"""Composite Masked Multi-Task Losses for OffTarget-MPNN.

Implements the loss formulations from ``DESIGN_QuADMET_GPT_MLP.md`` and
``MLP_Design_SigLIP_SoftInfoNCS.md``:
  1. Autoregressive Cross-Entropy (with label smoothing 0.05) over hierarchical
     pocket Semantic IDs ``[z_1 (Leiden cluster), z_2, z_3, z_4 (RQ-VAE)]``.
  2. SigLIP pairwise sigmoid contrastive loss between compound representations
     and ProteinMPNN SE(3) pocket vectors (polypharmacology-safe, batch-size robust).
  3. Affinity- & Leiden-Cluster-Weighted Soft-InfoNCE loss on the interpolated
     GPT + Similarity MLP continuous interaction matrix, turning sparse drug-target
     pairs into a smooth continuous pharmacological surface across protein classes.
  4. Masked Smooth-L1 (Huber) loss for standardized ADMET regression tasks.
  5. Masked Asymmetric Loss (ASL) for imbalanced ADMET classification tasks.
  6. Huber + Pairwise RankNet margin loss for PLINDER ``pAffinity`` regression.
  7. Pocket residue sequence Cross-Entropy loss in ProteinMPNN's 21-AA space.
  8. Learnable homoscedastic uncertainty weighting across modalities.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MaskedAsymmetricLoss(nn.Module):
    """Asymmetric focal binary cross-entropy for imbalanced toxicity / CYP endpoints."""

    def __init__(self, gamma_neg: float = 2.0, gamma_pos: float = 0.5, clip: float = 0.02):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
        if mask.sum() == 0:
            return logits.sum() * 0.0
        probs = torch.sigmoid(logits)
        xs_pos = probs
        xs_neg = 1.0 - probs
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp_min(1e-7))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp_min(1e-7))
        loss = -(los_pos + los_neg)

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            weight = torch.pow((1.0 - pt).clamp_min(1e-7), one_sided_gamma)
            loss = loss * weight

        return (loss * mask).sum() / mask.sum().clamp_min(1.0)


class SigLIPLoss(nn.Module):
    """Pairwise sigmoid contrastive loss (handles many-to-many polypharmacology & small batches)."""

    def __init__(self, init_temp: float = 10.0, init_bias: float = -5.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.log(torch.tensor(init_temp, dtype=torch.float32)))
        self.bias = nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))

    def forward(
        self,
        lig_emb: Tensor,
        pkt_emb: Tensor,
        leiden_ids: Tensor | None = None,
    ) -> Tensor:
        if lig_emb.size(0) == 0:
            return lig_emb.sum() * 0.0
        z_l = F.normalize(lig_emb, dim=-1)
        z_p = F.normalize(pkt_emb, dim=-1)
        temp = self.log_temp.exp().clamp(1.0, 50.0)
        logits = temp * (z_l @ z_p.T) + self.bias  # [B, B]

        n = z_l.size(0)
        # Diagonal pairs are true crystal complexes (+1); off-diagonal are (-1).
        # If two items share identical pocket embedding (>0.999 cosine), treat as positive too!
        pkt_sim = (z_p @ z_p.T).detach()
        pos_mask = torch.eye(n, dtype=torch.bool, device=z_l.device) | (pkt_sim > 0.995)
        labels = torch.where(pos_mask, torch.ones_like(logits), -torch.ones_like(logits))

        # Downweight same-Leiden-cluster off-diagonals slightly so homologous pockets aren't pushed too far apart
        weights = torch.ones_like(logits)
        if leiden_ids is not None:
            same_cluster = (leiden_ids.unsqueeze(1) == leiden_ids.unsqueeze(0)) & (~pos_mask)
            weights = torch.where(same_cluster, torch.full_like(weights, 0.5), weights)

        loss = -F.logsigmoid(labels * logits) * weights
        return loss.mean()


class AffinityClusterSoftInfoNCELoss(nn.Module):
    """Soft-InfoNCE over the interpolated GPT + Similarity MLP continuous matrix.

    Constructs smooth target distributions over batch pockets by combining:
      - Exact complex match + ProteinMPNN SE(3) pocket cosine similarity
      - Same STRING Leiden protein cluster bonus
      - Normalized pAffinity potency weighting
    """

    def __init__(self, temperature: float = 0.15, pocket_temp: float = 0.20):
        super().__init__()
        self.temperature = temperature
        self.pocket_temp = pocket_temp

    def forward(
        self,
        sim_matrix: Tensor,
        pkt_emb: Tensor,
        p_affinity: Tensor,
        leiden_ids: Tensor,
    ) -> Tensor:
        """
        Args:
            sim_matrix: [B_pl, B_pl] interpolated joint similarity logits (S^joint)
            pkt_emb:    [B_pl, D] true ProteinMPNN pocket vectors
            p_affinity: [B_pl] pAffinity in [3, 12]
            leiden_ids: [B_pl] Leiden cluster indices in [0..9]
        """
        n = sim_matrix.size(0)
        if n < 2:
            return sim_matrix.sum() * 0.0

        with torch.no_grad():
            z_p = F.normalize(pkt_emb, dim=-1)
            pkt_cos = z_p @ z_p.T  # [-1, 1]
            same_cl = (leiden_ids.unsqueeze(1) == leiden_ids.unsqueeze(0)).float()
            aff_norm = ((p_affinity - 5.0) / 4.0).clamp(-0.5, 1.5)  # potency boost for high-affinity pairs
            eye = torch.eye(n, device=sim_matrix.device)

            # Soft target logits: diagonal dominates, but homologous high-Cosine/same-Leiden pockets get smooth mass
            soft_logits = (pkt_cos / self.pocket_temp) + 0.75 * same_cl + 3.5 * eye + 0.5 * aff_norm.unsqueeze(1) * eye
            q_soft = F.softmax(soft_logits, dim=-1)

        log_p = F.log_softmax(sim_matrix / self.temperature, dim=-1)
        loss_l2p = -(q_soft * log_p).sum(dim=-1).mean()
        log_p_t = F.log_softmax(sim_matrix.T / self.temperature, dim=-1)
        loss_p2l = -(q_soft.T * log_p_t).sum(dim=-1).mean()
        return 0.5 * (loss_l2p + loss_p2l)


def ranknet_pairwise_loss(pred_aff: Tensor, true_aff: Tensor, margin_min_diff: float = 0.35) -> Tensor:
    """Pairwise potency ordering loss (RankNet) for pairs differing by >= margin_min_diff log units."""
    if pred_aff.numel() < 2:
        return pred_aff.sum() * 0.0
    diff_true = true_aff.unsqueeze(1) - true_aff.unsqueeze(0)
    valid = diff_true > margin_min_diff
    if not valid.any():
        return pred_aff.sum() * 0.0
    diff_pred = pred_aff.unsqueeze(1) - pred_aff.unsqueeze(0)
    return F.softplus(-diff_pred[valid]).mean()


class CompositeOffTargetLoss(nn.Module):
    """Homoscedastic uncertainty-weighted composite multi-task loss."""

    def __init__(self, reg_indices: list[int], cls_indices: list[int], label_smoothing: float = 0.05):
        super().__init__()
        self.reg_indices = reg_indices
        self.cls_indices = cls_indices
        self.label_smoothing = label_smoothing

        self.asl = MaskedAsymmetricLoss(gamma_neg=1.5, gamma_pos=0.25, clip=0.01)
        self.siglip = SigLIPLoss()
        self.soft_infonce = AffinityClusterSoftInfoNCELoss()

        # Learnable log-variances s_k = log(sigma_k^2) for 6 task groups:
        #   0: ADMET (GPT + refined MLP)
        #   1: Autoregressive Pocket Semantic IDs
        #   2: SigLIP + Soft-InfoNCE Contrastive Alignment
        #   3: Binding Affinity (Huber + RankNet)
        #   4: Pocket Amino-Acid Sequence Cross-Entropy
        #   5: Cross-modal ADMET imputation consistency (GPT <-> Refined MLP)
        self.log_vars = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def _weighted_term(self, idx: int, loss_val: Tensor, active: bool) -> Tensor:
        if not active:
            return loss_val * 0.0
        s = self.log_vars[idx].clamp(-3.0, 3.0)
        return 0.5 * torch.exp(-s) * loss_val + 0.5 * s

    def compute_admet_loss(self, preds: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
        """Per-active-endpoint balanced multi-task ADMET loss (Smooth-L1 + BCE/ASL)."""
        task_losses: list[Tensor] = []
        if self.reg_indices:
            p_reg = preds[:, self.reg_indices]
            t_reg = targets[:, self.reg_indices]
            m_reg = mask[:, self.reg_indices]
            cnt_reg = m_reg.sum(dim=0)
            huber = F.smooth_l1_loss(p_reg, t_reg, reduction="none", beta=0.5) * m_reg
            active_reg = cnt_reg > 0.5
            if active_reg.any():
                task_losses.append((huber[:, active_reg].sum(dim=0) / cnt_reg[active_reg]))

        if self.cls_indices:
            p_cls = preds[:, self.cls_indices]
            t_cls = targets[:, self.cls_indices]
            m_cls = mask[:, self.cls_indices]
            cnt_cls = m_cls.sum(dim=0)
            active_cls = cnt_cls > 0.5
            if active_cls.any():
                bce = F.binary_cross_entropy_with_logits(p_cls, t_cls, reduction="none") * m_cls
                bce_per_task = bce[:, active_cls].sum(dim=0) / cnt_cls[active_cls]
                asl_mean = self.asl(p_cls, t_cls, m_cls)
                task_losses.append(0.75 * bce_per_task + 0.25 * asl_mean)

        if not task_losses:
            return preds.sum() * 0.0
        return torch.cat(task_losses, dim=0).mean()

    def forward(self, model_out: dict[str, Tensor], batch: dict[str, Tensor]) -> dict[str, Tensor]:
        device = batch["z"].device
        has_admet = bool(batch["admet_mask"].sum().item() > 0)
        plinder_mask: Tensor = batch["has_pocket"].bool()
        n_pl = int(plinder_mask.sum().item())
        has_plinder = n_pl > 0

        # 1. ADMET Loss (supervises both initial GPT readout and final Similarity-MLP refined readout)
        if has_admet:
            l_admet_gpt = self.compute_admet_loss(
                model_out["admet_gpt_logits"], batch["admet_targets"], batch["admet_mask"]
            )
            l_admet_final = self.compute_admet_loss(
                model_out["admet_final_logits"], batch["admet_targets"], batch["admet_mask"]
            )
            loss_admet = 0.35 * l_admet_gpt + 0.65 * l_admet_final
        else:
            loss_admet = torch.zeros((), device=device)

        # 2. Autoregressive Pocket Semantic IDs [z_1 (0..9), z_2, z_3, z_4 (0..K-1)]
        if has_plinder:
            ar_losses = []
            true_codes = batch["pocket_codes"][plinder_mask]  # [B_pl, 4]
            for step_i, logits_step in enumerate(model_out["pocket_code_logits"]):
                step_l = F.cross_entropy(
                    logits_step[plinder_mask],
                    true_codes[:, step_i],
                    label_smoothing=self.label_smoothing,
                )
                ar_losses.append(step_l)
            loss_ar = sum(ar_losses) / len(ar_losses)
        else:
            loss_ar = torch.zeros((), device=device)

        # 3. SigLIP + Affinity/Cluster Soft-InfoNCE + Continuous ProteinMPNN Cosine Alignment
        if has_plinder:
            true_pkt = F.normalize(batch["pocket_emb_256"][plinder_mask], dim=-1)
            pred_pkt = F.normalize(model_out["pred_pocket_emb"][plinder_mask], dim=-1)
            lig_emb_pl = model_out["compound_proj"][plinder_mask]
            leiden_pl = batch["pocket_codes"][plinder_mask, 0]
            aff_pl = batch["p_affinity"][plinder_mask]

            l_cos = (1.0 - (pred_pkt * true_pkt).sum(dim=-1)).mean()
            l_siglip = self.siglip(lig_emb_pl, true_pkt, leiden_ids=leiden_pl)

            # Pairwise interpolated similarity matrix across PLINDER items in the batch
            pair_joint: Tensor = model_out["batch_pair_joint_sim"]
            l_soft_nce = (
                self.soft_infonce(pair_joint, true_pkt, aff_pl, leiden_pl)
                if pair_joint.size(0) >= 2
                else torch.zeros((), device=device)
            )
            loss_contrast = l_cos + l_siglip + l_soft_nce
        else:
            loss_contrast = torch.zeros((), device=device)

        # 4. Binding Affinity Loss (GPT head + Similarity MLP pairwise diagonal + RankNet + distant-fold selectivity margin)
        if has_plinder:
            aff_true = batch["p_affinity"][plinder_mask]
            aff_gpt = model_out["pred_affinity_gpt"][plinder_mask]
            aff_mlp = model_out["pred_affinity_mlp_diag"]
            l_aff_huber = 0.5 * F.smooth_l1_loss(aff_gpt, aff_true, beta=0.5) + 0.5 * F.smooth_l1_loss(
                aff_mlp, aff_true, beta=0.5
            )
            aff_joint = 0.5 * (aff_gpt + aff_mlp)
            l_rank = ranknet_pairwise_loss(aff_joint, aff_true)

            # Anchor structurally & functionally unrelated off-diagonal pockets toward basal weak/non-binding (<=4.75)
            l_neg_aff = torch.zeros((), device=device)
            pair_aff = model_out.get("batch_pair_pred_aff")
            if pair_aff is not None and pair_aff.size(0) >= 2:
                with torch.no_grad():
                    z_p = F.normalize(batch["pocket_emb_256"][plinder_mask], dim=-1)
                    pkt_cos = z_p @ z_p.T
                    leiden_pl = batch["pocket_codes"][plinder_mask, 0]
                    diff_cl = leiden_pl.unsqueeze(1) != leiden_pl.unsqueeze(0)
                    non_homol = diff_cl & (pkt_cos < 0.20)
                if non_homol.any():
                    l_neg_aff = F.relu(pair_aff[non_homol] - 4.75).mean()

            loss_affinity = l_aff_huber + 0.4 * l_rank + 0.25 * l_neg_aff
        else:
            loss_affinity = torch.zeros((), device=device)

        # 5. Pocket Amino-Acid Sequence Loss (ProteinMPNN 21-AA vocabulary)
        if has_plinder:
            seq_logits = model_out["pocket_seq_logits"][plinder_mask]  # [B_pl, L_max, 21]
            seq_targets = batch["pocket_seq_tokens"][plinder_mask]    # [B_pl, L_max], -100 for pad
            valid_tok = seq_targets >= 0
            if valid_tok.any():
                loss_seq = F.cross_entropy(
                    seq_logits.reshape(-1, seq_logits.size(-1)),
                    seq_targets.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=0.05,
                )
            else:
                loss_seq = torch.zeros((), device=device)
        else:
            loss_seq = torch.zeros((), device=device)

        # 6. Imputation Consistency Regularizer on unlabeled ADMET slots (keeps imputed PLINDER ADMET calibrated)
        unlabeled_mask = 1.0 - batch["admet_mask"]
        if unlabeled_mask.sum() > 0:
            diff_imp = F.smooth_l1_loss(
                model_out["admet_final_logits"],
                model_out["admet_gpt_logits"].detach(),
                reduction="none",
                beta=0.5,
            )
            loss_impute_reg = 0.15 * (diff_imp * unlabeled_mask).sum() / unlabeled_mask.sum().clamp_min(1.0)
        else:
            loss_impute_reg = torch.zeros((), device=device)

        total_loss = (
            self._weighted_term(0, loss_admet, has_admet)
            + self._weighted_term(1, loss_ar, has_plinder)
            + self._weighted_term(2, loss_contrast, has_plinder)
            + self._weighted_term(3, loss_affinity, has_plinder)
            + self._weighted_term(4, loss_seq, has_plinder)
            + self._weighted_term(5, loss_impute_reg, bool(unlabeled_mask.sum().item() > 0))
        )

        return {
            "loss": total_loss,
            "loss_admet": loss_admet.detach(),
            "loss_ar_pocket": loss_ar.detach(),
            "loss_contrastive": loss_contrast.detach(),
            "loss_affinity": loss_affinity.detach(),
            "loss_pocket_seq": loss_seq.detach(),
            "loss_impute_reg": loss_impute_reg.detach(),
        }

"""Unified OffTarget-MPNN Architecture & Vanilla QuADMET-Former Baseline.

Architecture of ``OffTargetMPNN`` (``DESIGN_QuADMET_GPT_MLP.md``):
  1. Compound SE(3) + Topological Encoder:
       - ``QuADMETFormerBackbone`` (TorchMD-NET pretrained on QMugs + E3FP) ->
         per-atom contracted SE(3)-invariant features [N, 386] + QM molecule descriptors [B, 1027].
       - Concatenated per atom with RDKit SE(3)-chiral & pharmacophore vector [N, 32]
         -> 2-layer Adapter MLP (418 -> d_model) -> unpooled atom tokens [h_1 .. h_M]
         (non-polar C-H hydrogens masked out after all-atom 3D message passing).
       - Global RDKit Chiral Morgan + MACCS + 2D physchem [B, 1211] + QM descriptors [B, 1027]
         -> Residual MLP -> K_fp=4 Global Context Tokens [CPD_GLOBAL_1 .. 4].

  2. Unified Prefix-Causal GPT Sequence:
       [CPD_GLOBAL_1..4, h_1..h_M]          (Stage 1: Bidirectional Ligand Prefix)
       -> [<ADMET_1> .. <ADMET_22>]         (Stage 2: Intrinsic ADMET Queries -> GPT ADMET readout
                                             that causally conditions downstream off-target tokens!)
       -> [<PKT_BOS>, z_1, z_2, z_3]        (Stage 3a: Autoregressive Pocket Semantic IDs:
                                             z_1=Leiden CL1..CL10, z_2..z_4=RQ-VAE ProteinMPNN IDs)
       -> [<PKT_LATENT>]                    (Stage 3b: Continuous ProteinMPNN SE(3) pocket readout)
       -> [<AFFINITY_Q>]                    (Stage 4: Pocket-conditioned pAffinity readout)

  3. Contrastive Similarity & Homogeneous Cluster Imputation MLP:
       - Scores compound representation e_L against both batch pockets and a persistent
         Leiden-balanced PLINDER Pocket Prototype Bank across CL1..CL10 using
         [e_L || e_P || e_L * e_P || |e_L - e_P|].
       - Smoothly interpolates continuous MLP similarity S^MLP with sparse GPT attention/code
         similarity S^GPT via learnable gate gamma: S^joint = gamma * S^MLP + (1 - gamma) * S^GPT.
       - Feeds imputed off-target affinity & Leiden-cluster interaction profile back into the
         ADMET Refinement Residual MLP to boost TDC ADMET accuracy via 3D pocket transfer learning.

  4. Ligand-Conditioned ProteinMPNN Pocket Sequence Decoder:
       - Cross-attends from L_max=32 pocket residue slots to [<PKT_LATENT>, h_1..h_M] and decodes
         21-letter amino acid probabilities via a head initialized directly from Vanilla
         ProteinMPNN's pretrained ``W_out`` weights!
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .chem_featurizer import ATOM_CHEM_DIM, GLOBAL_FP_DIM
from .quadmet_encoder import QuADMETFormerBackbone
from .rq_codebook import DEFAULT_RQ_CODEBOOK_SIZE, DEFAULT_RQ_LEVELS, NUM_LEIDEN_CLUSTERS
from .tdc_specs import NUM_ADMET_TASKS


@dataclass
class OffTargetModelConfig:
    d_model: int = 256
    n_gpt_layers: int = 4
    n_heads: int = 8
    dropout: float = 0.10
    num_global_fp_tokens: int = 4
    num_admet_tasks: int = NUM_ADMET_TASKS
    num_leiden_clusters: int = NUM_LEIDEN_CLUSTERS
    rq_levels: int = DEFAULT_RQ_LEVELS
    rq_codebook_size: int = DEFAULT_RQ_CODEBOOK_SIZE
    pocket_emb_dim: int = 256
    max_atom_tokens: int = 80
    max_pocket_seq_len: int = 32
    prototype_bank_size: int = 100  # 10 prototypes per Leiden cluster CL1..CL10


class PreNormTransformerBlock(nn.Module):
    """Clean Pre-LayerNorm Transformer block supporting arbitrary prefix-causal boolean masks."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        """
        Args:
            x: [B, T, D]
            attn_bias: [B * n_heads, T, T] additive float mask (0.0 allowed, -1e9 masked)
        """
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_bias.to(dtype=h.dtype), need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class TaskSpecificReadout(nn.Module):
    """Independent per-task linear hyperplanes and base-rate biases over [B, T, H] -> [B, T]."""

    def __init__(self, num_tasks: int, in_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_tasks, in_dim))
        self.bias = nn.Parameter(torch.zeros(num_tasks))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h: Tensor) -> Tensor:
        return (h * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)


class SimilarityImputationMLP(nn.Module):
    """Pairwise Compound-Pocket Similarity & Affinity MLP with Sparse-Continuous Interpolation."""

    def __init__(self, dim: int = 256, num_clusters: int = NUM_LEIDEN_CLUSTERS, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_clusters = num_clusters

        # Pairwise interaction feature [e_L || e_P || e_L * e_P || |e_L - e_P|] -> 4 * dim
        self.pair_net = nn.Sequential(
            nn.Linear(dim * 4, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
        )
        self.sim_logit_head = nn.Linear(dim, 1)
        self.affinity_head = nn.Linear(dim, 1)

        # Learnable interpolation gate gamma in (0, 1): S^joint = gamma * S^MLP + (1 - gamma) * S^GPT
        self.interp_logit = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))

    def score_pairs(self, lig_emb: Tensor, pkt_emb: Tensor) -> tuple[Tensor, Tensor]:
        """Score all B x P pairs between ``lig_emb`` [B, D] and ``pkt_emb`` [P, D].

        Returns:
            sim_logits: [B, P] compatibility logits
            pred_aff:   [B, P] predicted pAffinity in [3, 12] range (centered around 6.0)
        """
        b = lig_emb.size(0)
        p = pkt_emb.size(0)
        e_l = F.normalize(lig_emb, dim=-1).unsqueeze(1).expand(b, p, self.dim)
        e_p = F.normalize(pkt_emb, dim=-1).unsqueeze(0).expand(b, p, self.dim)
        pair_feat = torch.cat([e_l, e_p, e_l * e_p, torch.abs(e_l - e_p)], dim=-1)  # [B, P, 4D]
        h = self.pair_net(pair_feat)
        sim_logits = self.sim_logit_head(h).squeeze(-1)                              # [B, P]
        # Center affinity prior around median PLINDER pAffinity ~6.0
        pred_aff = 6.0 + 4.5 * torch.tanh(self.affinity_head(h).squeeze(-1) / 4.0)   # [B, P]
        return sim_logits, pred_aff

    def interpolate(self, sim_mlp: Tensor, sim_gpt: Tensor) -> Tensor:
        gamma = torch.sigmoid(self.interp_logit)
        return gamma * sim_mlp + (1.0 - gamma) * sim_gpt


class PocketSequenceDecoder(nn.Module):
    """Ligand- and <PKT_LATENT>-conditioned Pocket Sequence Decoder in ProteinMPNN's 21-AA space."""

    def __init__(self, d_model: int = 256, max_len: int = 32, dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        self.pos_queries = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.to_mpnn_hidden = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        # Exact shape of Vanilla ProteinMPNN W_out: Linear(128, 21)
        self.w_out = nn.Linear(128, 21)

    def init_from_proteinmpnn(self, weight: Tensor, bias: Tensor) -> None:
        with torch.no_grad():
            if self.w_out.weight.shape == weight.shape:
                self.w_out.weight.copy_(weight)
                self.w_out.bias.copy_(bias)

    def forward(self, pkt_latent_tok: Tensor, atom_tokens: Tensor, atom_pad_mask: Tensor) -> Tensor:
        """
        Args:
            pkt_latent_tok: [B, 1, D] GPT <PKT_LATENT> hidden state
            atom_tokens:    [B, M, D] Prefix atom + global tokens
            atom_pad_mask:  [B, M] bool (True where padded!)
        Returns:
            seq_logits: [B, max_len, 21]
        """
        bsz = pkt_latent_tok.size(0)
        memory = torch.cat([pkt_latent_tok, atom_tokens], dim=1)  # [B, 1+M, D]
        pkt_valid = torch.zeros((bsz, 1), dtype=torch.bool, device=pkt_latent_tok.device)
        mem_pad_mask = torch.cat([pkt_valid, atom_pad_mask], dim=1)

        q = self.pos_queries.expand(bsz, -1, -1) + pkt_latent_tok
        attn_out, _ = self.cross_attn(q, memory, memory, key_padding_mask=mem_pad_mask, need_weights=False)
        h = self.ln1(q + attn_out)
        h_128 = self.to_mpnn_hidden(h)
        return self.w_out(h_128)


class OffTargetMPNN(nn.Module):
    """Full OffTarget-MPNN Model (QuADMET-Former + Prefix-Causal GPT + Similarity Imputation MLP)."""

    def __init__(
        self,
        cfg: OffTargetModelConfig | None = None,
        quadmet_ckpt_path: str | Path | None = None,
        proteinmpnn_w_out: tuple[Tensor, Tensor] | None = None,
    ):
        super().__init__()
        self.cfg = cfg or OffTargetModelConfig()
        d = self.cfg.d_model

        # 1. Pretrained Vanilla QuADMET-Former SE(3) encoder
        self.quadmet = QuADMETFormerBackbone(ckpt_path=quadmet_ckpt_path)

        # Atom Adapter: [386 (QuADMET contracted scalar+vector+QM) + 32 (RDKit chiral/chem)] = 418 -> d_model
        self.atom_adapter = nn.Sequential(
            nn.Linear(386 + ATOM_CHEM_DIM, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Global Context Adapter: [1211 (RDKit Morgan+MACCS+Physchem) + 1027 (QuADMET E3FP+Dipole+HL)] = 2238 -> K*d
        global_in_dim = GLOBAL_FP_DIM + 1027
        self.global_adapter = nn.Sequential(
            nn.Linear(global_in_dim, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d * 2, self.cfg.num_global_fp_tokens * d),
        )
        self.global_token_norm = nn.LayerNorm(d)
        self.global_pos_emb = nn.Parameter(torch.randn(1, self.cfg.num_global_fp_tokens, d) * 0.02)

        # 2. Learnable Prefix-Causal GPT query & autoregressive embeddings
        self.admet_queries = nn.Parameter(torch.randn(1, self.cfg.num_admet_tasks, d) * 0.02)
        self.pkt_bos_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pkt_latent_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.affinity_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Embeddings for teacher-forced / autoregressively generated discrete pocket tokens [z_1, z_2, z_3]
        self.leiden_code_emb = nn.Embedding(self.cfg.num_leiden_clusters, d)
        self.rq_code_embs = nn.ModuleList(
            [nn.Embedding(self.cfg.rq_codebook_size, d) for _ in range(self.cfg.rq_levels)]
        )
        self.causal_step_pos = nn.Parameter(
            torch.randn(1, self.cfg.num_admet_tasks + 1 + self.cfg.rq_levels + 2, d) * 0.02
        )

        # Prefix-Causal GPT Transformer Stack
        self.gpt_blocks = nn.ModuleList(
            [PreNormTransformerBlock(d, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_gpt_layers)]
        )
        self.gpt_final_ln = nn.LayerNorm(d)

        # Stage 2 GPT Intrinsic ADMET Readout Heads (shared hidden trunk + independent per-task hyperplanes)
        self.admet_gpt_trunk = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
        )
        self.admet_gpt_head = TaskSpecificReadout(self.cfg.num_admet_tasks, d // 2)

        # Stage 3a Autoregressive Pocket Code Classification Heads:
        #   <PKT_BOS> -> z_1 (Leiden cluster 0..9)
        #   z_1       -> z_2 (RQ level 0)
        #   z_2       -> z_3 (RQ level 1)
        #   z_3       -> z_4 (RQ level 2)
        self.head_z1_leiden = nn.Linear(d, self.cfg.num_leiden_clusters)
        self.heads_z_rq = nn.ModuleList(
            [nn.Linear(d, self.cfg.rq_codebook_size) for _ in range(self.cfg.rq_levels)]
        )

        # Stage 3b Continuous ProteinMPNN Pocket Projection (<PKT_LATENT> -> 256-dim ProteinMPNN space)
        self.pocket_latent_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, self.cfg.pocket_emb_dim),
        )
        self.compound_proj_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, self.cfg.pocket_emb_dim),
        )

        # Stage 4 GPT Joint Binding Affinity Head
        self.affinity_gpt_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

        # 3. Contrastive Similarity & Homogeneous Cluster Imputation MLP
        self.similarity_mlp = SimilarityImputationMLP(
            dim=self.cfg.pocket_emb_dim,
            num_clusters=self.cfg.num_leiden_clusters,
            dropout=self.cfg.dropout,
        )

        # Persistent Leiden-Balanced Pocket Prototype Bank (populated from PLINDER training pockets, saved in state_dict!)
        proto_init = F.normalize(torch.randn(self.cfg.prototype_bank_size, self.cfg.pocket_emb_dim), dim=-1)
        proto_clusters = torch.arange(self.cfg.prototype_bank_size) % self.cfg.num_leiden_clusters
        self.register_buffer("prototype_pockets", proto_init)
        self.register_buffer("prototype_clusters", proto_clusters)
        self.register_buffer("prototype_initialized", torch.tensor(False))

        # Off-target -> ADMET Refinement Residual MLP:
        # Combines [g_ADMET_k (d) || compound_proj (256) || attn_pooled_pocket (256) || cluster_aff_10 (10) || cluster_prob_10 (10)]
        refine_in = d + self.cfg.pocket_emb_dim * 2 + self.cfg.num_leiden_clusters * 2
        self.admet_refine_trunk = nn.Sequential(
            nn.Linear(refine_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d // 2),
            nn.SiLU(),
        )
        self.admet_refine_head = TaskSpecificReadout(self.cfg.num_admet_tasks, d // 2)
        self.admet_refine_gate = nn.Parameter(torch.full((1, self.cfg.num_admet_tasks), 0.35))

        # Target regression standardization buffers (mean/std fitted strictly on training split)
        self.register_buffer("admet_target_mean", torch.zeros(self.cfg.num_admet_tasks))
        self.register_buffer("admet_target_std", torch.ones(self.cfg.num_admet_tasks))

        # 4. Pocket Sequence Decoder (initialized with Vanilla ProteinMPNN W_out)
        self.pocket_seq_decoder = PocketSequenceDecoder(
            d_model=d,
            max_len=self.cfg.max_pocket_seq_len,
            dropout=self.cfg.dropout,
        )
        if proteinmpnn_w_out is not None:
            self.pocket_seq_decoder.init_from_proteinmpnn(*proteinmpnn_w_out)

    def set_prototype_bank(self, pocket_embs: Tensor, cluster_ids: Tensor) -> None:
        """Populate the persistent Leiden-balanced PLINDER prototype bank (no test leakage)."""
        with torch.no_grad():
            k = min(pocket_embs.size(0), self.cfg.prototype_bank_size)
            normed = F.normalize(pocket_embs[:k].to(self.prototype_pockets.device, dtype=torch.float32), dim=-1)
            self.prototype_pockets[:k].copy_(normed)
            self.prototype_clusters[:k].copy_(cluster_ids[:k].to(self.prototype_clusters.device))
            if k < self.cfg.prototype_bank_size:
                reps = (self.cfg.prototype_bank_size + k - 1) // k
                self.prototype_pockets.copy_(normed.repeat(reps, 1)[: self.cfg.prototype_bank_size])
                self.prototype_clusters.copy_(
                    cluster_ids[:k].to(self.prototype_clusters.device).repeat(reps)[: self.cfg.prototype_bank_size]
                )
            self.prototype_initialized.fill_(True)

    def set_admet_normalization(self, mean: Tensor, std: Tensor) -> None:
        with torch.no_grad():
            self.admet_target_mean.copy_(mean.to(self.admet_target_mean.device, dtype=torch.float32))
            self.admet_target_std.copy_(std.clamp_min(1e-6).to(self.admet_target_std.device, dtype=torch.float32))

    def _pack_prefix_tokens(
        self,
        atom_inv: Tensor,
        atom_chem: Tensor,
        batch_idx: Tensor,
        keep_mask: Tensor,
        global_fp: Tensor,
        mol_qm: Tensor,
        kept_flat_idx: Tensor | None = None,
        kept_batch_idx: Tensor | None = None,
        kept_slot_idx: Tensor | None = None,
        max_kept_atoms: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Build padded ligand prefix [B, K_fp + M_max, D] and padding boolean mask (True = padded)."""
        bsz = global_fp.size(0)
        d = self.cfg.d_model
        k_fp = self.cfg.num_global_fp_tokens

        atom_proj = self.atom_adapter(torch.cat([atom_inv, atom_chem], dim=-1))  # [N_all, D]
        glob_raw = self.global_adapter(torch.cat([global_fp, mol_qm], dim=-1)).view(bsz, k_fp, d)
        glob_toks = self.global_token_norm(glob_raw + self.global_pos_emb)        # [B, K_fp, D]

        if (
            kept_flat_idx is not None
            and kept_batch_idx is not None
            and kept_slot_idx is not None
            and max_kept_atoms is not None
        ):
            # Zero-sync vectorized scatter into padded tensor!
            max_m = max(1, min(int(max_kept_atoms), self.cfg.max_atom_tokens))
            padded_atoms = atom_proj.new_zeros((bsz, max_m, d))
            atom_pad = torch.ones((bsz, max_m), dtype=torch.bool, device=atom_proj.device)
            if int(max_kept_atoms) > self.cfg.max_atom_tokens:
                in_cap = kept_slot_idx < max_m
                f_idx = kept_flat_idx[in_cap]
                b_idx = kept_batch_idx[in_cap]
                s_idx = kept_slot_idx[in_cap]
            else:
                f_idx, b_idx, s_idx = kept_flat_idx, kept_batch_idx, kept_slot_idx
            padded_atoms[b_idx, s_idx] = atom_proj[f_idx]
            atom_pad[b_idx, s_idx] = False
        else:
            # Fallback when called directly without pre-collated indices
            mol_atoms: list[Tensor] = []
            max_m = 1
            for b_i in range(bsz):
                sel = (batch_idx == b_i) & keep_mask
                if not sel.any():
                    sel = batch_idx == b_i
                toks_b = atom_proj[sel][: self.cfg.max_atom_tokens]
                mol_atoms.append(toks_b)
                if toks_b.size(0) > max_m:
                    max_m = toks_b.size(0)

            padded_atoms = atom_proj.new_zeros((bsz, max_m, d))
            atom_pad = torch.ones((bsz, max_m), dtype=torch.bool, device=atom_proj.device)
            for b_i, toks_b in enumerate(mol_atoms):
                m_len = toks_b.size(0)
                padded_atoms[b_i, :m_len] = toks_b
                atom_pad[b_i, :m_len] = False

        prefix_tokens = torch.cat([glob_toks, padded_atoms], dim=1)  # [B, K_fp + max_m, D]
        glob_pad = torch.zeros((bsz, k_fp), dtype=torch.bool, device=atom_proj.device)
        prefix_pad_mask = torch.cat([glob_pad, atom_pad], dim=1)     # [B, L_pref]

        valid_f = (~prefix_pad_mask).float().unsqueeze(-1)
        mean_pref = (prefix_tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        compound_summary = torch.cat([glob_toks[:, 0, :], mean_pref], dim=-1)  # [B, 2D]

        return prefix_tokens, prefix_pad_mask, compound_summary

    def _build_prefix_causal_bias(self, prefix_pad_mask: Tensor, n_causal: int) -> Tensor:
        """Create [B * n_heads, L_pref + n_causal, L_pref + n_causal] additive attention mask.

        - Prefix tokens attend bidirectionally to all non-padded prefix tokens (never to causal tokens).
        - Causal tokens attend to all non-padded prefix tokens AND causally (j <= i) to causal tokens.
        """
        bsz, l_pref = prefix_pad_mask.shape
        t_tot = l_pref + n_causal
        device = prefix_pad_mask.device

        # Base allowed matrix [T, T]
        allow = torch.zeros((t_tot, t_tot), dtype=torch.bool, device=device)
        allow[:, :l_pref] = True  # Everyone can attend to ligand prefix
        causal_tril = torch.tril(torch.ones((n_causal, n_causal), dtype=torch.bool, device=device))
        allow[l_pref:, l_pref:] = causal_tril

        # Combine with per-sample key padding on prefix [B, 1, T]
        key_pad = torch.zeros((bsz, t_tot), dtype=torch.bool, device=device)
        key_pad[:, :l_pref] = prefix_pad_mask
        allow_b = allow.unsqueeze(0) & (~key_pad.unsqueeze(1))  # [B, T, T]

        bias = torch.where(allow_b, torch.zeros((1,), device=device), torch.full((1,), -1e9, device=device))
        # Expand across attention heads -> [B * n_heads, T, T]
        bias_heads = bias.unsqueeze(1).expand(bsz, self.cfg.n_heads, t_tot, t_tot).reshape(
            bsz * self.cfg.n_heads, t_tot, t_tot
        )
        return bias_heads

    def _run_gpt_and_heads(
        self,
        prefix_tokens: Tensor,
        prefix_pad_mask: Tensor,
        compound_summary: Tensor,
        pocket_codes_tf: Tensor | None = None,
    ) -> dict[str, Tensor | list[Tensor]]:
        """Run Prefix-Causal GPT (teacher-forced when ``pocket_codes_tf`` provided, greedy rollout otherwise)."""
        bsz, l_pref, d = prefix_tokens.shape
        n_admet = self.cfg.num_admet_tasks

        # If no teacher-forced codes are supplied (e.g. TDC molecules or inference), do fast greedy rollout
        # of [z_1, z_2, z_3] first, or single-pass when teacher-forced!
        if pocket_codes_tf is None:
            codes_work = torch.zeros((bsz, 1 + self.cfg.rq_levels), dtype=torch.long, device=prefix_tokens.device)
            # Autoregressively roll out z_1, z_2, z_3 so <PKT_LATENT> & <AFFINITY_Q> see self-consistent discrete tokens
            for step_k in range(self.cfg.rq_levels):
                partial = self._forward_gpt_sequence(prefix_tokens, prefix_pad_mask, codes_work)
                if step_k == 0:
                    codes_work[:, 0] = partial["code_logits"][0].argmax(dim=-1)
                else:
                    codes_work[:, step_k] = partial["code_logits"][step_k].argmax(dim=-1)
            gpt_res = self._forward_gpt_sequence(prefix_tokens, prefix_pad_mask, codes_work)
            codes_work[:, -1] = gpt_res["code_logits"][-1].argmax(dim=-1)
        else:
            # For mixed batches (some PLINDER rows with true codes, some TDC rows without):
            # fill non-pocket rows via a detached greedy pass or zero code, then teacher-force PLINDER rows
            gpt_res = self._forward_gpt_sequence(prefix_tokens, prefix_pad_mask, pocket_codes_tf.clamp_min(0))
            codes_work = pocket_codes_tf.clamp_min(0)

        h_prefix = gpt_res["h_prefix"]        # [B, L_pref, D] contextualized SE(3)-Transformer prefix
        h_admet = gpt_res["h_admet"]          # [B, 22, D]
        h_pkt_lat = gpt_res["h_pkt_latent"]   # [B, 1, D]
        h_aff = gpt_res["h_affinity"]         # [B, 1, D]
        code_logits: list[Tensor] = gpt_res["code_logits"]

        # Contextualized post-Transformer compound representation (residual with pre-GPT summary)
        valid_f = (~prefix_pad_mask).to(dtype=h_prefix.dtype).unsqueeze(-1)
        mean_h_pref = (h_prefix * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        ctx_compound_summary = compound_summary + torch.cat([h_prefix[:, 0, :], mean_h_pref], dim=-1)

        admet_gpt_logits = self.admet_gpt_head(self.admet_gpt_trunk(h_admet))               # [B, 22]
        pred_pkt_emb = F.normalize(self.pocket_latent_proj(h_pkt_lat.squeeze(1)), dim=-1)   # [B, 256]
        compound_proj = F.normalize(self.compound_proj_head(ctx_compound_summary), dim=-1)  # [B, 256]
        pred_aff_gpt = 6.0 + 4.5 * torch.tanh(self.affinity_gpt_head(h_aff.squeeze(1)).squeeze(-1) / 4.0)  # [B]

        # Prototype Bank Continuous Imputation across all 10 STRING Leiden Clusters (CL1..CL10)
        sim_mlp_proto, aff_mlp_proto = self.similarity_mlp.score_pairs(compound_proj, self.prototype_pockets)  # [B, P]
        # Sparse/structured GPT score over prototype bank: cosine(<PKT_LATENT>, proto) + Leiden log-prob
        leiden_logp = F.log_softmax(code_logits[0], dim=-1)  # [B, 10]
        sim_gpt_proto = 5.0 * (pred_pkt_emb @ self.prototype_pockets.T) + leiden_logp[:, self.prototype_clusters]
        sim_joint_proto = self.similarity_mlp.interpolate(sim_mlp_proto, sim_gpt_proto)  # [B, P]

        attn_proto = F.softmax(sim_joint_proto, dim=-1)                     # [B, P]
        imputed_pocket_ctx = attn_proto @ self.prototype_pockets            # [B, 256]

        # Vectorized homogeneous Leiden-cluster-level pooled affinity & binding propensity [B, 10] (zero GPU syncs)
        leiden_probs = F.softmax(code_logits[0], dim=-1)                    # [B, 10]
        c_oh = F.one_hot(self.prototype_clusters.clamp(0, self.cfg.num_leiden_clusters - 1), num_classes=self.cfg.num_leiden_clusters)
        c_mask_bp = c_oh.T.unsqueeze(0).bool()                              # [1, 10, P]
        masked_sim = sim_joint_proto.unsqueeze(1).masked_fill(~c_mask_bp, -1e9)
        w_clusters = F.softmax(masked_sim, dim=-1) * c_mask_bp.to(dtype=sim_joint_proto.dtype)
        cluster_aff_vec = (w_clusters * aff_mlp_proto.unsqueeze(1)).sum(dim=-1) / 10.0  # [B, 10]
        cluster_prob_vec = leiden_probs                                                 # [B, 10]

        # Off-target-informed ADMET Refinement MLP (Group-Lifted Interaction Context -> ADMET)
        shared_off_ctx = torch.cat(
            [compound_proj, imputed_pocket_ctx, cluster_aff_vec, cluster_prob_vec], dim=-1
        )  # [B, 256 + 256 + 20 = 532]
        shared_exp = shared_off_ctx.unsqueeze(1).expand(bsz, n_admet, -1)
        refine_delta = self.admet_refine_head(
            self.admet_refine_trunk(torch.cat([h_admet, shared_exp], dim=-1))
        )  # [B, 22]
        admet_final_logits = admet_gpt_logits + torch.tanh(self.admet_refine_gate) * refine_delta

        # Pocket Sequence Decoder (ProteinMPNN 21-AA space)
        seq_logits = self.pocket_seq_decoder(h_pkt_lat, prefix_tokens, prefix_pad_mask)  # [B, L_max, 21]

        return {
            "admet_gpt_logits": admet_gpt_logits,
            "admet_final_logits": admet_final_logits,
            "pocket_code_logits": code_logits,
            "pred_pocket_codes": codes_work,
            "pred_pocket_emb": pred_pkt_emb,
            "compound_proj": compound_proj,
            "imputed_pocket_ctx": imputed_pocket_ctx,
            "group_lifted_emb": shared_off_ctx,
            "pred_affinity_gpt": pred_aff_gpt,
            "pocket_seq_logits": seq_logits,
            "leiden_probs": leiden_probs,
            "cluster_imputed_pAffinity": cluster_aff_vec * 10.0,
            "proto_joint_sim": sim_joint_proto,
            "proto_pred_affinity": aff_mlp_proto,
        }

    def _forward_gpt_sequence(
        self,
        prefix_tokens: Tensor,
        prefix_pad_mask: Tensor,
        codes: Tensor,
    ) -> dict[str, Tensor | list[Tensor]]:
        """Single forward pass of the Prefix-Causal GPT given prefix and token inputs [z_1, z_2, z_3]."""
        bsz = prefix_tokens.size(0)
        n_admet = self.cfg.num_admet_tasks

        # Input tokens after prefix:
        #   [0 .. 21]        : <ADMET_1..22>
        #   [22]             : <PKT_BOS>   -> predicts z_1 (Leiden cluster)
        #   [23]             : emb(z_1)    -> predicts z_2 (RQ level 0)
        #   [24]             : emb(z_2)    -> predicts z_3 (RQ level 1)
        #   [25]             : emb(z_3)    -> predicts z_4 (RQ level 2)
        #   [26]             : <PKT_LATENT> -> continuous ProteinMPNN pocket embedding
        #   [27]             : <AFFINITY_Q> -> pocket-conditioned pAffinity
        z1_tok = self.leiden_code_emb(codes[:, 0].clamp(0, self.cfg.num_leiden_clusters - 1)).unsqueeze(1)
        rq_in_toks = [
            self.rq_code_embs[lvl](codes[:, 1 + lvl].clamp(0, self.cfg.rq_codebook_size - 1)).unsqueeze(1)
            for lvl in range(self.cfg.rq_levels - 1)
        ]

        causal_seq = torch.cat(
            [
                self.admet_queries.expand(bsz, -1, -1),
                self.pkt_bos_token.expand(bsz, -1, -1),
                z1_tok,
                *rq_in_toks,
                self.pkt_latent_query.expand(bsz, -1, -1),
                self.affinity_query.expand(bsz, -1, -1),
            ],
            dim=1,
        )
        n_causal = causal_seq.size(1)
        causal_seq = causal_seq + self.causal_step_pos[:, :n_causal, :]

        full_seq = torch.cat([prefix_tokens, causal_seq], dim=1)
        attn_bias = self._build_prefix_causal_bias(prefix_pad_mask, n_causal)

        h = full_seq
        for blk in self.gpt_blocks:
            h = blk(h, attn_bias)
        h = self.gpt_final_ln(h)

        l_pref = prefix_tokens.size(1)
        h_prefix = h[:, :l_pref, :]
        h_causal = h[:, l_pref:, :]

        h_admet = h_causal[:, :n_admet, :]
        idx_bos = n_admet
        code_logits: list[Tensor] = [self.head_z1_leiden(h_causal[:, idx_bos, :])]
        for lvl in range(self.cfg.rq_levels):
            code_logits.append(self.heads_z_rq[lvl](h_causal[:, idx_bos + 1 + lvl, :]))

        idx_pkt_lat = idx_bos + 1 + self.cfg.rq_levels
        h_pkt_latent = h_causal[:, idx_pkt_lat : idx_pkt_lat + 1, :]
        h_affinity = h_causal[:, idx_pkt_lat + 1 : idx_pkt_lat + 2, :]

        return {
            "h_prefix": h_prefix,
            "h_admet": h_admet,
            "code_logits": code_logits,
            "h_pkt_latent": h_pkt_latent,
            "h_affinity": h_affinity,
        }

    def forward(self, batch: dict[str, Tensor], teacher_force_pockets: bool = True) -> dict[str, Tensor]:
        """Full forward pass for interleaved PLINDER + TDC batches or SMILES-only inference."""
        q_out = self.quadmet(
            z=batch["z"],
            pos=batch["pos"],
            batch=batch["batch"],
            num_graphs=int(batch["global_fp"].size(0)),
        )
        prefix_tokens, prefix_pad_mask, compound_summary = self._pack_prefix_tokens(
            atom_inv=q_out.atom_invariant,
            atom_chem=batch["atom_chem"],
            batch_idx=batch["batch"],
            keep_mask=batch["keep_token_mask"].bool(),
            global_fp=batch["global_fp"],
            mol_qm=q_out.mol_qm_features,
            kept_flat_idx=batch.get("kept_flat_idx"),
            kept_batch_idx=batch.get("kept_batch_idx"),
            kept_slot_idx=batch.get("kept_slot_idx"),
            max_kept_atoms=batch.get("max_kept_atoms"),  # type: ignore[arg-type]
        )

        use_tf = (
            teacher_force_pockets
            and "pocket_codes" in batch
            and "has_pocket" in batch
            and bool(batch["has_pocket"].any().item())
        )
        out = self._run_gpt_and_heads(
            prefix_tokens=prefix_tokens,
            prefix_pad_mask=prefix_pad_mask,
            compound_summary=compound_summary,
            pocket_codes_tf=batch["pocket_codes"] if use_tf else None,
        )
        out["quadmet_mol_pooled"] = q_out.mol_pooled

        # If batch contains ground-truth PLINDER pockets, evaluate pairwise Similarity MLP + GPT interpolation
        if "has_pocket" in batch and bool(batch["has_pocket"].any().item()):
            pl_mask = batch["has_pocket"].bool()
            true_pkt_pl = F.normalize(batch["pocket_emb_256"][pl_mask], dim=-1)     # [B_pl, 256]
            comp_pl = out["compound_proj"][pl_mask]                                 # [B_pl, 256]
            pred_pkt_pl = out["pred_pocket_emb"][pl_mask]                           # [B_pl, 256]
            leiden_pl = batch["pocket_codes"][pl_mask, 0]                           # [B_pl]

            sim_mlp_b, aff_mlp_b = self.similarity_mlp.score_pairs(comp_pl, true_pkt_pl)
            leiden_logp_pl = F.log_softmax(out["pocket_code_logits"][0][pl_mask], dim=-1)
            sim_gpt_b = 5.0 * (pred_pkt_pl @ true_pkt_pl.T) + leiden_logp_pl[:, leiden_pl]
            out["batch_pair_joint_sim"] = self.similarity_mlp.interpolate(sim_mlp_b, sim_gpt_b)
            out["batch_pair_pred_aff"] = aff_mlp_b
            out["pred_affinity_mlp_diag"] = torch.diagonal(aff_mlp_b)
        else:
            empty = batch["global_fp"].new_zeros((0, 0))
            out["batch_pair_joint_sim"] = empty
            out["batch_pair_pred_aff"] = empty
            out["pred_affinity_mlp_diag"] = batch["global_fp"].new_zeros((0,))

        return out  # type: ignore[return-value]


class VanillaQuADMETBaseline(nn.Module):
    """Exact Vanilla QuADMET-Former Downstream Baseline (TorchMD_ET + 3-layer SiLU MLP head).

    Matches ``TorchMD_ET.f_predict`` in ``algo_quadmetformer/quadmetformer_zenodo/models/torchmdnet.py``
    for direct apples-to-apples benchmarking against ``OffTargetMPNN`` on TDC ADMET splits.
    """

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        target_size: int = NUM_ADMET_TASKS,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.quadmet = QuADMETFormerBackbone(ckpt_path=ckpt_path)
        self.f_predict = nn.Sequential(
            nn.Linear(256, head_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, head_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, target_size),
        )
        self.register_buffer("admet_target_mean", torch.zeros(target_size))
        self.register_buffer("admet_target_std", torch.ones(target_size))

    def set_admet_normalization(self, mean: Tensor, std: Tensor) -> None:
        with torch.no_grad():
            self.admet_target_mean.copy_(mean.to(self.admet_target_mean.device, dtype=torch.float32))
            self.admet_target_std.copy_(std.clamp_min(1e-6).to(self.admet_target_std.device, dtype=torch.float32))

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        q_out = self.quadmet(
            z=batch["z"],
            pos=batch["pos"],
            batch=batch["batch"],
            num_graphs=int(batch["global_fp"].size(0)),
        )
        return self.f_predict(q_out.mol_pooled)

#!/usr/bin/env python3
"""Two-Stage Multi-Domain Trainer for OffTarget-MPNN & Vanilla QuADMET-Former Baseline.

Trains on interleaved mini-batches of:
  - STRING Leiden cluster-balanced PLINDER 3D protein-ligand pockets (supervising
    autoregressive Pocket Semantic IDs, SigLIP + Soft-InfoNCE Similarity MLP alignment,
    binding affinity pAffinity, and ProteinMPNN 21-AA pocket sequence decoding)
  - 22-endpoint Therapeutics Data Commons (TDC) ADMET scaffold-split training sets
    (supervising intrinsic GPT ADMET queries + Off-Target Similarity-MLP ADMET refinement)

Supports:
  - NVIDIA GB10 CUDA (BF16 AMP + TF32), Apple Silicon Metal (MPS), and CPU
  - Two-stage unfreezing (Stage 1 frozen QuADMET-Former backbone warmup -> Stage 2
    top-2 equivariant layers fine-tuned at 0.1x learning rate)
  - Strict early stopping / checkpoint selection on ``valid`` ONLY (zero ``test`` touch)
  - Both ``--model-type off_trgt_mpnn`` and ``--model-type quadmet_vanilla``
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.data import (  # noqa: E402
    LeidenClusterBalancedInterleavedSampler,
    Molecule3DCache,
    OffTargetMultiDomainDataset,
    UnifiedSample,
    collate_off_target_batch,
    compute_admet_target_stats,
)
from off_trgt_mpnn.device_utils import autocast_context, resolve_device, seed_everything  # noqa: E402
from off_trgt_mpnn.logging_utils import get_logger, install_global_excepthook, logged_section  # noqa: E402
from off_trgt_mpnn.losses import CompositeOffTargetLoss  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig, VanillaQuADMETBaseline  # noqa: E402
from off_trgt_mpnn.protein_mpnn_wrapper import VanillaProteinMPNNWrapper  # noqa: E402
from off_trgt_mpnn.tdc_specs import NUM_ADMET_TASKS, TDC_ADMET_SPECS, compute_tdc_endpoint_metric  # noqa: E402


def load_domain_samples(
    data_dir: Path,
    seed: int = 1,
    include_plinder: bool = True,
    max_tdc_train: int = 0,
    max_tdc_valid: int = 0,
) -> tuple[list[UnifiedSample], list[UnifiedSample], list[UnifiedSample]]:
    """Load UnifiedSample lists for (train, valid, plinder_val) for a given TDC seed."""
    tdc_dir = data_dir / "tdc_admet"
    tr_npz = np.load(tdc_dir / f"multitask_train_seed{seed}.npz", allow_pickle=True)
    va_npz = np.load(tdc_dir / f"multitask_valid_seed{seed}.npz", allow_pickle=True)

    rng = np.random.default_rng(seed * 101)

    def _tdc_to_samples(npz_obj, prefix: str, limit: int = 0) -> list[UnifiedSample]:
        smis = npz_obj["smiles"].tolist()
        y_mat = npz_obj["y"].astype(np.float32)
        m_mat = npz_obj["mask"].astype(np.float32)
        indices = np.arange(len(smis))
        if limit > 0 and len(indices) > limit:
            # Prefer molecules with multiple measured ADMET tasks or rare endpoints
            obs_counts = m_mat.sum(axis=1)
            probs = obs_counts / max(obs_counts.sum(), 1.0)
            indices = np.sort(rng.choice(indices, size=limit, replace=False, p=probs))

        out: list[UnifiedSample] = []
        zero_pkt = np.zeros(256, dtype=np.float32)
        zero_codes = np.zeros(4, dtype=np.int64)
        for i in indices:
            out.append(
                UnifiedSample(
                    sample_id=f"{prefix}_{i}",
                    smiles=str(smis[int(i)]),
                    domain="tdc",
                    admet_targets=y_mat[int(i)],
                    admet_mask=m_mat[int(i)],
                    has_pocket=False,
                    pocket_emb_256=zero_pkt,
                    pocket_codes=zero_codes,
                    p_affinity=0.0,
                    pocket_seq_native="",
                    pocket_seq_mpnn="",
                    leiden_cluster_idx=-1,
                    affinity_bin=0,
                )
            )
        return out

    train_samples = _tdc_to_samples(tr_npz, "tdc_tr", limit=max_tdc_train)
    valid_tdc_samples = _tdc_to_samples(va_npz, "tdc_va", limit=max_tdc_valid)
    plinder_val_samples: list[UnifiedSample] = []

    if include_plinder and (data_dir / "plinder_pockets.npz").exists():
        pl_npz = np.load(data_dir / "plinder_pockets.npz", allow_pickle=True)
        embs = pl_npz["pocket_emb_256"].astype(np.float32)
        codes = pl_npz["pocket_codes"].astype(np.int64)
        leiden = pl_npz["leiden_idx"].astype(np.int64)
        affs = pl_npz["p_affinity"].astype(np.float32)
        abins = pl_npz["affinity_bin"].astype(np.int64)
        splits = pl_npz["split"].tolist()

        metas: list[dict[str, Any]] = []
        with open(data_dir / "plinder_pockets_meta.jsonl", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    metas.append(json.loads(line))

        zero_y = np.zeros(NUM_ADMET_TASKS, dtype=np.float32)
        zero_m = np.zeros(NUM_ADMET_TASKS, dtype=np.float32)
        for i, m in enumerate(metas):
            sp = str(splits[i])
            samp = UnifiedSample(
                sample_id=f"pl_{m['ligand_id']}",
                smiles=str(m["smiles"]),
                domain="plinder",
                admet_targets=zero_y,
                admet_mask=zero_m,
                has_pocket=True,
                pocket_emb_256=embs[i],
                pocket_codes=codes[i],
                p_affinity=float(affs[i]),
                pocket_seq_native=str(m.get("pocket_seq_native", "")),
                pocket_seq_mpnn=str(m.get("pocket_seq_mpnn", "")),
                leiden_cluster_idx=int(leiden[i]),
                affinity_bin=int(abins[i]),
            )
            if sp == "train":
                train_samples.append(samp)
            elif sp == "val":
                plinder_val_samples.append(samp)

    return train_samples, valid_tdc_samples, plinder_val_samples


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=(device.type == "cuda")) if isinstance(v, torch.Tensor) else v
    return out


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    model_type: str,
    tdc_val_loader: DataLoader,
    plinder_val_loader: DataLoader | None,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate ADMET validation metrics + PLINDER pocket/affinity validation metrics."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_raw_y: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for batch in tdc_val_loader:
        b_dev = move_batch_to_device(batch, device)
        if model_type == "off_trgt_mpnn":
            out = model(b_dev, teacher_force_pockets=False)
            logits = out["admet_final_logits"]
        else:
            logits = model(b_dev)
        all_logits.append(logits.cpu().numpy())
        all_raw_y.append(batch["admet_raw"].numpy())
        all_masks.append(batch["admet_mask"].numpy())

    t_mean = model.admet_target_mean.cpu().numpy()
    t_std = model.admet_target_std.cpu().numpy()

    endpoint_scores: dict[str, float] = {}
    normalized_utility: list[float] = []

    if all_logits:
        pred_mat = np.concatenate(all_logits, axis=0)
        true_mat = np.concatenate(all_raw_y, axis=0)
        mask_mat = np.concatenate(all_masks, axis=0)

        for spec in TDC_ADMET_SPECS:
            obs = mask_mat[:, spec.idx] > 0.5
            if obs.sum() < 3:
                continue
            yt = true_mat[obs, spec.idx]
            raw_p = pred_mat[obs, spec.idx]
            if spec.task_type == "regression":
                yp = raw_p * t_std[spec.idx] + t_mean[spec.idx]
            else:
                yp = 1.0 / (1.0 + np.exp(-np.clip(raw_p, -30.0, 30.0)))
            sc = compute_tdc_endpoint_metric(spec, yt, yp)
            if np.isfinite(sc):
                endpoint_scores[spec.tdc_name] = round(float(sc), 4)
                # Convert every metric into higher-is-better normalized validation utility
                if spec.metric == "mae":
                    denom = max(float(np.std(yt)), 1e-3)
                    normalized_utility.append(1.0 - min(sc / denom, 2.0))
                else:
                    normalized_utility.append(float(sc))

    plinder_metrics: dict[str, float] = {}
    if model_type == "off_trgt_mpnn" and plinder_val_loader is not None and len(plinder_val_loader) > 0:
        cos_sims, aff_preds, aff_trues, leiden_hits = [], [], [], []
        for batch in plinder_val_loader:
            b_dev = move_batch_to_device(batch, device)
            out = model(b_dev, teacher_force_pockets=False)
            true_p = F.normalize(b_dev["pocket_emb_256"], dim=-1)
            cos = (out["pred_pocket_emb"] * true_p).sum(dim=-1).cpu().numpy()
            cos_sims.append(cos)
            aff_preds.append(out["pred_affinity_gpt"].cpu().numpy())
            aff_trues.append(batch["p_affinity"].numpy())
            pred_cl = out["pocket_code_logits"][0].argmax(dim=-1).cpu().numpy()
            true_cl = batch["pocket_codes"][:, 0].numpy()
            leiden_hits.append((pred_cl == true_cl).astype(np.float32))

        if cos_sims:
            c_all = np.concatenate(cos_sims)
            ap_all = np.concatenate(aff_preds)
            at_all = np.concatenate(aff_trues)
            lh_all = np.concatenate(leiden_hits)
            aff_mae = float(np.mean(np.abs(ap_all - at_all)))
            sp_r = float(spearmanr(at_all, ap_all)[0]) if len(at_all) > 2 and np.std(ap_all) > 1e-9 else 0.0
            if np.isnan(sp_r):
                sp_r = 0.0
            plinder_metrics = {
                "pocket_cosine_sim": round(float(np.mean(c_all)), 4),
                "leiden_cluster_acc": round(float(np.mean(lh_all)), 4),
                "pAffinity_mae": round(aff_mae, 4),
                "pAffinity_spearman": round(sp_r, 4),
            }

    mean_admet_utility = float(np.mean(normalized_utility)) if normalized_utility else 0.0
    selection_score = mean_admet_utility + 0.15 * plinder_metrics.get("pocket_cosine_sim", 0.0)

    return {
        "selection_score": round(selection_score, 5),
        "mean_admet_utility": round(mean_admet_utility, 5),
        "admet_valid_metrics": endpoint_scores,
        "plinder_valid_metrics": plinder_metrics,
    }


def train_one_seed(
    seed: int,
    model_type: str,
    data_dir: Path,
    ckpt_dir: Path,
    weights_dir: Path,
    cfg_dict: dict[str, Any],
    mol_cache: Molecule3DCache,
    cache_path: Path | None = None,
    max_tdc_train: int = 0,
    max_tdc_valid: int = 0,
    logger=None,
) -> dict[str, Any]:
    log = logger or get_logger("off_trgt_mpnn.train")
    seed_everything(seed)

    dev_info = resolve_device(cfg_dict.get("device", "auto"), enable_amp=bool(cfg_dict.get("enable_amp", True)))
    log.info(
        "[Seed %d | %s] Device=%s (%s) | AMP=%s (%s)",
        seed,
        model_type,
        dev_info.device,
        dev_info.device_name,
        dev_info.amp_enabled,
        dev_info.amp_dtype,
    )

    include_pl = model_type == "off_trgt_mpnn"
    train_samples, valid_tdc_samples, plinder_val_samples = load_domain_samples(
        data_dir=data_dir,
        seed=seed,
        include_plinder=include_pl,
        max_tdc_train=max_tdc_train,
        max_tdc_valid=max_tdc_valid,
    )
    t_mean, t_std = compute_admet_target_stats([s for s in train_samples if s.domain == "tdc"])

    # Pre-warm 3D conformers into shared cache once so epochs iterate rapidly, and persist immediately
    t_cache0 = time.time()
    unique_smis = list({s.smiles for s in (train_samples + valid_tdc_samples + plinder_val_samples)})
    n_new = mol_cache.precompute_many(unique_smis)
    if n_new > 0:
        log.info(
            "Generated & cached %d new 3D ETKDGv3 conformers in %.1fs (cache size=%d).",
            n_new,
            time.time() - t_cache0,
            len(mol_cache._mem),
        )
        if cache_path is not None:
            mol_cache.save_npz(cache_path)
            log.info("Persisted 3D conformer cache -> %s", cache_path)

    m_cfg_raw = cfg_dict.get("model", {})
    m_cfg = OffTargetModelConfig(**m_cfg_raw)
    tr_cfg = cfg_dict.get("training", {})

    quadmet_ckpt = weights_dir / "quadmetformer" / "single_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt"
    pmpnn_ckpt = weights_dir / "proteinmpnn" / "vanilla_model_weights" / "v_48_020.pt"

    if model_type == "off_trgt_mpnn":
        pmpnn = VanillaProteinMPNNWrapper(ckpt_path=pmpnn_ckpt, device="cpu")
        model: nn.Module = OffTargetMPNN(
            cfg=m_cfg,
            quadmet_ckpt_path=quadmet_ckpt,
            proteinmpnn_w_out=pmpnn.get_w_out_weights(),
        )
        proto_path = data_dir / "plinder_prototype_bank.npz"
        if proto_path.exists():
            pb = np.load(proto_path)
            model.set_prototype_bank(
                torch.from_numpy(pb["prototype_pockets"]),
                torch.from_numpy(pb["prototype_clusters"]),
            )
    elif model_type == "quadmet_vanilla":
        model = VanillaQuADMETBaseline(ckpt_path=quadmet_ckpt)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    model.set_admet_normalization(torch.from_numpy(t_mean), torch.from_numpy(t_std))
    model.to(dev_info.device)

    reg_idx = [s.idx for s in TDC_ADMET_SPECS if s.task_type == "regression"]
    cls_idx = [s.idx for s in TDC_ADMET_SPECS if s.task_type == "binary"]
    criterion = CompositeOffTargetLoss(reg_idx, cls_idx).to(dev_info.device)

    train_ds = OffTargetMultiDomainDataset(
        train_samples,
        mol_cache=mol_cache,
        admet_mean=t_mean,
        admet_std=t_std,
        is_train=True,
        max_pocket_seq_len=m_cfg.max_pocket_seq_len,
        seed=seed,
    )
    val_tdc_ds = OffTargetMultiDomainDataset(
        valid_tdc_samples,
        mol_cache=mol_cache,
        admet_mean=t_mean,
        admet_std=t_std,
        is_train=False,
        max_pocket_seq_len=m_cfg.max_pocket_seq_len,
        seed=seed,
    )

    batch_size = int(tr_cfg.get("batch_size", 32))
    steps_per_epoch = tr_cfg.get("steps_per_epoch")
    num_workers = int(tr_cfg.get("num_workers", 0)) if dev_info.backend == "cuda" else 0

    sampler = LeidenClusterBalancedInterleavedSampler(
        train_samples,
        batch_size=batch_size,
        plinder_fraction=float(tr_cfg.get("plinder_fraction", 0.5)) if include_pl else 0.0,
        steps_per_epoch=int(steps_per_epoch) if steps_per_epoch else None,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_off_target_batch,
        num_workers=num_workers,
        pin_memory=(dev_info.backend == "cuda"),
    )
    val_tdc_loader = DataLoader(
        val_tdc_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate_off_target_batch,
        num_workers=0,
    )
    val_pl_loader = None
    if plinder_val_samples:
        val_pl_ds = OffTargetMultiDomainDataset(
            plinder_val_samples,
            mol_cache=mol_cache,
            admet_mean=t_mean,
            admet_std=t_std,
            is_train=False,
            max_pocket_seq_len=m_cfg.max_pocket_seq_len,
            seed=seed,
        )
        val_pl_loader = DataLoader(
            val_pl_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            collate_fn=collate_off_target_batch,
            num_workers=0,
        )

    epochs = int(tr_cfg.get("epochs", 20))
    warmup_frozen = int(tr_cfg.get("warmup_frozen_epochs", max(1, epochs // 3)))
    base_lr = float(tr_cfg.get("lr", 3e-4))
    bb_mult = float(tr_cfg.get("backbone_lr_mult", 0.1))
    wd = float(tr_cfg.get("weight_decay", 1e-2))
    grad_clip = float(tr_cfg.get("grad_clip", 1.0))

    # Stage 1: freeze pretrained QuADMET-Former equivariant layers during warmup
    model.quadmet.freeze_backbone(freeze_qm_heads=True)

    def _build_optimizer() -> torch.optim.Optimizer:
        bb_params = [p for p in model.quadmet.parameters() if p.requires_grad]
        bb_ids = {id(p) for p in bb_params}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
        crit_params = [p for p in criterion.parameters() if p.requires_grad]
        groups = [{"params": head_params + crit_params, "lr": base_lr, "weight_decay": wd}]
        if bb_params:
            groups.append({"params": bb_params, "lr": base_lr * bb_mult, "weight_decay": wd * 0.5})
        return torch.optim.AdamW(groups)

    optimizer = _build_optimizer()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=base_lr * 0.05)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"{model_type}_best_seed{seed}.pt"
    best_score = -1e9
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        if epoch == warmup_frozen + 1:
            log.info("[Seed %d] Stage 2 transition at epoch %d: unfreezing top-2 QuADMET-Former layers.", seed, epoch)
            model.quadmet.unfreeze_top_layers(num_top_layers=2)
            optimizer = _build_optimizer()
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - epoch + 1), eta_min=base_lr * 0.05
            )

        sampler.set_epoch(epoch)
        model.train()
        criterion.train()
        t0 = time.time()
        running_loss = 0.0
        comp_sums: dict[str, float] = {}
        n_steps = 0

        for batch in train_loader:
            b_dev = move_batch_to_device(batch, dev_info.device)
            optimizer.zero_grad(set_to_none=True)

            with autocast_context(dev_info):
                if model_type == "off_trgt_mpnn":
                    out = model(b_dev, teacher_force_pockets=True)
                    loss_dict = criterion(out, b_dev)
                    loss = loss_dict["loss"]
                else:
                    preds = model(b_dev)
                    loss = criterion.compute_admet_loss(preds, b_dev["admet_targets"], b_dev["admet_mask"])
                    loss_dict = {"loss": loss, "loss_admet": loss.detach()}

            if not torch.isfinite(loss):
                log.warning("[Seed %d | Epoch %d] Skipping non-finite batch loss: %s", seed, epoch, loss.item())
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(criterion.parameters()), grad_clip)
            optimizer.step()

            running_loss += float(loss.detach().item())
            for lk, lv in loss_dict.items():
                if lk != "loss":
                    comp_sums[lk] = comp_sums.get(lk, 0.0) + float(lv.item())
            n_steps += 1

        scheduler.step()
        val_report = evaluate_validation(
            model=model,
            model_type=model_type,
            tdc_val_loader=val_tdc_loader,
            plinder_val_loader=val_pl_loader,
            device=dev_info.device,
        )
        avg_loss = running_loss / max(1, n_steps)
        dt = time.time() - t0

        improved = val_report["selection_score"] >= best_score
        if improved:
            best_score = val_report["selection_score"]
            torch.save(
                {
                    "model_type": model_type,
                    "seed": seed,
                    "epoch": epoch,
                    "best_selection_score": best_score,
                    "model_config": asdict(m_cfg),
                    "model_state_dict": model.state_dict(),
                    "val_report": val_report,
                    "total_params": sum(p.numel() for p in model.parameters()),
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "device_name": dev_info.device_name,
                },
                best_ckpt_path,
            )

        rec = {
            "epoch": epoch,
            "stage": 1 if epoch <= warmup_frozen else 2,
            "lr_head": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(avg_loss, 5),
            "loss_components": {k: round(v / max(1, n_steps), 5) for k, v in comp_sums.items()},
            "elapsed_sec": round(dt, 2),
            "improved": improved,
            **val_report,
        }
        history.append(rec)
        log.info(
            "[Seed %d | %-15s | Ep %02d/%02d] loss=%.4f | val_util=%.4f | pkt_cos=%.4f | %.1fs %s",
            seed,
            model_type,
            epoch,
            epochs,
            avg_loss,
            val_report["mean_admet_utility"],
            val_report["plinder_valid_metrics"].get("pocket_cosine_sim", 0.0),
            dt,
            "(*BEST*)" if improved else "",
        )

    hist_path = ckpt_dir / f"{model_type}_history_seed{seed}.json"
    with open(hist_path, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    return {
        "seed": seed,
        "model_type": model_type,
        "best_checkpoint": str(best_ckpt_path),
        "best_selection_score": best_score,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "device": dev_info.device_name,
    }


def main() -> int:
    logger = get_logger("off_trgt_mpnn.train")
    install_global_excepthook(logger)

    parser = argparse.ArgumentParser(description="Train OffTarget-MPNN or Vanilla QuADMET-Former Baseline.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default_gb10.json")
    parser.add_argument("--model-type", choices=["off_trgt_mpnn", "quadmet_vanilla"], default="off_trgt_mpnn")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list (e.g. --seeds 1 2 3 4 5)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="auto | cuda | mps | cpu")
    parser.add_argument("--max-tdc-train", type=int, default=0, help="Optional cap on TDC train molecules for smoke tests")
    parser.add_argument("--max-tdc-valid", type=int, default=0, help="Optional cap on TDC valid molecules for smoke tests")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    if args.device is not None:
        cfg["device"] = args.device
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.steps_per_epoch is not None:
        cfg.setdefault("training", {})["steps_per_epoch"] = args.steps_per_epoch
    if args.batch_size is not None:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size

    seeds = args.seeds if args.seeds is not None else cfg.get("training", {}).get("seeds", [1, 2, 3, 4, 5])
    cache_path = args.data_dir / f"mol3d_cache_{cfg.get('num_confs', 1)}conf.npz"
    mol_cache = Molecule3DCache(cache_npz_path=cache_path, num_confs=int(cfg.get("num_confs", 1)))

    summaries = []
    with logged_section(logger, f"Train {args.model_type} across seeds {seeds}"):
        for s in seeds:
            res = train_one_seed(
                seed=int(s),
                model_type=args.model_type,
                data_dir=args.data_dir,
                ckpt_dir=args.ckpt_dir,
                weights_dir=args.weights_dir,
                cfg_dict=cfg,
                mol_cache=mol_cache,
                cache_path=cache_path,
                max_tdc_train=args.max_tdc_train,
                max_tdc_valid=args.max_tdc_valid,
                logger=logger,
            )
            summaries.append(res)
        mol_cache.save_npz(cache_path)

    summary_file = args.ckpt_dir / f"{args.model_type}_training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as fh:
        json.dump(summaries, fh, indent=2)
    logger.info("Training complete. Summary written to %s", summary_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

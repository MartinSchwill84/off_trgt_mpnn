#!/usr/bin/env python3
"""Official TDC ADMET Leaderboard 5-Seed Benchmark & Off-Target Evaluation Harness.

Evaluates trained checkpoints of ``off_trgt_mpnn`` and/or ``quadmet_vanilla`` across
TDC seeds (official submission requires ``--seeds 1 2 3 4 5``):
  1. Predicts on every endpoint's held-out 20% ``test.csv`` in exact TDC row order.
  2. Saves raw ``y_pred_test`` arrays & CSVs under ``predictions/<model_type>/seed_<s>/``
     (as required by TDC Leaderboard FAIR4RS & audit guidelines in ``publish_TDC_strategy.md``).
  3. Runs ``tdc.benchmark_group.admet_group.evaluate_many(predictions_list)`` when full
     test sets are evaluated (plus built-in exact metric computation for single/subset runs).
  4. Evaluates ``off_trgt_mpnn`` on the held-out PLINDER ``test`` pockets (Top-3 / Top-10
     off-target retrieval recall, Leiden cluster accuracy, ProteinMPNN latent cosine
     similarity, pAffinity MAE & Spearman r, and de novo pocket sequence recovery).
  5. Writes ``predictions/tdc_leaderboard_report.json`` and ``predictions/TDC_BENCHMARK_COMPARISON.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.data import Molecule3DCache  # noqa: E402
from off_trgt_mpnn.device_utils import resolve_device  # noqa: E402
from off_trgt_mpnn.inference import PocketReferenceBank  # noqa: E402
from off_trgt_mpnn.logging_utils import get_logger, install_global_excepthook, log_exception, logged_section  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig, VanillaQuADMETBaseline  # noqa: E402
from off_trgt_mpnn.protein_mpnn_wrapper import MPNN_ALPHABET  # noqa: E402
from off_trgt_mpnn.tdc_specs import (  # noqa: E402
    TDC_ADMET_SPECS,
    TDCEndpointSpec,
    compute_tdc_endpoint_metric,
    load_pytdc_admet_group,
    summarize_5seed_metrics,
)


def load_trained_model(ckpt_path: Path, model_type: str, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if model_type == "off_trgt_mpnn":
        cfg = OffTargetModelConfig(**ckpt.get("model_config", {}))
        model: torch.nn.Module = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=None)
    else:
        model = VanillaQuADMETBaseline(ckpt_path=None)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict_smiles_multitask(
    model: torch.nn.Module,
    model_type: str,
    smiles_list: list[str],
    mol_cache: Molecule3DCache,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict calibrated [N, 22] ADMET matrix for an ordered list of SMILES."""
    mol_cache.precompute_many(list(dict.fromkeys(smiles_list)))
    t_mean = model.admet_target_mean.cpu().numpy()
    t_std = model.admet_target_std.cpu().numpy()

    all_preds: list[np.ndarray] = []
    for start in range(0, len(smiles_list), batch_size):
        chunk = smiles_list[start : start + batch_size]
        graphs = [mol_cache.get(smi, sample_random_conf=False) for smi in chunk]
        z_l, pos_l, chem_l, keep_l, b_idx = [], [], [], [], []
        for b_i, g in enumerate(graphs):
            n_a = len(g.z)
            z_l.append(torch.from_numpy(g.z))
            pos_l.append(torch.from_numpy(g.pos))
            chem_l.append(torch.from_numpy(g.atom_chem))
            keep_l.append(torch.from_numpy(g.keep_token_mask))
            b_idx.append(torch.full((n_a,), b_i, dtype=torch.long))

        batch = {
            "z": torch.cat(z_l, dim=0).to(device),
            "pos": torch.cat(pos_l, dim=0).to(device),
            "atom_chem": torch.cat(chem_l, dim=0).to(device),
            "keep_token_mask": torch.cat(keep_l, dim=0).to(device),
            "batch": torch.cat(b_idx, dim=0).to(device),
            "global_fp": torch.from_numpy(np.stack([g.global_fp for g in graphs], axis=0)).to(device),
        }

        if model_type == "off_trgt_mpnn":
            logits = model(batch, teacher_force_pockets=False)["admet_final_logits"].cpu().numpy()
        else:
            logits = model(batch).cpu().numpy()

        calibrated = np.zeros_like(logits, dtype=np.float64)
        for spec in TDC_ADMET_SPECS:
            col = logits[:, spec.idx]
            if spec.task_type == "regression":
                calibrated[:, spec.idx] = col * t_std[spec.idx] + t_mean[spec.idx]
            else:
                calibrated[:, spec.idx] = 1.0 / (1.0 + np.exp(-np.clip(col, -30.0, 30.0)))
        all_preds.append(calibrated)

    return np.concatenate(all_preds, axis=0) if all_preds else np.zeros((0, 22), dtype=np.float64)


@torch.no_grad()
def evaluate_plinder_heldout_test(
    model: OffTargetMPNN,
    data_dir: Path,
    mol_cache: Molecule3DCache,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate off-target pocket retrieval, sequence decoding & affinity on PLINDER test split."""
    if not (data_dir / "plinder_pockets.npz").exists():
        return {}

    pl_npz = np.load(data_dir / "plinder_pockets.npz", allow_pickle=True)
    splits = pl_npz["split"].tolist()
    embs = pl_npz["pocket_emb_256"].astype(np.float32)
    codes = pl_npz["pocket_codes"].astype(np.int64)
    affs = pl_npz["p_affinity"].astype(np.float32)

    metas = [json.loads(line) for line in open(data_dir / "plinder_pockets_meta.jsonl", encoding="utf-8") if line.strip()]
    test_idx = [i for i, sp in enumerate(splits) if sp == "test"]
    if not test_idx:
        return {}

    bank = PocketReferenceBank.load(data_dir, splits=("train", "val"))
    bank_embs = torch.from_numpy(bank.embeddings).to(device)
    bank_leiden = torch.from_numpy(bank.leiden_indices).to(device)

    test_smis = [metas[i]["smiles"] for i in test_idx]
    mol_cache.precompute_many(list(dict.fromkeys(test_smis)))
    graphs = [mol_cache.get(smi, sample_random_conf=False) for smi in test_smis]

    z_l, pos_l, chem_l, keep_l, b_idx = [], [], [], [], []
    for b_i, g in enumerate(graphs):
        n_a = len(g.z)
        z_l.append(torch.from_numpy(g.z))
        pos_l.append(torch.from_numpy(g.pos))
        chem_l.append(torch.from_numpy(g.atom_chem))
        keep_l.append(torch.from_numpy(g.keep_token_mask))
        b_idx.append(torch.full((n_a,), b_i, dtype=torch.long))

    batch = {
        "z": torch.cat(z_l, dim=0).to(device),
        "pos": torch.cat(pos_l, dim=0).to(device),
        "atom_chem": torch.cat(chem_l, dim=0).to(device),
        "keep_token_mask": torch.cat(keep_l, dim=0).to(device),
        "batch": torch.cat(b_idx, dim=0).to(device),
        "global_fp": torch.from_numpy(np.stack([g.global_fp for g in graphs], axis=0)).to(device),
    }

    out = model(batch, teacher_force_pockets=False)
    true_pkt_te = F.normalize(torch.from_numpy(embs[test_idx]).to(device), dim=-1)
    cos_sim = (out["pred_pocket_emb"] * true_pkt_te).sum(dim=-1).cpu().numpy()

    pred_leiden = out["pocket_code_logits"][0].argmax(dim=-1).cpu().numpy()
    true_leiden = codes[test_idx, 0]

    # Score against full pocket bank for Top-3 and Top-10 target family / Pfam / Leiden retrieval
    sim_mlp, aff_mlp = model.similarity_mlp.score_pairs(out["compound_proj"], bank_embs)
    leiden_logp = F.log_softmax(out["pocket_code_logits"][0], dim=-1)
    sim_gpt = 5.0 * (out["pred_pocket_emb"] @ bank_embs.T) + leiden_logp[:, bank_leiden]
    joint_sim = model.similarity_mlp.interpolate(sim_mlp, sim_gpt).cpu().numpy()

    top3_family_hit, top10_family_hit = [], []
    for row_i, te_i in enumerate(test_idx):
        true_pf = metas[te_i].get("pfam")
        true_cl = metas[te_i].get("leiden_cluster")
        ranked = np.argsort(-joint_sim[row_i])[:10]
        top3_m = [bank.metadata[int(j)] for j in ranked[:3]]
        top10_m = [bank.metadata[int(j)] for j in ranked[:10]]
        hit3 = any((true_pf and m.get("pfam") == true_pf) or (m.get("leiden_cluster") == true_cl) for m in top3_m)
        hit10 = any((true_pf and m.get("pfam") == true_pf) or (m.get("leiden_cluster") == true_cl) for m in top10_m)
        top3_family_hit.append(float(hit3))
        top10_family_hit.append(float(hit10))

    # Affinity evaluation
    true_aff_te = affs[test_idx]
    # Pairwise affinity against each test item's true pocket + GPT affinity blend
    _, aff_true_pkt = model.similarity_mlp.score_pairs(out["compound_proj"], true_pkt_te)
    pred_aff = 0.5 * out["pred_affinity_gpt"].cpu().numpy() + 0.5 * torch.diagonal(aff_true_pkt).cpu().numpy()
    aff_mae = float(np.mean(np.abs(pred_aff - true_aff_te)))
    sp_r = float(spearmanr(true_aff_te, pred_aff)[0]) if len(true_aff_te) > 2 and np.std(pred_aff) > 1e-9 else 0.0
    if np.isnan(sp_r):
        sp_r = 0.0

    # De novo pocket AA sequence composition / motif overlap
    seq_logits = out["pocket_seq_logits"].cpu().numpy()
    aa_matches = []
    for row_i, te_i in enumerate(test_idx):
        nat = metas[te_i].get("pocket_seq_native", "")
        if not nat:
            continue
        L = min(len(nat), seq_logits.shape[1])
        pred_seq = "".join(MPNN_ALPHABET[int(a)] for a in seq_logits[row_i, :L, :20].argmax(axis=-1))
        aa_matches.append(sum(1 for a, b in zip(nat[:L], pred_seq) if a == b) / max(1, L))

    return {
        "n_test_complexes": len(test_idx),
        "pocket_latent_cosine": round(float(np.mean(cos_sim)), 4),
        "leiden_cluster_top1_acc": round(float(np.mean(pred_leiden == true_leiden)), 4),
        "top3_family_recall": round(float(np.mean(top3_family_hit)), 4),
        "top10_family_recall": round(float(np.mean(top10_family_hit)), 4),
        "pAffinity_mae": round(aff_mae, 4),
        "pAffinity_spearman": round(sp_r, 4),
        "denovo_pocket_aa_identity": round(float(np.mean(aa_matches)) if aa_matches else 0.0, 4),
    }


def evaluate_model_across_seeds(
    model_type: str,
    seeds: list[int],
    ckpt_dir: Path,
    data_dir: Path,
    pred_dir: Path,
    tdc_raw_data_dir: Path,
    mol_cache: Molecule3DCache,
    device: torch.device,
    max_test_per_endpoint: int = 0,
    logger=None,
) -> dict[str, Any]:
    log = logger or get_logger("off_trgt_mpnn.benchmark_tdc")
    tdc_dir = data_dir / "tdc_admet"

    # Load all 22 endpoint test DataFrames once & collect unique test SMILES so each molecule is encoded ONCE per seed!
    ep_test_dfs: dict[str, pd.DataFrame] = {}
    unique_test_smiles: list[str] = []
    seen_s: set[str] = set()

    for spec in TDC_ADMET_SPECS:
        df = pd.read_csv(tdc_dir / spec.csv_prefix / "test.csv")
        if max_test_per_endpoint > 0:
            df = df.iloc[:max_test_per_endpoint].reset_index(drop=True)
        ep_test_dfs[spec.csv_prefix] = df
        for smi in df["Drug"].astype(str).tolist():
            if smi not in seen_s:
                seen_s.add(smi)
                unique_test_smiles.append(smi)

    smi_to_row = {smi: idx for idx, smi in enumerate(unique_test_smiles)}
    log.info(
        "[%s] Benchmarking across %d unique held-out TDC test molecules (22 endpoints, seeds=%s)...",
        model_type,
        len(unique_test_smiles),
        seeds,
    )

    predictions_list_for_pytdc: list[dict[str, np.ndarray]] = []
    per_seed_metrics: list[dict[str, float]] = []
    plinder_seed_reports: list[dict[str, float]] = []

    for s in seeds:
        ckpt_path = ckpt_dir / f"{model_type}_best_seed{s}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}; train seed {s} first via scripts/03_train_off_trgt_mpnn.py.")

        model = load_trained_model(ckpt_path, model_type, device)
        pred_matrix = predict_smiles_multitask(
            model=model,
            model_type=model_type,
            smiles_list=unique_test_smiles,
            mol_cache=mol_cache,
            device=device,
        )

        seed_out_dir = pred_dir / model_type / f"seed_{s}"
        seed_out_dir.mkdir(parents=True, exist_ok=True)

        seed_preds_pytdc: dict[str, np.ndarray] = {}
        seed_scores: dict[str, float] = {}

        for spec in TDC_ADMET_SPECS:
            df_ep = ep_test_dfs[spec.csv_prefix]
            row_indices = [smi_to_row[str(smi)] for smi in df_ep["Drug"].tolist()]
            y_pred = pred_matrix[row_indices, spec.idx]
            y_true = df_ep["Y"].to_numpy(dtype=np.float64)

            # Save audit artifacts (NPY + CSV) per TDC leaderboard verification rules
            np.save(seed_out_dir / f"{spec.csv_prefix}_y_pred_test.npy", y_pred.astype(np.float32))
            out_df = df_ep.copy()
            out_df["Y_pred"] = y_pred
            out_df.to_csv(seed_out_dir / f"{spec.csv_prefix}_test_predictions.csv", index=False)

            seed_preds_pytdc[spec.csv_prefix] = y_pred
            seed_scores[spec.csv_prefix] = compute_tdc_endpoint_metric(spec, y_true, y_pred)

        predictions_list_for_pytdc.append(seed_preds_pytdc)
        per_seed_metrics.append(seed_scores)

        if model_type == "off_trgt_mpnn" and isinstance(model, OffTargetMPNN):
            pl_rep = evaluate_plinder_heldout_test(model, data_dir=data_dir, mol_cache=mol_cache, device=device)
            if pl_rep:
                plinder_seed_reports.append(pl_rep)

    summary_metrics = summarize_5seed_metrics(per_seed_metrics)

    # Also invoke official PyTDC admet_group.evaluate_many() when full test sets are evaluated!
    pytdc_official_eval = None
    if max_test_per_endpoint <= 0:
        try:
            tdc_raw_data_dir.mkdir(parents=True, exist_ok=True)
            grp = load_pytdc_admet_group(tdc_raw_data_dir)
            if len(seeds) == 5:
                pytdc_official_eval = grp.evaluate_many(predictions_list_for_pytdc)
                log.info("[%s] Official PyTDC admet_group.evaluate_many() verified across 5 seeds!", model_type)
            else:
                # Pad/verify single-seed via grp.evaluate()
                single_eval = grp.evaluate(predictions_list_for_pytdc[0])
                pytdc_official_eval = {k: [float(v[0] if isinstance(v, (list, tuple)) else v), 0.0] for k, v in single_eval.items()}
                log.info("[%s] Official PyTDC admet_group.evaluate() verified!", model_type)
        except Exception as exc:  # noqa: BLE001
            log_exception(log, "PyTDC evaluate_many verification", exc)

    plinder_summary: dict[str, list[float]] = {}
    if plinder_seed_reports:
        for k in plinder_seed_reports[0]:
            vals = [r[k] for r in plinder_seed_reports]
            plinder_summary[k] = [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]

    return {
        "model_type": model_type,
        "seeds": seeds,
        "tdc_metrics_mean_std": summary_metrics,
        "pytdc_official_evaluate_many": pytdc_official_eval,
        "plinder_heldout_test_mean_std": plinder_summary,
    }


def write_markdown_comparison(reports: dict[str, dict[str, Any]], out_md: Path) -> None:
    lines = [
        "# TDC ADMET Benchmark Group & PLINDER Off-Target Evaluation Report",
        "",
        "Generated automatically by `scripts/04_benchmark_tdc_leaderboard.py`.",
        "",
        "## 1. TDC ADMET 22-Endpoint Leaderboard Table (`mean ± std`)",
        "",
        "| # | Category | Benchmark | Metric | Direction | `OffTarget-MPNN` | `QuADMET-Former (Vanilla)` | Winner |",
        "|---|---|---|---|---|---|---|---|",
    ]

    off_m = reports.get("off_trgt_mpnn", {}).get("tdc_metrics_mean_std", {})
    van_m = reports.get("quadmet_vanilla", {}).get("tdc_metrics_mean_std", {})
    wins_off, wins_van = 0, 0

    for spec in TDC_ADMET_SPECS:
        arrow = "↑" if spec.higher_is_better else "↓"
        o_pair = off_m.get(spec.csv_prefix)
        v_pair = van_m.get(spec.csv_prefix)
        o_str = f"{o_pair[0]:.4f} ± {o_pair[1]:.4f}" if o_pair else "—"
        v_str = f"{v_pair[0]:.4f} ± {v_pair[1]:.4f}" if v_pair else "—"

        winner = "—"
        if o_pair and v_pair:
            if abs(o_pair[0] - v_pair[0]) < 1e-6:
                winner = "Tie"
            elif (spec.higher_is_better and o_pair[0] > v_pair[0]) or (not spec.higher_is_better and o_pair[0] < v_pair[0]):
                winner = "**OffTarget-MPNN**"
                wins_off += 1
            else:
                winner = "QuADMET-Vanilla"
                wins_van += 1

        lines.append(
            f"| {spec.idx + 1} | {spec.category} | `{spec.tdc_name}` | `{spec.metric.upper()}` | {arrow} | {o_str} | {v_str} | {winner} |"
        )

    if off_m and van_m:
        lines.extend(["", f"**Head-to-Head Summary:** `OffTarget-MPNN` won **{wins_off}** endpoints vs **{wins_van}** for `QuADMET-Vanilla`."])

    pl_sum = reports.get("off_trgt_mpnn", {}).get("plinder_heldout_test_mean_std", {})
    if pl_sum:
        lines.extend(
            [
                "",
                "## 2. Held-Out PLINDER Off-Target & Pocket Sequence Metrics (`OffTarget-MPNN`)",
                "",
                "| Metric | `mean ± std` |",
                "|---|---|",
            ]
        )
        for k, pair in pl_sum.items():
            lines.append(f"| `{k}` | {pair[0]:.4f} ± {pair[1]:.4f} |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    logger = get_logger("off_trgt_mpnn.benchmark_tdc")
    install_global_excepthook(logger)

    parser = argparse.ArgumentParser(description="Benchmark OffTarget-MPNN vs QuADMET-Former on TDC ADMET & PLINDER.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["off_trgt_mpnn", "quadmet_vanilla"],
        default=["off_trgt_mpnn", "quadmet_vanilla"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--pred-dir", type=Path, default=REPO_ROOT / "predictions")
    default_tdc_raw = REPO_ROOT.parent / "data_TDC_commons_benchmark" / "data"
    if not default_tdc_raw.exists():
        default_tdc_raw = REPO_ROOT / "data_processed" / "pytdc_raw"
    parser.add_argument(
        "--tdc-raw-data",
        type=Path,
        default=default_tdc_raw,
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-test-per-endpoint", type=int, default=0, help="0 = full official TDC test sets")
    args = parser.parse_args()

    dev_info = resolve_device(args.device, enable_amp=False)
    cache_path = args.data_dir / "mol3d_cache_test.npz"
    mol_cache = Molecule3DCache(cache_npz_path=cache_path, num_confs=1)

    all_reports: dict[str, dict[str, Any]] = {}
    with logged_section(logger, f"Benchmark TDC Leaderboard ({args.models}, seeds={args.seeds})"):
        for m_type in args.models:
            rep = evaluate_model_across_seeds(
                model_type=m_type,
                seeds=[int(s) for s in args.seeds],
                ckpt_dir=args.ckpt_dir,
                data_dir=args.data_dir,
                pred_dir=args.pred_dir,
                tdc_raw_data_dir=args.tdc_raw_data,
                mol_cache=mol_cache,
                device=dev_info.device,
                max_test_per_endpoint=args.max_test_per_endpoint,
                logger=logger,
            )
            all_reports[m_type] = rep
        mol_cache.save_npz(cache_path)

    args.pred_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.pred_dir / "tdc_leaderboard_report.json"
    md_out = args.pred_dir / "TDC_BENCHMARK_COMPARISON.md"
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(all_reports, fh, indent=2)
    write_markdown_comparison(all_reports, md_out)
    logger.info("Saved TDC leaderboard JSON report -> %s and Markdown comparison -> %s", json_out, md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Therapeutics Data Commons (TDC) 22-Endpoint ADMET Benchmark Group Specifications.

Provides:
  1. Canonical metadata for all 22 official TDC ADMET Group benchmarks (exact TDC
     display name, CSV file prefix, task type, and official leaderboard metric:
     MAE, Spearman, AUROC, or AUPRC).
  2. Python 3.15 ``pkg_resources`` compatibility shim so ``tdc.benchmark_group.admet_group``
     runs natively on Python 3.10–3.15 without legacy ``setuptools<81``.
  3. Exact standalone metric computation matching ``admet_group.evaluate_many()``.
"""
from __future__ import annotations

import importlib.metadata
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score


@dataclass(frozen=True)
class TDCEndpointSpec:
    idx: int
    tdc_name: str       # Official PyTDC benchmark name (case-insensitive in admet_group.get)
    csv_prefix: str     # Lowercase filename prefix in data_TDC_commons_benchmark/admet_csv/
    task_type: str      # "regression" | "binary"
    metric: str         # "mae" | "spearman" | "auroc" | "auprc"
    category: str       # "Absorption" | "Distribution" | "Metabolism" | "Excretion" | "Toxicity"
    higher_is_better: bool


TDC_ADMET_SPECS: tuple[TDCEndpointSpec, ...] = (
    # Absorption (6)
    TDCEndpointSpec(0, "Caco2_Wang", "caco2_wang", "regression", "mae", "Absorption", False),
    TDCEndpointSpec(1, "HIA_Hou", "hia_hou", "binary", "auroc", "Absorption", True),
    TDCEndpointSpec(2, "Pgp_Broccatelli", "pgp_broccatelli", "binary", "auroc", "Absorption", True),
    TDCEndpointSpec(3, "Bioavailability_Ma", "bioavailability_ma", "binary", "auroc", "Absorption", True),
    TDCEndpointSpec(4, "Lipophilicity_AstraZeneca", "lipophilicity_astrazeneca", "regression", "mae", "Absorption", False),
    TDCEndpointSpec(5, "Solubility_AqSolDB", "solubility_aqsoldb", "regression", "mae", "Absorption", False),
    # Distribution (3)
    TDCEndpointSpec(6, "BBB_Martins", "bbb_martins", "binary", "auroc", "Distribution", True),
    TDCEndpointSpec(7, "PPBR_AZ", "ppbr_az", "regression", "mae", "Distribution", False),
    TDCEndpointSpec(8, "VDss_Lombardo", "vdss_lombardo", "regression", "spearman", "Distribution", True),
    # Metabolism (6)
    TDCEndpointSpec(9, "CYP2C9_Veith", "cyp2c9_veith", "binary", "auprc", "Metabolism", True),
    TDCEndpointSpec(10, "CYP2D6_Veith", "cyp2d6_veith", "binary", "auprc", "Metabolism", True),
    TDCEndpointSpec(11, "CYP3A4_Veith", "cyp3a4_veith", "binary", "auprc", "Metabolism", True),
    TDCEndpointSpec(12, "CYP2C9_Substrate_CarbonMangels", "cyp2c9_substrate_carbonmangels", "binary", "auprc", "Metabolism", True),
    TDCEndpointSpec(13, "CYP2D6_Substrate_CarbonMangels", "cyp2d6_substrate_carbonmangels", "binary", "auprc", "Metabolism", True),
    TDCEndpointSpec(14, "CYP3A4_Substrate_CarbonMangels", "cyp3a4_substrate_carbonmangels", "binary", "auroc", "Metabolism", True),
    # Excretion (3)
    TDCEndpointSpec(15, "Half_Life_Obach", "half_life_obach", "regression", "spearman", "Excretion", True),
    TDCEndpointSpec(16, "Clearance_Hepatocyte_AZ", "clearance_hepatocyte_az", "regression", "spearman", "Excretion", True),
    TDCEndpointSpec(17, "Clearance_Microsome_AZ", "clearance_microsome_az", "regression", "spearman", "Excretion", True),
    # Toxicity (4)
    TDCEndpointSpec(18, "LD50_Zhu", "ld50_zhu", "regression", "mae", "Toxicity", False),
    TDCEndpointSpec(19, "hERG", "herg", "binary", "auroc", "Toxicity", True),
    TDCEndpointSpec(20, "AMES", "ames", "binary", "auroc", "Toxicity", True),
    TDCEndpointSpec(21, "DILI", "dili", "binary", "auroc", "Toxicity", True),
)

NUM_ADMET_TASKS = len(TDC_ADMET_SPECS)  # 22
SPEC_BY_PREFIX = {s.csv_prefix: s for s in TDC_ADMET_SPECS}
SPEC_BY_NAME_LOWER = {s.tdc_name.lower(): s for s in TDC_ADMET_SPECS}
TDC_OFFICIAL_SEEDS = (1, 2, 3, 4, 5)


def ensure_pkg_resources_shim() -> None:
    """Install lightweight stdlib ``importlib.metadata`` shim for ``pkg_resources`` on Python 3.15+."""
    if "pkg_resources" in sys.modules:
        return
    try:
        __import__("pkg_resources")
    except ModuleNotFoundError:
        shim = types.ModuleType("pkg_resources")
        shim.get_distribution = lambda dist_name: types.SimpleNamespace(
            version=importlib.metadata.version(dist_name)
        )
        sys.modules["pkg_resources"] = shim


def load_pytdc_admet_group(tdc_data_dir: str | Path):
    """Instantiate official ``tdc.benchmark_group.admet_group`` against local unpacked data."""
    ensure_pkg_resources_shim()
    from tdc.benchmark_group import admet_group  # type: ignore[import-untyped]

    return admet_group(path=str(tdc_data_dir))


def compute_tdc_endpoint_metric(spec: TDCEndpointSpec, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the exact official TDC metric for one endpoint."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        return float("nan")

    if spec.metric == "mae":
        return float(mean_absolute_error(yt, yp))
    if spec.metric == "spearman":
        if len(yt) < 2 or np.std(yp) < 1e-12:
            return 0.0
        corr, _ = spearmanr(yt, yp)
        return float(0.0 if np.isnan(corr) else corr)
    if spec.metric == "auroc":
        if len(np.unique(yt)) < 2:
            return 0.5
        return float(roc_auc_score(yt.astype(int), yp))
    if spec.metric == "auprc":
        if len(np.unique(yt)) < 2:
            return float(np.mean(yt))
        return float(average_precision_score(yt.astype(int), yp))
    raise ValueError(f"Unknown TDC metric: {spec.metric!r}")


def summarize_5seed_metrics(per_seed_scores: list[dict[str, float]]) -> dict[str, list[float]]:
    """Aggregate per-seed endpoint metrics into ``{csv_prefix: [round(mean, 3), round(std, 3)]}``."""
    summary: dict[str, list[float]] = {}
    all_keys = sorted({k for d in per_seed_scores for k in d})
    for k in all_keys:
        vals = [d[k] for d in per_seed_scores if k in d and np.isfinite(d[k])]
        if vals:
            summary[k] = [round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=0)), 4)]
    return summary

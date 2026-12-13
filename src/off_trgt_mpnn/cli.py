"""Console CLI wrappers linking ``pyproject.toml`` entrypoints to ``scripts/``."""
from __future__ import annotations

import runpy
from pathlib import Path

from .logging_utils import repo_root


def _exec_script(script_name: str) -> None:
    script_path = Path(repo_root()) / "scripts" / script_name
    runpy.run_path(str(script_path), run_name="__main__")


def stage_weights_main() -> None:
    _exec_script("01_stage_and_verify_weights.py")


def build_data_main() -> None:
    _exec_script("02_build_datasets.py")


def train_main() -> None:
    _exec_script("03_train_off_trgt_mpnn.py")


def benchmark_tdc_main() -> None:
    _exec_script("04_benchmark_tdc_leaderboard.py")


def predict_main() -> None:
    _exec_script("05_predict_smiles.py")


def benchmark_bindingdb_main() -> None:
    _exec_script("08_benchmark_bindingdb_offtargets.py")


def figures_main() -> None:
    _exec_script("09_generate_all_publication_figures.py")


def web_main() -> None:
    _exec_script("10_serve_local_web.py")


def package_releases_main() -> None:
    _exec_script("11_build_release_and_zenodo_packages.py")

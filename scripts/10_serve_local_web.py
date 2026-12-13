#!/usr/bin/env python3
"""Zero-Extra-Dependency Local HTML Web Server for OffTarget-MPNN (CUDA / Apple MPS / CPU).

Hosts `web/off_trgt_mpnn_app.html` on `http://127.0.0.1:8765` (configurable) using Python's
standard-library `ThreadingHTTPServer` so researchers on macOS (Apple Silicon MPS) or
Linux/Windows (NVIDIA CUDA / CPU) can paste SMILES in their browser and obtain:
  - 2D RDKit molecular structure depiction + physicochemical properties
  - Top-K predicted 3D off-target protein interaction partners (ProteinMPNN pocket sequences,
    wild-type sequences, binding affinities pAffinity / Kd, and STRING Leiden classes)
  - De novo ligand-conditioned ProteinMPNN 21-AA pocket motif
  - Full 22-endpoint Therapeutics Data Commons (TDC) ADMET profile
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.inference import OffTargetPredictor, PocketReferenceBank  # noqa: E402
from off_trgt_mpnn.logging_utils import get_logger, install_global_excepthook  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig  # noqa: E402
from off_trgt_mpnn.protein_mpnn_wrapper import VanillaProteinMPNNWrapper  # noqa: E402


def render_molecule_svg_and_physchem(smiles: str) -> tuple[str, dict[str, Any]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", {}
    phy = {
        "mw": round(float(Descriptors.MolWt(mol)), 1),
        "logp": round(float(Crippen.MolLogP(mol)), 2),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 1),
        "qed": round(float(QED.qed(mol)), 3),
    }
    try:
        drawer = rdMolDraw2D.MolDraw2DSVG(240, 180)
        drawer.drawOptions().padding = 0.08
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
    except Exception:
        svg = ""
    return svg, phy


def parse_smiles_lines(lines: list[str]) -> tuple[list[str], list[str]]:
    smis, labels = [], []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        smis.append(parts[0])
        labels.append(parts[1].strip() if len(parts) > 1 else parts[0])
    return smis, labels


def build_handler(predictor: OffTargetPredictor, html_path: Path, ckpt_label: str, logger):
    class OffTargetStudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("HTTP %s - " + fmt, self.address_string(), *args)

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html", "/off_trgt_mpnn_app.html"):
                html_bytes = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path.startswith("/assets/logo.jpeg"):
                logo_candidates = [
                    html_path.parent.parent / "assets" / "off_trgt_mpnn_logo.jpeg",
                    REPO_ROOT / "assets" / "off_trgt_mpnn_logo.jpeg",
                ]
                for lp in logo_candidates:
                    if lp.exists():
                        img_bytes = lp.read_bytes()
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(img_bytes)))
                        self.end_headers()
                        self.wfile.write(img_bytes)
                        return
                self._send_json({"error": "Logo asset not found"}, status=HTTPStatus.NOT_FOUND)
                return

            if self.path.startswith("/api/health"):
                bank_n = len(predictor.pocket_bank.metadata) if predictor.pocket_bank else 0
                self._send_json(
                    {
                        "status": "ok",
                        "backend": predictor.dev_info.backend,
                        "device_name": predictor.dev_info.device_name,
                        "pocket_bank_size": bank_n,
                        "checkpoint_name": ckpt_label,
                    }
                )
                return

            self._send_json({"error": f"Not found: {self.path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.startswith("/api/predict"):
                self._send_json({"error": f"Unknown endpoint: {self.path}"}, status=HTTPStatus.NOT_FOUND)
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len).decode("utf-8")
                req = json.loads(raw_body) if raw_body else {}
                raw_inputs = req.get("inputs") or []
                if isinstance(raw_inputs, str):
                    raw_inputs = [raw_inputs]
                top_k = max(1, min(25, int(req.get("top_k", 3))))

                smis, labels = parse_smiles_lines(raw_inputs)
                if not smis:
                    self._send_json({"error": "Please provide at least one valid SMILES string."}, status=HTTPStatus.BAD_REQUEST)
                    return

                chars = predictor.predict_smiles(smis, top_k=top_k)
                enriched = []
                for lbl, c in zip(labels, chars):
                    d = c.to_dict()
                    svg, phy = render_molecule_svg_and_physchem(c.canonical_smiles)
                    d["label"] = lbl
                    d["svg_2d"] = svg
                    d["physchem"] = phy
                    enriched.append(d)

                self._send_json(
                    {
                        "device_name": predictor.dev_info.device_name,
                        "backend": predictor.dev_info.backend,
                        "results": enriched,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Web prediction error")
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return OffTargetStudioHandler


def load_studio_predictor(ckpt_path: Path, data_dir: Path, device: str) -> tuple[OffTargetPredictor, str]:
    if ckpt_path.exists():
        pred = OffTargetPredictor.from_checkpoint(ckpt_path=ckpt_path, data_dir=data_dir, device=device)
        return pred, ckpt_path.name

    # Fallback if run before training finishes
    pmpnn = VanillaProteinMPNNWrapper()
    q_ckpt = REPO_ROOT / "weights" / "quadmetformer" / "single_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt"
    model = OffTargetMPNN(
        cfg=OffTargetModelConfig(),
        quadmet_ckpt_path=q_ckpt,
        proteinmpnn_w_out=pmpnn.get_w_out_weights(),
    )
    bank = PocketReferenceBank.load(data_dir) if (data_dir / "plinder_pockets.npz").exists() else None
    return OffTargetPredictor(model=model, pocket_bank=bank, device=device), "pretrained_init"


def main() -> int:
    logger = get_logger("off_trgt_mpnn.web_studio")
    install_global_excepthook(logger)

    parser = argparse.ArgumentParser(description="Launch local OffTarget-MPNN HTML Studio (CUDA / Apple MPS / CPU).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "off_trgt_mpnn_best_seed1.pt")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--html", type=Path, default=REPO_ROOT / "web" / "off_trgt_mpnn_app.html")
    parser.add_argument("--device", type=str, default="auto", help="auto (CUDA -> MPS -> CPU) | cuda | mps | cpu")
    parser.add_argument("--open-browser", action="store_true", help="Automatically open default web browser")
    args = parser.parse_args()

    predictor, ckpt_label = load_studio_predictor(args.checkpoint, args.data_dir, args.device)
    handler_cls = build_handler(predictor, args.html, ckpt_label, logger)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)

    url = f"http://{args.host}:{args.port}"
    logger.info(
        "OffTarget-MPNN Studio live at %s | Backend=%s (%s) | Checkpoint=%s",
        url,
        predictor.dev_info.backend,
        predictor.dev_info.device_name,
        ckpt_label,
    )
    if args.open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down OffTarget-MPNN Studio.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Comprehensive Pytest Verification Suite for OffTarget-MPNN (off_trgt_mpnn)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from off_trgt_mpnn.chem_featurizer import canonicalize_with_inchikey, smiles_to_3d_graph
from off_trgt_mpnn.data import (
    LeidenClusterBalancedInterleavedSampler,
    Molecule3DCache,
    OffTargetMultiDomainDataset,
    UnifiedSample,
    collate_off_target_batch,
)
from off_trgt_mpnn.inference import OffTargetPredictor, PocketReferenceBank
from off_trgt_mpnn.logging_utils import catch_and_log, default_log_path
from off_trgt_mpnn.losses import CompositeOffTargetLoss
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig, VanillaQuADMETBaseline
from off_trgt_mpnn.protein_mpnn_wrapper import MPNN_ALPHABET, VanillaProteinMPNNWrapper
from off_trgt_mpnn.quadmet_encoder import QuADMETFormerBackbone
from off_trgt_mpnn.rq_codebook import LeidenClusterOntology, ResidualPocketCodebook
from off_trgt_mpnn.tdc_specs import NUM_ADMET_TASKS, TDC_ADMET_SPECS

REPO_ROOT = Path(__file__).resolve().parents[1]
WS_ROOT = REPO_ROOT.parent
QUADMET_CKPT = REPO_ROOT / "weights" / "quadmetformer" / "single_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt"
PMPNN_CKPT = REPO_ROOT / "weights" / "proteinmpnn" / "vanilla_model_weights" / "v_48_020.pt"


def test_exception_capture_to_log_txt(tmp_path, monkeypatch):
    tmp_log = tmp_path / "test_log.txt"
    monkeypatch.setenv("OFF_TRGT_LOG_FILE", str(tmp_log))

    @catch_and_log(context="unit_test_intentional_error", reraise=False, default="SAFE_FALLBACK")
    def _faulty_fn():
        raise ValueError("Synthetic malformed molecule exception for log.txt verification")

    res = _faulty_fn()
    assert res == "SAFE_FALLBACK"
    assert tmp_log.exists()
    text = tmp_log.read_text(encoding="utf-8")
    assert "EXCEPTION in unit_test_intentional_error" in text
    assert "Synthetic malformed molecule exception" in text


def test_se3_invariance_and_chiral_enantiomer_sensitivity():
    g_r = smiles_to_3d_graph("C[C@H](O)c1ccccc1", seed=11)
    g_s = smiles_to_3d_graph("C[C@@H](O)c1ccccc1", seed=11)
    # Stereocenter CIP + signed tetrahedral volume features must distinguish R vs S
    assert not np.allclose(g_r.atom_chem[:, :4], g_s.atom_chem[:, :4])

    enc = QuADMETFormerBackbone(ckpt_path=QUADMET_CKPT).eval()
    assert enc.loaded_checkpoint_Keys >= 140

    z = torch.from_numpy(g_r.z)
    pos = torch.from_numpy(g_r.pos)
    batch = torch.zeros_like(z)
    with torch.no_grad():
        out_orig = enc(z, pos, batch, num_graphs=1)

        # Proper 3D rotation R in SO(3) + translation
        ang = 0.87
        rot = torch.tensor(
            [
                [np.cos(ang), 0.0, np.sin(ang)],
                [0.0, 1.0, 0.0],
                [-np.sin(ang), 0.0, np.cos(ang)],
            ],
            dtype=torch.float32,
        )
        pos_se3 = pos @ rot.T + torch.tensor([-4.2, 9.1, 1.7], dtype=torch.float32)
        out_se3 = enc(z, pos_se3, batch, num_graphs=1)

    diff = (out_orig.atom_invariant - out_se3.atom_invariant).abs().max().item()
    assert diff < 1e-4, f"Expected strict SE(3) invariance (<1e-4), got {diff}"


def test_vanilla_proteinmpnn_pocket_extraction():
    sample_dir = WS_ROOT / "data_PLINDER_protein_small_mol" / "PLINDER_PDB_SMILES_affinity" / "structures" / "3l14__1__1.C"
    if not sample_dir.exists():
        pytest.skip("Sample PLINDER structure folder not present")

    pmpnn = VanillaProteinMPNNWrapper(ckpt_path=PMPNN_CKPT, device="cpu")
    pkt = pmpnn.encode_and_decode_pocket(
        pdb_path=sample_dir / "main_chain.pdb",
        sdf_path=sample_dir / "ligand.sdf",
    )
    assert pkt.pocket_emb_256.shape == (256,)
    assert pkt.n_pocket_residues >= 8
    assert len(pkt.pocket_seq_native) == pkt.n_pocket_residues
    assert len(pkt.pocket_seq_mpnn) == pkt.n_pocket_residues
    assert all(ch in MPNN_ALPHABET for ch in pkt.pocket_seq_mpnn)
    assert pkt.mpnn_pocket_recovery > 0.25


def test_leiden_ontology_and_rq_codebook():
    leiden_tsv = (
        WS_ROOT
        / "data_PLINDER_protein_small_mol"
        / "PLINDER_PDB_SMILES_affinity"
        / "string_leiden_cluster_descriptions_sampling_group.tsv"
    )
    if leiden_tsv.exists():
        ont = LeidenClusterOntology.from_plinder_files(leiden_tsv=leiden_tsv)
        assert ont.assign_cluster(gene_symbol="CA2")[0] == "CL1"
        assert ont.assign_cluster(gene_symbol="EGFR")[0] == "CL2"
        assert ont.assign_cluster(gene_symbol="BRD4")[0] == "CL3"
        assert ont.assign_cluster(gene_symbol="ADRB2")[0] == "CL5"
        assert ont.assign_cluster(gene_symbol="CYP3A4")[0] == "CL6"

    rng = np.random.default_rng(7)
    embs = rng.normal(size=(64, 256)).astype(np.float32)
    leiden = (np.arange(64) % 10).astype(np.int64)
    cb = ResidualPocketCodebook(num_levels=3, codebook_size=16, dim=256).fit(embs, seed=7)
    codes = cb.encode(embs, leiden)
    assert codes.shape == (64, 4)
    assert np.array_equal(codes[:, 0], leiden)
    rec = cb.decode_rq(codes)
    assert rec.shape == (64, 256)


def test_prefix_gpt_similarity_mlp_and_baseline_forward_backward():
    cfg = OffTargetModelConfig(d_model=128, n_gpt_layers=2, n_heads=4, prototype_bank_size=20)
    pmpnn = VanillaProteinMPNNWrapper(ckpt_path=PMPNN_CKPT, device="cpu")
    model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=QUADMET_CKPT, proteinmpnn_w_out=pmpnn.get_w_out_weights())
    baseline = VanillaQuADMETBaseline(ckpt_path=QUADMET_CKPT)

    cache = Molecule3DCache(num_confs=1)
    rng = np.random.default_rng(123)
    samples = [
        UnifiedSample(
            "pl1",
            "Nc1cc(Cl)c(S(N)(=O)=O)cc1S(N)(=O)=O",
            "plinder",
            np.zeros(22, np.float32),
            np.zeros(22, np.float32),
            True,
            rng.normal(size=(256,)).astype(np.float32),
            np.array([0, 1, 2, 3]),
            6.5,
            "SNANHHLVHLVSLTTPPV",
            "SNTYHHFVFLHSFPYPPV",
            0,
            1,
        ),
        UnifiedSample(
            "pl2",
            "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1O",
            "plinder",
            np.zeros(22, np.float32),
            np.zeros(22, np.float32),
            True,
            rng.normal(size=(256,)).astype(np.float32),
            np.array([1, 4, 5, 6]),
            8.2,
            "LGKGSFGKVMLARVKTG",
            "LGKGSFGKVYKGRVKTG",
            1,
            2,
        ),
        UnifiedSample(
            "tdc1",
            "CC(=O)Oc1ccccc1C(=O)O",
            "tdc",
            np.ones(22, np.float32),
            np.ones(22, np.float32),
            False,
            np.zeros(256, np.float32),
            np.zeros(4, np.int64),
            0.0,
            "",
            "",
            -1,
            0,
        ),
    ]

    sampler = LeidenClusterBalancedInterleavedSampler(samples, batch_size=3, steps_per_epoch=2)
    batches = list(sampler)
    assert len(batches) == 2

    ds = OffTargetMultiDomainDataset(samples, cache, is_train=True)
    batch = collate_off_target_batch([ds[i] for i in range(3)])

    reg_idx = [s.idx for s in TDC_ADMET_SPECS if s.task_type == "regression"]
    cls_idx = [s.idx for s in TDC_ADMET_SPECS if s.task_type == "binary"]
    crit = CompositeOffTargetLoss(reg_idx, cls_idx)

    out = model(batch, teacher_force_pockets=True)
    loss_dict = crit(out, batch)
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()
    assert model.similarity_mlp.interp_logit.grad is not None

    base_out = baseline(batch)
    assert base_out.shape == (3, NUM_ADMET_TASKS)
    base_loss = crit.compute_admet_loss(base_out, batch["admet_targets"], batch["admet_mask"])
    base_loss.backward()


def test_smiles_only_predictor_and_leakage_audit():
    cfg = OffTargetModelConfig(d_model=128, n_gpt_layers=2, n_heads=4, prototype_bank_size=20)
    model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=QUADMET_CKPT)

    data_dir = REPO_ROOT / "data_processed"
    bank = PocketReferenceBank.load(data_dir) if (data_dir / "plinder_pockets.npz").exists() else None
    predictor = OffTargetPredictor(model=model, pocket_bank=bank, device="cpu")

    preds = predictor.predict_smiles(["Nc1cc(Cl)c(S(N)(=O)=O)cc1S(N)(=O)=O"], top_k=5)
    assert len(preds) == 1
    p = preds[0]
    assert len(p.admet_predictions) == 22
    for spec in TDC_ADMET_SPECS:
        val = p.admet_predictions[spec.tdc_name]["value"]
        if spec.task_type == "binary":
            assert 0.0 <= val <= 1.0
    assert len(p.denovo_proteinmpnn_pocket_motif) >= 10
    if bank is not None:
        assert len(p.top_off_targets) == 5
        assert all(len(h.proteinmpnn_pocket_sequence) >= 8 for h in p.top_off_targets)

    audit_file = data_dir / "leakage_audit_report.json"
    if audit_file.exists():
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        assert audit["plinder_summary"]["zero_tdc_test_leakage_verified"] is True


def test_apple_mps_backend_if_available():
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available in current execution context")

    cfg = OffTargetModelConfig(d_model=128, n_gpt_layers=2, n_heads=4, prototype_bank_size=20)
    model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=QUADMET_CKPT)
    predictor_cpu = OffTargetPredictor(model=model, pocket_bank=None, device="cpu")
    res_cpu = predictor_cpu.predict_smiles("CC(=O)Oc1ccccc1C(=O)O", top_k=3)[0]

    predictor_mps = OffTargetPredictor(model=model, pocket_bank=None, device="mps")
    res_mps = predictor_mps.predict_smiles("CC(=O)Oc1ccccc1C(=O)O", top_k=3)[0]

    for ep in ("hERG", "Caco2_Wang", "CYP3A4_Veith"):
        v_cpu = res_cpu.admet_predictions[ep]["value"]
        v_mps = res_mps.admet_predictions[ep]["value"]
        assert abs(v_cpu - v_mps) < 1e-3, f"CPU vs MPS mismatch on {ep}: {v_cpu} vs {v_mps}"


def test_nvidia_cuda_bf16_backend_if_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available in current execution context")

    cfg = OffTargetModelConfig(d_model=128, n_gpt_layers=2, n_heads=4, prototype_bank_size=20)
    model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=QUADMET_CKPT)
    predictor_cpu = OffTargetPredictor(model=model, pocket_bank=None, device="cpu")
    res_cpu = predictor_cpu.predict_smiles("CC(=O)Oc1ccccc1C(=O)O", top_k=3)[0]

    predictor_cuda = OffTargetPredictor(model=model, pocket_bank=None, device="cuda")
    res_cuda = predictor_cuda.predict_smiles("CC(=O)Oc1ccccc1C(=O)O", top_k=3)[0]

    for ep in ("hERG", "Caco2_Wang", "CYP3A4_Veith"):
        v_cpu = res_cpu.admet_predictions[ep]["value"]
        v_cuda = res_cuda.admet_predictions[ep]["value"]
        assert abs(v_cpu - v_cuda) < 1e-3, f"CPU vs CUDA mismatch on {ep}: {v_cpu} vs {v_cuda}"


def test_local_html_web_studio_and_license_files():
    assert (REPO_ROOT / "LICENSE").exists()
    assert (REPO_ROOT / "THIRD_PARTY_NOTICES.md").exists()
    assert (REPO_ROOT / "web" / "off_trgt_mpnn_app.html").exists()

    import importlib.util
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    spec = importlib.util.spec_from_file_location("web_srv", REPO_ROOT / "scripts" / "10_serve_local_web.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = OffTargetModelConfig(d_model=128, n_gpt_layers=2, n_heads=4, prototype_bank_size=20)
    model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=QUADMET_CKPT)
    predictor = OffTargetPredictor(model=model, pocket_bank=None, device="cpu")
    handler = mod.build_handler(predictor, REPO_ROOT / "web" / "off_trgt_mpnn_app.html", "unit_test_ckpt", mod.get_logger("test_web_unit"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "OffTarget-MPNN Local Research Studio" in html
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health").read().decode("utf-8"))
        assert health["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/predict",
            data=json.dumps({"inputs": ["CC(=O)Oc1ccccc1C(=O)O  Aspirin"], "top_k": 3}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert len(resp["results"]) == 1
        assert resp["results"][0]["label"] == "Aspirin"
        assert "<svg" in resp["results"][0]["svg_2d"]
        assert len(resp["results"][0]["admet_predictions"]) == 22
    finally:
        srv.shutdown()
        srv.server_close()

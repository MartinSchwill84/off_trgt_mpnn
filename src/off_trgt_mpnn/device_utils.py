"""Cross-platform device selection & precision setup for NVIDIA GB10 CUDA, Apple MPS, and CPU."""
from __future__ import annotations

import os
import random
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    backend: str          # "cuda" | "mps" | "cpu"
    device_name: str
    amp_enabled: bool
    amp_dtype: torch.dtype


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (CPU, CUDA, MPS) for reproducible research."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Enable TF32 matmul on Ampere / Hopper / Blackwell (NVIDIA GB10) for fast high-precision training
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def resolve_device(requested: str | None = None, enable_amp: bool = True) -> DeviceInfo:
    """Resolve the best available compute backend.

    Priority when ``requested`` is None or ``"auto"``:
      1. ``cuda`` (e.g., NVIDIA GB10 Grace-Blackwell superchip — uses BF16 AMP if supported)
      2. ``mps``  (Apple Silicon M-series GPU — FP32 default for numerical stability in SE(3) norms)
      3. ``cpu``  (Deterministic fallback)
    """
    req = (requested or os.environ.get("OFF_TRGT_DEVICE", "auto")).strip().lower()

    if req in ("auto", ""):
        if torch.cuda.is_available():
            req = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            req = "mps"
        else:
            req = "cpu"

    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        dev = torch.device(req)
        name = torch.cuda.get_device_name(dev)
        bf16_ok = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
        return DeviceInfo(
            device=dev,
            backend="cuda",
            device_name=name,
            amp_enabled=bool(enable_amp),
            amp_dtype=amp_dtype,
        )

    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested, but torch.backends.mps.is_available() is False.")
        dev = torch.device("mps")
        return DeviceInfo(
            device=dev,
            backend="mps",
            device_name="Apple Silicon Metal (MPS)",
            amp_enabled=False,  # Keep FP32 on MPS for strict SE(3) distance/norm precision
            amp_dtype=torch.float32,
        )

    dev = torch.device("cpu")
    return DeviceInfo(
        device=dev,
        backend="cpu",
        device_name="CPU",
        amp_enabled=False,
        amp_dtype=torch.float32,
    )


def autocast_context(dev_info: DeviceInfo):
    """Return an AMP autocast context on CUDA (BF16 on GB10) and a no-op elsewhere."""
    if dev_info.amp_enabled and dev_info.backend == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dev_info.amp_dtype)
    return nullcontext()

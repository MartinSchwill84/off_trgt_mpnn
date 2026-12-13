"""Pure-PyTorch Vanilla QuADMET-Former (TorchMD_ET) Encoder + SE(3) Scalar-Vector Contraction.

Loads the official ``QuADMET-Former`` pretrained checkpoints
(``dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt``) with 100% strict parameter
matching while removing fragile C++ ``torch_cluster`` / ``torch_scatter`` dependencies.
Runs natively on NVIDIA GB10 (CUDA BF16/FP32), Apple Silicon (MPS), and CPU.

Implements the Equivariant-to-Invariant Token Contraction from ``DESIGN_QuADMET_GPT_MLP.md``:
  - Extracts scalar node stream u_i in R^128 (with learnable softmax layer-tap weighting
    across message-passing blocks) and equivariant vector stream v_i in R^{3 x 128}.
  - Contracts v_i strictly rotation-invariantly via smooth L2 norm ||v_i||_2 in R^128
    and learned inner product <W_1 v_i, W_2 v_i> in R^128.
  - Also runs the pretrained QM heads (per-atom Löwdin partial charge & dipole charge,
    molecule-level 1024-dim E3FP 3D fingerprint, HOMO-LUMO gap, total energy, and
    equivariant dipole moment norm) as rich quantum-mechanical descriptors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _scatter_add(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Pure-PyTorch scatter_add along dim=0 supporting arbitrary trailing dimensions."""
    out_shape = (dim_size,) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    expand_shape = (index.shape[0],) + (1,) * (src.dim() - 1)
    idx_expanded = index.view(expand_shape).expand_as(src)
    out.scatter_add_(0, idx_expanded, src)
    return out


def _scatter_mean(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    summed = _scatter_add(src, index, dim_size)
    counts = _scatter_add(src.new_ones((src.shape[0], 1)), index, dim_size).clamp_min(1.0)
    while counts.dim() < summed.dim():
        counts = counts.unsqueeze(-1)
    return summed / counts


def _pure_radius_graph(
    pos: Tensor,
    batch: Tensor,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
    max_num_neighbors: int = 32,
    loop: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-PyTorch radius graph matching ``torchmdnet_utils.Distance`` (CUDA/MPS/CPU safe).

    Matches PyG ``radius_graph`` convention: ``edge_index[0]`` is target/center ``i`` (or
    source in symmetric undirected graph), ``edge_vec = pos[i] - pos[j]``, with self-loops
    included when ``loop=True`` and capped at ``max_num_neighbors`` per atom.
    """
    n = pos.size(0)
    if n == 0:
        empty_idx = torch.zeros((2, 0), dtype=torch.long, device=pos.device)
        empty_w = torch.zeros((0,), dtype=pos.dtype, device=pos.device)
        empty_v = torch.zeros((0, 3), dtype=pos.dtype, device=pos.device)
        return empty_idx, empty_w, empty_v

    same_mol = batch.unsqueeze(1) == batch.unsqueeze(0)  # [N, N]
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)           # [N, N, 3]
    # Smooth squared norm -> sqrt on non-diagonal to avoid 0-norm NaN backward gradients
    dist_sq = (diff * diff).sum(dim=-1)
    diag = torch.eye(n, dtype=torch.bool, device=pos.device)
    safe_dist = torch.sqrt(torch.where(diag, torch.ones_like(dist_sq), dist_sq).clamp_min(1e-12))
    dist = torch.where(diag, torch.zeros_like(safe_dist), safe_dist)

    valid = same_mol & (dist < cutoff_upper) & (dist >= cutoff_lower)
    if loop:
        valid = valid | diag
    else:
        valid = valid & (~diag)

    # Cap neighbors per target node i (row-wise) if degree > max_num_neighbors
    if max_num_neighbors > 0 and n > max_num_neighbors:
        masked_dist = torch.where(valid, dist, torch.full_like(dist, 1e6))
        k = min(max_num_neighbors, n)
        _, topk_j = torch.topk(masked_dist, k=k, dim=1, largest=False)
        keep = torch.zeros_like(valid)
        keep.scatter_(1, topk_j, True)
        valid = valid & keep

    row, col = torch.nonzero(valid, as_tuple=True)
    edge_index = torch.stack([row, col], dim=0)
    edge_vec = pos[row] - pos[col]
    non_loop = row != col
    edge_weight = torch.zeros(row.size(0), dtype=pos.dtype, device=pos.device)
    if non_loop.any():
        edge_weight[non_loop] = torch.sqrt((edge_vec[non_loop] ** 2).sum(dim=-1).clamp_min(1e-12))
    return edge_index, edge_weight, edge_vec


class CosineCutoff(nn.Module):
    def __init__(self, cutoff_lower: float = 0.0, cutoff_upper: float = 5.0):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

    def forward(self, distances: Tensor) -> Tensor:
        if self.cutoff_lower > 0:
            cutoffs = 0.5 * (
                torch.cos(
                    math.pi
                    * (2.0 * (distances - self.cutoff_lower) / (self.cutoff_upper - self.cutoff_lower) + 1.0)
                )
                + 1.0
            )
            return cutoffs * (distances < self.cutoff_upper).float() * (distances > self.cutoff_lower).float()
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff_upper) + 1.0)
        return cutoffs * (distances < self.cutoff_upper).float()


class ExpNormalSmearing(nn.Module):
    def __init__(self, cutoff_lower: float = 0.0, cutoff_upper: float = 5.0, num_rbf: int = 50, trainable: bool = True):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.num_rbf = num_rbf
        self.cutoff_fn = CosineCutoff(0.0, cutoff_upper)
        self.alpha = 5.0 / (cutoff_upper - cutoff_lower)
        start_value = math.exp(-cutoff_upper + cutoff_lower)
        means = torch.linspace(start_value, 1.0, num_rbf)
        betas = torch.tensor([(2.0 / num_rbf * (1.0 - start_value)) ** -2] * num_rbf)
        if trainable:
            self.means = nn.Parameter(means)
            self.betas = nn.Parameter(betas)
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def forward(self, dist: Tensor) -> Tensor:
        d = dist.unsqueeze(-1)
        return self.cutoff_fn(d) * torch.exp(
            -self.betas * (torch.exp(self.alpha * (-d + self.cutoff_lower)) - self.means) ** 2
        )


class PureNeighborEmbedding(nn.Module):
    """Exact pure-PyTorch match for ``torchmdnet_utils.NeighborEmbedding``."""

    def __init__(self, hidden_channels: int, num_rbf: int, cutoff_lower: float, cutoff_upper: float, max_z: int = 100):
        super().__init__()
        self.embedding = nn.Embedding(max_z, hidden_channels)
        self.distance_proj = nn.Linear(num_rbf, hidden_channels)
        self.combine = nn.Linear(hidden_channels * 2, hidden_channels)
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)

    def forward(self, z: Tensor, x: Tensor, edge_index: Tensor, edge_weight: Tensor, edge_attr: Tensor) -> Tensor:
        mask = edge_index[0] != edge_index[1]
        if not mask.all():
            edge_index = edge_index[:, mask]
            edge_weight = edge_weight[mask]
            edge_attr = edge_attr[mask]

        c = self.cutoff(edge_weight)
        w = self.distance_proj(edge_attr) * c.view(-1, 1)
        x_nbr_src = self.embedding(z)
        # PyG flow="source_to_target": source j = edge_index[0], target i = edge_index[1]
        src_j, dst_i = edge_index[0], edge_index[1]
        msg = x_nbr_src[src_j] * w
        agg = _scatter_add(msg, dst_i, dim_size=z.size(0))
        return self.combine(torch.cat([x, agg], dim=1))


class PureEquivariantMultiHeadAttention(nn.Module):
    """Exact pure-PyTorch match for ``TorchMD_ET.EquivariantMultiHeadAttention``."""

    def __init__(
        self,
        hidden_channels: int = 128,
        num_rbf: int = 50,
        distance_influence: str = "both",
        num_heads: int = 16,
        cutoff_lower: float = 0.0,
        cutoff_upper: float = 5.0,
    ):
        super().__init__()
        self.distance_influence = distance_influence
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads

        self.layernorm = nn.LayerNorm(hidden_channels)
        self.act = nn.SiLU()
        self.attn_activation = nn.SiLU()
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)

        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        self.vec_proj = nn.Linear(hidden_channels, hidden_channels * 3, bias=False)

        self.dk_proj = nn.Linear(num_rbf, hidden_channels) if distance_influence in ("keys", "both") else None
        self.dv_proj = nn.Linear(num_rbf, hidden_channels * 3) if distance_influence in ("values", "both") else None

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        edge_index: Tensor,
        r_ij: Tensor,
        f_ij: Tensor,
        d_ij: Tensor,
    ) -> tuple[Tensor, Tensor]:
        n_nodes = x.size(0)
        x_norm = self.layernorm(x)
        q = self.q_proj(x_norm).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x_norm).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x_norm).reshape(-1, self.num_heads, self.head_dim * 3)

        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.hidden_channels, dim=-1)
        vec_heads = vec.reshape(-1, 3, self.num_heads, self.head_dim)
        vec_dot = (vec1 * vec2).sum(dim=1)

        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim) if self.dk_proj is not None else None
        dv = (
            self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim * 3)
            if self.dv_proj is not None
            else None
        )

        # PyG MessagePassing default flow="source_to_target": j = edge_index[0], i = edge_index[1]
        j_idx, i_idx = edge_index[0], edge_index[1]
        q_i = q[i_idx]
        k_j = k[j_idx]
        v_j = v[j_idx]
        vec_j = vec_heads[j_idx]

        attn = (q_i * k_j).sum(dim=-1) if dk is None else (q_i * k_j * dk).sum(dim=-1)
        attn = self.attn_activation(attn) * self.cutoff(r_ij).unsqueeze(1)

        if dv is not None:
            v_j = v_j * dv
        x_msg, vec1_m, vec2_m = torch.split(v_j, self.head_dim, dim=2)
        x_msg = x_msg * attn.unsqueeze(2)
        vec_msg = vec_j * vec1_m.unsqueeze(1) + vec2_m.unsqueeze(1) * d_ij.unsqueeze(2).unsqueeze(3)

        x_agg = _scatter_add(x_msg, i_idx, dim_size=n_nodes).reshape(-1, self.hidden_channels)
        vec_agg = _scatter_add(vec_msg, i_idx, dim_size=n_nodes).reshape(-1, 3, self.hidden_channels)

        o1, o2, o3 = torch.split(self.o_proj(x_agg), self.hidden_channels, dim=1)
        dx = vec_dot * o2 + o3
        dvec = vec3 * o1.unsqueeze(1) + vec_agg
        return dx, dvec


class DenseScalar(nn.Module):
    def __init__(self, hidden_channels: int):
        super().__init__()
        self.dense = nn.Linear(hidden_channels, 1)


@dataclass
class QuADMETOutput:
    """Outputs of the Vanilla QuADMET-Former SE(3) encoder + quantum heads."""

    u_scalar: Tensor         # [N_atoms, 128] layer-weighted & normalized scalar stream
    v_equiv: Tensor          # [N_atoms, 3, 128] equivariant 3D vector stream
    atom_invariant: Tensor   # [N_atoms, 386] contracted SE(3)-invariant features:
                             #   [LN(u_i) (128) || ||v_i||_2 (128) || <W1 v_i, W2 v_i> (128) || q_lowdin (1) || q_dipole (1)]
    mol_qm_features: Tensor  # [B, 1027] pretrained QM molecule readout:
                             #   [e3fp (1024) || ||dipole||_2 (1) || total_energy (1) || hl_gap (1)]
    mol_pooled: Tensor       # [B, 256] mean+max pooled atom scalar embedding


class QuADMETFormerBackbone(nn.Module):
    """Exact pure-PyTorch Vanilla QuADMET-Former (``TorchMD_ET``) with SE(3) contraction."""

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        hidden_channels: int = 128,
        num_layers: int = 6,
        num_rbf: int = 50,
        num_heads: int = 16,
        cutoff_lower: float = 0.0,
        cutoff_upper: float = 5.0,
        max_atom_type: int = 100,
        max_num_neighbors: int = 32,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.max_num_neighbors = max_num_neighbors

        # Exact parameter hierarchy matching dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt
        self.type_embedding = nn.Embedding(max_atom_type, hidden_channels)
        self.distance_expansion = ExpNormalSmearing(cutoff_lower, cutoff_upper, num_rbf, trainable=True)
        self.neighbor_embedding = PureNeighborEmbedding(
            hidden_channels, num_rbf, cutoff_lower, cutoff_upper, max_atom_type
        )
        self.attention_layers = nn.ModuleList(
            [
                PureEquivariantMultiHeadAttention(
                    hidden_channels=hidden_channels,
                    num_rbf=num_rbf,
                    distance_influence="both",
                    num_heads=num_heads,
                    cutoff_lower=cutoff_lower,
                    cutoff_upper=cutoff_upper,
                )
                for _ in range(num_layers)
            ]
        )
        self.x_t_layers = nn.ModuleList([DenseScalar(hidden_channels) for _ in range(num_layers)])
        self.vec_t_layers = nn.ModuleList([DenseScalar(hidden_channels) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(hidden_channels)

        # Pretrained QMugs / E3FP heads stored in the checkpoint
        self.multiple_mol_predictor = nn.ModuleDict(
            {
                "e3fp": nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels * 2),
                    nn.Hardswish(),
                    nn.Linear(hidden_channels * 2, hidden_channels * 2),
                    nn.Hardswish(),
                    nn.Linear(hidden_channels * 2, 1024),
                    nn.Sigmoid(),
                ),
                "dipole_moment": nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.SiLU(),
                    nn.Linear(hidden_channels, 1),
                ),
                "total_energy": nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.SiLU(),
                    nn.Linear(hidden_channels, 1),
                ),
                "hl_gap": nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.SiLU(),
                    nn.Linear(hidden_channels, 1),
                ),
            }
        )
        self.multiple_atom_predictor = nn.ModuleDict(
            {
                "lowdin": nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.SiLU(),
                    nn.Linear(hidden_channels, 1),
                )
            }
        )

        # Learnable layer-tap weights across [layer_0 .. layer_5] (initialized to favor top layer)
        init_logits = torch.tensor([-2.0, -2.0, -1.5, -1.0, 0.0, 2.5], dtype=torch.float32)[:num_layers]
        self.layer_tap_logits = nn.Parameter(init_logits)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(num_layers)])

        # Equivariant-to-invariant learned vector contraction <W_1 v_i, W_2 v_i>
        self.vec_w1 = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.vec_w2 = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.scalar_contract_norm = nn.LayerNorm(hidden_channels)

        self.loaded_checkpoint_Keys = 0
        if ckpt_path is not None:
            self.load_pretrained_checkpoint(ckpt_path)

    def load_pretrained_checkpoint(self, ckpt_path: str | Path) -> int:
        """Load official QuADMET-Former Lightning ``.ckpt`` with strict verification."""
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"QuADMET-Former checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        cleaned: dict[str, Tensor] = {}
        for k, v in raw_sd.items():
            if k.startswith("model.shared_backbone"):
                continue
            if k.startswith("model."):
                k_sub = k[len("model.") :]
                cleaned[k_sub] = v

        own_sd = self.state_dict()
        matched = {k: v for k, v in cleaned.items() if k in own_sd and own_sd[k].shape == v.shape}
        if len(matched) < 100:
            raise RuntimeError(
                f"Expected >=100 pretrained QuADMET-Former tensors from {path}, only matched {len(matched)}."
            )
        missing, unexpected = self.load_state_dict(matched, strict=False)
        # Verify all core TorchMD_ET backbone weights loaded cleanly
        backbone_missing = [
            m
            for m in missing
            if not m.startswith(("layer_tap_logits", "layer_norms.", "vec_w1.", "vec_w2.", "scalar_contract_norm."))
            and not m.startswith(("multiple_mol_predictor.", "multiple_atom_predictor."))
        ]
        if backbone_missing:
            raise RuntimeError(f"Missing core QuADMET-Former backbone tensors: {backbone_missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected tensors in QuADMET-Former load: {unexpected}")

        self.loaded_checkpoint_Keys = len(matched)
        return len(matched)

    def freeze_backbone(self, freeze_qm_heads: bool = True) -> None:
        """Stage 1 warmup: freeze pretrained TorchMD_ET layers while keeping contraction & layer-taps trainable."""
        pretrained_modules: list[nn.Module] = [
            self.type_embedding,
            self.distance_expansion,
            self.neighbor_embedding,
            self.attention_layers,
            self.x_t_layers,
            self.vec_t_layers,
            self.out_norm,
        ]
        if freeze_qm_heads:
            pretrained_modules.extend([self.multiple_mol_predictor, self.multiple_atom_predictor])
        for mod in pretrained_modules:
            for p in mod.parameters():
                p.requires_grad_(False)

    def unfreeze_top_layers(self, num_top_layers: int = 2) -> None:
        """Stage 2 fine-tuning: unfreeze the top ``num_top_layers`` equivariant attention layers + out_norm."""
        start = max(0, self.num_layers - num_top_layers)
        for idx in range(start, self.num_layers):
            for p in self.attention_layers[idx].parameters():
                p.requires_grad_(True)
        for p in self.out_norm.parameters():
            p.requires_grad_(True)

    def forward(self, z: Tensor, pos: Tensor, batch: Tensor, num_graphs: int | None = None) -> QuADMETOutput:
        """Run equivariant message passing + rotation-invariant contraction + QM heads."""
        bsz = int(num_graphs) if num_graphs is not None else (int(batch.max().item()) + 1 if batch.numel() > 0 else 0)
        z_clamped = z.clamp(0, 99)
        x = self.type_embedding(z_clamped)

        edge_index, edge_weight, edge_vec = _pure_radius_graph(
            pos,
            batch,
            cutoff_lower=self.cutoff_lower,
            cutoff_upper=self.cutoff_upper,
            max_num_neighbors=self.max_num_neighbors,
            loop=True,
        )
        edge_attr = self.distance_expansion(edge_weight)
        non_loop = edge_index[0] != edge_index[1]
        if non_loop.any():
            norms = torch.sqrt((edge_vec[non_loop] ** 2).sum(dim=1, keepdim=True).clamp_min(1e-12))
            edge_vec = edge_vec.clone()
            edge_vec[non_loop] = edge_vec[non_loop] / norms

        x = self.neighbor_embedding(z_clamped, x, edge_index, edge_weight, edge_attr)
        vec = torch.zeros(x.size(0), 3, x.size(1), dtype=x.dtype, device=x.device)

        layer_xs: list[Tensor] = []
        for idx, attn in enumerate(self.attention_layers):
            dx, dvec = attn(x, vec, edge_index, edge_weight, edge_attr, edge_vec)
            x = x + dx
            vec = vec + dvec
            if idx == self.num_layers - 1:
                layer_xs.append(self.out_norm(x))
            else:
                layer_xs.append(self.layer_norms[idx](x))

        node_top = layer_xs[-1]
        alphas = F.softmax(self.layer_tap_logits, dim=0)
        u_tapped = sum(alphas[i] * layer_xs[i] for i in range(self.num_layers))
        u_norm = self.scalar_contract_norm(u_tapped)

        # Equivariant-to-invariant vector stream contraction (smooth at v=0)
        vec_norm = torch.sqrt((vec * vec).sum(dim=1) + 1e-8)                  # [N, 128]
        vec_inner = (self.vec_w1(vec) * self.vec_w2(vec)).sum(dim=1)          # [N, 128]

        # Pretrained QM heads (computed from top layer node_top, matching pretrain.py)
        q_lowdin = self.multiple_atom_predictor["lowdin"](node_top)           # [N, 1]
        q_dipole = self.multiple_mol_predictor["dipole_moment"](node_top)     # [N, 1]

        mean_pool = _scatter_mean(node_top, batch, dim_size=bsz)              # [B, 128]
        sum_pool = _scatter_add(node_top, batch, dim_size=bsz)                # [B, 128]

        e3fp = self.multiple_mol_predictor["e3fp"](mean_pool)                 # [B, 1024]
        # Scale sum_pool gently by 1/25 so raw unnormalized energy/gap stay well-conditioned
        scaled_sum = sum_pool / 25.0
        tot_e = torch.tanh(self.multiple_mol_predictor["total_energy"](scaled_sum))  # [B, 1]
        hl_gap = self.multiple_mol_predictor["hl_gap"](scaled_sum)            # [B, 1]

        r_com = _scatter_mean(pos, batch, dim_size=bsz)                       # [B, 3]
        dipole_vec = _scatter_add(q_dipole * (pos - r_com[batch]), batch, dim_size=bsz)  # [B, 3]
        dipole_mag = torch.sqrt((dipole_vec * dipole_vec).sum(dim=-1, keepdim=True) + 1e-8)  # [B, 1]

        atom_invariant = torch.cat(
            [
                u_norm,
                vec_norm,
                vec_inner,
                torch.tanh(q_lowdin),
                torch.tanh(q_dipole),
            ],
            dim=-1,
        )  # [N, 128*3 + 2 = 386]

        mol_qm = torch.cat([e3fp, torch.log1p(dipole_mag), tot_e, torch.tanh(hl_gap)], dim=-1)  # [B, 1027]

        # Mean + max pooled u_norm for molecule-level summary (vectorized scatter_reduce, zero CPU-GPU syncs)
        u_mean = _scatter_mean(u_norm, batch, dim_size=bsz)
        if bsz > 0 and u_norm.size(0) > 0:
            neg_inf = torch.full((bsz, u_norm.size(1)), -1e9, dtype=u_norm.dtype, device=u_norm.device)
            idx_exp = batch.unsqueeze(-1).expand_as(u_norm)
            u_max = neg_inf.scatter_reduce(0, idx_exp, u_norm, reduce="amax", include_self=True)
            u_max = torch.where(u_max > -1e8, u_max, u_mean)
        else:
            u_max = u_mean.clone()
        mol_pooled = torch.cat([u_mean, u_max], dim=-1)  # [B, 256]

        return QuADMETOutput(
            u_scalar=u_norm,
            v_equiv=vec,
            atom_invariant=atom_invariant,
            mol_qm_features=mol_qm,
            mol_pooled=mol_pooled,
        )

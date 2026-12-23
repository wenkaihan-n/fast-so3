"""PyTorch modules for exact low-product SO(3) Clebsch-Gordan layers and MACE degree-2 contractions.

All modules reproduce e3nn outputs to single/double-precision floating-point accuracy without
approximation and are compatible with torch.compile.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .catalog import (
    active_monomial_factors,
    active_pair_factors,
    distinct_pair_joint_factors,
    load_algorithm_db,
    load_cg_factors,
    load_joint_factors,
    load_mace_sym2_factors,
    natural_parity_paths,
)


class FastBilinearCG(nn.Module):
    """Exact R-product evaluation of a single Clebsch-Gordan coupling (l1, l2 -> l3) in e3nn basis.

    Evaluates ((x @ U^T) * (y @ V^T)) @ W using R scalar multiplications instead of (2*l1+1)*(2*l2+1).
    """

    def __init__(
        self,
        l1: int,
        l2: int,
        l3: int,
        baseline_pairs: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.l1, self.l2, self.l3 = l1, l2, l3
        U, V, W = active_pair_factors(l1, l2, l3) if baseline_pairs else load_cg_factors(l1, l2, l3)
        self.num_products = int(U.shape[0])
        self.register_buffer("U_t", torch.tensor(U.T, dtype=dtype))
        self.register_buffer("V_t", torch.tensor(V.T, dtype=dtype))
        self.register_buffer("W", torch.tensor(W, dtype=dtype))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Contract x (..., 2*l1+1) and y (..., 2*l2+1) into output (..., 2*l3+1)."""
        return ((x @ self.U_t) * (y @ self.V_t)) @ self.W


class FastChannelWiseConv(nn.Module):
    """Node-amortized channel-wise SO(3) graph convolution ('uvu' in e3nn, as in NequIP / MACE).

    Projects node features onto U once per node, gathers onto edges, performs R_tot elementwise
    multiplications with projected edge spherical harmonics and per-edge channel weights, scatter-sums
    messages onto target nodes, and applies W once per node.

    Product counts across natural-parity layers (0e + 1o + ... + lmax):
      - lmax = 2 (11 paths):  53 products/channel/edge  (vs.  79 active pairs)
      - lmax = 3 (23 paths): 167 products/channel/edge  (vs. 311 active pairs)
      - lmax = 4 (42 paths): 427 products/channel/edge  (vs. 974 active pairs)
    """

    def __init__(
        self,
        lmax: int = 4,
        channels: int = 128,
        paths: Optional[List[Tuple[int, int, int]]] = None,
        baseline_pairs: bool = False,
        dtype: torch.dtype = torch.float32,
        db: Optional[dict] = None,
    ):
        super().__init__()
        self.lmax = lmax
        self.channels = channels
        self.paths = natural_parity_paths(lmax) if paths is None else list(paths)
        db = load_algorithm_db() if (db is None and not baseline_pairs) else db

        irreps_in = sorted({a for a, _, _ in self.paths})
        irreps_sh = sorted({b for _, b, _ in self.paths})
        off_a: Dict[int, int] = {}
        dim_a = 0
        for l in irreps_in:
            off_a[l] = dim_a
            dim_a += 2 * l + 1

        off_b: Dict[int, int] = {}
        dim_b = 0
        for l in irreps_sh:
            off_b[l] = dim_b
            dim_b += 2 * l + 1

        path_factors = []
        for a, b, c in self.paths:
            U, V, W = active_pair_factors(a, b, c) if baseline_pairs else load_cg_factors(a, b, c, db=db)
            path_factors.append(((a, b, c), U, V, W))

        self.num_paths = len(path_factors)
        self.num_products = sum(U.shape[0] for _, U, _, _ in path_factors)
        self.dim_in = dim_a
        self.dim_sh = dim_b
        self.dim_out = sum(2 * c + 1 for (a, b, c), _, _, _ in path_factors)

        U_big = np.zeros((dim_a, self.num_products), dtype=np.float64)
        V_big = np.zeros((dim_b, self.num_products), dtype=np.float64)
        W_big = np.zeros((self.num_products, self.dim_out), dtype=np.float64)
        path_idx: List[int] = []
        cur_r, cur_o = 0, 0
        for p_id, ((a, b, c), U, V, W) in enumerate(path_factors):
            r = U.shape[0]
            dc = 2 * c + 1
            U_big[off_a[a] : off_a[a] + 2 * a + 1, cur_r : cur_r + r] = U.T
            V_big[off_b[b] : off_b[b] + 2 * b + 1, cur_r : cur_r + r] = V.T
            W_big[cur_r : cur_r + r, cur_o : cur_o + dc] = W
            path_idx.extend([p_id] * r)
            cur_r += r
            cur_o += dc

        self.register_buffer("U_big", torch.tensor(U_big, dtype=dtype))
        self.register_buffer("V_big", torch.tensor(V_big, dtype=dtype))
        self.register_buffer("W_big", torch.tensor(W_big, dtype=dtype))
        self.register_buffer("path_idx", torch.tensor(path_idx, dtype=torch.long))

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_sh: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_weights: torch.Tensor,
        num_nodes: Optional[int] = None,
    ) -> torch.Tensor:
        """Evaluate channel-wise equivariant graph convolution.

        Args:
            node_feat: (N, C, dim_in) node features ordered by l = 0, ..., lmax.
            edge_sh: (E, dim_sh) edge spherical harmonics ordered by l = 0, ..., lmax.
            src: (E,) source node indices.
            dst: (E,) destination node indices.
            edge_weights: (E, C, num_paths) radial edge weights per path and channel.
            num_nodes: optional N (defaults to node_feat.shape[0]).
        Returns:
            out: (N, C, dim_out) aggregated equivariant messages per path.
        """
        n_nodes = node_feat.shape[0] if num_nodes is None else num_nodes
        proj_x = torch.matmul(node_feat, self.U_big)
        proj_y = torch.matmul(edge_sh, self.V_big)
        w_exp = edge_weights[:, :, self.path_idx]
        msg = proj_x[src] * proj_y.unsqueeze(1) * w_exp
        agg = torch.zeros(n_nodes, self.channels, self.num_products, device=node_feat.device, dtype=node_feat.dtype)
        agg.index_add_(0, dst, msg)
        return torch.matmul(agg, self.W_big)


class FastJointEquivariantLayer(nn.Module):
    """Joint multi-output natural-parity SO(3) layer sharing multiplications across outputs of each (l1, l2).

    Exact product counts across full natural-parity layers:
      - lmax = 2 (11 paths,  35 outputs):  45 products  (vs.  71 distinct active pairs,    83 non-zeros)
      - lmax = 3 (23 paths,  99 outputs): 131 products  (vs. 234 distinct active pairs,   353 non-zeros)
      - lmax = 4 (42 paths, 230 outputs): 315 products  (vs. 595 distinct active pairs, 1,158 non-zeros)
    """

    def __init__(
        self,
        lmax: int = 4,
        baseline_pairs: bool = False,
        dtype: torch.dtype = torch.float32,
        db: Optional[dict] = None,
    ):
        super().__init__()
        self.lmax = lmax
        db = load_algorithm_db() if (db is None and not baseline_pairs) else db
        grouped: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for a, b, c in natural_parity_paths(lmax):
            grouped[(a, b)].append(c)

        off = {l: l * l for l in range(lmax + 1)}
        dim_in = (lmax + 1) ** 2
        blocks = []
        for (a, b), cs in sorted(grouped.items()):
            cs_sorted = sorted(cs)
            if baseline_pairs:
                U, V, W = distinct_pair_joint_factors(a, b, cs_sorted)
            else:
                U, V, W = load_joint_factors(a, b, cs_sorted, db=db)
            blocks.append((a, b, cs_sorted, U, V, W))

        self.blocks_meta = [(a, b, cs, U.shape[0]) for a, b, cs, U, _, _ in blocks]
        self.num_products = sum(U.shape[0] for _, _, _, U, _, _ in blocks)
        self.dim_in = dim_in
        self.dim_out = sum(W.shape[1] for _, _, _, _, _, W in blocks)

        U_big = np.zeros((dim_in, self.num_products), dtype=np.float64)
        V_big = np.zeros((dim_in, self.num_products), dtype=np.float64)
        W_big = np.zeros((self.num_products, self.dim_out), dtype=np.float64)
        cur_r, cur_o = 0, 0
        for a, b, _, U, V, W in blocks:
            r, do = U.shape[0], W.shape[1]
            U_big[off[a] : off[a] + 2 * a + 1, cur_r : cur_r + r] = U.T
            V_big[off[b] : off[b] + 2 * b + 1, cur_r : cur_r + r] = V.T
            W_big[cur_r : cur_r + r, cur_o : cur_o + do] = W
            cur_r += r
            cur_o += do

        self.register_buffer("U_big", torch.tensor(U_big, dtype=dtype))
        self.register_buffer("V_big", torch.tensor(V_big, dtype=dtype))
        self.register_buffer("W_big", torch.tensor(W_big, dtype=dtype))

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_sh: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        num_nodes: Optional[int] = None,
    ) -> torch.Tensor:
        """Evaluate joint multi-output equivariant message passing (post-scatter linear mixing)."""
        n_nodes = node_feat.shape[0] if num_nodes is None else num_nodes
        proj_x = torch.matmul(node_feat, self.U_big)
        proj_y = torch.matmul(edge_sh, self.V_big)
        msg = proj_x[src] * proj_y.unsqueeze(1)
        agg = torch.zeros(
            n_nodes, node_feat.shape[1], self.num_products, device=node_feat.device, dtype=node_feat.dtype
        )
        agg.index_add_(0, dst, msg)
        return torch.matmul(agg, self.W_big)


class FastMACESym2(nn.Module):
    """Exact low-product MACE degree-2 (nu = 2) symmetric contraction with species-dependent weights.

    Supported blocks:
      - 'nu2_l012':   0e+1o+2e -> 0e+1o+2e  (28 products vs. 40 active monomials, 61 non-zeros)
      - 'nu2_l2_02':  l=2 -> 0+2            ( 9 products vs. 14 active monomials, 17 non-zeros)
      - 'nu2_l3_02':  l=3 -> 0+2            (10 products vs. 24 active monomials, 31 non-zeros)
      - 'nu2_l3_024': l=3 -> 0+2+4          (17 products vs. 27 active monomials, 70 non-zeros)
      - 'nu2_l4_024': l=4 -> 0+2+4          (22 products vs. 43 active monomials, 100 non-zeros)
    """

    def __init__(
        self,
        block: str = "nu2_l012",
        channels: int = 128,
        num_elements: int = 10,
        baseline_monomials: bool = False,
        dtype: torch.dtype = torch.float32,
        db: Optional[dict] = None,
    ):
        super().__init__()
        self.block = block
        self.channels = channels
        U, V, W, S = load_mace_sym2_factors(block, db=db)
        if baseline_monomials:
            U, V, W = active_monomial_factors(S)
        self.num_products = int(U.shape[0])
        self.dim_in = int(U.shape[1])
        self.num_forms = int(W.shape[1])

        self.register_buffer("U_t", torch.tensor(U.T, dtype=dtype))
        self.register_buffer("V_t", torch.tensor(V.T, dtype=dtype))
        self.register_buffer("W", torch.tensor(W, dtype=dtype))
        g = torch.Generator().manual_seed(0)
        self.elem_weights = nn.Parameter(
            torch.randn(num_elements, self.num_forms, channels, generator=g, dtype=dtype) * 0.1
        )

    def forward_forms(self, x: torch.Tensor) -> torch.Tensor:
        """Compute all m_forms equivariant quadratic couplings (N, C, num_forms) from x (N, C, dim_in)."""
        return ((x @ self.U_t) * (x @ self.V_t)) @ self.W

    def forward(self, x: torch.Tensor, elem_idx: torch.Tensor) -> torch.Tensor:
        """Compute species-weighted MACE degree-2 contraction (N, C) from x (N, C, dim_in) and elem_idx (N,)."""
        forms = self.forward_forms(x)
        w_el = self.elem_weights[elem_idx]
        return (forms * w_el.transpose(1, 2)).sum(dim=2)

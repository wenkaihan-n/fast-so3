"""Catalog loader for exact low-product SO(3) Clebsch-Gordan and MACE degree-2 factorizations.

All factor triples (U, V, W) have shapes (R, d1), (R, d2), (R, d3) with one row per scalar product
and reconstruct e3nn's real Clebsch-Gordan tensors o3.wigner_3j(l1, l2, l3) * sqrt(2*l3 + 1)
to double-precision machine zero (<= 5e-15, and < 1e-54 after 4-5 Gauss-Newton steps in 60-digit arithmetic).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from e3nn import o3

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "algorithms" / "so3_e3nn_l_le_4.json"
_DB_CACHE: Optional[Dict[str, dict]] = None


def load_algorithm_db(db_path: Optional[Path] = None) -> Dict[str, dict]:
    """Load the master JSON dictionary of exact SO(3) and MACE nu=2 decompositions."""
    global _DB_CACHE
    if db_path is None:
        if _DB_CACHE is None:
            with open(DEFAULT_DB_PATH, "r", encoding="utf-8") as fh:
                _DB_CACHE = json.load(fh)
        return _DB_CACHE
    with open(db_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def wigner_3j_target(l1: int, l2: int, l3: int) -> np.ndarray:
    """Return e3nn real Clebsch-Gordan tensor o3.wigner_3j(l1, l2, l3) * sqrt(2*l3 + 1) in float64."""
    if not (abs(l1 - l2) <= l3 <= l1 + l2):
        raise ValueError(f"Invalid triangle inequality for ({l1}, {l2} -> {l3})")
    return (o3.wigner_3j(l1, l2, l3, dtype=torch.float64) * math.sqrt(2 * l3 + 1)).numpy()


def natural_parity_paths(lmax: int) -> List[Tuple[int, int, int]]:
    """Return all natural-parity paths (l1, l2 -> l3) with 0 <= l1, l2, l3 <= lmax and l1 + l2 + l3 even."""
    paths: List[Tuple[int, int, int]] = []
    for l1 in range(lmax + 1):
        for l2 in range(lmax + 1):
            for l3 in range(abs(l1 - l2), min(l1 + l2, lmax) + 1):
                if (l1 + l2 + l3) % 2 == 0:
                    paths.append((l1, l2, l3))
    return paths


def load_cg_factors(
    l1: int,
    l2: int,
    l3: int,
    db: Optional[Dict[str, dict]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact factor matrices (U, V, W) of shapes (R, 2*l1+1), (R, 2*l2+1), (R, 2*l3+1) in e3nn convention."""
    C_target = wigner_3j_target(l1, l2, l3)
    if l1 == 0:
        R = 2 * l3 + 1
        U, V, W = np.ones((R, 1)), np.eye(R), np.eye(R)
        scale = float(np.sum(C_target * np.einsum("ri,rj,rk->ijk", U, V, W)) / R)
        W_scaled = W * scale
    elif l2 == 0:
        R = 2 * l3 + 1
        U, V, W = np.eye(R), np.ones((R, 1)), np.eye(R)
        scale = float(np.sum(C_target * np.einsum("ri,rj,rk->ijk", U, V, W)) / R)
        W_scaled = W * scale
    elif l3 == 0:
        R = 2 * l1 + 1
        U, V, W = np.eye(R), np.eye(R), np.ones((R, 1))
        scale = float(np.sum(C_target * np.einsum("ri,rj,rk->ijk", U, V, W)) / R)
        W_scaled = W * scale
    else:
        db = load_algorithm_db() if db is None else db
        triple = [l1, l2, l3]
        order = np.argsort(triple, kind="mergesort")
        a, b, c = triple[order[0]], triple[order[1]], triple[order[2]]
        key = f"cg{a}{b}{c}"
        if key not in db:
            raise KeyError(f"Coupling {key} (from ({l1},{l2}->{l3})) not in database (supported: l <= 4)")
        entry = db[key]
        factors_sorted = [
            np.array(entry["U"], dtype=np.float64),
            np.array(entry["V"], dtype=np.float64),
            np.array(entry["W"], dtype=np.float64),
        ]
        inv = np.argsort(order)
        U, V, W = factors_sorted[inv[0]], factors_sorted[inv[1]], factors_sorted[inv[2]]
        C_hat = np.einsum("ri,rj,rk->ijk", U, V, W)
        alpha = float(np.sum(C_target * C_hat) / max(np.sum(C_hat * C_hat), 1e-30))
        W_scaled = W * alpha

    err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W_scaled) - C_target)))
    if err > 1e-11:
        raise RuntimeError(f"Factor reconstruction error on ({l1},{l2}->{l3}): max_abs_err={err:.2e}")
    return U, V, W_scaled


def active_pair_factors(l1: int, l2: int, l3: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched active-pair baseline: one product per non-zero input pair (i, j) of C^{(l1,l2->l3)}."""
    C = wigner_3j_target(l1, l2, l3)
    d1, d2, _ = C.shape
    U_list, V_list, W_list = [], [], []
    for i in range(d1):
        for j in range(d2):
            sl = C[i, j, :]
            if np.max(np.abs(sl)) > 1e-12:
                u = np.zeros(d1)
                u[i] = 1.0
                v = np.zeros(d2)
                v[j] = 1.0
                U_list.append(u)
                V_list.append(v)
                W_list.append(sl)
    return np.array(U_list), np.array(V_list), np.array(W_list)


def load_joint_factors(
    l1: int,
    l2: int,
    l3_list: Sequence[int],
    db: Optional[Dict[str, dict]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact joint multi-output factors for (l1, l2 -> oplus_{l3 in l3_list} l3)."""
    cs = list(l3_list)
    if len(cs) == 1:
        return load_cg_factors(l1, l2, cs[0], db=db)
    db = load_algorithm_db() if db is None else db
    C_target = np.concatenate([wigner_3j_target(l1, l2, c) for c in cs], axis=2)
    a, b = (l1, l2) if l1 <= l2 else (l2, l1)
    key = f"joint_{a}{b}_" + "".join(map(str, cs))
    if key not in db:
        raise KeyError(f"Joint block {key} not in database")
    entry = db[key]
    if l1 <= l2:
        U = np.array(entry["U"], dtype=np.float64)
        V = np.array(entry["V"], dtype=np.float64)
    else:
        U = np.array(entry["V"], dtype=np.float64)
        V = np.array(entry["U"], dtype=np.float64)
    W = np.array(entry["W"], dtype=np.float64).copy()

    C_hat = np.einsum("ri,rj,rk->ijk", U, V, W)
    col = 0
    for c in cs:
        dc = 2 * c + 1
        sub_t = C_target[:, :, col : col + dc]
        sub_h = C_hat[:, :, col : col + dc]
        alpha = float(np.sum(sub_t * sub_h) / max(np.sum(sub_h * sub_h), 1e-30))
        W[:, col : col + dc] *= alpha
        col += dc

    err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W) - C_target)))
    if err > 1e-11:
        raise RuntimeError(f"Joint block error on ({l1},{l2}->{cs}): max_abs_err={err:.2e}")
    return U, V, W


def distinct_pair_joint_factors(
    l1: int,
    l2: int,
    l3_list: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct active input-pair baseline across all outputs l3 in l3_list sharing input pair (l1, l2)."""
    C_cat = np.concatenate([wigner_3j_target(l1, l2, c) for c in l3_list], axis=2)
    d1, d2, _ = C_cat.shape
    U_list, V_list, W_list = [], [], []
    for i in range(d1):
        for j in range(d2):
            sl = C_cat[i, j, :]
            if np.max(np.abs(sl)) > 1e-12:
                u = np.zeros(d1)
                u[i] = 1.0
                v = np.zeros(d2)
                v[j] = 1.0
                U_list.append(u)
                V_list.append(v)
                W_list.append(sl)
    return np.array(U_list), np.array(V_list), np.array(W_list)


def mace_sym2_target(block: str) -> np.ndarray:
    """Build the symmetric quadratic-form tensor S (shape: d x d x m_forms) in e3nn convention."""
    if block == "nu2_l012":
        ls = [0, 1, 2]
        off = {0: 0, 1: 1, 2: 4}
        slices = []
        for L in ls:
            for i1, l1 in enumerate(ls):
                for l2 in ls[i1:]:
                    if not (abs(l1 - l2) <= L <= l1 + l2) or (l1 + l2 + L) % 2 != 0:
                        continue
                    C = wigner_3j_target(l1, l2, L) / math.sqrt(2 * L + 1)
                    for m in range(2 * L + 1):
                        S = np.zeros((9, 9), dtype=np.float64)
                        S[off[l1] : off[l1] + 2 * l1 + 1, off[l2] : off[l2] + 2 * l2 + 1] = C[:, :, m]
                        slices.append(0.5 * (S + S.T))
        return np.stack(slices, axis=2)

    sub_specs = {
        "nu2_l2_02": (2, [0, 2]),
        "nu2_l2_02_squares": (2, [0, 2]),
        "nu2_l3_02": (3, [0, 2]),
        "nu2_l3_024": (3, [0, 2, 4]),
        "nu2_l4_024": (4, [0, 2, 4]),
    }
    if block not in sub_specs:
        raise KeyError(f"Unknown MACE nu=2 block '{block}'. Supported: ['nu2_l012', {', '.join(sub_specs)}]")
    l_in, l_outs = sub_specs[block]
    C_cat = np.concatenate([wigner_3j_target(l_in, l_in, L) for L in l_outs], axis=2)
    return 0.5 * (C_cat + C_cat.transpose(1, 0, 2))


def load_mace_sym2_factors(
    block: str = "nu2_l012",
    db: Optional[Dict[str, dict]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (U, V, W, S_target) for a MACE degree-2 symmetric contraction block."""
    db = load_algorithm_db() if db is None else db
    if block not in db:
        raise KeyError(f"MACE nu=2 block '{block}' not found in database")
    entry = db[block]
    U = np.array(entry["U"], dtype=np.float64)
    V = np.array(entry["V"], dtype=np.float64)
    W = np.array(entry["W"], dtype=np.float64)
    S = mace_sym2_target(block)
    S_hat = np.einsum("ri,rj,rk->ijk", U, V, W)
    S_hat = 0.5 * (S_hat + S_hat.transpose(1, 0, 2))
    err = float(np.max(np.abs(S_hat - S)))
    if err > 1e-11:
        raise RuntimeError(f"MACE block '{block}' reconstruction error: {err:.2e}")
    return U, V, W, S


def active_monomial_factors(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched active-monomial baseline (one product per active unordered pair x_i x_j) for symmetric S (d, d, m)."""
    d, _, _ = S.shape
    U_m, V_m, W_m = [], [], []
    for i in range(d):
        for j in range(i, d):
            coeff = S[i, j, :] if i == j else 2.0 * S[i, j, :]
            if np.max(np.abs(coeff)) > 1e-12:
                u = np.zeros(d)
                u[i] = 1.0
                v = np.zeros(d)
                v[j] = 1.0
                U_m.append(u)
                V_m.append(v)
                W_m.append(coeff)
    return np.array(U_m), np.array(V_m), np.array(W_m)

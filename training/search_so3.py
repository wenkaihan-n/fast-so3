#!/usr/bin/env python3
"""Cubic-norm continuation + damped Gauss-Newton search for exact low-product SO(3) and MACE operators.

Minimizes 0.5 * ||fit - C||_F^2 + mu * sum_r (||u_r||_2^3 + ||v_r||_2^3 + ||w_r||_2^3) / 3
across an annealing schedule mu -> 0 via L-BFGS-B (equivalent at factor balance to the amplitude
sum penalty mu * sum_r lambda_r), followed by damped Gauss-Newton polishing in float64 to machine precision.

Examples:
  # Rediscover the exact 8-product decomposition of parity-odd CG (1, 2 -> 2) (tight count K = 11):
  python training/search_so3.py --kind single --l1 1 --l2 2 --l3 2 --rank 8 --starts 4

  # Rediscover the exact 9-product MACE nu=2 contraction on l=2 -> 0+2 (14 active monomials):
  python training/search_so3.py --kind sym --block nu2_l2_02 --rank 9 --starts 4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fast_so3.catalog import mace_sym2_target, wigner_3j_target  # noqa: E402

MU_SCHEDULE = (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9, 0.0)


def _split(x: np.ndarray, R: int, shape: tuple[int, int, int]):
    d1, d2, d3 = shape
    return x[: R * d1].reshape(R, d1), x[R * d1 : R * (d1 + d2)].reshape(R, d2), x[R * (d1 + d2) :].reshape(R, d3)


def _fit(U: np.ndarray, V: np.ndarray, W: np.ndarray, sym: bool) -> np.ndarray:
    T = np.einsum("ri,rj,rk->ijk", U, V, W)
    return 0.5 * (T + T.transpose(1, 0, 2)) if sym else T


def _objective(x: np.ndarray, C: np.ndarray, R: int, mu: float, sym: bool):
    U, V, W = _split(x, R, C.shape)
    D = _fit(U, V, W, sym) - C
    nu, nv, nw = (np.linalg.norm(M, axis=1) for M in (U, V, W))
    f = 0.5 * float((D ** 2).sum()) + mu * float((nu ** 3 + nv ** 3 + nw ** 3).sum()) / 3.0
    gU = np.einsum("ijk,rj,rk->ri", D, V, W) + mu * nu[:, None] * U
    gV = np.einsum("ijk,ri,rk->rj", D, U, W) + mu * nv[:, None] * V
    gW = np.einsum("ijk,ri,rj->rk", D, U, V) + mu * nw[:, None] * W
    return f, np.concatenate([gU.ravel(), gV.ravel(), gW.ravel()])


def _polish(x: np.ndarray, C: np.ndarray, R: int, sym: bool):
    U, V, W = (M.copy() for M in _split(x, R, C.shape))
    d1, d2, d3 = C.shape
    for _ in range(40):
        r = (_fit(U, V, W, sym) - C).ravel()
        if np.max(np.abs(r)) < 3e-15:
            break
        JU = np.einsum("ai,rb,rc->abcri", np.eye(d1), V, W)
        JV = np.einsum("ra,bj,rc->abcrj", U, np.eye(d2), W)
        JW = np.einsum("ra,rb,ck->abcrk", U, V, np.eye(d3))
        if sym:
            JU, JV, JW = (0.5 * (J + J.transpose(1, 0, 2, 3, 4)) for J in (JU, JV, JW))
        J = np.concatenate([JU.reshape(C.size, -1), JV.reshape(C.size, -1), JW.reshape(C.size, -1)], axis=1)
        step = -np.linalg.lstsq(J, r, rcond=1e-11)[0]
        t = 1.0
        accepted = False
        while t > 1e-6:
            Un = U + t * step[: R * d1].reshape(R, d1)
            Vn = V + t * step[R * d1 : R * (d1 + d2)].reshape(R, d2)
            Wn = W + t * step[R * (d1 + d2) :].reshape(R, d3)
            if np.linalg.norm(_fit(Un, Vn, Wn, sym) - C) < np.linalg.norm(r):
                U, V, W = Un, Vn, Wn
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break
    return U, V, W, float(np.max(np.abs(_fit(U, V, W, sym) - C)))


def search_exact_decomposition(C: np.ndarray, rank: int, sym: bool = False, starts: int = 8):
    d1, d2, d3 = C.shape
    best = None
    for seed in range(starts):
        t0 = time.time()
        rng = np.random.default_rng(1000003 * rank + 7919 * seed)
        x = rng.uniform(0.25, 0.75) * rng.standard_normal(rank * (d1 + d2 + d3))
        res = float("inf")
        for mu in MU_SCHEDULE:
            x = minimize(
                _objective, x, args=(C, rank, mu, sym), jac=True, method="L-BFGS-B",
                options=dict(maxiter=15000, maxfun=30000, ftol=1e-18, gtol=1e-13),
            ).x
            res = float(np.max(np.abs(_fit(*_split(x, rank, C.shape), sym) - C)))
            if mu <= 1e-7 and res > 3e-3:
                break
        dt = time.time() - t0
        if res < 1e-5:
            U, V, W, r_pol = _polish(x, C, rank, sym)
            amp_sum = float((np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1) * np.linalg.norm(W, axis=1)).sum())
            print(f"  start {seed:2d} ({dt:4.1f}s): EXACT FIT! max_abs_residual={r_pol:.2e}, sum_lambda={amp_sum:.4f}")
            if r_pol < 1e-12 and (best is None or amp_sum < best["amplitude_sum"]):
                best = dict(U=U, V=V, W=W, max_abs_residual=r_pol, amplitude_sum=amp_sum, seed=seed)
        else:
            print(f"  start {seed:2d} ({dt:4.1f}s): stalled at residual={res:.2e}")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["single", "joint", "sym"], default="single")
    ap.add_argument("--l1", type=int, default=1)
    ap.add_argument("--l2", type=int, default=2)
    ap.add_argument("--l3", type=int, nargs="+", default=[2])
    ap.add_argument("--block", default="nu2_l2_02", help="MACE block when --kind sym")
    ap.add_argument("--rank", type=int, required=True, help="Target number of scalar multiplications R")
    ap.add_argument("--starts", type=int, default=4)
    args = ap.parse_args()

    if args.kind == "single":
        C = wigner_3j_target(args.l1, args.l2, args.l3[0])
        sym = False
        desc = f"CG ({args.l1},{args.l2}->{args.l3[0]})"
    elif args.kind == "joint":
        C = np.concatenate([wigner_3j_target(args.l1, args.l2, c) for c in args.l3], axis=2)
        sym = False
        desc = f"Joint CG ({args.l1},{args.l2}->{'+'.join(map(str, args.l3))})"
    else:
        C = mace_sym2_target(args.block)
        sym = True
        desc = f"MACE nu=2 ({args.block})"

    print(f"Searching {desc} (shape {C.shape}) at rank R = {args.rank} across {args.starts} starts...")
    best = search_exact_decomposition(C, args.rank, sym=sym, starts=args.starts)
    if best is not None:
        print(f"Best exact scheme: R={args.rank}, residual={best['max_abs_residual']:.2e}, sum_lambda={best['amplitude_sum']:.4f}")
    else:
        print(f"No exact scheme found in {args.starts} starts.")


if __name__ == "__main__":
    main()

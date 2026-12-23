#!/usr/bin/env python3
"""Algorithm 1: Vacancy Catalysis (iterative unit deletion and regularized refit, Section 4).

Demonstrates escaping minimal-nuclear-norm local minima (e.g. 8-product schoolbook on 2x2 matrix
multiplication or 12-product tight decomposition on D_4) without presetting rank:
  - Delete one active unit r, perturb remaining weights by Gaussian noise nu in {0.02, 0.08},
    and refit on the unchanged regularized objective F_{2/L} via L-BFGS.
  - Accept the deletion if and only if F_{2/L} strictly decreases by more than tolerance epsilon = 1e-9.
  - Repeat until no single-unit deletion lowers the objective.

By Theorem 4 (Theorem C.16), starting from the 2x2 schoolbook trap:
  - For L < L* = 7.8542 (e.g. L = 3 or L = 7.8), every 8 -> 7 deletion raises F_{2/L} and is rejected.
  - For L > L* = 7.8542 (e.g. L = 7.9 or L = 12), 8 -> 7 lowers F_{2/L} and relaxes into minimal Strassen,
    whereas 7 -> 6 is strictly rejected.

Usage:
  python training/vacancy_catalysis.py --target mm2 --depths 3 7.8 7.9 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from training.train_bilinear import (  # noqa: E402
    build_target_tensor,
    polish_and_certify,
    refit_amplitude_objective,
    run_single_seed,
)


def schoolbook_2x2_balanced() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 8-unit balanced 2x2 schoolbook initialization (to test catalysis directly from the trap)."""
    U, V, W = [], [], []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                u = np.zeros(4); u[2 * i + j] = 1.0
                v = np.zeros(4); v[2 * j + k] = 1.0
                w = np.zeros(4); w[2 * k + i] = 1.0
                U.append(u); V.append(v); W.append(w)
    return np.array(U), np.array(V), np.array(W)


def vacancy_catalysis(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    T: np.ndarray,
    depth: float = 12.0,
    gamma: float = 1e-3,
    tol: float = 1e-9,
    noise_levels: Tuple[float, ...] = (0.02, 0.08),
    order: str = "weakest",
    no_delete_control: bool = False,
    seed: int = 0,
):
    """Run Algorithm 1 (Vacancy Catalysis) on active units (U, V, W)."""
    rng = np.random.default_rng(seed)
    # Filter initially active units and establish baseline objective value H
    lams = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1) * np.linalg.norm(W, axis=1)
    keep = np.where(lams > 1e-2)[0]
    U_cur, V_cur, W_cur, H_cur = refit_amplitude_objective(U[keep], V[keep], W[keep], T, depth=depth, gamma=gamma)

    history: List[Tuple[int, float]] = [(U_cur.shape[0], H_cur)]
    while U_cur.shape[0] > 1:
        R = U_cur.shape[0]
        amps = np.linalg.norm(U_cur, axis=1) * np.linalg.norm(V_cur, axis=1) * np.linalg.norm(W_cur, axis=1)
        indices = list(np.argsort(amps)) if order == "weakest" else list(rng.permutation(R))
        accepted = False

        for r in indices:
            if no_delete_control:
                Ub, Vb, Wb = U_cur.copy(), V_cur.copy(), W_cur.copy()
            else:
                mask = [i for i in range(R) if i != r]
                Ub, Vb, Wb = U_cur[mask].copy(), V_cur[mask].copy(), W_cur[mask].copy()

            for nu in noise_levels:
                Up = Ub + nu * rng.standard_normal(Ub.shape)
                Vp = Vb + nu * rng.standard_normal(Vb.shape)
                Wp = Wb + nu * rng.standard_normal(Wb.shape)
                U_try, V_try, W_try, H_try = refit_amplitude_objective(Up, Vp, Wp, T, depth=depth, gamma=gamma)
                if H_try < H_cur - tol:
                    U_cur, V_cur, W_cur, H_cur = U_try, V_try, W_try, H_try
                    # Prune any units that collapsed to zero during refit
                    amps_new = np.linalg.norm(U_cur, axis=1) * np.linalg.norm(V_cur, axis=1) * np.linalg.norm(W_cur, axis=1)
                    nz = np.where(amps_new > 1e-2)[0]
                    if len(nz) < U_cur.shape[0]:
                        U_cur, V_cur, W_cur, H_cur = refit_amplitude_objective(
                            U_cur[nz], V_cur[nz], W_cur[nz], T, depth=depth, gamma=gamma
                        )
                    history.append((U_cur.shape[0], H_cur))
                    accepted = not no_delete_control
                    break
            if accepted:
                break
        if not accepted:
            break

    R_final, res_final, amp_sum = polish_and_certify(U_cur, V_cur, W_cur, T)
    return dict(
        final_products=R_final,
        final_objective=H_cur,
        polished_residual=res_final,
        amplitude_sum=amp_sum,
        history=history,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="mm2", help="Target tensor (mm2, D4, cg122, cg123, ...)")
    ap.add_argument("--depths", type=float, nargs="+", default=[3.0, 7.8, 7.9, 12.0])
    ap.add_argument("--from-adam", action="store_true", help="Train from scratch with Adam first (default on non-mm2)")
    ap.add_argument("--no-delete-control", action="store_true", help="Matched perturbation+refit control without deletion")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    T = build_target_tensor(args.target)
    for L in args.depths:
        if args.target == "mm2" and not args.from_adam:
            U0, V0, W0 = schoolbook_2x2_balanced()
        else:
            # Train a standard-scale Adam network first (which stalls in the minimal-nuclear-norm trap)
            res_adam = run_single_seed(
                T, width=24, sigma=0.05, optimizer_name="adam", depth=L, lr=3e-3, gamma=1e-3, steps=8000, seed=args.seed
            )
            print(f"  [Adam start at L={L}] ended at {res_adam['products']} products (sum_lam={res_adam['amp_sum']:.4f})")
            U0, V0, W0 = res_adam["U"], res_adam["V"], res_adam["W"]

        out = vacancy_catalysis(
            U0, V0, W0, T, depth=L, gamma=1e-3, no_delete_control=args.no_delete_control, seed=args.seed
        )
        steps_str = " -> ".join(f"R={r} (F={h:.6f})" for r, h in out["history"])
        print(
            f"  L={L:4.1f}: {steps_str} | certified R={out['final_products']} "
            f"(res={out['polished_residual']:.1e}, sum_lambda={out['amplitude_sum']:.4f})"
        )


if __name__ == "__main__":
    main()

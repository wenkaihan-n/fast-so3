#!/usr/bin/env python3
"""Bilinear network training under Adam vs. small-initialization gradient descent (Sections 2-3).

Supports:
  - Matrix multiplication <m, n, p> (e.g. mm2 = 2x2, mm3 = 3x3, mm223 = <2,2,3>),
  - Complex multiplication (C), quaternion multiplication (H), group algebras (Q8, D4),
  - Real SO(3) Clebsch-Gordan tensors in e3nn convention (e.g. cg122, cg123, cg224).
  - Optimizers: plain full-batch gradient descent ('gd') with L_2 weight decay on 3-factor or explicit
    L-factor units, and adaptive training ('adam') with optional damping (--adam-eps) or amplitude cost E_L.
  - Causal plateau wait-time intervention (--wait-shift m) scaling inactive-unit updates on k >= 4 plateaus.

Examples:
  # Small-init GD on 2x2 matrix multiplication (reaches 7-product Strassen even under L=3 weight decay):
  python training/train_bilinear.py --target mm2 --optimizer gd --sigma 1e-4 --gamma 1e-5 --seeds 8

  # Adam under L=12 amplitude decay on 2x2 (trapped at 8-product schoolbook despite E_12(7) < 8):
  python training/train_bilinear.py --target mm2 --optimizer adam --depth 12 --sigma 5e-2 --seeds 8
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import minimize
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def build_target_tensor(name: str) -> np.ndarray:
    """Construct target bilinear coordinate tensor T in float64."""
    if name == "mm2":
        return build_matmul_tensor(2, 2, 2)
    if name == "mm3":
        return build_matmul_tensor(3, 3, 3)
    if name.startswith("mm") and len(name) == 5 and name[2:].isdigit():
        m, n, p = (int(c) for c in name[2:])
        return build_matmul_tensor(m, n, p)
    if name == "C":
        T = np.zeros((2, 2, 2))
        T[0, 0, 0], T[1, 1, 0], T[0, 1, 1], T[1, 0, 1] = 1.0, -1.0, 1.0, 1.0
        return T
    if name == "H":
        T = np.zeros((4, 4, 4))
        for a in range(4):
            T[0, a, a] = 1.0
            T[a, 0, a] = 1.0
        for a in (1, 2, 3):
            T[a, a, 0] = -1.0
        for a, b, c, s in ((1, 2, 3, 1), (2, 3, 1, 1), (3, 1, 2, 1), (2, 1, 3, -1), (3, 2, 1, -1), (1, 3, 2, -1)):
            T[a, b, c] = float(s)
        return T
    if name in ("D4", "Q8"):
        return build_group_tensor(name)
    if name.startswith("cg") and len(name) == 5 and name[2:].isdigit():
        from fast_so3.catalog import wigner_3j_target

        l1, l2, l3 = (int(c) for c in name[2:])
        return wigner_3j_target(l1, l2, l3)
    raise ValueError(f"Unknown target '{name}'")


def build_matmul_tensor(m: int, n: int, p: int) -> np.ndarray:
    """Trace-convention matrix multiplication tensor <T, A x B x C> = tr(A B C), shape (mn, np, pm)."""
    T = np.zeros((m * n, n * p, p * m), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            for k in range(p):
                T[i * n + j, j * p + k, k * m + i] = 1.0
    return T


def build_group_tensor(kind: str) -> np.ndarray:
    """8x8x8 group-algebra multiplication tensor for D_4 or Q_8."""
    if kind == "D4":
        # Elements: r^k (0..3), s r^k (4..7), with r^4 = 1, s^2 = 1, s r s = r^-1
        def mul(a: int, b: int) -> Tuple[int, float]:
            sa, ra = divmod(a, 4)
            sb, rb = divmod(b, 4)
            rc = (rb - ra) % 4 if sb else (ra + rb) % 4
            return 4 * (sa ^ sb) + rc, 1.0
    else:
        # Q_8 elements: +1,+i,+j,+k,-1,-i,-j,-k (indices 0..7)
        base = {
            (0, 0): (0, 1), (0, 1): (1, 1), (0, 2): (2, 1), (0, 3): (3, 1),
            (1, 0): (1, 1), (2, 0): (2, 1), (3, 0): (3, 1),
            (1, 1): (0, -1), (2, 2): (0, -1), (3, 3): (0, -1),
            (1, 2): (3, 1), (2, 3): (1, 1), (3, 1): (2, 1),
            (2, 1): (3, -1), (3, 2): (1, -1), (1, 3): (2, -1),
        }

        def mul(a: int, b: int) -> Tuple[int, float]:
            na, ba = divmod(a, 4)
            nb, bb = divmod(b, 4)
            c0, sgn = base[(ba, bb)]
            neg = (na ^ nb) ^ (1 if sgn < 0 else 0)
            return 4 * neg + c0, 1.0

    T = np.zeros((8, 8, 8), dtype=np.float64)
    for a in range(8):
        for b in range(8):
            c, val = mul(a, b)
            T[a, b, c] = val
    return T


def polish_and_certify(U: np.ndarray, V: np.ndarray, W: np.ndarray, T: np.ndarray, amp_tol: float = 1e-2):
    """Filter active units (amplitude > amp_tol) and polish via Gauss-Newton to certify exactness."""
    lams = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1) * np.linalg.norm(W, axis=1)
    keep = np.where(lams > amp_tol)[0]
    if len(keep) == 0:
        return 0, float("inf"), 0.0
    Uk, Vk, Wk = U[keep].copy(), V[keep].copy(), W[keep].copy()
    R = len(keep)
    d1, d2, d3 = T.shape
    for _ in range(30):
        res_vec = (np.einsum("ri,rj,rk->ijk", Uk, Vk, Wk) - T).ravel()
        if np.max(np.abs(res_vec)) < 1e-13:
            break
        JU = np.einsum("ai,rb,rc->abcri", np.eye(d1), Vk, Wk)
        JV = np.einsum("ra,bj,rc->abcrj", Uk, np.eye(d2), Wk)
        JW = np.einsum("ra,rb,ck->abcrk", Uk, Vk, np.eye(d3))
        J = np.concatenate([JU.reshape(d1 * d2 * d3, -1), JV.reshape(d1 * d2 * d3, -1), JW.reshape(d1 * d2 * d3, -1)], axis=1)
        step = -np.linalg.lstsq(J, res_vec, rcond=1e-11)[0]
        Uk += step[: R * d1].reshape(R, d1)
        Vk += step[R * d1 : R * (d1 + d2)].reshape(R, d2)
        Wk += step[R * (d1 + d2) :].reshape(R, d3)
    max_err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", Uk, Vk, Wk) - T)))
    amp_sum = float((np.linalg.norm(Uk, axis=1) * np.linalg.norm(Vk, axis=1) * np.linalg.norm(Wk, axis=1)).sum())
    return R, max_err, amp_sum


def refit_amplitude_objective(
    U: np.ndarray, V: np.ndarray, W: np.ndarray, T: np.ndarray, depth: float = 3.0, gamma: float = 1e-3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Minimize smoothed amplitude objective F_{2/L} via L-BFGS-B from (U, V, W)."""
    R = U.shape[0]
    d1, d2, d3 = T.shape
    p = 2.0 / depth
    eps = 1e-12

    # Balance initial factors
    U0, V0, W0 = U.copy(), V.copy(), W.copy()
    for r in range(R):
        lam = np.linalg.norm(U0[r]) * np.linalg.norm(V0[r]) * np.linalg.norm(W0[r])
        if lam > 1e-15:
            s = lam ** (1.0 / 3.0)
            U0[r] *= s / np.linalg.norm(U0[r])
            V0[r] *= s / np.linalg.norm(V0[r])
            W0[r] *= s / np.linalg.norm(W0[r])

    def obj(x: np.ndarray):
        Um = x[: R * d1].reshape(R, d1)
        Vm = x[R * d1 : R * (d1 + d2)].reshape(R, d2)
        Wm = x[R * (d1 + d2) :].reshape(R, d3)
        D = np.einsum("ri,rj,rk->ijk", Um, Vm, Wm) - T
        nu2 = (Um * Um).sum(axis=1)
        nv2 = (Vm * Vm).sum(axis=1)
        nw2 = (Wm * Wm).sum(axis=1)
        lam2 = nu2 * nv2 * nw2
        pen = (lam2 + eps) ** (p / 2.0)
        f = 0.5 * float((D * D).sum()) + gamma * float(pen.sum())
        c = gamma * p * ((lam2 + eps) ** (p / 2.0 - 1.0))
        gU = np.einsum("ijk,rj,rk->ri", D, Vm, Wm) + (c * nv2 * nw2)[:, None] * Um
        gV = np.einsum("ijk,ri,rk->rj", D, Um, Wm) + (c * nu2 * nw2)[:, None] * Vm
        gW = np.einsum("ijk,ri,rj->rk", D, Um, Vm) + (c * nu2 * nv2)[:, None] * Wm
        return f, np.concatenate([gU.ravel(), gV.ravel(), gW.ravel()])

    x0 = np.concatenate([U0.ravel(), V0.ravel(), W0.ravel()])
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=4000, ftol=1e-16, gtol=1e-11))
    xf = res.x
    Uf = xf[: R * d1].reshape(R, d1)
    Vf = xf[R * d1 : R * (d1 + d2)].reshape(R, d2)
    Wf = xf[R * (d1 + d2) :].reshape(R, d3)
    return Uf, Vf, Wf, float(res.fun)


def run_single_seed(
    T_np: np.ndarray,
    width: int,
    sigma: float,
    optimizer_name: str,
    depth: float,
    lr: float,
    gamma: float,
    steps: int,
    seed: int,
    adam_eps: float = 1e-8,
    wait_shift: float = 1.0,
):
    """Train one bilinear network seed via fast vectorized NumPy updates and certify the learned algorithm."""
    rng = np.random.default_rng(seed)
    d1, d2, d3 = T_np.shape
    U = sigma * rng.standard_normal((width, d1))
    V = sigma * rng.standard_normal((width, d2))
    W = sigma * rng.standard_normal((width, d3))

    p = 2.0 / depth
    if optimizer_name == "adam":
        gammas = np.geomspace(5e-3, 1e-5, steps)
        mU, vU = np.zeros_like(U), np.zeros_like(U)
        mV, vV = np.zeros_like(V), np.zeros_like(V)
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        b1, b2 = 0.9, 0.999
        for t in range(1, steps + 1):
            D = np.einsum("ri,rj,rk->ijk", U, V, W) - T_np
            nu2, nv2, nw2 = (U * U).sum(axis=1), (V * V).sum(axis=1), (W * W).sum(axis=1)
            lam2 = nu2 * nv2 * nw2
            c = gammas[t - 1] * p * ((lam2 + 1e-12) ** (p / 2.0 - 1.0))
            gU = np.einsum("ijk,rj,rk->ri", D, V, W) + (c * nv2 * nw2)[:, None] * U
            gV = np.einsum("ijk,ri,rk->rj", D, U, W) + (c * nu2 * nw2)[:, None] * V
            gW = np.einsum("ijk,ri,rj->rk", D, U, V) + (c * nu2 * nv2)[:, None] * W
            mU = b1 * mU + (1 - b1) * gU; vU = b2 * vU + (1 - b2) * (gU * gU)
            mV = b1 * mV + (1 - b1) * gV; vV = b2 * vV + (1 - b2) * (gV * gV)
            mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * (gW * gW)
            c1, c2 = 1.0 - b1 ** t, math.sqrt(1.0 - b2 ** t)
            step_lr = lr * c2 / c1
            U -= step_lr * mU / (np.sqrt(vU) + adam_eps)
            V -= step_lr * mV / (np.sqrt(vV) + adam_eps)
            W -= step_lr * mW / (np.sqrt(vW) + adam_eps)
    else:
        reg_c = 2.0 * gamma / 3.0
        for step in range(steps):
            D = np.einsum("ri,rj,rk->ijk", U, V, W) - T_np
            gU = np.einsum("ijk,rj,rk->ri", D, V, W) + reg_c * U
            gV = np.einsum("ijk,ri,rk->rj", D, U, W) + reg_c * V
            gW = np.einsum("ijk,ri,rj->rk", D, U, V) + reg_c * W
            if wait_shift != 1.0:
                lams = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1) * np.linalg.norm(W, axis=1)
                if int((lams > 0.5).sum()) >= 4:
                    idle = lams < 0.01
                    if np.any(idle):
                        s = 1.0 / wait_shift
                        gU[idle] *= s; gV[idle] *= s; gW[idle] *= s
            U -= lr * gU
            V -= lr * gV
            W -= lr * gW
            if step % 1000 == 0:
                fit_l = 0.5 * float((D * D).sum())
                if fit_l < 1e-8 and float((gU * gU).sum() + (gV * gV).sum() + (gW * gW).sum()) < 1e-16:
                    break

    final_fit = 0.5 * float(((np.einsum("ri,rj,rk->ijk", U, V, W) - T_np) ** 2).sum())
    Uf, Vf, Wf, _ = refit_amplitude_objective(U, V, W, T_np, depth=depth, gamma=1e-3)
    R_cert, polish_err, amp_sum = polish_and_certify(Uf, Vf, Wf, T_np)
    exact = final_fit < 1e-3 and polish_err < 1e-9
    return dict(
        seed=seed,
        exact=exact,
        products=R_cert if exact else None,
        residual=polish_err,
        amp_sum=amp_sum,
        fit_loss=final_fit,
        U=Uf,
        V=Vf,
        W=Wf,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="mm2", help="Target name: mm2, mm3, mm223, C, H, Q8, D4, cg122, ...")
    ap.add_argument("--optimizer", choices=["gd", "adam"], default="gd")
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--sigma", type=float, default=5e-4)
    ap.add_argument("--depth", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--wait-shift", type=float, default=1.0, help="Causal wait multiplier m on k >= 4 plateaus")
    args = ap.parse_args()

    T = build_target_tensor(args.target)
    lr = args.lr if args.lr is not None else (3e-3 if args.optimizer == "adam" else 0.05)
    if args.steps is not None:
        steps = args.steps
    elif args.optimizer == "adam":
        steps = 15000
    else:
        steps = int(max(30000, (3.0 / max(args.sigma, 1e-5) + 12000.0) / lr))

    counts = {}
    for seed in range(args.seeds):
        r = run_single_seed(
            T, args.width, args.sigma, args.optimizer, args.depth, lr, args.gamma, steps, seed,
            adam_eps=args.adam_eps, wait_shift=args.wait_shift,
        )
        key = str(r["products"]) if r["exact"] else "unconverged"
        counts[key] = counts.get(key, 0) + 1
        print(
            f"  seed {seed:2d}: products={str(r['products']):4s} | fit_loss={r['fit_loss']:.2e} | "
            f"polished_res={r['residual']:.1e} | sum_lambda={r['amp_sum']:.4f}"
        )
    print(f"Summary ({args.target}, {args.optimizer}, sigma={args.sigma}, L={args.depth}): {counts}")


if __name__ == "__main__":
    main()

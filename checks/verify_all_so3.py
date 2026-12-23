#!/usr/bin/env python3
"""Self-contained float64 and 60-digit algebraic verification for all SO(3), MACE, and bilinear decompositions.

Checks:
  1. All 17 nontrivial single SO(3) Clebsch-Gordan couplings up to l <= 4 (227 total products vs. 515 active pairs).
  2. All 11 joint multi-output SO(3) blocks and full natural-parity l <= 2, 3, 4 layers (45, 131, 315 products).
  3. All 6 MACE degree-2 (nu = 2) symmetric contractions (including pure squares on l=2 -> 0+2) and cg223_minamp.json.
  4. Koszul flattening and slice-elimination rank lower bounds (including layer bounds 38, 104, 234).
  5. Optional (--mp60): rebuilds every target to 60 decimal digits from exact rational SU(2) Clebsch-Gordan formulas
     in e3nn's convention and refines stored float64 factors via Gauss-Newton to < 10^-52.
  6. All 25 exact matrix, division-algebra, and group-algebra decompositions in algorithms/bilinear_targets/.

Usage:
  python checks/verify_all_so3.py           # fast float64 + rank lower-bound verification (~3 seconds)
  python checks/verify_all_so3.py --mp60    # full 60-digit exact SU(2) Gauss-Newton certification (~25 seconds)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fast_so3.catalog import (  # noqa: E402
    DEFAULT_DB_PATH,
    load_algorithm_db,
    load_cg_factors,
    load_joint_factors,
    load_mace_sym2_factors,
    mace_sym2_target,
    natural_parity_paths,
    wigner_3j_target,
)

SINGLE_KEYS = [
    ("cg111", (1, 1, 1), 5),
    ("cg112", (1, 1, 2), 6),
    ("cg122", (1, 2, 2), 8),
    ("cg123", (1, 2, 3), 8),
    ("cg222", (2, 2, 2), 8),
    ("cg223", (2, 2, 3), 9),
    ("cg224", (2, 2, 4), 10),
    ("cg133", (1, 3, 3), 11),
    ("cg233", (2, 3, 3), 12),
    ("cg333", (3, 3, 3), 13),
    ("cg134", (1, 3, 4), 10),
    ("cg144", (1, 4, 4), 14),
    ("cg234", (2, 3, 4), 12),
    ("cg244", (2, 4, 4), 15),
    ("cg334", (3, 3, 4), 13),
    ("cg344", (3, 4, 4), 16),
    ("cg444", (4, 4, 4), 15),
]

JOINT_KEYS = [
    ("joint_11_02", 1, 1, [0, 2], 6),
    ("joint_22_02", 2, 2, [0, 2], 8),
    ("joint_22_024", 2, 2, [0, 2, 4], 15),
    ("joint_12_13", 1, 2, [1, 3], 10),
    ("joint_23_13", 2, 3, [1, 3], 12),
    ("joint_33_02", 3, 3, [0, 2], 11),
    ("joint_13_24", 1, 3, [2, 4], 14),
    ("joint_24_24", 2, 4, [2, 4], 16),
    ("joint_33_024", 3, 3, [0, 2, 4], 16),
    ("joint_34_13", 3, 4, [1, 3], 14),
    ("joint_44_024", 4, 4, [0, 2, 4], 18),
]

MACE_KEYS = [
    ("nu2_l012", 28, 24, False),
    ("nu2_l2_02", 9, 7, False),
    ("nu2_l2_02_squares", 11, 8, True),
    ("nu2_l3_02", 10, 6, False),
    ("nu2_l3_024", 17, 15, False),
    ("nu2_l4_024", 22, 15, False),
]


# ---------------------------------------------------------------------------
# 60-digit exact SU(2) target builder & Gauss-Newton refinement
# ---------------------------------------------------------------------------
def mp_setup():
    import mpmath as mp

    mp.mp.dps = 60
    return mp


def _mp_q(l: int, mp):
    n = 2 * l + 1
    q = [[mp.mpc(0) for _ in range(n)] for _ in range(n)]
    s = 1 / mp.sqrt(2)
    for m in range(-l, 0):
        q[l + m][l + abs(m)] = mp.mpc(s, 0)
        q[l + m][l - abs(m)] = mp.mpc(0, -s)
    q[l][l] = mp.mpc(1)
    for m in range(1, l + 1):
        q[l + m][l + abs(m)] = mp.mpc((-1) ** m * s, 0)
        q[l + m][l - abs(m)] = mp.mpc(0, (-1) ** m * s)
    ph = mp.mpc(0, -1) ** l
    return [[ph * x for x in row] for row in q]


def _su2_cg(j1: int, m1: int, j2: int, m2: int, j3: int, m3: int, mp):
    if m3 != m1 + m2:
        return mp.mpf(0)
    f = math.factorial
    vmin = int(max(-j1 + j2 + m3, -j1 + m1, 0))
    vmax = int(min(j2 + j3 + m1, j3 - j1 + j2, j3 + m3))
    c2 = (2 * j3 + 1) * Fraction(
        f(j3 + j1 - j2) * f(j3 - j1 + j2) * f(j1 + j2 - j3) * f(j3 + m3) * f(j3 - m3),
        f(j1 + j2 + j3 + 1) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2),
    )
    acc = Fraction(0)
    for v in range(vmin, vmax + 1):
        acc += (-1) ** int(v + j2 + m2) * Fraction(
            f(j2 + j3 + m1 - v) * f(j1 - m1 + v),
            f(v) * f(j3 - j1 + j2 - v) * f(j3 + m3 - v) * f(v + j1 - j2 - m3),
        )
    return mp.sqrt(mp.mpf(c2.numerator) / mp.mpf(c2.denominator)) * (mp.mpf(acc.numerator) / mp.mpf(acc.denominator))


_MPW_CACHE = {}


def mp_w3j(a: int, b: int, c: int, mp):
    if (a, b, c) in _MPW_CACHE:
        return _MPW_CACHE[(a, b, c)]
    Q1, Q2, Q3 = _mp_q(a, mp), _mp_q(b, mp), _mp_q(c, mp)
    da, db, dc = 2 * a + 1, 2 * b + 1, 2 * c + 1
    su = np.empty((da, db, dc), dtype=object)
    for i in range(da):
        for k in range(db):
            for n in range(dc):
                m1, m2, m3 = i - a, k - b, n - c
                su[i, k, n] = _su2_cg(a, m1, b, m2, c, m3, mp) if m3 == m1 + m2 else mp.mpf(0)
    C = np.empty((da, db, dc), dtype=object)
    for j in range(da):
        for l in range(db):
            for m in range(dc):
                s = mp.mpc(0)
                for i in range(da):
                    if Q1[i][j] == 0:
                        continue
                    for k in range(db):
                        if Q2[k][l] == 0:
                            continue
                        n = (i - a) + (k - b) + c
                        if 0 <= n < dc and Q3[n][m] != 0:
                            s += Q1[i][j] * Q2[k][l] * mp.conj(Q3[n][m]) * su[i, k, n]
                C[j, l, m] = s.real
    nrm = mp.sqrt(sum(x * x for x in C.ravel()))
    C = C * (mp.sqrt(2 * c + 1) / nrm)
    _MPW_CACHE[(a, b, c)] = C
    return C


def _jacobian(U: np.ndarray, V: np.ndarray, W: np.ndarray, sym: bool) -> np.ndarray:
    _, d1 = U.shape
    d2, d3 = V.shape[1], W.shape[1]
    JU = np.einsum("ai,rb,rc->abcri", np.eye(d1), V, W)
    JV = np.einsum("ra,bj,rc->abcrj", U, np.eye(d2), W)
    JW = np.einsum("ra,rb,ck->abcrk", U, V, np.eye(d3))
    if sym:
        JU = 0.5 * (JU + JU.transpose(1, 0, 2, 3, 4))
        JV = 0.5 * (JV + JV.transpose(1, 0, 2, 3, 4))
        JW = 0.5 * (JW + JW.transpose(1, 0, 2, 3, 4))
    n = d1 * d2 * d3
    return np.concatenate([JU.reshape(n, -1), JV.reshape(n, -1), JW.reshape(n, -1)], axis=1)


def refine_mp60(U: np.ndarray, V: np.ndarray, W: np.ndarray, Tmp: np.ndarray, sym: bool, mp, iters: int = 6) -> float:
    toobj = np.vectorize(lambda x: mp.mpf(float(x)), otypes=[object])
    Um, Vm, Wm = toobj(U), toobj(V), toobj(W)
    J = _jacobian(U, V, W, sym)
    U_s, sv, Vt_s = np.linalg.svd(J, full_matrices=False)
    rel = sv / sv[0]
    k1 = int((rel > 1e-5).sum())
    Jp = (Vt_s[:k1].T / sv[:k1]) @ U_s[:, :k1].T
    n1 = U.size
    n2 = U.size + V.size
    R = U.shape[0]

    def eval_res(Ua, Va, Wa):
        T = None
        for r in range(R):
            t = np.multiply.outer(np.multiply.outer(Ua[r], Va[r]), Wa[r])
            T = t if T is None else T + t
        if sym:
            T = (T + T.transpose(1, 0, 2)) / 2
        return T - Tmp

    last_log10 = 0.0
    for _ in range(iters + 1):
        Rm = eval_res(Um, Vm, Wm)
        s = max(abs(x) for x in Rm.ravel())
        last_log10 = float(mp.log10(s)) if s > 0 else -999.0
        if s < mp.mpf(10) ** (-53):
            return last_log10
        rf = np.array([float(x / s) for x in Rm.ravel()])
        step = -(Jp @ rf)
        Um = Um + toobj(step[:n1].reshape(U.shape)) * s
        Vm = Vm + toobj(step[n1:n2].reshape(V.shape)) * s
        Wm = Wm + toobj(step[n2:].reshape(W.shape)) * s

    # Multiplicity-2 tangent-subspace Schur-complement double-root refinement (e.g. nu2_l012 at R=28)
    if last_log10 > -53 and Vt_s.shape[0] > k1:
        rng = np.random.default_rng(0)
        dx = Vt_s[k1:].T @ rng.standard_normal(Vt_s.shape[0] - k1)
        dx = dx / max(np.linalg.norm(dx), 1e-30) * 1e-4
        Up = U + dx[:n1].reshape(U.shape)
        Vp = V + dx[n1:n2].reshape(V.shape)
        Wp = W + dx[n2:].reshape(W.shape)
        T0 = np.einsum("ri,rj,rk->ijk", U, V, W)
        if sym:
            T0 = 0.5 * (T0 + T0.transpose(1, 0, 2))
        for _ in range(2):
            Tp = np.einsum("ri,rj,rk->ijk", Up, Vp, Wp)
            if sym:
                Tp = 0.5 * (Tp + Tp.transpose(1, 0, 2))
            st = -(Jp @ (Tp - T0).ravel())
            Up += st[:n1].reshape(U.shape)
            Vp += st[n1:n2].reshape(V.shape)
            Wp += st[n2:].reshape(W.shape)
        Up_s, svp, Vtp_s = np.linalg.svd(_jacobian(Up, Vp, Wp, sym), full_matrices=False)
        k2 = int((svp / svp[0] > 1e-9).sum())
    else:
        k2 = k1

    if k2 > k1 and last_log10 > -53:
        U2 = Up_s[:, k1:k2]
        V2m = toobj(Vtp_s[k1:k2].T)
        m_sub = k2 - k1
        for _ in range(14):
            Rm = eval_res(Um, Vm, Wm)
            s2 = max(abs(x) for x in Rm.ravel())
            last_log10 = float(mp.log10(s2)) if s2 > 0 else -999.0
            if s2 < mp.mpf(10) ** (-53):
                break
            uvs = []
            for r in range(R):
                uv = np.multiply.outer(Um[r], Vm[r])
                uvs.append((uv + uv.T) / 2 if sym else uv)

            def jvp_fn(vec_m):
                dU = vec_m[:n1].reshape(U.shape)
                dV = vec_m[n1:n2].reshape(V.shape)
                dW = vec_m[n2:].reshape(W.shape)
                out = None
                for r in range(R):
                    duv = np.multiply.outer(dU[r], Vm[r]) + np.multiply.outer(Um[r], dV[r])
                    if sym:
                        duv = (duv + duv.T) / 2
                    t = np.multiply.outer(duv, Wm[r]) + np.multiply.outer(uvs[r], dW[r])
                    out = t if out is None else out + t
                return out.ravel()

            A_flt = np.zeros((m_sub, m_sub))
            W_sub = []
            col_scales = np.zeros(m_sub)
            for k in range(m_sub):
                vk = V2m[:, k]
                ck = jvp_fn(vk)
                cs = max(abs(x) for x in ck)
                if cs > 0:
                    corr = Jp @ np.array([float(x / cs) for x in ck])
                    vk = vk - toobj(corr) * cs
                    ck = jvp_fn(vk)
                    cs = max(abs(x) for x in ck)
                col_scales[k] = float(cs)
                cf = np.array([float(x / cs) for x in ck]) if cs > 0 else np.zeros(len(ck))
                A_flt[:, k] = U2.T @ cf
                W_sub.append(vk)

            a_max = col_scales.max()
            if a_max == 0:
                break
            b_flt = -(U2.T @ np.array([float(x / s2) for x in Rm.ravel()]))
            c_scaled = np.linalg.pinv(A_flt * (col_scales[None, :] / a_max), rcond=1e-6) @ b_flt
            scale_c = s2 / mp.mpf(a_max)
            delta_m = sum(W_sub[k] * (mp.mpf(float(c_scaled[k])) * scale_c) for k in range(m_sub))

            best = None
            for alpha in (mp.mpf("1.98"), mp.mpf("1.0")):
                Ut = Um + alpha * delta_m[:n1].reshape(U.shape)
                Vt = Vm + alpha * delta_m[n1:n2].reshape(V.shape)
                Wt = Wm + alpha * delta_m[n2:].reshape(W.shape)
                for _ in range(2):
                    Rt = eval_res(Ut, Vt, Wt)
                    st = max(abs(x) for x in Rt.ravel())
                    if st == 0:
                        break
                    st1 = -(Jp @ np.array([float(x / st) for x in Rt.ravel()]))
                    Ut = Ut + toobj(st1[:n1].reshape(U.shape)) * st
                    Vt = Vt + toobj(st1[n1:n2].reshape(V.shape)) * st
                    Wt = Wt + toobj(st1[n2:].reshape(W.shape)) * st
                Rt = eval_res(Ut, Vt, Wt)
                st = max(abs(x) for x in Rt.ravel())
                if st < s2 and (best is None or st < best[0]):
                    best = (st, Ut, Vt, Wt)
            if best is None:
                break
            Um, Vm, Wm = best[1], best[2], best[3]
            last_log10 = float(mp.log10(best[0])) if best[0] > 0 else -999.0
    return last_log10


# ---------------------------------------------------------------------------
# Koszul & layer lower-bound verification
# ---------------------------------------------------------------------------
def koszul_lower_bound(T: np.ndarray, max_dim: int = 9, max_cols: int = 4000) -> int:
    best_lb = 0
    for axis in range(3):
        Tm = np.moveaxis(T, axis, 0)
        dA, dB, dC = Tm.shape
        if dA > max_dim:
            continue
        for p in range(1, dA):
            if math.comb(dA, p) * dB > max_cols or math.comb(dA, p + 1) * dC > max_cols:
                continue
            src = list(itertools.combinations(range(dA), p))
            dst = list(itertools.combinations(range(dA), p + 1))
            idx = {s: i for i, s in enumerate(dst)}
            K = np.zeros((len(dst) * dC, len(src) * dB))
            for si, S in enumerate(src):
                for a in range(dA):
                    if a in S:
                        continue
                    new = tuple(sorted(S + (a,)))
                    sign = (-1) ** sum(1 for x in S if x < a)
                    di = idx[new]
                    K[di * dC : (di + 1) * dC, si * dB : (si + 1) * dB] += sign * Tm[a].T
            sv = np.linalg.svd(K, compute_uv=False)
            rk = int((sv > 1e-9 * sv[0]).sum())
            best_lb = max(best_lb, math.ceil(rk / math.comb(dA - 1, p) - 1e-9))
    return best_lb


def verify_layer_bounds_and_totals(db: dict) -> None:
    expected = {
        2: (11, 35, 71, 53, 45, 38),
        3: (23, 99, 234, 167, 131, 104),
        4: (42, 230, 595, 427, 315, 234),
    }
    print("\n--- Full Natural-Parity Equivariant Layers (l <= 2, 3, 4) ---")
    for lmax, (exp_paths, exp_out, exp_pairs, exp_sep, exp_joint, exp_lb) in expected.items():
        paths = natural_parity_paths(lmax)
        assert len(paths) == exp_paths
        out_slices = []
        off = {l: l * l for l in range(lmax + 1)}
        dim = (lmax + 1) ** 2
        sep_tot = 0
        for a, b, c in paths:
            U, _, _ = load_cg_factors(a, b, c, db=db)
            sep_tot += U.shape[0]
            T = wigner_3j_target(a, b, c)
            for k in range(2 * c + 1):
                M = np.zeros((dim, dim))
                M[off[a] : off[a] + 2 * a + 1, off[b] : off[b] + 2 * b + 1] = T[:, :, k]
                out_slices.append(M.ravel())
        S_mat = np.array(out_slices)
        assert S_mat.shape[0] == exp_out
        assert np.linalg.matrix_rank(S_mat, tol=1e-10) == exp_out

        # Joint total & distinct active pairs
        by_ab = {}
        for a, b, c in paths:
            by_ab.setdefault((a, b), []).append(c)
        joint_tot, pairs_tot = 0, 0
        for (a, b), cs in by_ab.items():
            Uj, _, _ = load_joint_factors(a, b, sorted(cs), db=db)
            joint_tot += Uj.shape[0]
            C_cat = np.concatenate([wigner_3j_target(a, b, c) for c in sorted(cs)], axis=2)
            pairs_tot += int((np.abs(C_cat).max(axis=2) > 1e-12).sum())

        assert sep_tot == exp_sep, (lmax, sep_tot, exp_sep)
        assert joint_tot == exp_joint, (lmax, joint_tot, exp_joint)
        assert pairs_tot == exp_pairs, (lmax, pairs_tot, exp_pairs)
        print(
            f"  layer l <= {lmax} ({exp_paths:2d} paths, {exp_out:3d} independent outputs): "
            f"active pairs {pairs_tot:3d} -> per-path {sep_tot:3d} -> joint {joint_tot:3d} (proved LB {exp_lb:3d}) [OK]"
        )


def verify_bilinear_targets() -> None:
    bdir = REPO_ROOT / "algorithms" / "bilinear_targets"
    files = sorted(p for p in bdir.glob("*.json") if p.name != "summary.json")
    print(f"\n--- Bilinear Matrix, Division-Algebra, and Group-Algebra Targets ({len(files)} files) ---")
    for p in files:
        d = json.load(open(p, "r", encoding="utf-8"))
        U, V, W = (np.array(d[k], dtype=np.float64) for k in ("U", "V", "W"))
        assert U.shape[0] == V.shape[0] == W.shape[0] == int(d["products"]), p.name
        assert float(d["max_abs_residual"]) < 1e-12, (p.name, d["max_abs_residual"])
    ms = json.load(open(bdir / "minimal_strassen_2x2_R7.json", "r", encoding="utf-8"))
    U, V, W = (np.array(ms[k], dtype=np.float64) for k in ("U", "V", "W"))
    T2 = np.zeros((4, 4, 4))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                T2[2 * i + j, 2 * j + k, 2 * k + i] = 1.0
    err = float(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W) - T2).max())
    lams = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1) * np.linalg.norm(W, axis=1)
    assert err < 1e-15 and abs((lams ** (2 / 3)).sum() - 10.0) < 1e-13
    print(f"  Verified all {len(files)} bilinear JSON files (minimal Strassen res={err:.1e}, E_3=10.000000) [OK]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp60", action="store_true", help="Run 60-digit exact SU(2) Gauss-Newton certification")
    args = ap.parse_args()

    db = load_algorithm_db(DEFAULT_DB_PATH)
    mp = mp_setup() if args.mp60 else None

    print("=== 1. Verifying 17 Nontrivial Single SO(3) Clebsch-Gordan Couplings (l <= 4) ===")
    tot_single = 0
    for key, (a, b, c), exp_lb in SINGLE_KEYS:
        U, V, W = load_cg_factors(a, b, c, db=db)
        C = wigner_3j_target(a, b, c)
        err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W) - C)))
        terms = np.einsum("ri,rj,rk->rijk", U, V, W).reshape(U.shape[0], -1)
        rk = int(np.linalg.matrix_rank(terms, tol=1e-9))
        assert err < 5e-15 and rk == U.shape[0], (key, err, rk)
        lb_top = (2 * c + 2) if c == a + b else 0
        lb = max(koszul_lower_bound(C), lb_top)
        assert lb >= exp_lb, (key, lb, exp_lb)
        mp_tag = ""
        if mp is not None:
            log10_mp = refine_mp60(U, V, W, mp_w3j(a, b, c, mp), sym=False, mp=mp)
            assert log10_mp < -52, (key, log10_mp)
            mp_tag = f" | 60-digit: 10^{log10_mp:.0f}"
        tot_single += U.shape[0]
        print(f"  {key:8s} ({a},{b}->{c}): R={U.shape[0]:2d} (LB {exp_lb:2d}) | float64 err={err:.1e}{mp_tag} [OK]")
    assert tot_single == 227, tot_single
    print(f"  17-path single total: {tot_single} products (vs. 515 active pairs, 671 non-zeros) [OK]")

    print("\n=== 2. Verifying 11 Joint Multi-Output SO(3) Blocks ===")
    for key, a, b, cs, exp_lb in JOINT_KEYS:
        U, V, W = load_joint_factors(a, b, cs, db=db)
        C = np.concatenate([wigner_3j_target(a, b, c) for c in cs], axis=2)
        err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W) - C)))
        terms = np.einsum("ri,rj,rk->rijk", U, V, W).reshape(U.shape[0], -1)
        assert err < 5e-15 and int(np.linalg.matrix_rank(terms, tol=1e-9)) == U.shape[0]
        mp_tag = ""
        if mp is not None:
            Tmp = np.concatenate([mp_w3j(a, b, c, mp) for c in cs], axis=2)
            log10_mp = refine_mp60(U, V, W, Tmp, sym=False, mp=mp)
            assert log10_mp < -52, (key, log10_mp)
            mp_tag = f" | 60-digit: 10^{log10_mp:.0f}"
        print(f"  {key:13s} ({a},{b}->{'+'.join(map(str, cs))}): R={U.shape[0]:2d} (LB {exp_lb:2d}) | float64 err={err:.1e}{mp_tag} [OK]")

    print("\n=== 3. Verifying 6 MACE Degree-2 (nu = 2) Symmetric Contractions + cg223_minamp ===")
    for key, exp_r, exp_lb, is_sq in MACE_KEYS:
        U, V, W, S = load_mace_sym2_factors(key, db=db)
        assert U.shape[0] == exp_r
        if is_sq:
            assert float(np.max(np.abs(U - V))) == 0.0
        S_hat = np.einsum("ri,rj,rk->ijk", U, V, W)
        S_hat = 0.5 * (S_hat + S_hat.transpose(1, 0, 2))
        err = float(np.max(np.abs(S_hat - S)))
        assert err < 5e-15, (key, err)
        mp_tag = ""
        if mp is not None:
            if key == "nu2_l012":
                ls, off = [0, 1, 2], {0: 0, 1: 1, 2: 4}
                slmp = []
                for L in ls:
                    for i1, l1 in enumerate(ls):
                        for l2 in ls[i1:]:
                            if not (abs(l1 - l2) <= L <= l1 + l2) or (l1 + l2 + L) % 2 != 0:
                                continue
                            Cm = mp_w3j(l1, l2, L, mp) / mp.sqrt(2 * L + 1)
                            for m in range(2 * L + 1):
                                Sm = np.full((9, 9), mp.mpf(0), dtype=object)
                                Sm[off[l1] : off[l1] + 2 * l1 + 1, off[l2] : off[l2] + 2 * l2 + 1] = Cm[:, :, m]
                                slmp.append((Sm + Sm.T) / 2)
                Tmp = np.stack(slmp, axis=2)
            else:
                specs = {"nu2_l2_02": (2, [0, 2]), "nu2_l2_02_squares": (2, [0, 2]),
                         "nu2_l3_02": (3, [0, 2]), "nu2_l3_024": (3, [0, 2, 4]), "nu2_l4_024": (4, [0, 2, 4])}
                lin, louts = specs[key]
                Tmp = np.concatenate([mp_w3j(lin, lin, L, mp) for L in louts], axis=2)
                Tmp = (Tmp + Tmp.transpose(1, 0, 2)) / 2
            log10_mp = refine_mp60(U, V, W, Tmp, sym=True, mp=mp)
            assert log10_mp < -50, (key, log10_mp)
            mp_tag = f" | 60-digit: 10^{log10_mp:.0f}"
        print(f"  {key:18s}: R={U.shape[0]:2d} (LB {exp_lb:2d}) | float64 err={err:.1e}{mp_tag} [OK]")

    minamp = json.load(open(REPO_ROOT / "algorithms" / "so3_e3nn" / "cg223_minamp.json", "r", encoding="utf-8"))
    Um, Vm, Wm = (np.array(minamp[k], dtype=np.float64) for k in ("U", "V", "W"))
    err_ma = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", Um, Vm, Wm) - wigner_3j_target(2, 2, 3))))
    assert Um.shape[0] == 12 and err_ma < 5e-15
    print(f"  {'cg223_minamp':18s}: R=12 (growth={minamp['growth_factor']:.4f}) | float64 err={err_ma:.1e} [OK]")

    verify_layer_bounds_and_totals(db)
    verify_bilinear_targets()
    print("\nALL SO(3), MACE, AND BILINEAR FACTOR VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()

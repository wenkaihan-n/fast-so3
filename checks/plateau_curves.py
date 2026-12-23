"""Exact certificates: no set of k >= 4 schoolbook terms is a local minimum of the k-unit loss (2x2 matrix multiplication).

Setting.  T = sum_{a,b,c in {0,1}} E_ab (x) E_bc (x) E_ca.  A network with k units is theta = (A_r, B_r, C_r), r = 1..k, and
L_k(theta) = 1/2 || sum_r A_r (x) B_r (x) C_r - T ||^2.  A plateau is the network whose units are k of the eight terms.

For every k = 4,...,7 and one representative Omega of each class of k-subsets under the 48 symmetries of the cube {0,1}^3
(flips of a, b, c and permutations of the three indices; each acts on the parameters by an orthogonal map that preserves L_k),
the script verifies in exact rational arithmetic:

  1. the gradient of L_k at the plateau is zero and L_k = (8 - k)/2;
  2. the Hessian H (an integer matrix) is positive semidefinite (symmetric elimination), with nullity 5k, and its kernel is
     spanned by two rescalings per unit and one 'tilt' or 'shear' per unit and index (defined below);
  3. for the integer vector kappa listed below, H kappa = 0; the systems H d2 = -b2 and H d3 = -b3 are solvable, where b2 and b3
     are the coefficients of t^2 and t^3 of the gradient along theta0 + t kappa and theta0 + t kappa + t^2 d2;
  4. the polynomial p(t) = L_k(theta0 + t kappa + t^2 d2 + t^3 d3) - (8 - k)/2 has zero coefficients of t, ..., t^5, a
     negative coefficient of t^6, and a zero coefficient of t^7.

Hence L_k < (8 - k)/2 at points arbitrarily close to the plateau.  The script also checks that the 13 representatives cover all
162 subsets.  kappa is written in terms of two kinds of kernel vectors of H (see `kernel_vector`):
  tilt  (r, x): rotate the vector with index x in {a, b, c} of unit r towards the value it does not have (allowed when the
                neighbouring term is not in Omega);
  shear (r, x): the same change in the first of the two factors that contain this vector, compensated in the neighbouring unit
                (when the neighbouring term is in Omega).
Run:  python plateau_curves.py            (about a minute)
"""
import itertools
import sys
from fractions import Fraction as Fr

IDX = [(i, j) for i in range(2) for j in range(2)]


def flat(i, j):
    return 2 * i + j


T = [[[0] * 4 for _ in range(4)] for _ in range(4)]
for a in range(2):
    for b in range(2):
        for c in range(2):
            T[flat(a, b)][flat(b, c)][flat(c, a)] = 1


def plateau(om):
    """parameter vector of the plateau: slots A, B, C; unit r; entry (i, j) -> index 4k*slot + 4r + 2i + j"""
    k = len(om)
    x = [Fr(0)] * (12 * k)
    for r, (a, b, c) in enumerate(om):
        x[4 * r + flat(a, b)] = Fr(1)
        x[4 * k + 4 * r + flat(b, c)] = Fr(1)
        x[8 * k + 4 * r + flat(c, a)] = Fr(1)
    return x


def kernel_vector(om, kind, r, x):
    """integer kernel vectors of the Hessian at the plateau (see the module docstring)"""
    k = len(om)
    idx = {o: i for i, o in enumerate(om)}
    a, b, c = om[r]
    nb = tuple(o ^ (i == x) for i, o in enumerate((a, b, c)))
    a2, b2, c2 = nb
    v = [Fr(0)] * (12 * k)

    def put(slot, unit, i, j, val):
        v[4 * k * slot + 4 * unit + flat(i, j)] += val

    if kind == 'scale':
        # rescaling symmetry of unit r: (A, B, C) -> (xA, B/x, C) for x = 0 and (A, B, C) -> (xA, B, C/x) for x = 1
        put(0, r, a, b, 1)
        if x == 0:
            put(1, r, b, c, -1)
        else:
            put(2, r, c, a, -1)
        return v
    if kind == 'tilt':
        assert nb not in idx, 'a tilt needs a missing neighbour'
        if x == 0:
            put(0, r, a2, b, 1); put(2, r, c, a2, 1)
        if x == 1:
            put(0, r, a, b2, 1); put(1, r, b2, c, 1)
        if x == 2:
            put(1, r, b, c2, 1); put(2, r, c2, a, 1)
    else:
        assert nb in idx, 'a shear needs a neighbour in Omega'
        r2 = idx[nb]
        if x == 0:
            put(0, r, a2, b, 1); put(2, r2, c, a, -1)
        if x == 1:
            put(0, r, a, b2, 1); put(1, r2, b, c, -1)
        if x == 2:
            put(1, r, b, c2, 1); put(2, r2, c, a, -1)
    return v


# ---------------------------------------------------------------- polynomial (in t) arithmetic with exact coefficients
def padd(p, q):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]


def pmul(p, q, maxdeg=None):
    n = len(p) + len(q) - 1
    if maxdeg is not None:
        n = min(n, maxdeg + 1)
    out = [Fr(0)] * n
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        for j, qj in enumerate(q):
            if i + j >= n:
                break
            if qj != 0:
                out[i + j] += pi * qj
    return out


def curve(x0, ds):
    """list of polynomials (coefficient lists), one per parameter: x0 + t d1 + t^2 d2 + ..."""
    return [[x0[m]] + [d[m] for d in ds] for m in range(len(x0))]


def residual(P, k):
    """polynomial tensor sum_r A_r (x) B_r (x) C_r - T along the curve P"""
    X = [[[[Fr(-T[i][j][l])] for l in range(4)] for j in range(4)] for i in range(4)]
    for r in range(k):
        for i in range(4):
            pa = P[4 * r + i]
            if not any(pa):
                continue
            for j in range(4):
                pb = P[4 * k + 4 * r + j]
                if not any(pb):
                    continue
                pab = pmul(pa, pb)
                for l in range(4):
                    pc = P[8 * k + 4 * r + l]
                    if any(pc):
                        X[i][j][l] = padd(X[i][j][l], pmul(pab, pc))
    return X


def loss_poly(P, k):
    X = residual(P, k)
    out = [Fr(0)]
    for i in range(4):
        for j in range(4):
            for l in range(4):
                if any(X[i][j][l]):
                    out = padd(out, pmul(X[i][j][l], X[i][j][l]))
    return [c / 2 for c in out]


def grad_coeff(P, k, deg):
    """coefficient of t^deg of the gradient of L_k along the curve P (a vector of length 12k)"""
    X = residual(P, k)
    g = [Fr(0)] * (12 * k)
    for r in range(k):
        A = [P[4 * r + i] for i in range(4)]; B = [P[4 * k + 4 * r + j] for j in range(4)]; C = [P[8 * k + 4 * r + l] for l in range(4)]
        for i in range(4):
            for j in range(4):
                for l in range(4):
                    x = X[i][j][l]
                    if not any(x):
                        continue
                    if any(B[j]) and any(C[l]):
                        q = pmul(pmul(x, B[j], deg), C[l], deg)
                        if len(q) > deg: g[4 * r + i] += q[deg]
                    if any(A[i]) and any(C[l]):
                        q = pmul(pmul(x, A[i], deg), C[l], deg)
                        if len(q) > deg: g[4 * k + 4 * r + j] += q[deg]
                    if any(A[i]) and any(B[j]):
                        q = pmul(pmul(x, A[i], deg), B[j], deg)
                        if len(q) > deg: g[8 * k + 4 * r + l] += q[deg]
    return g


# ---------------------------------------------------------------- exact linear algebra
def hessian(x0, k):
    n = 12 * k
    H = []
    for m in range(n):
        e = [Fr(0)] * n; e[m] = Fr(1)
        H.append(grad_coeff(curve(x0, [e]), k, 1))
    assert all(H[i][j] == H[j][i] for i in range(n) for j in range(n))
    return H


def psd_rank(H):
    """symmetric elimination on the successive Schur complements; returns (is_psd, rank)"""
    n = len(H)
    M = [row[:] for row in H]
    rank = 0
    for i in range(n):
        d = M[i][i]
        if d < 0:
            return False, rank
        if d == 0:
            if any(M[i][j] != 0 for j in range(i + 1, n)):
                return False, rank
            continue
        rank += 1
        for j in range(i + 1, n):
            if M[j][i] != 0:
                f = M[j][i] / d
                for l in range(i + 1, n):
                    M[j][l] -= f * M[i][l]
                M[j][i] = Fr(0)
    return True, rank


def solve(H, b):
    """one exact solution of H x = b (free variables zero); None if inconsistent"""
    n = len(H)
    M = [H[i][:] + [b[i]] for i in range(n)]
    piv_cols = []
    row = 0
    for col in range(n):
        p = next((i for i in range(row, n) if M[i][col] != 0), None)
        if p is None:
            continue
        M[row], M[p] = M[p], M[row]
        pv = M[row][col]
        M[row] = [v / pv for v in M[row]]
        for i in range(n):
            if i != row and M[i][col] != 0:
                f = M[i][col]
                M[i] = [vi - f * vr for vi, vr in zip(M[i], M[row])]
        piv_cols.append(col)
        row += 1
    if any(M[i][n] != 0 for i in range(row, n)):
        return None
    x = [Fr(0)] * n
    for i, col in enumerate(piv_cols):
        x[col] = M[i][n]
    return x


def rank_of(vectors):
    """rank of a list of rational vectors (exact elimination)"""
    M = [v[:] for v in vectors]
    rank = 0
    ncol = len(M[0])
    for col in range(ncol):
        p = next((i for i in range(rank, len(M)) if M[i][col] != 0), None)
        if p is None:
            continue
        M[rank], M[p] = M[p], M[rank]
        for i in range(rank + 1, len(M)):
            if M[i][col] != 0:
                f = M[i][col] / M[rank][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[rank])]
        rank += 1
    return rank


def matvec(H, v):
    return [sum(hij * vj for hij, vj in zip(row, v) if hij != 0 and vj != 0) for row in H]


# ---------------------------------------------------------------- classes and symmetry
def orbits(k):
    verts = list(itertools.product((0, 1), repeat=3))
    syms = []
    for perm in itertools.permutations(range(3)):
        for fl in itertools.product((0, 1), repeat=3):
            syms.append(lambda v, perm=perm, fl=fl: tuple(v[perm[i]] ^ fl[i] for i in range(3)))
    seen = {}
    for sub in itertools.combinations(verts, k):
        key = min(tuple(sorted(s(v) for v in sub)) for s in syms)
        seen.setdefault(key, []).append(sub)
    return seen


def canon(om):
    k = len(om)
    verts = [tuple(o) for o in om]
    best = None
    for perm in itertools.permutations(range(3)):
        for fl in itertools.product((0, 1), repeat=3):
            key = tuple(sorted(tuple(v[perm[i]] ^ fl[i] for i in range(3)) for v in verts))
            if best is None or key < best:
                best = key
    return best


# kappa for each class: list of (kind, unit index in the listed order, coordinate 0/1/2 = a/b/c, integer coefficient)
CERTIFICATES = {
    '000 001 010 011': [('tilt', 0, 0, 1), ('shear', 0, 2, -1), ('shear', 1, 1, 1), ('shear', 2, 2, 1), ('tilt', 3, 0, -1)],
    '000 001 010 100': [('shear', 0, 0, 1), ('shear', 0, 1, 1), ('shear', 1, 2, -1), ('tilt', 2, 0, 1), ('tilt', 3, 1, -1)],
    '000 001 010 101': [('shear', 0, 1, 1), ('shear', 1, 0, 1), ('shear', 1, 2, -1), ('tilt', 2, 0, -1)],
    '000 001 010 111': [('shear', 0, 1, 1), ('tilt', 1, 0, -1), ('shear', 1, 2, -1), ('tilt', 2, 0, 1), ('tilt', 3, 2, 1)],
    '000 001 110 111': [('tilt', 0, 0, 1), ('tilt', 1, 0, -1), ('shear', 1, 2, -1), ('tilt', 2, 1, 1), ('shear', 3, 2, -1)],
    '000 011 101 110': [('tilt', 0, 0, 1), ('tilt', 0, 1, 1), ('tilt', 0, 2, -2), ('tilt', 1, 0, 1), ('tilt', 1, 1, 1), ('tilt', 1, 2, -2), ('tilt', 2, 0, 1), ('tilt', 2, 1, -2), ('tilt', 2, 2, 1), ('tilt', 3, 0, 1), ('tilt', 3, 1, -2), ('tilt', 3, 2, 1)],
    '000 001 010 011 100': [('shear', 2, 1, 1), ('tilt', 3, 0, -1), ('shear', 3, 2, 1), ('shear', 4, 0, -1)],
    '000 001 010 100 111': [('shear', 0, 0, 1), ('shear', 0, 2, -1), ('tilt', 1, 1, -1), ('tilt', 3, 1, 1), ('tilt', 4, 2, -1)],
    '000 001 010 101 110': [('shear', 0, 1, 1), ('shear', 1, 0, 1), ('shear', 1, 2, 1), ('shear', 4, 0, 1)],
    '000 001 010 011 100 101': [('shear', 2, 2, 1), ('shear', 3, 1, -1), ('shear', 5, 0, 1), ('shear', 5, 2, 1)],
    '000 001 010 011 100 111': [('shear', 2, 1, 1), ('shear', 3, 0, 1), ('shear', 3, 2, 1), ('shear', 4, 0, 1)],
    '000 001 010 101 110 111': [('shear', 0, 1, 1), ('shear', 1, 0, 1), ('shear', 1, 2, -1), ('shear', 5, 1, 1)],
    '000 001 010 011 100 101 110': [('shear', 2, 0, 1), ('shear', 2, 2, -1), ('shear', 3, 1, -1), ('shear', 5, 0, 1)],
}


# two of the three classes with k = 3 (not part of the proposition; the third class, 000 001 110, has no such direction)
CERTIFICATES_K3 = {
    '000 001 010': [('tilt', 0, 0, 1), ('tilt', 1, 1, -1), ('shear', 1, 2, 1), ('tilt', 2, 0, -1), ('shear', 2, 1, -1), ('tilt', 2, 2, 1)],
    '000 011 101': [('tilt', 0, 0, 2), ('tilt', 0, 1, -3), ('tilt', 0, 2, 2), ('tilt', 1, 0, 1), ('tilt', 1, 1, -1), ('tilt', 1, 2, 3),
                    ('tilt', 2, 0, 3), ('tilt', 2, 1, 2), ('tilt', 2, 2, -1)],
}


def kernel_basis(om):
    """the 5k kernel vectors: two rescalings per unit and, per unit and index, a tilt or a shear"""
    idx = set(om)
    out = []
    for r, o in enumerate(om):
        out.append(('scale', r, 0)); out.append(('scale', r, 1))
        for x in range(3):
            nb = tuple(v ^ (i == x) for i, v in enumerate(o))
            out.append(('shear' if nb in idx else 'tilt', r, x))
    return out


def flatness(oms, trials, rng):
    """for random integer vectors of the kernel: are the coefficients of t^2, ..., t^5 of the reduced expansion exactly zero?
    returns (all zero, number of trials with a negative coefficient of t^6)"""
    om = [tuple(int(ch) for ch in t) for t in oms.split()]
    k = len(om)
    x0 = plateau(om)
    H = hessian(x0, k)
    basis = kernel_basis(om)
    allzero = True; neg = 0
    for _ in range(trials):
        kappa = [Fr(0)] * (12 * k)
        for kind, r, x in basis:
            coef = rng.randint(-50, 50)
            if coef:
                kappa = [a + coef * b for a, b in zip(kappa, kernel_vector(om, kind, r, x))]
        if any(matvec(H, kappa)):
            return False, neg
        b2 = grad_coeff(curve(x0, [kappa]), k, 2)
        d2 = solve(H, [-v for v in b2])
        if d2 is None:
            return False, neg
        b3 = grad_coeff(curve(x0, [kappa, d2]), k, 3)
        d3 = solve(H, [-v for v in b3])
        if d3 is None:
            return False, neg
        p = loss_poly(curve(x0, [kappa, d2, d3]), k)
        allzero = allzero and not any(p[1:6])
        neg += p[6] < 0
    return allzero, neg


def expansion(oms, kappa_spec):
    """the curve and the polynomial p for a kernel vector given as a combination of tilts and shears (no other checks)"""
    om = [tuple(int(ch) for ch in t) for t in oms.split()]
    k = len(om); n = 12 * k
    x0 = plateau(om)
    H = _hess_cache.setdefault(oms, None) or hessian(x0, k)
    _hess_cache[oms] = H
    kappa = [Fr(0)] * n
    for kind, r, x, coef in kappa_spec:
        if coef:
            kappa = [a + coef * b for a, b in zip(kappa, kernel_vector(om, kind, r, x))]
    if any(matvec(H, kappa)):
        return None
    b2 = grad_coeff(curve(x0, [kappa]), k, 2)
    d2 = solve(H, [-v for v in b2])
    if d2 is None:
        return None
    b3 = grad_coeff(curve(x0, [kappa, d2]), k, 3)
    d3 = solve(H, [-v for v in b3])
    if d3 is None:
        return None
    return dict(p=loss_poly(curve(x0, [kappa, d2, d3]), k), kappa=kappa, d2=d2, d3=d3)


_hess_cache = {}


def check(oms, kappa_spec, verbose=True):
    om = [tuple(int(ch) for ch in t) for t in oms.split()]
    k = len(om); n = 12 * k
    x0 = plateau(om)
    P0 = curve(x0, [])
    L0 = loss_poly(P0, k)[0]
    g0 = grad_coeff(P0, k, 0)
    ok = (L0 == Fr(8 - k, 2)) and not any(g0)
    H = hessian(x0, k)
    psd, rank = psd_rank(H)
    ok = ok and psd and (n - rank == 5 * k)
    kappa = [Fr(0)] * n
    for kind, r, x, coef in kappa_spec:
        v = kernel_vector(om, kind, r, x)
        kappa = [a + coef * b for a, b in zip(kappa, v)]
    ok = ok and not any(matvec(H, kappa))
    b2 = grad_coeff(curve(x0, [kappa]), k, 2)
    d2 = solve(H, [-v for v in b2])
    if d2 is None:
        return False, None
    b3 = grad_coeff(curve(x0, [kappa, d2]), k, 3)
    d3 = solve(H, [-v for v in b3])
    if d3 is None:
        return False, None
    p = loss_poly(curve(x0, [kappa, d2, d3]), k)
    low = [c for c in p[1:6]]
    ok = ok and (p[0] == Fr(8 - k, 2)) and not any(low) and p[6] < 0 and p[7] == 0
    # the kernel is spanned by the 5k vectors of `kernel_basis` (two rescalings per unit; a tilt or a shear per unit and index)
    basis = [kernel_vector(om, kind, r, x) for kind, r, x in kernel_basis(om)]
    ok = ok and all(not any(matvec(H, v)) for v in basis) and rank_of(basis) == 5 * k
    nk = sum(v * v for v in kappa)
    info = dict(k=k, rank=rank, nullity=n - rank, c6=p[6], norm2=nk, d2=d2, d3=d3, kappa=kappa, p=p)
    if verbose:
        print('k=%d  {%s}: grad = 0, L = %s, Hessian PSD %s (rank %d, nullity %d); p(t) = %s t^6 %+.4g t^7 + ...; |kappa|^2 = %s; c6/|kappa|^6 = %.6f   %s'
              % (k, oms, L0, psd, rank, n - rank, p[6], float(p[7]) if len(p) > 7 else 0.0, nk, float(p[6]) / float(nk) ** 3, 'OK' if ok else 'FAILED'), flush=True)
    return ok, info


if __name__ == '__main__':
    allok = True
    covered = {}
    for oms, spec in CERTIFICATES.items():
        ok, info = check(oms, spec)
        allok = allok and ok
        om = [tuple(int(ch) for ch in t) for t in oms.split()]
        covered[canon(om)] = len(om)
    total = 0
    for k in (4, 5, 6, 7):
        orb = orbits(k)
        miss = [key for key in orb if key not in covered]
        total += sum(len(v) for v in orb.values())
        print('k=%d: %d classes, %d subsets; classes without a certificate: %d' % (k, len(orb), sum(len(v) for v in orb.values()), len(miss)))
        allok = allok and not miss
    print('subsets covered: %d' % total)
    # closed form on a three-parameter family for the class without edges: all a-tilts x; b-tilts y, y, z, z; c-tilts z, z, y, y
    oms = '000 011 101 110'
    fam_ok = True
    for x, y, z in itertools.product(range(-3, 4), repeat=3):
        if (x, y, z) == (0, 0, 0):
            continue
        spec = []
        for r in range(4):
            spec += [('tilt', r, 0, x), ('tilt', r, 1, y if r < 2 else z), ('tilt', r, 2, z if r < 2 else y)]
        info = expansion(oms, spec)
        fam_ok = fam_ok and info is not None and not any(info['p'][1:6]) and info['p'][6] == 32 * x * x * (y + z) ** 2 * (y * y + 6 * y * z + z * z)
    print('{%s}: coefficient of t^6 equals 32 x^2 (y+z)^2 (y^2 + 6yz + z^2) on the grid {-3..3}^3: %s' % (oms, fam_ok))
    allok = allok and fam_ok
    # the curve displayed in the paper for the plateau with seven terms (all but E11 (x) E11 (x) E11): entries are polynomials in t,
    # written as {degree: coefficient}; matrices as [[00, 01], [10, 11]]
    c = lambda *pairs: [Fr(dict(pairs).get(d, 0)) for d in range(4)]
    Z = c()
    disp = {  # unit: (A, B, C)
        '000': ([c((0, 1)), Z, Z, Z], [c((0, 1)), Z, Z, c((2, 1))], [c((0, 1)), Z, Z, Z]),
        '001': ([c((0, 1)), Z, Z, c((2, -1))], [Z, c((0, 1)), Z, c((1, 1))], [Z, Z, c((0, 1)), c((1, -1))]),
        '010': ([Z, c((0, 1)), Z, c((1, 1))], [Z, Z, c((0, 1)), c((1, -1))], [c((0, 1)), Z, Z, c((2, -1))]),
        '011': ([c((1, -1)), c((0, 1)), Z, c((3, 2))], [Z, Z, Z, c((0, 1))], [c((1, 1)), Z, c((0, 1)), Z]),
        '100': ([Z, Z, c((0, 1)), Z], [c((0, 1)), Z, Z, Z], [Z, c((0, 1)), Z, Z]),
        '101': ([c((1, 1)), Z, c((0, 1)), c((3, -1))], [Z, c((0, 1)), Z, Z], [Z, Z, Z, c((0, 1))]),
        '110': ([Z, Z, Z, c((0, 1))], [Z, Z, c((0, 1)), c((3, -1))], [c((1, -1)), c((0, 1)), Z, Z]),
    }
    names = list(disp)
    P = [disp[nm][slot][i] for slot in range(3) for nm in names for i in range(4)]
    p7 = loss_poly(P, 7)
    while p7 and p7[-1] == 0:
        p7.pop()
    ok7 = p7 == [Fr(1, 2), 0, 0, 0, 0, 0, Fr(-1), 0, Fr(13, 2)]
    print('displayed curve for k = 7: L = 1/2 - t^6 + (13/2) t^8 exactly: %s' % ok7)
    allok = allok and ok7
    print('--- k = 3 (two of the three classes):')
    for oms, spec in CERTIFICATES_K3.items():
        ok, info = check(oms, spec)
        allok = allok and ok
    import random
    rng = random.Random(0)
    ntr = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print('--- reduced expansion on the whole kernel (%d random integer kernel vectors per class, exact arithmetic):' % ntr)
    for oms in list(CERTIFICATES) + list(CERTIFICATES_K3) + ['000 001 110']:
        zero, neg = flatness(oms, ntr, rng)
        print('  {%s}: coefficients of t^2..t^5 all zero: %s; trials with negative t^6 coefficient: %d' % (oms, zero, neg), flush=True)
        allok = allok and zero
    print('ALL CHECKS PASSED' if allok else 'SOME CHECK FAILED')
    sys.exit(0 if allok else 1)

"""Numerical check of the lemma on the clock of one idle unit against a fixed residual (Appendix E.4).

z = (A, B, C), phi(z) = <R, A x B x C>, flow dz/dt = grad phi(z).  Claims: c = phi / |z|^3 does not decrease along the
flow, and if c(0) = c0 > 0 the time t_a at which |z| reaches a satisfies
    (sqrt(3) / |R|_sigma) (1/r - 1/a)  <=  t_a  <=  (1/r - 1/a) / (3 c0),      r = |z(0)|.
Tested for random residuals and random initial units, and for the residual of a plateau of the ladder (spectral norm 1)."""
import numpy as np
from scipy.integrate import solve_ivp

rng = np.random.default_rng(0)
d = 4


def spec_norm(R, tries=200):
    best = 0.0
    for _ in range(tries):
        a, b, c = (rng.normal(size=d) for _ in range(3))
        for _ in range(200):
            a = np.einsum('ijk,j,k->i', R, b, c); a /= np.linalg.norm(a)
            b = np.einsum('ijk,i,k->j', R, a, c); b /= np.linalg.norm(b)
            c = np.einsum('ijk,i,j->k', R, a, b); c /= np.linalg.norm(c)
        best = max(best, float(np.einsum('ijk,i,j,k->', R, a, b, c)))
    return best


def run(R, z0, a_target):
    def phi(z):
        A, B, C = z[:d], z[d:2 * d], z[2 * d:]
        return float(np.einsum('ijk,i,j,k->', R, A, B, C))
    def rhs(t, z):
        A, B, C = z[:d], z[d:2 * d], z[2 * d:]
        return np.concatenate([np.einsum('ijk,j,k->i', R, B, C), np.einsum('ijk,i,k->j', R, A, C), np.einsum('ijk,i,j->k', R, A, B)])
    ev = lambda t, z: np.linalg.norm(z) - a_target
    ev.terminal = True; ev.direction = 1
    r = np.linalg.norm(z0); c0 = phi(z0) / r ** 3
    sol = solve_ivp(rhs, [0, 2.0 / (3 * c0 * r)], z0, events=ev, rtol=1e-10, atol=1e-13, dense_output=True)
    ts = np.linspace(0, sol.t[-1], 400)
    cs = np.array([phi(sol.sol(t)) / np.linalg.norm(sol.sol(t)) ** 3 for t in ts])
    return sol.t_events[0][0] if len(sol.t_events[0]) else None, c0, r, float(np.min(np.diff(cs)))


ok = True
n = 0
# the tensor of 2x2 matrix multiplication minus three schoolbook terms: a plateau of the ladder (spectral norm exactly 1)
T = np.zeros((4, 4, 4))
for i in range(2):
    for j in range(2):
        for k in range(2):
            T[i * 2 + j, j * 2 + k, k * 2 + i] = 1.0
terms = [(i, j, k) for i in range(2) for j in range(2) for k in range(2)]
Rlad = T.copy()
for (i, j, k) in terms[:3]:
    Rlad[i * 2 + j, j * 2 + k, k * 2 + i] -= 1.0
cases = [('ladder residual, 5 terms missing', Rlad)] + [(f'random residual {q}', rng.normal(size=(d, d, d))) for q in range(4)]
for name, R in cases:
    s = spec_norm(R)
    worst_lo = np.inf; worst_hi = np.inf; mono = 0.0; m = 0
    while m < 40:
        z0 = 1e-2 * rng.normal(size=3 * d)
        A, B, C = z0[:d], z0[d:2 * d], z0[2 * d:]
        if np.einsum('ijk,i,j,k->', R, A, B, C) <= 0:
            continue
        a_t = 0.3
        t_a, c0, r, dmin = run(R, z0, a_t)
        assert t_a is not None
        lo = np.sqrt(3) / s * (1 / r - 1 / a_t); hi = (1 / r - 1 / a_t) / (3 * c0)
        worst_lo = min(worst_lo, t_a / lo); worst_hi = min(worst_hi, hi / t_a); mono = min(mono, dmin)
        ok &= (t_a >= lo * (1 - 1e-6)) and (t_a <= hi * (1 + 1e-6)) and (dmin > -1e-9)
        m += 1; n += 1
    print(f"{name}: spectral norm {s:.4f}; over 40 units: smallest t_a / lower bound {worst_lo:.3f}, smallest upper bound / t_a {worst_hi:.3f}, most negative step of c {mono:.1e}")
print('ALL CHECKS PASSED' if ok else 'FAILED', n)

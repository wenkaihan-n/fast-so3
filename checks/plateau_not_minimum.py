"""Exact (symbolic) check that the four-unit schoolbook plateau of 2x2 matrix multiplication is not a local minimum of the
four-unit loss.

Family: for s real, the four units
    u_i = e0 beta_i^T,   v_i = V_i,   w_i = gamma_i e0^T          (2x2 matrices, i = 1..4)
with (beta_i, gamma_i) = (p, p), (e0, e1), (e1, e0), (e1, e1), p = e0 + s e1, and V_i the basis dual to {beta_i gamma_i^T}:
    V_1 = E00,  V_2 = E01 - s E00,  V_3 = E10 - s E00,  V_4 = E11 - s^2 E00.
For every s these units sum to the same tensor S = sum_{b,c} E_0b (x) E_bc (x) E_c0 (the four schoolbook terms with a = e0),
so the loss is 2 for every s, and s = 0 is the plateau.  We verify symbolically that (i) the gradient of the loss vanishes for
every s, and (ii) the second derivative of the loss along an explicit direction d(s) is negative for small s != 0.
Then every neighbourhood of the plateau contains points with loss below 2."""
import sympy as sp

s = sp.symbols('s', real=True)
E = lambda i, j: sp.Matrix(2, 2, lambda a, b: 1 if (a, b) == (i, j) else 0)
e0 = sp.Matrix([1, 0]); e1 = sp.Matrix([0, 1]); p = e0 + s * e1
beta = [p, e0, e1, e1]; gam = [p, e1, e0, e1]
V = [E(0, 0), E(0, 1) - s * E(0, 0), E(1, 0) - s * E(0, 0), E(1, 1) - s ** 2 * E(0, 0)]
U = [e0 * b.T for b in beta]; W = [g * e0.T for g in gam]

# the tensor of 2x2 matrix multiplication: <T, A (x) B (x) C> = tr(ABC); T[(i,j),(k,l),(m,n)] = [j=k][l=m][n=i]
def Tentry(i, j, k, l, m, n):
    return 1 if (j == k and l == m and n == i) else 0


idx = [(i, j) for i in range(2) for j in range(2)]


def tensor(Us, Vs, Ws):
    out = {}
    for (i, j) in idx:
        for (k, l) in idx:
            for (m, n) in idx:
                out[(i, j, k, l, m, n)] = sum(Us[r][i, j] * Vs[r][k, l] * Ws[r][m, n] for r in range(len(Us)))
    return out


X = tensor(U, V, W)
R = {key: sp.simplify(Tentry(*key) - val) for key, val in X.items()}
loss = sp.simplify(sum(v ** 2 for v in R.values()) / 2)
print('loss along the family:', loss)

# (i) gradient: -<R, dU (x) V (x) W> etc. for every basis direction
maxg = 0
for r in range(4):
    for (a, b) in idx:
        gU = sp.simplify(sum(R[(a, b, k, l, m, n)] * V[r][k, l] * W[r][m, n] for (k, l) in idx for (m, n) in idx))
        gV = sp.simplify(sum(R[(i, j, a, b, m, n)] * U[r][i, j] * W[r][m, n] for (i, j) in idx for (m, n) in idx))
        gW = sp.simplify(sum(R[(i, j, k, l, a, b)] * U[r][i, j] * V[r][k, l] for (i, j) in idx for (k, l) in idx))
        assert gU == 0 and gV == 0 and gW == 0, (r, a, b, gU, gV, gW)
print('gradient: identically zero for every s')

# (ii) second derivative along d = (dU_i = e1 alpha_i^T, dV_i = 0, dW_i = c_i e1^T):
#      q = |sum_i dU_i (x) V_i (x) W_i + U_i (x) V_i (x) dW_i|^2 - 2 <R, sum_i dU_i (x) V_i (x) dW_i>
al = [sp.Matrix(sp.symbols(f'a{i}0 a{i}1')) for i in range(1, 5)]
cc = [sp.Matrix(sp.symbols(f'c{i}0 c{i}1')) for i in range(1, 5)]
dU = [e1 * a.T for a in al]; dW = [c * e1.T for c in cc]
X1 = tensor(dU, V, W); X1b = tensor(U, V, dW)
X2 = tensor(dU, V, dW)
q = sp.expand(sum((X1[k] + X1b[k]) ** 2 for k in X1) - 2 * sum(R[k] * X2[k] for k in X2))
vars_ = [x for a in al for x in a] + [x for c in cc for x in c]
A = sp.Matrix(16, 16, lambda i, j: sp.diff(q, vars_[i], vars_[j]) / 2)          # q = x' A x
# kernel of A at s = 0: spanned by k1 = (a_1[0] = c_1[0] = 1), k2 = (a_2[0] = c_2[1] = 1), k3 = (a_3[1] = c_3[0] = 1), k4 = (a_4[1] = c_4[1] = 1)
pos = {str(v): i for i, v in enumerate(vars_)}
pairs = [('a10', 'c10'), ('a20', 'c21'), ('a31', 'c30'), ('a41', 'c41')]
Kb = sp.zeros(16, 4); Cb = []
for j, (x, y_) in enumerate(pairs):
    Kb[pos[x], j] = 1; Kb[pos[y_], j] = 1
    v = sp.zeros(16, 1); v[pos[x]] = 1; v[pos[y_]] = -1; Cb.append(v)
for name, i in pos.items():
    if not any(name in pr for pr in pairs):
        v = sp.zeros(16, 1); v[i] = 1; Cb.append(v)
Cb = sp.Matrix.hstack(*Cb)                                   # 16 x 12 complement
AKK = Kb.T * A * Kb; AKC = Kb.T * A * Cb; ACC = Cb.T * A * Cb
Sred = sp.simplify(AKK - AKC * ACC.inv() * AKC.T)           # reduced form on the kernel: min over the complement
print('reduced 4x4 form on the kernel (series to s^8):')
sp.pprint(Sred.applyfunc(lambda x: sp.series(x, s, 0, 9).removeO()))
# try the directions kappa in a small set and report the reduced second derivative
best = None
for kap in ([0, 1, -1, 0], [0, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, -1], [1, 1, 1, 1], [1, -1, -1, 1], [0, 1, 0, 0], [0, 0, 1, 0]):
    kv = sp.Matrix(kap)
    val = sp.factor(sp.simplify((kv.T * Sred * kv)[0, 0]))
    ser = sp.series(val, s, 0, 11)
    print('kappa =', kap, ' reduced second derivative =', val, ' series:', ser)

# ---- explicit direction for kappa = k2 - k3 and a direct re-evaluation of the second derivative
kv = sp.Matrix([0, 1, -1, 0])
y = -(ACC.inv() * AKC.T) * kv
d = sp.simplify(Kb * kv + Cb * y)
den = sp.lcm([sp.fraction(sp.together(x))[1] for x in d])
dpoly = sp.simplify(d * den)
print('common denominator:', sp.factor(den))
for name, val in zip([str(v) for v in vars_], dpoly):
    print('  ', name, '=', sp.factor(val))
qd = sp.factor(sp.simplify(q.subs({v: val for v, val in zip(vars_, dpoly)})))
print('q(d(s)) with the polynomial direction =', qd)
print('norm^2 of the polynomial direction    =', sp.factor(sp.simplify((dpoly.T * dpoly)[0, 0])))

# ---- (iii) the full Hessian of the four-unit loss at the plateau theta(0) is positive semidefinite (exact rational LDL^T)
from fractions import Fraction
U0 = [u.subs(s, 0) for u in U]; V0 = [v.subs(s, 0) for v in V]; W0 = [w.subs(s, 0) for w in W]
names = []
syms = []
for r in range(4):
    for which in 'UVW':
        for (a, b) in idx:
            syms.append(sp.Symbol(f'{which}{r}{a}{b}'))
tsym = sp.Symbol('t')
dUf = [sp.Matrix(2, 2, lambda a, b: sp.Symbol(f'U{r}{a}{b}')) for r in range(4)]
dVf = [sp.Matrix(2, 2, lambda a, b: sp.Symbol(f'V{r}{a}{b}')) for r in range(4)]
dWf = [sp.Matrix(2, 2, lambda a, b: sp.Symbol(f'W{r}{a}{b}')) for r in range(4)]
R0 = {key: (1 if (key[1] == key[2] and key[3] == key[4] and key[5] == key[0]) else 0) - val for key, val in tensor(U0, V0, W0).items()}
X1f = {key: sum(dUf[r][key[0], key[1]] * V0[r][key[2], key[3]] * W0[r][key[4], key[5]] + U0[r][key[0], key[1]] * dVf[r][key[2], key[3]] * W0[r][key[4], key[5]]
                + U0[r][key[0], key[1]] * V0[r][key[2], key[3]] * dWf[r][key[4], key[5]] for r in range(4)) for key in R0}
X2f = {key: sum(dUf[r][key[0], key[1]] * dVf[r][key[2], key[3]] * W0[r][key[4], key[5]] + dUf[r][key[0], key[1]] * V0[r][key[2], key[3]] * dWf[r][key[4], key[5]]
                + U0[r][key[0], key[1]] * dVf[r][key[2], key[3]] * dWf[r][key[4], key[5]] for r in range(4)) for key in R0}
qfull = sp.expand(sum(v ** 2 for v in X1f.values()) - 2 * sum(R0[k] * X2f[k] for k in R0))
Hf = sp.Matrix(48, 48, lambda i, j: sp.diff(qfull, syms[i], syms[j]) / 2)
Mx = [[Fraction(int(Hf[i, j])) for j in range(48)] for i in range(48)]
psd = True; rank = 0
n_ = 48
for i in range(n_):                       # symmetric Gaussian elimination: the trailing block stays the Schur complement
    if Mx[i][i] < 0:
        psd = False; break
    if Mx[i][i] == 0:
        if any(Mx[i][j] != 0 for j in range(i + 1, n_)):
            psd = False; break
        continue
    rank += 1
    piv = Mx[i][i]
    for j in range(i + 1, n_):
        if Mx[j][i] != 0:
            f = Mx[j][i] / piv
            for k_ in range(i, n_):
                Mx[j][k_] -= f * Mx[i][k_]
print('full 48 x 48 Hessian of the four-unit loss at the plateau: integer entries, positive semidefinite (exact):', psd, ' rank', rank, ' nullity', 48 - rank)

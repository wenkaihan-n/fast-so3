# `fast-so3`: Exact Low-Multiplication $SO(3)$ Equivariant Operators & Bilinear Vacancy Catalysis

Official code and exact factor-matrix catalog for:

> **When Does Gradient Descent Find the Fastest Algorithm? Energy, Dynamics, and Catalysis**  
> **Wenkai Han** (Broad Institute of MIT and Harvard)

`fast-so3` provides **machine-precision exact bilinear decompositions** (zero approximation error: $\le 5\times 10^{-15}$ in `float64` against `e3nn.o3.wigner_3j`, refining to $< 10^{-54}$ in 60-digit exact $SU(2)$ arithmetic) for all $SO(3)$ Clebsch–Gordan couplings, shared-input multi-output layers, and MACE degree-2 ($\nu=2$) symmetric contractions up to angular momentum $l \le 4$, together with drop-in `torch.compile`-ready PyTorch modules and the full codebase for bilinear thermodynamics, saddle-plateau kinetics, and **vacancy catalysis** (Algorithm 1).

---

## Highlights: Exact Multiplication Savings ($l \le 4$, `e3nn` Real Basis)

| Equivariant Operator / Layer | Dense Pairs | Non-Zeros | Active Pairs | Minimal-Norm ($K$) | **`fast-so3` (Exact)** | Proved Lower Bound | Savings vs. Active Pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **17 single CG couplings** ($1 \le l_1 \le l_2 \le l_3 \le 4$) | 538 | 671 | 515 | 307 | **227** | 175 | **$-56\%$** |
| **Full equivariant layer $l \le 2$** ($0e\oplus 1o\oplus 2e$, 11 paths) | 81 | 83 | 71 | — | **45** *(sep. 53)* | 38 | **$-37\%$** |
| **Full equivariant layer $l \le 3$** (23 natural-parity paths) | 256 | 353 | 234 | — | **131** *(sep. 167)* | 104 | **$-44\%$** |
| **Full equivariant layer $l \le 4$** (42 natural-parity paths) | 625 | 1,158 | 595 | — | **315** *(sep. 427)* | 234 | **$-47\%$** *(−73% vs. nnz)* |
| **MACE $\nu=2$ contraction** ($0e\oplus 1o\oplus 2e \to 0e\oplus 1o\oplus 2e$) | 45 | 61 | 40 | — | **28** | 24 | **$-30\%$** |
| **MACE $\nu=2$ sub-blocks** ($l=2\to 0\oplus 2$ / $l=3\to 0\oplus 2$ / $l=3\to 0\oplus 2\oplus 4$ / $l=4\to 0\oplus 2\oplus 4$) | 15 / 28 / 28 / 45 | 17 / 31 / 70 / 100 | 14 / 24 / 27 / 43 | — | **9 / 10 / 17 / 22** | 7 / 6 / 15 / 15 | **$-36\%$ to $-58\%$** |

Five single Clebsch–Gordan paths match proved lower bounds, closing exact real tensor rank: $(1,1\to 1)=5$, $(1,1\to 2)=6$, $(1,2\to 2)=8$, $(1,3\to 3)=11$, and $(1,4\to 4)=14$ ($\operatorname{rank}(1,l\to l) = 3l+2$ for $l \le 4$). Four joint blocks likewise close exact rank: $(1,1\to 0\oplus 2)=6$, $(1,2\to 1\oplus 3)=10$, $(2,2\to 0\oplus 2\oplus 4)=15$, and $(1,3\to 2\oplus 4)=14$.

---

## Installation

```bash
git clone https://github.com/wenkaihan-n/fast-so3.git
cd fast-so3
pip install -e .
```

Dependencies: `numpy`, `scipy`, `torch>=2.1`, `e3nn>=0.5`, `mpmath`, `sympy`.

---

## Quickstart: PyTorch & `e3nn`-Compatible Modules

```python
import torch
from fast_so3 import (
    FastBilinearCG,
    FastChannelWiseConv,
    FastJointEquivariantLayer,
    FastMACESym2,
    load_cg_factors,
)

# 1. Raw certified factor matrices (U, V, W) in exact e3nn 0.6+ convention:
#    Reconstructs o3.wigner_3j(4, 4, 4) * sqrt(9) in 20 products (vs. 77 active pairs, 97 non-zeros)
U, V, W = load_cg_factors(4, 4, 4)  # shapes: (20, 9), (20, 9), (20, 9)

# 2. Single Clebsch-Gordan coupling module:
cg_444 = FastBilinearCG(4, 4, 4)
x, y = torch.randn(1024, 9), torch.randn(1024, 9)
out = cg_444(x, y)  # exact match to e3nn contraction using 20 scalar products

# 3. Node-amortized channel-wise SO(3) graph convolution ('uvu' in e3nn; NequIP / MACE):
conv = FastChannelWiseConv(lmax=4, channels=128)  # 427 products/ch/edge vs. 974 active pairs
# Compile for 1.6x-3.2x matched speedups on GH200 GPUs:
# conv = torch.compile(conv)

# 4. Joint multi-output equivariant layer (shares products across outputs of each (l1, l2)):
joint_layer = FastJointEquivariantLayer(lmax=4)   # 315 products vs. 595 distinct active pairs

# 5. MACE degree-2 (nu = 2) symmetric contraction with element-dependent weights:
mace_sym2 = FastMACESym2(block="nu2_l012", channels=128, num_elements=10)  # 28 products vs. 40 monomials
```

---

## Reproducing All Mathematical Proofs, 60-Digit Certificates & Experiments

### 1. Algebraic & 60-Digit Exact $SU(2)$ Verification (`checks/`)
```bash
# Float64 verification against e3nn + Koszul & slice-elimination rank lower bounds (~3s):
python checks/verify_all_so3.py

# Full 60-decimal-digit exact rational SU(2) Gauss-Newton certification (< 10^-52 across all operators):
python checks/verify_all_so3.py --mp60

# Analytical certificates for Theorem 1 (Strassen floor & L*=7.8542), Hurwitz H, Theorem 2 (Q8 vs. D4), and sharpness:
python checks/verify_theorems.py

# Exact rational-arithmetic proof of Proposition D.7 (sixth-order instability across all 13 cube-symmetry plateau classes):
python checks/plateau_curves.py

# Symbolic SymPy proof of strict second-order saddles along the 4-unit level-2 critical manifold:
python checks/plateau_not_minimum.py

# Numerical verification of two-sided O(1/r) idle-unit clock bounds (Lemma D.9):
python checks/idle_clock.py
```

### 2. Thermodynamics, Saddle-Plateau Kinetics & Vacancy Catalysis (`training/`)
```bash
# Small-initialization GD escapes to 7-product Strassen even under L=3 weight decay (kinetic control):
python training/train_bilinear.py --target mm2 --optimizer gd --sigma 1e-4 --gamma 1e-5 --seeds 8

# Adaptive training (Adam) stalls in the 8-product schoolbook local minimum even at L=12 where E_12(7) < 8:
python training/train_bilinear.py --target mm2 --optimizer adam --depth 12 --sigma 5e-2 --seeds 8

# Algorithm 1 (Vacancy Catalysis): crosses 8 -> 7 iff L > L* = 7.8542 (rejected at L=3, 7.8; accepted at L=7.9, 12):
python training/vacancy_catalysis.py --target mm2 --depths 3 7.8 7.9 12

# Cubic-norm continuation + damped Gauss-Newton search on SO(3) / MACE operators:
python training/search_so3.py --kind single --l1 1 --l2 2 --l3 2 --rank 8 --starts 4
```

### 3. GPU / CPU Layer & MACE Benchmarks (`benchmarks/`)
```bash
# Full GH200 / CUDA benchmark (N=4,096 nodes, E=131,072 edges, C=128 channels, torch.compile):
python benchmarks/bench_so3_layers.py --device cuda --nodes 4096 --channels 128 --reps 30

# Fast CPU numerical equivalence & timing smoke check against e3nn:
python benchmarks/bench_so3_layers.py --device cpu --nodes 64 --degree 8 --channels 16 --reps 3 --no-compile
```

---

## Repository Structure

```text
fast-so3/
├── fast_so3/                      # Importable PyTorch + e3nn-compatible package
│   ├── catalog.py                 # Factor loader & slot-permutation intertwiner in e3nn convention
│   └── modules.py                 # FastBilinearCG, FastChannelWiseConv, FastJointEquivariantLayer, FastMACESym2
├── algorithms/
│   ├── so3_e3nn_l_le_4.json       # Unified master catalog of all SO(3) (l <= 4) & MACE (nu = 2) factorizations
│   ├── so3_e3nn/                  # Per-operator JSON files (cg111..cg444, cgj_*, nu2_*, cg223_minamp)
│   └── bilinear_targets/          # Exact decompositions for matrix (<m,n,p>), algebra (C, H, O), and group (Q8, D4) targets
├── checks/                        # Self-contained 60-digit, rational-arithmetic, symbolic, and theorem verifiers
├── training/                      # Bilinear training, causal plateau interventions, vacancy catalysis, and continuation search
└── benchmarks/                    # Matched PyTorch / torch.compile / e3nn benchmark suite
```

---

## Citation

```bibtex
@article{han2026fastest,
  title   = {When Does Gradient Descent Find the Fastest Algorithm? {E}nergy, Dynamics, and Catalysis},
  author  = {Han, Wenkai},
  journal = {Preprint},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

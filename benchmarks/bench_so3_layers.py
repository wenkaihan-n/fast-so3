#!/usr/bin/env python3
"""Benchmark exact low-product SO(3) equivariant layers and MACE degree-2 contractions (Section 5 & Figure 4).

Compares:
  1. Channel-wise SO(3) graph convolutions (l <= 2, 3, 4) against matched active-pair baselines and e3nn
     (in eager PyTorch and torch.compile, forward and forward + backward).
  2. Joint multi-output equivariant layers (45, 131, 315 products vs. 71, 234, 595 distinct active pairs).
  3. MACE degree-2 (nu = 2) symmetric contractions (full 0e+1o+2e: 28 vs. 40 monomials, plus l in {2,3,4} sub-blocks).

Examples:
  # Quick CPU/CUDA numerical equivalence & timing smoke check:
  python benchmarks/bench_so3_layers.py --device cpu --nodes 128 --channels 32 --reps 5 --no-compile

  # Full GH200 / CUDA benchmark matching Figure 4 (4,096 nodes, degree 32, 128 channels, torch.compile):
  python benchmarks/bench_so3_layers.py --device cuda --nodes 4096 --channels 128 --reps 30
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import e3nn
from e3nn import o3

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fast_so3 import (  # noqa: E402
    FastChannelWiseConv,
    FastJointEquivariantLayer,
    FastMACESym2,
    natural_parity_paths,
)


class E3nnChannelWiseRef(torch.nn.Module):
    """Reference e3nn o3.TensorProduct ('uvu') + index_add_ graph convolution."""

    def __init__(self, lmax: int, channels: int, for_compile: bool = False):
        super().__init__()
        irreps_l = list(range(lmax + 1))
        paths = natural_parity_paths(lmax)
        ir_x = o3.Irreps(" + ".join(f"{channels}x{l}{'e' if l % 2 == 0 else 'o'}" for l in irreps_l))
        ir_sh = o3.Irreps(" + ".join(f"1x{l}{'e' if l % 2 == 0 else 'o'}" for l in irreps_l))
        ir_out = []
        instr = []
        for k_out, (a, b, c) in enumerate(paths):
            p_char = "e" if (a + b) % 2 == 0 else "o"
            ir_out.append((channels, o3.Irrep(f"{c}{p_char}")))
            instr.append((a, b, k_out, "uvu", True))

        if for_compile and hasattr(e3nn, "set_optimization_defaults"):
            prev = e3nn.get_optimization_defaults()
            e3nn.set_optimization_defaults(jit_script_fx=False)
            try:
                self.tp = o3.TensorProduct(ir_x, ir_sh, o3.Irreps(ir_out), instr, internal_weights=False, shared_weights=False)
            finally:
                e3nn.set_optimization_defaults(**prev)
        else:
            self.tp = o3.TensorProduct(ir_x, ir_sh, o3.Irreps(ir_out), instr, internal_weights=False, shared_weights=False)

    def forward(self, x_flat: torch.Tensor, edge_sh: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, w_flat: torch.Tensor, n_nodes: int):
        msg = self.tp(x_flat[src], edge_sh, w_flat)
        out = torch.zeros(n_nodes, msg.shape[1], device=x_flat.device, dtype=x_flat.dtype)
        out.index_add_(0, dst, msg)
        return out


def time_call(fn, warmup: int = 5, reps: int = 30, device: str = "cpu") -> float:
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lmax", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--nodes", type=int, default=4096)
    ap.add_argument("--degree", type=int, default=32)
    ap.add_argument("--sym-nodes", type=int, default=32768)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    dev = args.device
    N, E, C = args.nodes, args.nodes * args.degree, args.channels
    g = torch.Generator().manual_seed(0)
    src = torch.randint(0, N, (E,), generator=g).to(dev)
    dst = torch.randint(0, N, (E,), generator=g).to(dev)

    print(f"=== 1. Channel-Wise SO(3) Graph Convolution (N={N}, E={E}, C={C}, device={dev}) ===")
    for lmax in args.lmax:
        mod_pairs = FastChannelWiseConv(lmax=lmax, channels=C, baseline_pairs=True).to(dev)
        mod_ours = FastChannelWiseConv(lmax=lmax, channels=C, baseline_pairs=False).to(dev)
        mod_e3nn = E3nnChannelWiseRef(lmax=lmax, channels=C, for_compile=not args.no_compile).to(dev)

        x = torch.randn(N, C, mod_ours.dim_in, device=dev)
        sh = torch.randn(E, mod_ours.dim_sh, device=dev)
        w = torch.randn(E, C, mod_ours.num_paths, device=dev)

        # Convert (N, C, dim_in) -> e3nn 'mul_ir' flat layout [N, sum_l C*(2l+1)] to verify exact match against e3nn
        x_blocks = []
        off = 0
        for l in range(lmax + 1):
            dl = 2 * l + 1
            x_blocks.append(x[:, :, off : off + dl].reshape(N, C * dl))
            off += dl
        x_e3nn = torch.cat(x_blocks, dim=1)
        w_e3nn = w.transpose(1, 2).reshape(E, C * mod_ours.num_paths)

        with torch.no_grad():
            y_pairs = mod_pairs(x, sh, src, dst, w, N)
            y_ours = mod_ours(x, sh, src, dst, w, N)
            y_e3nn_flat = mod_e3nn(x_e3nn, sh, src, dst, w_e3nn, N)
            # Reshape y_ours blocks to e3nn 'mul_ir' layout
            y_ours_blocks = []
            off_o = 0
            for _, _, c in mod_ours.paths:
                dc = 2 * c + 1
                y_ours_blocks.append(y_ours[:, :, off_o : off_o + dc].reshape(N, C * dc))
                off_o += dc
            y_ours_flat = torch.cat(y_ours_blocks, dim=1)
            err_pairs = float(((y_ours - y_pairs).abs().max() / y_pairs.abs().max()).item())
            err_e3nn = float(((y_ours_flat - y_e3nn_flat).abs().max() / y_e3nn_flat.abs().max()).item())
            assert err_pairs < 1e-5 and err_e3nn < 1e-5, (lmax, err_pairs, err_e3nn)

        fn_e = torch.compile(mod_e3nn) if not args.no_compile else mod_e3nn
        fn_p = torch.compile(mod_pairs) if not args.no_compile else mod_pairs
        fn_o = torch.compile(mod_ours) if not args.no_compile else mod_ours
        t_e = time_call(lambda: fn_e(x_e3nn, sh, src, dst, w_e3nn, N), warmup=args.warmup, reps=args.reps, device=dev)
        t_p = time_call(lambda: fn_p(x, sh, src, dst, w, N), warmup=args.warmup, reps=args.reps, device=dev)
        t_o = time_call(lambda: fn_o(x, sh, src, dst, w, N), warmup=args.warmup, reps=args.reps, device=dev)

        def run_fb(fn_call, *tensors):
            for t in tensors:
                t.grad = None
            out = fn_call()
            out.sum().backward()

        xe_g = x_e3nn.detach().clone().requires_grad_(True)
        we_g = w_e3nn.detach().clone().requires_grad_(True)
        x_g = x.detach().clone().requires_grad_(True)
        w_g = w.detach().clone().requires_grad_(True)
        t_e_fb = time_call(lambda: run_fb(lambda: fn_e(xe_g, sh, src, dst, we_g, N), xe_g, we_g), warmup=args.warmup, reps=args.reps, device=dev)
        t_p_fb = time_call(lambda: run_fb(lambda: fn_p(x_g, sh, src, dst, w_g, N), x_g, w_g), warmup=args.warmup, reps=args.reps, device=dev)
        t_o_fb = time_call(lambda: run_fb(lambda: fn_o(x_g, sh, src, dst, w_g, N), x_g, w_g), warmup=args.warmup, reps=args.reps, device=dev)
        print(
            f"  l <= {lmax} ({mod_ours.num_paths:2d} paths): products {mod_pairs.num_products:3d} -> {mod_ours.num_products:3d} | rel_err vs e3nn={err_e3nn:.1e}\n"
            f"    fwd     : e3nn={t_e:7.2f} ms, pairs={t_p:7.2f} ms, ours={t_o:7.2f} ms ({t_p/t_o:.2f}x vs pairs, {t_e/t_o:.2f}x vs e3nn)\n"
            f"    fwd+bwd : e3nn={t_e_fb:7.2f} ms, pairs={t_p_fb:7.2f} ms, ours={t_o_fb:7.2f} ms ({t_p_fb/t_o_fb:.2f}x vs pairs, {t_e_fb/t_o_fb:.2f}x vs e3nn)"
        )

    print(f"\n=== 2. Joint Multi-Output Equivariant Layers (N={N}, E={E}, C={C}, device={dev}) ===")
    for lmax in args.lmax:
        jp = FastJointEquivariantLayer(lmax=lmax, baseline_pairs=True).to(dev)
        jo = FastJointEquivariantLayer(lmax=lmax, baseline_pairs=False).to(dev)
        x = torch.randn(N, C, jo.dim_in, device=dev)
        sh = torch.randn(E, jo.dim_in, device=dev)
        with torch.no_grad():
            yp, yo = jp(x, sh, src, dst, N), jo(x, sh, src, dst, N)
            err = float(((yo - yp).abs().max() / yp.abs().max()).item())
            assert err < 1e-5
        print(f"  joint layer l <= {lmax}: distinct pairs {jp.num_products:3d} -> ours {jo.num_products:3d} (-{100*(1-jo.num_products/jp.num_products):.0f}%) | rel_err={err:.1e} [OK]")

    Ns = min(args.sym_nodes, 2048) if dev == "cpu" else args.sym_nodes
    print(f"\n=== 3. MACE Degree-2 (nu = 2) Symmetric Contractions (N={Ns}, C={C}, device={dev}) ===")
    for blk in ("nu2_l012", "nu2_l2_02", "nu2_l3_02", "nu2_l3_024", "nu2_l4_024"):
        mp_mod = FastMACESym2(block=blk, channels=C, baseline_monomials=True).to(dev)
        mo_mod = FastMACESym2(block=blk, channels=C, baseline_monomials=False).to(dev)
        xs = torch.randn(Ns, C, mo_mod.dim_in, device=dev)
        el = torch.randint(0, 10, (Ns,), device=dev)
        with torch.no_grad():
            yp, yo = mp_mod(xs, el), mo_mod(xs, el)
            err = float(((yo - yp).abs().max() / yp.abs().max()).item())
            assert err < 1e-5, (blk, err)
        fn_mp = torch.compile(mp_mod) if not args.no_compile else mp_mod
        fn_mo = torch.compile(mo_mod) if not args.no_compile else mo_mod
        tp = time_call(lambda: fn_mp(xs, el), warmup=args.warmup, reps=args.reps, device=dev)
        to = time_call(lambda: fn_mo(xs, el), warmup=args.warmup, reps=args.reps, device=dev)
        print(
            f"  {blk:12s}: monomials {mp_mod.num_products:2d} -> ours {mo_mod.num_products:2d} | "
            f"rel_err={err:.1e} | fwd mono={tp:6.2f} ms, ours={to:6.2f} ms ({tp/to:.2f}x)"
        )


if __name__ == "__main__":
    main()

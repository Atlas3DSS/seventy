"""The exact GGUF products (csrc/gguf_gemv.cu) against FP64 products of the CPU-dequantized weights: gguf_gemv on
dense rows and on expert plans, the fused gate, up and SwiGLU (gguf_gemv_swiglu), and the prefill expert GEMM
(gguf_moe_gemm) in each of its input and output orders; the Q4_K, Q5_K and Q6_K tiles (gguf_tile_k) on their
kernel and, bit for bit as the GGUF rows, on the others; the planar repacks (gguf_planar, gguf_unplanar) and the Q8_0
and K-quant tiles (gguf_tile, gguf_untile, gguf_select, gguf_untile_k) round-trip."""

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
EXACT = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_0", "MXFP4"]
PLANAR = ["Q6_K", "Q8_0", "IQ4_NL", "Q2_0"]
TILED = ["Q4_K", "Q5_K", "Q6_K"]
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")]


def random_blocks(kind: str, count: int, seed: int) -> np.ndarray:
    """count random blocks of kind with small finite scales (as tests/test_gguf.py)."""
    from test_gguf import random_blocks as blocks

    return blocks(kind, count, seed)


def weights(kind: str, planar: bool, experts: int, n: int, k: int, seed: int):
    """Random GGUF weights [experts, n, k] on the GPU in the kernel's layout (planar: repacked), the kind the kernel
    takes, and the FP64 dequantized weights."""
    from seventy.ops import kernels

    values, _ = gguf.BLOCKS[kind]
    blocks = random_blocks(kind, experts * n * (k // values), seed).reshape(experts, n, -1)
    dense = torch.from_numpy(gguf.dequantize(blocks.reshape(experts * n, -1), kind).astype(np.float64))
    w = torch.from_numpy(blocks).cuda()
    if planar:
        return kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind], dense.reshape(experts, n, k)
    return w, kind, dense.reshape(experts, n, k)


def k_for(kind: str) -> int:
    """A row length with a partial 256-value step for the 32-value types (the tail path), else 512."""
    return 320 if gguf.BLOCKS[kind][0] == 32 else 512


def close(got: torch.Tensor, want: torch.Tensor, rtol: float = 2e-5):
    torch.testing.assert_close(got.double().cpu(), want, rtol=rtol, atol=rtol * float(want.abs().max()))


@pytest.mark.parametrize("cols", [1, 8, 20, 29])
def test_dense_rows_match_fp64(cols):
    from seventy.ops import kernels

    for kind, planar in [(k, False) for k in EXACT] + [(k, True) for k in PLANAR]:
        n, k = 70, k_for(kind)
        w, wk, dense = weights(kind, planar, 1, n, k, cols + len(kind))
        g = torch.Generator().manual_seed(cols)
        x = (torch.randn(cols, k, generator=g) * 0.3).half()
        out = torch.zeros(cols, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x.cuda(), w[0], wk, k, out)
        close(out, x.double() @ dense[0].T)


@pytest.mark.parametrize("tokens", [1, 5])
def test_expert_plan_and_fused_swiglu_match_fp64(tokens):
    from seventy.ops import kernels

    for kind, planar in [(k, False) for k in EXACT] + [(k, True) for k in PLANAR]:
        experts, n, top = 6, 96, 2
        k = k_for(kind)
        w, wk, dense = weights(kind, planar, experts, n, k, tokens + len(kind))
        u, _, udense = weights(kind, planar, experts, n, k, 7 * tokens + len(kind))
        g = torch.Generator().manual_seed(tokens)
        x = (torch.randn(tokens, k, generator=g) * 0.3).half()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        pw = torch.rand(tokens * top, generator=g)
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x.cuda(), w, wk, k, y, plan, row_div=top, pair_weight=pw.cuda())
        pairs = ids.reshape(-1).tolist()
        gate = torch.stack([dense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        close(y, gate * pw.double()[:, None])
        up = torch.stack([udense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        f = min(1.0, (3e4 / float(gate.abs().max() * up.abs().max())) ** 0.5)
        xs = (x.double() * f).half()
        gate = torch.stack([dense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
        up = torch.stack([udense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
        h = torch.zeros(tokens * top, n, dtype=torch.float16, device="cuda")
        kernels.gguf_gemv_swiglu(xs.cuda(), w, u, wk, k, h, plan, row_div=top)
        g16, u16 = gate.half().double(), up.half().double()
        close(h, g16 / (1 + torch.exp(-g16)) * u16, rtol=2e-3)


@pytest.mark.parametrize("tokens,experts", [(90, 6), (200, 3)])
def test_prefill_gemm_matches_fp64(tokens, experts):
    """Slots of up to 64 pairs (full, more than 32 and at most 32 pairs), 160 rows (a partial block of 128), FP32 out
    with pair weights by pair or in plan order (x in plan order too), and FP16 out in plan order."""
    from seventy.ops import kernels

    for kind, planar in [(k, False) for k in EXACT] + [(k, True) for k in PLANAR]:
        n, top = 160, 2
        k = k_for(kind)
        w, wk, dense = weights(kind, planar, experts, n, k, tokens + len(kind))
        g = torch.Generator().manual_seed(tokens)
        x = (torch.randn(tokens, k, generator=g) * 0.3).half()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        pw = torch.rand(tokens * top, generator=g)
        plan, _, _ = kernels.moe_plan_large(ids.reshape(-1).cuda(), 0, experts, 64)
        pairs = ids.reshape(-1).tolist()
        want = torch.stack([dense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        order = plan[0].cpu().long()
        y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_moe_gemm(x.cuda(), w, wk, k, y, plan, row_div=top, pair_weight=pw.cuda())
        close(y, want * pw.double()[:, None])
        h = torch.zeros(tokens * top, n, dtype=torch.float16, device="cuda")
        kernels.gguf_moe_gemm(x.cuda(), w, wk, k, h, plan, row_div=top, compact=2)
        close(h, want[order], rtol=2e-3)
        xp = x[order // top].cuda()
        kernels.gguf_moe_gemm(xp, w, wk, k, y, plan, pair_weight=pw.cuda(), compact=3)
        close(y, want[order] * pw.double()[order][:, None])


def test_planar_repack_round_trips():
    from seventy.ops import kernels

    for kind in PLANAR:
        k = k_for(kind) * 2
        blocks = torch.from_numpy(random_blocks(kind, 2 * 3 * (k // gguf.BLOCKS[kind][0]), 3)).reshape(2, 3, -1).cuda()
        back, base = kernels.gguf_unplanar(kernels.gguf_planar(blocks, kind), kernels.GGUF_PLANAR[kind], k)
        assert base == kind
        assert torch.equal(back, blocks)


def test_linear_rows_past_one_launch_match_single_rows():
    """A GGUF Linear with 40 or 100 rows (a verify step of several sequences: GGUF_ROWS rows per launch) gives each
    row bit for bit what that row gives alone, and the FP64 product of the dequantized weight."""
    from seventy.model.layers import Linear

    from seventy.ops import kernels

    for kind in ("Q8_0", "Q8_0T", "Q4_K"):
        n, k = 96, 512
        w, wk, dense = weights("Q8_0" if kind == "Q8_0T" else kind, False, 1, n, k, 7)
        lin = Linear.from_gguf(kernels.gguf_tile(w[0], k) if kind == "Q8_0T" else w[0], kind, k)
        g = torch.Generator().manual_seed(3)
        for rows in (40, 100):
            x = (torch.randn(rows, k, generator=g) * 0.3).half().cuda()
            y = lin(x)
            alone = torch.cat([lin(x[i : i + 1]) for i in range(rows)])
            assert torch.equal(y, alone), (kind, rows)
            close(y.float(), x.double().cpu() @ dense[0].T, rtol=2e-3)


@pytest.mark.parametrize("n,k", [(96, 320), (64, 64), (2048, 512), (256, 8192)])
def test_q8_0_tiles_match_fp64_in_any_rows(n, k):
    """Dense Q8_0 in tiles (Q8_0T): the FP64 product of the dequantized weight for 32 rows, and each row bit for bit
    the same alone and in 2 to 31 rows (the staged kernel up to 6 rows, the other above; k 8192 does not fit the
    staged kernel); an FP16 output is the FP32 output rounded."""
    from seventy.ops import kernels

    w, _, dense = weights("Q8_0", False, 1, n, k, n + k)
    t = kernels.gguf_tile(w[0], k)
    g = torch.Generator().manual_seed(k)
    x = (torch.randn(32, k, generator=g) * 0.3).half().cuda()
    full = torch.zeros(32, n, dtype=torch.float32, device="cuda")
    kernels.gguf_gemv(x, t, "Q8_0T", k, full)
    close(full, x.double().cpu() @ dense[0].T)
    for rows in (1, 2, 5, 6, 7, 8, 9, 16, 17, 31):
        part = torch.zeros(rows, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[:rows], t, "Q8_0T", k, part)
        assert torch.equal(part, full[:rows]), rows
        alone = torch.zeros(1, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[rows - 1 : rows], t, "Q8_0T", k, alone)
        assert torch.equal(alone[0], full[rows - 1]), rows
    half = torch.zeros(5, n, dtype=torch.float16, device="cuda")
    kernels.gguf_gemv(x[:5], t, "Q8_0T", k, half)
    assert torch.equal(half, full[:5].half())


def test_q8_0_tiles_round_trip():
    """gguf_untile undoes gguf_tile, gguf_select takes rows in any order (several parts), and gguf_dequant reads the
    tiles as the Q8_0 rows."""
    from seventy.ops import kernels

    n, k = 160, 192
    w, _, _ = weights("Q8_0", False, 1, n, k, 5)
    t = kernels.gguf_tile(w[0], k)
    assert t.shape == w[0].shape
    assert torch.equal(kernels.gguf_untile(t, k), w[0])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(1)).cuda()
    assert torch.equal(kernels.gguf_untile(t, k, order[:40]), w[0][order[:40]])
    old = kernels.GGUF_SELECT_ROWS
    try:
        kernels.GGUF_SELECT_ROWS = 64
        picked = kernels.gguf_select(t, "Q8_0T", k, order)
    finally:
        kernels.GGUF_SELECT_ROWS = old
    assert torch.equal(picked, kernels.gguf_tile(w[0][order], k))
    assert torch.equal(kernels.gguf_dequant(t, "Q8_0T", k), kernels.gguf_dequant(w[0], "Q8_0", k))


@pytest.mark.parametrize("k", [256, 512, 1024, 2048])
@pytest.mark.parametrize("tokens", [1, 5])
def test_expert_tiles_match_fp64(tokens, k):
    """Q4_K, Q5_K and Q6_K experts in 32-row tiles (GGUF_TILED) on gguf_kt_kernel, with 1 to 8 steps per row (1
    to 4 splits) and 96 rows (a partial block): a plan's products with pair weights and the fused gate, up and SwiGLU
    match the FP64 products of the dequantized weights, the same from a pointer table, and each pair bit for bit the
    same as in a step of one token."""
    from seventy.ops import kernels

    for kind in TILED:
        experts, n, top = 6, 96, 2
        w, _, dense = weights(kind, False, experts, n, k, tokens + k + len(kind))
        u, _, udense = weights(kind, False, experts, n, k, 7 * tokens + k + len(kind))
        tk = kernels.GGUF_TILED[kind]
        tw, tu = kernels.gguf_tile_k(w, kind), kernels.gguf_tile_k(u, kind)
        g = torch.Generator().manual_seed(tokens + k)
        x = (torch.randn(tokens, k, generator=g) * 0.3).half()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        one = kernels.moe_plan(ids[:1].reshape(-1).cuda(), 0, experts, 8)
        pairs = ids.reshape(-1).tolist()
        y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x.cuda(), tw, tk, k, y, plan, row_div=top, pair_weight=pw)
        gate = torch.stack([dense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        close(y, gate * pw.double().cpu()[:, None])
        ptrs = torch.tensor([tw[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
        yp = torch.zeros_like(y)
        kernels.gguf_gemv(x.cuda(), tw, tk, k, yp, plan, row_div=top, pair_weight=pw, ptrs=ptrs)
        assert torch.equal(yp, y), kind
        y1 = torch.zeros(top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[:1].cuda(), tw, tk, k, y1, one, row_div=top, pair_weight=pw[:top])
        assert torch.equal(y1, y[:top]), kind
        up = torch.stack([udense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        f = min(1.0, (3e4 / float(gate.abs().max() * up.abs().max())) ** 0.5)
        xs = (x.double() * f).half()
        gate = torch.stack([dense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
        up = torch.stack([udense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
        h = torch.zeros(tokens * top, n, dtype=torch.float16, device="cuda")
        kernels.gguf_gemv_swiglu(xs.cuda(), tw, tu, tk, k, h, plan, row_div=top)
        g16, u16 = gate.half().double(), up.half().double()
        close(h, g16 / (1 + torch.exp(-g16)) * u16, rtol=2e-3)
        uptrs = torch.tensor([tu[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
        hp = torch.zeros_like(h)
        kernels.gguf_gemv_swiglu(xs.cuda(), tw, tu, tk, k, hp, plan, row_div=top, gate_ptrs=ptrs, up_ptrs=uptrs)
        assert torch.equal(hp, h), kind
        h1 = torch.zeros(top, n, dtype=torch.float16, device="cuda")
        kernels.gguf_gemv_swiglu(xs[:1].cuda(), tw, tu, tk, k, h1, one, row_div=top)
        assert torch.equal(h1, h[:top]), kind


def test_expert_tiles_in_the_other_kernels():
    """The prefill expert GEMM reads the tiles (GGUF_TILED) bit for bit as the GGUF rows;
    gguf_untile_k undoes gguf_tile_k, and gguf_dequant reads the tiles."""
    from seventy.ops import kernels

    for kind in TILED:
        experts, n, k, top, tokens = 3, 160, 512, 2, 40
        w, _, _ = weights(kind, False, experts, n, k, 11 + len(kind))
        tk = kernels.GGUF_TILED[kind]
        tw = kernels.gguf_tile_k(w, kind)
        back, base = kernels.gguf_untile_k(tw, tk)
        assert base == kind and torch.equal(back, w)
        assert torch.equal(kernels.gguf_dequant(tw[1], tk, k), kernels.gguf_dequant(w[1], kind, k))
        g = torch.Generator().manual_seed(len(kind))
        x = (torch.randn(tokens, k, generator=g) * 0.3).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().reshape(-1).cuda()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan, _, _ = kernels.moe_plan_large(ids, 0, experts, 64)
        a, b = (torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda") for _ in range(2))
        kernels.gguf_moe_gemm(x, w, kind, k, a, plan, row_div=top, pair_weight=pw)
        kernels.gguf_moe_gemm(x, tw, tk, k, b, plan, row_div=top, pair_weight=pw)
        assert torch.equal(a, b), kind


@pytest.mark.parametrize("k", [256, 1024, 2048])
def test_dense_tiles_match_fp64(k):
    """Dense Q4_K, Q5_K and Q6_K weights in 32-row tiles on gguf_kt_kernel without a plan (1 to 32 rows of x,
    8 per slot): FP16 and FP32 outputs (the column slice of a wider output) match the FP64 products, and each row of x
    gives the same sums alone as in any number of rows."""
    from seventy.ops import kernels

    for kind in TILED:
        n = 96
        w, _, dense = weights(kind, False, 1, n, k, k + len(kind))
        tw, tk = kernels.gguf_tile_k(w[0], kind), kernels.GGUF_TILED[kind]
        g = torch.Generator().manual_seed(k)
        x = (torch.randn(32, k, generator=g) * 0.3).half().cuda()
        want = x.double().cpu() @ dense[0].T
        alone = torch.zeros(1, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[5:6], tw, tk, k, alone)
        for m in (1, 5, 8, 13, 32):
            wide = torch.zeros(m, n + 40, dtype=torch.float32, device="cuda")
            kernels.gguf_gemv(x[:m], tw, tk, k, wide[:, 20 : 20 + n])
            close(wide[:, 20 : 20 + n], want[:m])
            assert bool((wide[:, :20] == 0).all()) and bool((wide[:, 20 + n :] == 0).all())
            if m > 5:
                assert torch.equal(wide[5:6, 20 : 20 + n], alone), (kind, m)
            h = torch.zeros(m, n, dtype=torch.float16, device="cuda")
            kernels.gguf_gemv(x[:m], tw, tk, k, h)
            close(h, want[:m].half().double(), rtol=1e-3)


def test_dense_tiles_untile_select_and_dequant_on_the_gpu():
    """gguf_untile_k_gpu gives the GGUF rows of the tiles (as gguf_untile_k), gguf_dequant reads the tiles, and
    gguf_select of tiles gives the tiles of the selected rows."""
    from seventy.ops import kernels

    for kind in TILED:
        n, k = 128, 1024
        w, _, _ = weights(kind, False, 1, n, k, 3 + len(kind))
        tw, tk = kernels.gguf_tile_k(w[0], kind), kernels.GGUF_TILED[kind]
        back, base = kernels.gguf_untile_k_gpu(tw, tk, k)
        assert base == kind and torch.equal(back, w[0])
        assert torch.equal(kernels.gguf_dequant(tw, tk, k), kernels.gguf_dequant(w[0], kind, k))
        index = torch.randperm(n, generator=torch.Generator().manual_seed(1))[:64].cuda()
        assert torch.equal(kernels.gguf_select(tw, tk, k, index), kernels.gguf_tile_k(w[0][index], kind))

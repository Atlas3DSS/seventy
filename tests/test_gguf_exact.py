"""The exact GGUF products (csrc/gguf_gemv.cu) against FP64 products of the CPU-dequantized weights: gguf_gemv on
dense rows and on expert plans, the fused gate, up and SwiGLU (gguf_gemv_swiglu), and the prefill expert GEMM
(gguf_moe_gemm) in each of its input and output orders; the planar repacks (gguf_planar, gguf_unplanar) and the Q8_0
tiles (gguf_tile, gguf_untile, gguf_select) round-trip."""

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
EXACT = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_0", "MXFP4"]
PLANAR = ["Q6_K", "Q8_0", "IQ4_NL", "Q2_0"]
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


@pytest.mark.parametrize("cols", [1, 8])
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

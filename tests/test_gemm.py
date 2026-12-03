import pytest
import torch

from seventy import nvfp4
from seventy.ops import kernels

pytestmark = pytest.mark.gpu


def make_parts(rows, k, seed):
    torch.manual_seed(seed)
    return [nvfp4.quantize(torch.randn(r, k) * (0.02 * (i + 1))) for i, r in enumerate(rows)]


def reference(x, parts):
    dense = torch.cat([nvfp4.dequantize(p, torch.float32) for p in parts])
    return x.float().cpu() @ dense.T


@pytest.mark.parametrize("m", [1, 13, 64])
@pytest.mark.parametrize("rows, k", [([40, 30], 1536), ([12, 12], 5120)])
def test_gemm_matches_reference(m, rows, k):
    parts = make_parts(rows, k, seed=m * 7 + k)
    w = nvfp4.pack_for_gemm([p.to("cuda") for p in parts])
    x = (torch.randn(m, k) * 2).half()
    out = kernels.nvfp4_gemm(x.cuda(), w).float().cpu()
    ref = reference(x, parts)
    err = (out - ref).abs().max().item()
    assert err <= 2e-3 * ref.abs().max().item() + 1e-3, err


@pytest.mark.parametrize("splits", [1, 80])
def test_splits_agree(splits):
    parts = make_parts([200], 1024, seed=11)
    w = nvfp4.pack_for_gemm([parts[0].to("cuda")])
    x = torch.randn(9, 1024).half().cuda()
    base = kernels.nvfp4_gemm(x, w, splits=1)
    torch.testing.assert_close(kernels.nvfp4_gemm(x, w, splits=splits), base, rtol=2e-3, atol=2e-3)


def test_model_shape_from_checkpoint(model_path):
    from seventy.checkpoint import Checkpoint

    with Checkpoint(model_path) as ckpt:
        p = "model.language_model.layers.0.mlp"
        parts = [ckpt.nvfp4_part(f"{p}.gate_proj", rows=(0, 4352)), ckpt.nvfp4_part(f"{p}.up_proj", rows=(0, 4352))]
    w = nvfp4.pack_for_gemm([q.to("cuda") for q in parts])
    torch.manual_seed(0)
    x = torch.randn(16, 5120).half()
    out = kernels.nvfp4_gemm(x.cuda(), w).float().cpu()
    ref = reference(x, parts)
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 1e-3, rel


def test_dequantize_from_gemm_layout():
    parts = make_parts([40, 30], 1536, seed=5)
    w = nvfp4.pack_for_gemm([p.to("cuda") for p in parts], block_rows=32)
    dense = kernels.nvfp4_gemm_dequantize(w).cpu()
    ref = torch.cat([nvfp4.dequantize(p, torch.float32) for p in parts]).half()
    diff = (dense.float() - ref.float()).abs()
    assert (diff <= ref.float().abs() * 1e-3 + 1e-7).all()


def test_pack_blocks_agree():
    parts = make_parts([100, 60], 128, seed=6)
    a = nvfp4.pack_for_gemm([p.to("cuda") for p in parts], block_rows=32)
    b = nvfp4.pack_for_gemm([p.to("cuda") for p in parts], block_rows=4096)
    assert torch.equal(a.wpk, b.wpk) and torch.equal(a.wsc, b.wsc) and torch.equal(a.alpha, b.alpha)


@pytest.mark.parametrize("m", [1, 56])
@pytest.mark.parametrize("n, k", [(100, 64), (5120, 1024)])
def test_dense_gemm_matches_reference(m, n, k):
    torch.manual_seed(m + n + k)
    w = (torch.randn(n, k) * 0.05).half()
    x = torch.randn(m, k).half()
    packed = kernels.DenseWeight(w.cuda())
    ref = x.float() @ w.float().T
    out = kernels.dense_gemm(x.cuda(), packed).cpu()
    assert (out - ref).abs().max().item() <= 1e-3 * ref.abs().max().item() + 1e-3
    out16 = kernels.dense_gemm(x.cuda(), packed, out_fp32=False).cpu().float()
    assert (out16 - ref).abs().max().item() <= 2e-3 * ref.abs().max().item() + 1e-3


@pytest.mark.parametrize("m", [1, 40])
def test_dense_gemm_writes_into_a_column_slice(m):
    """dense_gemm with out: the columns of a wider FP16 output (row stride > n), split-k and single-pass paths."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(m)
    w = (torch.randn(96, 2560, generator=g) * 0.02).half()
    x = torch.randn(m, 2560, generator=g).half().cuda()
    dw = kernels.DenseWeight(w.cuda())
    y = torch.full((m, 300), -7.0, dtype=torch.float16, device="cuda")
    kernels.dense_gemm(x, dw, out_fp32=False, out=y[:, 100:196])
    want = kernels.dense_gemm(x, dw, out_fp32=False)
    assert torch.equal(y[:, 100:196], want)
    assert bool((y[:, :100] == -7).all()) and bool((y[:, 196:] == -7).all())


@pytest.mark.parametrize("m", [1, 16, 40])
def test_dense_gemm_k_split_adds_its_partials(m):
    """FP16 weights with up to 64 rows take seventy_dense_gemm_wk with k split over blocks (9 splits for 257 columns
    of 2560): twice in a row against FP64, the counters back to 0 after each call, and each row the same as alone."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(m)
    w = (torch.randn(257, 2560, generator=g) * 0.02).half()
    x = torch.randn(m, 2560, generator=g).half()
    dw = kernels.DenseWeight(w.cuda())
    want = x.double() @ w.double().T
    for _ in range(2):
        got = kernels.dense_gemm(x.cuda(), dw)
        torch.testing.assert_close(got.double().cpu(), want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))
        assert int(dw.counters.abs().sum()) == 0
    assert torch.equal(kernels.dense_gemm(x[-1:].cuda(), dw), got[-1:])

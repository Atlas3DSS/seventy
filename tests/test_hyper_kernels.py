"""The hyper-connection kernels (csrc/hyper.cu) against their PyTorch definitions, and the fused pair (hc_down,
hc_up_combine) against FP64."""

import pytest
import torch
import torch.nn.functional as F

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

HC, HIDDEN, RANK = 4, 2560, 320


def grouped_norm(h, w, eps=1e-6):
    f = h.view(h.shape[0], -1, HIDDEN)
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).view(h.shape[0], -1) * w


@pytest.mark.parametrize("rows", [1, 64])
def test_hyper_connection_kernels(rows):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rows)
    h = (torch.randn(rows, HC * HIDDEN, generator=g) * 3).cuda()
    w = (1 + torch.randn(HC * HIDDEN, generator=g) * 0.1).cuda()
    n = kernels.hc_norm(h, w, HC, 1e-6)
    torch.testing.assert_close(n.float(), grouped_norm(h, w), rtol=2e-3, atol=2e-3)
    d = (torch.randn(rows, RANK + HC, generator=g) * 4).cuda()
    s, inj = kernels.hc_act(d, RANK, HC, True)
    torch.testing.assert_close(s.float(), F.silu(d[:, :RANK] / HC), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(inj, 2 * torch.sigmoid(d[:, RANK:] / HC), rtol=1e-5, atol=1e-6)
    u = (torch.randn(rows, HC * HIDDEN, generator=g) * 2).cuda()
    x = kernels.hc_combine(u, n, HC)
    want = (torch.sigmoid(u) * n.float()).view(rows, HC, HIDDEN).mean(1)
    torch.testing.assert_close(x.float(), want, rtol=2e-3, atol=2e-3)
    y = torch.randn(rows, HIDDEN, generator=g).half().cuda()
    want_h = h + (y.float()[:, None, :] * inj[:, :, None]).reshape(h.shape)
    torch.testing.assert_close(kernels.hc_inject(h.clone(), y, inj, HC), want_h, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("hidden,rank", [(HIDDEN, RANK), (2048, 256)])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_fused_hyper_connection_matches_fp64(rows, split, hidden, rank):
    """hc_down (unsliced, or sliced with its workspace: twice, the counters back to 0) and hc_up_combine (the norm
    folded into the first product, FP32 activations) against FP64 from the same FP16 weights: the block input, the
    injection weights and the stream scales."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rows)
    d = HC * hidden
    first = torch.randn(rank + HC + 4, d, generator=g) * 0.01
    first[rank + HC :] = 0
    up = torch.randn(d, rank, generator=g) * 0.02
    f16, u16 = first.half(), up.half()
    norm = 1 + torch.randn(d, generator=g) * 0.1
    h = torch.randn(rows, d, generator=g) * 3
    if split:
        work = kernels.hc_split_work(torch.device("cuda"), rank + HC, d)
        for _ in range(2):
            s, inj, rs = kernels.hc_down(h.cuda(), norm.cuda(), f16.cuda(), rank + HC, rank, HC, 1e-6, work=work)
        assert int(work[1].abs().sum()) == 0
    else:
        s, inj, rs = kernels.hc_down(h.cuda(), norm.cuda(), f16.cuda(), rank + HC, rank, HC, 1e-6)
    x = kernels.hc_up_combine(s, u16.cuda(), h.cuda(), norm.cuda(), rs, HC)
    h64 = h.double().view(rows, HC, hidden)
    want_rs = torch.rsqrt(h64.pow(2).mean(-1) + 1e-6)
    n = (h64 * want_rs[..., None]).reshape(rows, d) * norm.double()
    dd = n @ f16.double().T / HC
    want_s = dd[:, :rank] * torch.sigmoid(dd[:, :rank])
    want_x = (torch.sigmoid(want_s @ u16.double().T) * n).view(rows, HC, hidden).mean(1)
    torch.testing.assert_close(rs.double().cpu(), want_rs, rtol=1e-5, atol=0)
    torch.testing.assert_close(s.double().cpu(), want_s, rtol=1e-4, atol=1e-4 * float(want_s.abs().max()))
    torch.testing.assert_close(inj.double().cpu(), 2 * torch.sigmoid(dd[:, rank : rank + HC]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.double().cpu(), want_x, rtol=2e-3, atol=2e-3 * float(want_x.abs().max()))

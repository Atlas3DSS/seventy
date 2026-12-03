"""The mixture-of-experts kernels (csrc/moe.cu): the plan sorts the pairs of the local experts by expert, in a
stable order, into slots; the grouped GEMM gives each pair its expert's product, for NVFP4 and FP16 weights, the
same as a PyTorch product of the dequantized weights."""

import pytest
import torch

from seventy import nvfp4
from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def routes(tokens, k, experts, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(tokens)]).int().cuda()


@pytest.mark.parametrize("tokens,k,experts,e0,e1", [(1, 8, 256, 0, 256), (64, 10, 512, 0, 171), (3, 8, 16, 5, 9)])
def test_plan_sorts_local_pairs_into_slots(tokens, k, experts, e0, e1):
    from seventy.ops import kernels

    ids = routes(tokens, k, experts, tokens).reshape(-1)
    order, slot_expert, slot_start, slot_count, num, max_slots = kernels.moe_plan(ids, e0, e1)
    flat = ids.cpu().tolist()
    local = sorted((e - e0, p) for p, e in enumerate(flat) if e0 <= e < e1)
    n = len(local)
    assert order[:n].cpu().tolist() == [p for _, p in local]
    s = int(num.item())
    seen = []
    for i in range(s):
        e, a, c = int(slot_expert[i]), int(slot_start[i]), int(slot_count[i])
        assert 1 <= c <= kernels.MOE_ROWS_PER_SLOT
        assert all(flat[p] - e0 == e for p in order[a : a + c].cpu().tolist())
        seen += order[a : a + c].cpu().tolist()
    assert sorted(seen) == sorted(p for _, p in local) and s <= max_slots


@pytest.mark.parametrize("fmt", ["nvfp4", "fp16"])
@pytest.mark.parametrize("tokens,k,n,kk", [(1, 8, 1024, 2048), (64, 10, 1280, 2560)])
def test_grouped_gemm_matches_dense_products(fmt, tokens, k, n, kk):
    from seventy.ops import kernels

    experts, e0, e1 = 16, 4, 12
    g = torch.Generator().manual_seed(3)
    ids = routes(tokens, k, experts, 7)
    x = (torch.randn(tokens, kk, generator=g) * 0.5).half().cuda()
    dense = []
    if fmt == "nvfp4":
        parts = [nvfp4.quantize(torch.randn(n, kk, generator=g)) for _ in range(e1 - e0)]
        packed = torch.stack([p.packed for p in parts]).cuda()
        scales = torch.stack([p.scales for p in parts]).cuda()
        alpha = torch.stack([torch.full((n,), 1.0 / p.global_scale) for p in parts]).float().cuda()
        dense = [nvfp4.dequantize(p, torch.float32).cuda() for p in parts]
        weight = packed
    else:
        weight = (torch.randn(e1 - e0, n, kk, generator=g) * 0.05).half().cuda()
        scales = alpha = None
        dense = [weight[e].float() for e in range(e1 - e0)]
    plan = kernels.moe_plan(ids.reshape(-1), e0, e1)
    pw = torch.rand(tokens * k, generator=g).cuda()
    got16 = kernels.moe_gemm(x, k, weight, scales, alpha, plan, tokens * k)
    got32 = kernels.moe_gemm(x, k, weight, scales, alpha, plan, tokens * k, pair_weight=pw)
    flat = ids.reshape(-1).cpu().tolist()
    for p, e in enumerate(flat):
        if not e0 <= e < e1:
            assert not got16[p].any() and not got32[p].any()
            continue
        ref = x[p // k].float() @ dense[e - e0].T
        tol = 2e-3 * ref.abs().max().item() + 1e-3
        assert (got16[p].float() - ref).abs().max().item() < tol + 2e-3 * ref.abs().max().item()
        assert (got32[p] - ref * pw[p]).abs().max().item() < tol


@pytest.mark.parametrize("tokens,experts,k", [(1, 256, 8), (64, 512, 10)])
@pytest.mark.parametrize("renorm", [True, False])
def test_route_matches_softmax_topk(tokens, experts, k, renorm):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens + experts)
    logits = (torch.randn(tokens, experts, generator=g) * 2).cuda()
    ids, w = kernels.moe_route(logits, k, renorm)
    probs = torch.softmax(logits, dim=-1)
    want_w, want_ids = torch.topk(probs, k, dim=-1)
    if renorm:
        want_w = want_w / want_w.sum(-1, keepdim=True)
    assert torch.equal(ids.long(), want_ids)
    torch.testing.assert_close(w, want_w, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("tokens", [1, 64])
def test_route_reads_strided_logits_and_breaks_ties_low(tokens):
    """Logits that are the first columns of a wider product (row stride > experts), with exact ties."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens)
    wide = (torch.randint(-3, 4, (tokens, 513), generator=g).float()).cuda()
    ids, w = kernels.moe_route(wide, 10, True, experts=512)
    logits = wide[:, :512].cpu()
    for t in range(tokens):
        order = sorted(range(512), key=lambda e: (-logits[t, e].item(), e))[:10]
        assert ids[t].tolist() == order
        picked = logits[t, order]
        torch.testing.assert_close(w[t].cpu(), torch.softmax(picked, -1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shared", [True, False])
def test_finish_adds_local_picks_and_the_gated_shared_expert(shared):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(int(shared))
    t, k, dim, e0, e1 = 6, 10, 256, 128, 256
    ids = torch.randint(0, 512, (t * k,), generator=g, dtype=torch.int32)
    y = torch.randn(t * k, dim, generator=g)
    y[(ids < e0) | (ids >= e1)] = float("nan")
    sh = torch.randn(t, dim, generator=g).half()
    gate = torch.randn(t, 3, generator=g)
    out = kernels.moe_finish(y.cuda(), ids.cuda(), k, e0, e1, sh.cuda() if shared else None,
                             gate.cuda()[:, 1] if shared else None)
    local = ((ids >= e0) & (ids < e1)).view(t, k, 1)
    want = torch.where(local, y.view(t, k, dim), torch.zeros(())).sum(1)
    if shared:
        want = want + sh.float() * torch.sigmoid(gate[:, 1:2])
    torch.testing.assert_close(out.float().cpu(), want.half().float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("tokens,experts,k,e0,e1", [(1, 256, 8, 0, 256), (40, 256, 8, 0, 256), (64, 512, 10, 0, 171),
                                                     (5, 16, 4, 5, 9)])
def test_route_plan_is_route_then_plan(tokens, experts, k, e0, e1):
    """seventy_moe_route_plan gives the ids, weights and plan of moe_route then moe_plan, bit for bit (strided
    logits, ties)."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens + experts)
    wide = torch.randint(-6, 7, (tokens, experts + 3), generator=g).float().cuda() * 0.5
    ids, w = kernels.moe_route(wide, k, True, experts=experts)
    plan = kernels.moe_plan(ids.reshape(-1), e0, e1, 8)
    fids, fw, fplan = kernels.moe_route_plan(wide, k, True, experts, e0, e1, 8)
    assert torch.equal(fids, ids.reshape(-1)) and torch.equal(fw, w)
    n = int(plan[4])
    assert int(fplan[4]) == n and fplan[5] == plan[5]
    assert torch.equal(fplan[0][: (ids >= e0).logical_and(ids < e1).sum()], plan[0][: (ids >= e0).logical_and(
        ids < e1).sum()])
    for a, b in zip(fplan[1:4], plan[1:4]):
        assert torch.equal(a[:n], b[:n])


@pytest.mark.parametrize("shared", [True, False])
def test_finish_norm_is_finish_then_rms_norm(shared):
    """seventy_moe_finish_norm gives the output and the residual of moe_finish then rms_norm with the residual, bit
    for bit."""
    from seventy import ops
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(7 + int(shared))
    t, k, dim, e0, e1 = 5, 8, 2048, 0, 256
    ids = torch.randint(0, 256, (t * k,), generator=g, dtype=torch.int32).cuda()
    y = torch.randn(t * k, dim, generator=g).cuda()
    sh = torch.randn(t, dim, generator=g).half().cuda() if shared else None
    gate = torch.randn(t, 2, generator=g).cuda()[:, 1] if shared else None
    res = torch.randn(t, dim, generator=g).half().cuda()
    weight = (torch.rand(dim, generator=g) + 0.5).cuda()
    want, want_res = ops.rms_norm(kernels.moe_finish(y, ids, k, e0, e1, sh, gate), weight, 1e-6, res.clone())
    got, got_res = kernels.moe_finish(y, ids, k, e0, e1, sh, gate, norm=(weight, 1e-6, res))
    assert torch.equal(got, want) and torch.equal(got_res, want_res)


@pytest.mark.parametrize("fmt", ["fp16", "nvfp4", "nvfp4-offload", "nvfp4-cache"])
def test_gpu_moe_matches_the_per_expert_loop(fmt):
    """MoE._small (one product for the router and the shared gate, warp route, moe_finish) and MoE._large (the
    prefill path: compact rows, the PyTorch plan) against the per-expert loop (MoE._loop) on random experts of a
    small config, FP16 (seventy_moe_gemm) or NVFP4 repacked for the tensor cores (seventy_moe_mma; offload: 6 of
    the 16 experts in pinned host memory, read over PCIe; cache: 8 resident, 3 GPU slots for the other 8, over 40
    more decode steps), with BF16 router weights that need the power-of-two scale."""
    from types import SimpleNamespace

    from seventy.model.moe import ExpertCache, ExpertStack, MoE

    g = torch.Generator().manual_seed(3)
    hidden, width, experts, local = 256, 64, 32, 16
    m = MoE.__new__(MoE)
    m.cache = None
    m.cfg = SimpleNamespace(num_experts=experts, experts_per_token=4, norm_topk_prob=True)
    m.top_k, m.e0, m.e1, m.dtype, m.device = 4, 8, 24, torch.float16, torch.device("cuda")
    router = (torch.randn(experts, hidden, generator=g) * 0.05).bfloat16().float()
    router[0, :8] = torch.tensor([5e-8, -7e-8, 3e-7, 2.375, -1.5, 1e-6, 0.0, 4e-5]).bfloat16().float()
    m.router = router.cuda()
    m.shared_gate = (torch.randn(1, hidden, generator=g) * 0.05).bfloat16().float().cuda()
    m.gates, m.gate_scale = None, 1.0
    want_logits = torch.cat((m.router, m.shared_gate))
    assert m.use_fp16_gates() and m.gate_scale < 1.0
    assert torch.equal(torch.cat((m.router, m.shared_gate)).float() * m.gate_scale, want_logits)
    if fmt == "fp16":
        m.gate_up = ExpertStack(weight=(torch.randn(local, 2 * width, hidden, generator=g) * 0.05).half().cuda())
        m.down = ExpertStack(weight=(torch.randn(local, hidden, width, generator=g) * 0.05).half().cuda())
    else:
        def nv(n, k):
            return ExpertStack(packed=torch.randint(0, 256, (local, n, k // 2), generator=g, dtype=torch.uint8).cuda(),
                               scales=torch.randint(0x30, 0x40, (local, n, k // 16), generator=g,
                                                    dtype=torch.uint8).cuda(),
                               alpha=(torch.rand(local, n, generator=g) * 0.002 + 0.0005).cuda())

        m.gate_up, m.down = nv(2 * width, hidden), nv(hidden, width)
        resident = {"nvfp4-offload": list(range(10)), "nvfp4-cache": [1, 3, 5, 7, 9, 11, 13, 15]}.get(fmt)
        pool = 3 if fmt == "nvfp4-cache" else 0
        m.gate_up.to_gemm(resident, pool)
        m.down.to_gemm(resident, pool)
        if resident:
            assert m.gate_up.host[0].is_pinned() and m.gate_up.gemm_ptrs is not None
        if pool:
            m.cache = ExpertCache(m.gate_up, m.down, [0, 2, 4, 6, 8, 10, 12, 14])
            assert m.cache.residents() == [0, 2, 4]
    wgu = (torch.randn(2 * width, hidden, generator=g) * 0.05).half().cuda()
    wd = (torch.randn(hidden, width, generator=g) * 0.05).half().cuda()
    m.shared_gate_up = lambda x: x @ wgu.T
    m.shared_down = lambda x: x @ wd.T
    steps = (1, 7, 64, 300) + ((1, 2, 5, 1, 3) * 8 if fmt == "nvfp4-cache" else ())
    for tokens in steps:
        x = torch.randn(tokens, hidden, generator=g).half().cuda()
        got = m(x)
        ids, weights = m.route(x)
        want = m._loop(x, ids, weights, m._shared(x)).to(torch.float16)
        torch.testing.assert_close(got.float(), want.float(), rtol=3e-3, atol=3e-3)
    if fmt == "nvfp4-cache":
        owners = m.cache.residents()
        assert sorted(e for e in owners if e >= 0) == sorted(set(e for e in owners if e >= 0))
        assert all(e in m.gate_up.host_index for e in owners if e >= 0)
        for stack in (m.gate_up, m.down):
            ptrs = stack.gemm_ptrs[0].tolist()
            for e in range(local):
                if e in stack.bank_index:
                    assert ptrs[e] == stack.gemm.wpk[stack.bank_index[e]].data_ptr()
                elif e in owners:
                    slot = stack.gemm.wpk[stack.on_gpu + owners.index(e)]
                    assert ptrs[e] == slot.data_ptr() and torch.equal(slot.cpu(), stack.host[0][stack.host_index[e]])
                else:
                    assert ptrs[e] == stack.host[0][stack.host_index[e]].data_ptr()


@pytest.mark.parametrize("pairs,per", [(30, 8), (40960, 8)])
def test_large_plan_slots_cover_each_local_pair_once(pairs, per):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(pairs)
    ids = torch.randint(0, 512, (pairs,), generator=g, dtype=torch.int32).cuda()
    e0, e1 = 128, 256
    (order, se, ss, sc, num, max_slots), rows, local = kernels.moe_plan_large(ids, e0, e1, per)
    n = int(num.item())
    assert n <= max_slots and int(local) == int(((ids >= e0) & (ids < e1)).sum())
    seen = []
    for s in range(n):
        c = int(sc[s])
        assert 1 <= c <= per
        for r in range(int(ss[s]), int(ss[s]) + c):
            p = int(order[r])
            assert e0 + int(se[s]) == int(ids[p]) and int(rows[p]) == r
            seen.append(p)
    assert sorted(seen) == sorted(((ids >= e0) & (ids < e1)).nonzero().view(-1).tolist())


def _offloaded_moe(g, resident, pool):
    """A small MoE (32 experts, ranks' local experts 8 .. 23, NVFP4 repacked) with the local experts outside
    resident in pinned host memory and pool GPU slots."""
    from types import SimpleNamespace

    from seventy.model.moe import ExpertCache, ExpertStack, MoE

    hidden, width, experts, local = 256, 64, 32, 16
    m = MoE.__new__(MoE)
    m.cache = None
    m.cfg = SimpleNamespace(num_experts=experts, experts_per_token=4, norm_topk_prob=True)
    m.top_k, m.e0, m.e1, m.dtype, m.device = 4, 8, 24, torch.float16, torch.device("cuda")
    m.router = (torch.randn(experts, hidden, generator=g) * 0.05).bfloat16().float().cuda()
    m.shared_gate = (torch.randn(1, hidden, generator=g) * 0.05).bfloat16().float().cuda()
    m.gates, m.gate_scale = None, 1.0
    m.use_fp16_gates()

    def nv(n, k):
        return ExpertStack(packed=torch.randint(0, 256, (local, n, k // 2), generator=g, dtype=torch.uint8).cuda(),
                           scales=torch.randint(0x30, 0x40, (local, n, k // 16), generator=g, dtype=torch.uint8).cuda(),
                           alpha=(torch.rand(local, n, generator=g) * 0.002 + 0.0005).cuda())

    m.gate_up, m.down = nv(2 * width, hidden), nv(hidden, width)
    m.gate_up.to_gemm(resident, pool)
    m.down.to_gemm(resident, pool)
    if pool:
        m.cache = ExpertCache(m.gate_up, m.down, [e for e in range(local) if e not in resident])
    wgu = (torch.randn(2 * width, hidden, generator=g) * 0.05).half().cuda()
    wd = (torch.randn(hidden, width, generator=g) * 0.05).half().cuda()
    m.shared_gate_up = lambda x: x @ wgu.T
    m.shared_down = lambda x: x @ wd.T
    return m


def test_prefill_stage_feeds_each_layer_its_experts():
    """Three MoE layers with offloaded experts share a PrefillStage: prefill steps (MoE._large) read each layer's
    host experts from the bank the stage copied them into (one layer ahead, on its copy stream), in layer order over
    several passes and mixed with decode steps that move experts between the slots, and match the per-expert loop."""
    from seventy.model.moe import PrefillStage

    g = torch.Generator().manual_seed(11)
    layers = [_offloaded_moe(g, list(range(0, 16, 3)), pool) for pool in (0, 2, 4)]
    stage = PrefillStage(layers)
    assert [m.stage_index for m in layers] == [0, 1, 2]
    for rnd in range(3):
        for m in layers:
            tokens = (300, 90, 5)[(rnd + m.stage_index) % 3]
            x = torch.randn(tokens, 256, generator=g).half().cuda()
            got = m(x)
            ids, weights = m.route(x)
            want = m._loop(x, ids, weights, m._shared(x)).to(torch.float16)
            torch.testing.assert_close(got.float(), want.float(), rtol=3e-3, atol=3e-3)
    assert stage.held[0] in (0, 2) and stage.held[1] == 1


def test_cache_counts_every_local_pair():
    """With counting on, the expert cache adds each local (token, expert) pair of decode steps (in the plan kernel)
    and of prefill steps (count_prefill) to uses."""
    from seventy.model.moe import ExpertCache

    g = torch.Generator().manual_seed(5)
    m = _offloaded_moe(g, list(range(0, 16, 2)), 3)
    m.cache = ExpertCache(m.gate_up, m.down, [e for e in range(16) if e % 2], count=True)
    want = torch.zeros(16, dtype=torch.int64)
    for tokens in (1, 3, 200, 7, 64, 90, 2):
        x = torch.randn(tokens, 256, generator=g).half().cuda()
        ids, _ = m.route(x)
        local = ids.reshape(-1).long().cpu() - m.e0
        want += torch.bincount(local[(local >= 0) & (local < 16)], minlength=16)
        m(x)
    assert torch.equal(m.cache.uses.cpu().long(), want)

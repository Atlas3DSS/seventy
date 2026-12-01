"""The QSA kernels (csrc/qsa.cu) on a paged cache against the PyTorch definitions: pooled block keys, the positions
each query attends to (all visible ones up to the budget; past it, the best blocks and the unfinished last block),
and the attention over them with the output gate."""

import math

import pytest
import torch

from seventy import ops
from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

BS, C, TOP, HEADS, DIM = 16, 4, 8, 4, 128
HQ, HKV, D = 8, 2, 256


@pytest.mark.parametrize("ctx,new", [(20, 4), (37, 1), (90, 3), (200, 5)])
def test_qsa_kernels_match_reference(ctx, new):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(ctx + new)
    dev = "cuda"
    total = ctx + new
    blocks = -(-total // BS) + 1
    table = torch.randperm(blocks + 3, generator=g)[:blocks].int().to(dev)
    perm = torch.arange(total)
    slot = (table.cpu()[perm // BS].long() * BS + perm % BS).to(dev)
    nblk = blocks + 4
    raw = torch.randn(total, DIM, generator=g).half().to(dev)
    positions = torch.zeros(nblk, BS, 3, dtype=torch.int32, device=dev)
    positions.view(-1, 3)[slot] = perm.int().to(dev)[:, None].expand(-1, 3).contiguous()
    pooled = torch.zeros(nblk, BS // C, DIM, dtype=torch.float16, device=dev)
    k_norm = (1 + torch.randn(DIM, generator=g) * 0.1).to(dev)
    half_rot = 16
    inv_freq = (1.0 / (1e7 ** (torch.arange(0, half_rot, dtype=torch.float64) * 2 / 32))).float().to(dev)
    section = (6, 5, 5)
    ring = torch.zeros(3, 32, DIM, dtype=torch.float16, device=dev)
    slots_t = torch.tensor([1], dtype=torch.int32, device=dev)
    for a, b in ((0, ctx), (ctx, total)):
        if b == a:
            continue
        qs_ab = torch.tensor([0, b - a], dtype=torch.int32, device=dev)
        ctx_ab = torch.tensor([a], dtype=torch.int32, device=dev)
        kernels.qsa_pool(pooled, raw[a:b], ring, slots_t, positions, table[None], qs_ab, ctx_ab, b - a, k_norm,
                         inv_freq, section, 32, C, BS, 1e-6)
    nb = total // C
    keys = raw[: nb * C].float().view(nb, C, DIM).mean(1).half().float()
    keys = (keys * torch.rsqrt(keys.pow(2).mean(-1, keepdim=True) + 1e-6) * k_norm).half().float()
    pos3 = (torch.arange(nb) * C).to(dev)[None].expand(3, -1)
    cos, sin = ops.rotary_cos_sin(pos3, inv_freq, section)
    want_pooled = ops.apply_rotary(keys[:, None], cos, sin)[:, 0]
    starts = torch.arange(nb, device=dev) * C
    got_pooled = pooled.view(-1, DIM)[(table[starts // BS].long() * (BS // C) + (starts % BS) // C)]
    torch.testing.assert_close(got_pooled.float(), want_pooled, rtol=2e-3, atol=2e-3)

    q = torch.randn(new, HEADS, DIM, generator=g).half().to(dev)
    qs_new = torch.tensor([0, new], dtype=torch.int32, device=dev)
    ctx_t = torch.tensor([ctx], dtype=torch.int32, device=dev)
    sel = kernels.qsa_select(q, pooled, table[None], qs_new, ctx_t, C, TOP, total // C + 1, BS)
    scores = torch.relu(torch.einsum("qhd,bd->qbh", q.float(), got_pooled.float())).sum(-1) / math.sqrt(DIM)
    for i in range(new):
        visible = ctx + i + 1
        got = set(v for v in sel[i].tolist() if v >= 0)
        nbi = visible // C
        if nbi <= TOP:
            assert got == set(range(visible))
            continue
        best = torch.topk(scores[i, :nbi], TOP).indices.tolist()
        want = {b * C + j for b in best for j in range(C)} | set(range(nbi * C, visible))
        assert got == want, i

    k_cache = torch.randn(nblk, BS, HKV, D, generator=g).half().to(dev)
    v_cache = torch.randn(nblk, BS, HKV, D, generator=g).half().to(dev)
    qa = torch.randn(new, HQ, D, generator=g).half().to(dev)
    qkv = torch.randn(new, HQ * 2 * D, generator=g).half().to(dev)
    out = kernels.qsa_attention(qa, qkv, k_cache, v_cache, None, None, sel, table[None], qs_new, 1 / 16)
    for i in range(new):
        p = torch.tensor([v for v in sel[i].tolist() if v >= 0], device=dev)
        s = (table[p // BS].long() * BS + p % BS)
        kk = k_cache.view(-1, HKV, D)[s].float().repeat_interleave(HQ // HKV, dim=1)
        vv = v_cache.view(-1, HKV, D)[s].float().repeat_interleave(HQ // HKV, dim=1)
        att = torch.softmax(torch.einsum("hd,khd->hk", qa[i].float(), kk) / 16, dim=-1)
        o = torch.einsum("hk,khd->hd", att, vv).half().float()
        gate = qkv[i].view(HQ, 2, D)[:, 1].float()
        want = (o * torch.sigmoid(gate)).reshape(-1)
        torch.testing.assert_close(out[i].float(), want, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("hq,hkv", [(4, 1), (6, 1), (12, 1), (24, 2), (24, 1)])
@pytest.mark.parametrize("splits", [None, 1, 5])
def test_qsa_attention_over_any_selection(int8, hq, hkv, splits):
    """seventy_qsa_attention for any group size up to 32, split count and selection with holes (-1), on FP16 and
    INT8 caches (per token and KV head scales), against PyTorch."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(hq * 7 + hkv + (splits or 0) + int8)
    dev = "cuda"
    rows, width, total = 3, 2051, 2400
    blocks = -(-total // BS)
    table = torch.randperm(blocks + 5, generator=g)[:blocks].int().to(dev)
    nblk = blocks + 6
    sel = torch.full((rows, width), -1, dtype=torch.int32)
    for i in range(rows):
        n = (1700, width, 900)[i]
        pick = torch.randperm(total, generator=g)[:n].sort().values.int()
        at = torch.randperm(width, generator=g)[:n].sort().values
        sel[i, at] = pick
    sel = sel.to(dev)
    if int8:
        k_cache = torch.randint(-127, 128, (nblk, BS, hkv, D), generator=g, dtype=torch.int8).to(dev)
        v_cache = torch.randint(-127, 128, (nblk, BS, hkv, D), generator=g, dtype=torch.int8).to(dev)
        k_scale = (torch.rand(nblk, BS, hkv, generator=g) * 0.02 + 0.005).to(dev)
        v_scale = (torch.rand(nblk, BS, hkv, generator=g) * 0.02 + 0.005).to(dev)
        kf = k_cache.float() * k_scale[..., None]
        vf = v_cache.float() * v_scale[..., None]
    else:
        k_cache = torch.randn(nblk, BS, hkv, D, generator=g).half().to(dev)
        v_cache = torch.randn(nblk, BS, hkv, D, generator=g).half().to(dev)
        k_scale = v_scale = None
        kf, vf = k_cache.float(), v_cache.float()
    qa = torch.randn(rows, hq, D, generator=g).half().to(dev)
    qkv = torch.randn(rows, hq * 2 * D, generator=g).half().to(dev)
    qs_t = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    out = kernels.qsa_attention(qa, qkv, k_cache, v_cache, k_scale, v_scale, sel, table[None], qs_t, 1 / 16,
                                splits=splits)
    for i in range(rows):
        p = sel[i][sel[i] >= 0].long()
        s = table[p // BS].long() * BS + p % BS
        kk = kf.view(-1, hkv, D)[s].half().float().repeat_interleave(hq // hkv, dim=1)
        vv = vf.view(-1, hkv, D)[s].half().float().repeat_interleave(hq // hkv, dim=1)
        att = torch.softmax(torch.einsum("hd,khd->hk", qa[i].float(), kk) / 16, dim=-1)
        o = torch.einsum("hk,khd->hd", att, vv).half().float()
        gate = qkv[i].view(hq, 2, D)[:, 1].float()
        want = (o * torch.sigmoid(gate)).reshape(-1)
        torch.testing.assert_close(out[i].float(), want, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("tokens", [1, 5, 64])
def test_index_prep_matches_norm_rotary_and_key_write(tokens):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens)
    heads, dim, half = 4, 128, 32
    qk = torch.randn(tokens, (heads + 1) * dim, generator=g).cuda()
    q_norm = (1 + torch.randn(dim, generator=g) * 0.1).cuda()
    ang = torch.rand(tokens, half, generator=g).cuda() * 6
    cos, sin = torch.cos(ang), torch.sin(ang)
    q, raw = kernels.qsa_index_prep(qk, q_norm, cos, sin, heads, 1e-6)
    f = qk[:, : heads * dim].view(tokens, heads, dim)
    f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6) * q_norm
    want = ops.apply_rotary(f, cos, sin).half()
    torch.testing.assert_close(q.float(), want.float(), rtol=1e-3, atol=1e-3)
    assert torch.equal(raw, qk[:, heads * dim :].half())


@pytest.mark.parametrize("ctx,new", [(0, 300), (1500, 200), (40, 90)])
def test_prefill_selection_matches_the_kernel_scores(ctx, new):
    """qsa_select_prefill (block scores from cuBLAS on the gathered pooled keys) selects the same positions as
    qsa_select (the score kernel on the paged pooled cache)."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(ctx + new)
    dev = "cuda"
    heads, dim, c, top, bs = 4, 128, 4, 64, 16
    total = ctx + new
    blocks = -(-total // bs) + 1
    table = torch.randperm(blocks + 3, generator=g)[:blocks].int().to(dev)
    pooled = torch.randn(blocks + 4, bs // c, dim, generator=g).half().to(dev)
    q = torch.randn(new, heads, dim, generator=g).half().to(dev)
    qs = torch.tensor([0, new], dtype=torch.int32, device=dev)
    ctx_t = torch.tensor([ctx], dtype=torch.int32, device=dev)
    want = kernels.qsa_select(q, pooled, table[None], qs, ctx_t, c, top, total // c + 1, bs)
    nb = total // c
    pos = torch.arange(nb, device=dev) * c
    keys = pooled.view(-1, dim)[table[pos // bs].long() * (bs // c) + (pos % bs) // c]
    got = kernels.qsa_select_prefill(q, keys, qs, ctx_t, c, top, 0)
    for i in range(new):
        assert set(got[i].tolist()) == set(want[i].tolist()), i


def test_pool_after_rejected_drafts_uses_the_real_keys():
    """Decode and verify steps of one sequence: a verify block whose rejected drafts complete an indexer block
    pools it from their keys, and the block is pooled again from the real keys when its real last token comes
    (the ring keeps the raw keys of the last 32 positions). The final pooled keys equal one prefill of the real
    tokens."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(7)
    dev = "cuda"
    total = 60
    blocks = -(-(total + 8) // BS) + 1
    table = torch.arange(blocks, dtype=torch.int32, device=dev)
    positions = torch.zeros(blocks + 1, BS, 3, dtype=torch.int32, device=dev)
    positions.view(-1, 3)[: blocks * BS] = torch.arange(blocks * BS, device=dev).int()[:, None].expand(-1, 3)
    k_norm = (1 + torch.randn(DIM, generator=g) * 0.1).to(dev)
    inv_freq = (1.0 / (1e7 ** (torch.arange(0, 16, dtype=torch.float64) * 2 / 32))).float().to(dev)
    section = (6, 5, 5)
    real = torch.randn(total + 8, DIM, generator=g).half().to(dev)
    slots_t = torch.tensor([0], dtype=torch.int32, device=dev)

    def step(pooled, ring, keys, ctx):
        n = keys.shape[0]
        kernels.qsa_pool(pooled, keys, ring, slots_t, positions, table[None],
                         torch.tensor([0, n], dtype=torch.int32, device=dev),
                         torch.tensor([ctx], dtype=torch.int32, device=dev), n, k_norm, inv_freq, section, 32, C,
                         BS, 1e-6)

    want = torch.zeros(blocks + 1, BS // C, DIM, dtype=torch.float16, device=dev)
    step(want, torch.zeros(1, 32, DIM, dtype=torch.float16, device=dev), real[:total], 0)
    got = torch.zeros_like(want)
    ring = torch.zeros(1, 32, DIM, dtype=torch.float16, device=dev)
    step(got, ring, real[:21], 0)
    pos = 21
    accepted = (1, 0, 3, 2, 4, 1, 0, 2, 4, 3)
    for n in accepted:
        if pos + 5 > total:
            break
        drafts = real[pos : pos + 5].clone()
        drafts[n + 1 :] = torch.randn(4 - n, DIM, generator=g).half().to(dev)
        step(got, ring, drafts, pos)
        pos += n + 1
    while pos < total:
        step(got, ring, real[pos : pos + 1], pos)
        pos += 1
    nb = total // C
    starts = torch.arange(nb, device=dev) * C
    idx = (table[starts // BS].long() * (BS // C) + (starts % BS) // C)
    assert torch.equal(got.view(-1, DIM)[idx], want.view(-1, DIM)[idx])


def _block_selection(rows, width, total, gen):
    """Selections with the layout of qsa_select: entries 4 j .. 4 j + 3 hold the positions of one block of C tokens
    (or -1), the last C - 1 entries the unfinished last block (so entry e holds a position p with p % C == e % C)."""
    top = (width - (C - 1)) // C
    sel = torch.full((rows, width), -1, dtype=torch.int32)
    for i in range(rows):
        n = (top, top - 30, 40)[i % 3]
        blocks = torch.randperm(total // C - 1, generator=gen)[:n].int()
        at = torch.randperm(top, generator=gen)[:n]
        for c in range(C):
            sel[i, at * C + c] = blocks * C + c
        last = total // C - 1
        sel[i, top * C : top * C + 2] = torch.tensor([last * C, last * C + 1], dtype=torch.int32)
    return sel


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 90])
def test_split_kv_halves_merge_to_the_whole(int8, rows):
    """Two ranks that share a KV head, each with the keys and values of one parity of the slots (seventy_attn_prep
    split rows), attend over their entries for all 12 query heads; their parts merge (seventy_attention_partial,
    seventy_attention_merge) to the attention over the whole cache for each rank's 6 own heads. Also: the split
    prep writes each slot of its parity at row slot // 2 with the whole prep's values."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rows * 3 + int8)
    dev = "cuda"
    hq, width, total = 12, 2051, 2400
    blocks = -(-total // BS)
    table = torch.randperm(blocks + 5, generator=g)[:blocks].int().to(dev)
    nblk = blocks + 6
    sel = _block_selection(rows, width, total, g).to(dev)
    if int8:
        k_cache = torch.randint(-127, 128, (nblk, BS, 1, D), generator=g, dtype=torch.int8).to(dev)
        v_cache = torch.randint(-127, 128, (nblk, BS, 1, D), generator=g, dtype=torch.int8).to(dev)
        k_scale = (torch.rand(nblk, BS, 1, generator=g) * 0.02 + 0.005).to(dev)
        v_scale = (torch.rand(nblk, BS, 1, generator=g) * 0.02 + 0.005).to(dev)
    else:
        k_cache = torch.randn(nblk, BS, 1, D, generator=g).half().to(dev)
        v_cache = torch.randn(nblk, BS, 1, D, generator=g).half().to(dev)
        k_scale = v_scale = None
    qa = torch.randn(rows, hq, D, generator=g).half().to(dev)
    qkv = torch.randn(rows, hq * 2 * D, generator=g).half().to(dev)
    qs_t = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    whole = kernels.qsa_attention(qa, qkv, k_cache, v_cache, k_scale, v_scale, sel, table[None], qs_t, 1 / 16)
    parts = []
    for p in range(2):
        kp, vp = k_cache[:, p::2].contiguous(), v_cache[:, p::2].contiguous()
        ksp = k_scale[:, p::2].contiguous() if int8 else None
        vsp = v_scale[:, p::2].contiguous() if int8 else None
        got = {}

        def keep(ws, qkv_, rows_, hq_, splits):
            got["part"] = kernels.attention_partial(ws, rows_, hq_, splits)
            return None

        kernels.qsa_attention(qa, qkv, kp, vp, ksp, vsp, sel, table[None], qs_t, 1 / 16, kv_split=2, kv_part=p,
                              merge=keep)
        parts.append(got["part"])
    stacked = torch.stack(parts)
    for own0 in (0, 6):
        out = kernels.attention_merge(stacked, qkv, own0, 6)
        torch.testing.assert_close(out.float(), whole[:, own0 * D : (own0 + 6) * D].float(), rtol=2e-3, atol=2e-3)

    t = 37
    x = torch.randn(t, (hq * 2 + 2) * D, generator=g).half().to(dev)
    pos = torch.arange(100, 100 + t, dtype=torch.int64, device=dev).expand(3, t).contiguous()
    inv = (1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64))).to(dev)
    qn, kn = (torch.rand(D, generator=g) + 0.5).to(dev), (torch.rand(D, generator=g) + 0.5).to(dev)
    slots = torch.randperm(nblk * BS, generator=g)[:t].int().to(dev)
    kc, vc = torch.zeros_like(k_cache), torch.zeros_like(v_cache)
    kcs = torch.zeros_like(k_scale) if int8 else None
    vcs = torch.zeros_like(v_scale) if int8 else None
    q_whole = kernels.attn_prep(x, qn, kn, pos, inv, (11, 11, 10), slots, kc, vc, hq, 1, 1e-6, kcs, vcs)
    for p in range(2):
        kp, vp = torch.zeros_like(kc[:, p::2]), torch.zeros_like(vc[:, p::2])
        ksp = torch.zeros_like(kcs[:, p::2]) if int8 else None
        vsp = torch.zeros_like(vcs[:, p::2]) if int8 else None
        qp = kernels.attn_prep(x, qn, kn, pos, inv, (11, 11, 10), slots, kp, vp, hq, 1, 1e-6, ksp, vsp, kv_split=2,
                               kv_part=p)
        assert torch.equal(qp, q_whole)
        assert torch.equal(kp, kc[:, p::2]) and torch.equal(vp, vc[:, p::2])
        if int8:
            assert torch.equal(ksp, kcs[:, p::2]) and torch.equal(vsp, vcs[:, p::2])


@pytest.mark.parametrize("rows,nb,heads", [(1, 33, 4), (37, 1000, 4), (256, 4097, 4), (64, 64, 2)])
def test_prefill_scores_match_the_per_head_products(rows, nb, heads):
    """seventy_qsa_prefill_scores (one tensor-core kernel) against sum over heads of relu(q_h . key) / sqrt(128)."""
    from seventy.ops._lib import check, lib

    g = torch.Generator().manual_seed(rows + nb)
    q = torch.randn(rows, heads, 128, generator=g).half().cuda()
    keys = torch.randn(nb, 128, generator=g).half().cuda()
    ld = nb + 3
    got = torch.full((rows, ld), -7.0, device="cuda")
    check("qsa_prefill_scores", lib().seventy_qsa_prefill_scores(got.data_ptr(), ld, q.data_ptr(), heads,
                                                                 keys.data_ptr(), nb, rows, 1 / math.sqrt(128),
                                                                 torch.cuda.current_stream().cuda_stream))
    want = sum(torch.relu(q[:, h].float() @ keys.float().T) for h in range(heads)) / math.sqrt(128)
    torch.testing.assert_close(got[:, :nb], want, rtol=1e-3, atol=1e-3)
    assert bool((got[:, nb:] == -7.0).all())


def test_rope_cos_sin_matches_torch_bitwise():
    """kernels.rope_cos_sin against the PyTorch expression it replaces (Qwen4-Exp forward), bit for bit."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(5)
    half = 32
    inv = (1.0 / (10000.0 ** (torch.arange(0, 2 * half, 2, dtype=torch.float64) / (2 * half)))).float().cuda()
    axis = torch.randint(0, 3, (half,), generator=g).cuda()
    pos = torch.randint(0, 300000, (3, 77), generator=g).cuda()
    for scale in (1.0, 1.2345):
        cos, sin = kernels.rope_cos_sin(pos, axis, inv, scale)
        angles = pos.to(torch.float32)[axis].T * inv
        assert torch.equal(cos, torch.cos(angles) * scale)
        assert torch.equal(sin, torch.sin(angles) * scale)
    wide = torch.randint(0, 9000, (3, 200), generator=g).cuda()[:, :120]
    cos, sin = kernels.rope_cos_sin(wide, axis, inv, 1.0)
    angles = wide.to(torch.float32)[axis].T * inv
    assert torch.equal(cos, torch.cos(angles)) and torch.equal(sin, torch.sin(angles))


@pytest.mark.parametrize("int8", [False, True])
def test_qsa_attention_rows_do_not_depend_on_the_step(int8):
    """In steps of up to QSA_STEP_ROWS rows, each row's attention is the same bit for bit whether it runs alone or
    with other rows (its selection splits the same way): a speculative verify gives the plain greedy tokens."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(int(int8))
    dev = "cuda"
    rows, width, total, hq, hkv = 6, 2051, 2400, 24, 2
    blocks = -(-total // BS)
    table = torch.randperm(blocks + 5, generator=g)[:blocks].int().to(dev)
    nblk = blocks + 6
    sel = torch.stack([torch.randperm(total, generator=g)[:width].sort().values.int() for _ in range(rows)]).to(dev)
    if int8:
        k_cache = torch.randint(-127, 128, (nblk, BS, hkv, D), generator=g, dtype=torch.int8).to(dev)
        v_cache = torch.randint(-127, 128, (nblk, BS, hkv, D), generator=g, dtype=torch.int8).to(dev)
        k_scale = (torch.rand(nblk, BS, hkv, generator=g) * 0.02 + 0.005).to(dev)
        v_scale = (torch.rand(nblk, BS, hkv, generator=g) * 0.02 + 0.005).to(dev)
    else:
        k_cache = torch.randn(nblk, BS, hkv, D, generator=g).half().to(dev)
        v_cache = torch.randn(nblk, BS, hkv, D, generator=g).half().to(dev)
        k_scale = v_scale = None
    qa = torch.randn(rows, hq, D, generator=g).half().to(dev)
    qkv = torch.randn(rows, hq * 2 * D, generator=g).half().to(dev)
    qs_all = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    qs_one = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    all_rows = kernels.qsa_attention(qa, qkv, k_cache, v_cache, k_scale, v_scale, sel, table[None], qs_all, 1 / 16)
    for i in range(rows):
        one = kernels.qsa_attention(qa[i : i + 1], qkv[i : i + 1], k_cache, v_cache, k_scale, v_scale, sel[i : i + 1],
                                    table[None], qs_one, 1 / 16)
        assert torch.equal(one[0], all_rows[i])

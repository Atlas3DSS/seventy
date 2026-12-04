"""Thin wrappers that run our CUDA kernels on PyTorch tensors. Inputs must be CUDA tensors on the current device."""

from __future__ import annotations

import ctypes
import math
import os

import torch

from ..nvfp4 import GemmWeight, Nvfp4Weight
from ._lib import check, lib


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def _expect(t: torch.Tensor, name: str, dtype: torch.dtype) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}, not {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _expect(x, "x", torch.float16)
    _expect(weight, "weight", torch.float32)
    dim = x.shape[-1]
    if weight.numel() != dim:
        raise ValueError(f"weight has {weight.numel()} values for rows of {dim}")
    out = torch.empty_like(x) if out is None else out
    _expect(out, "out", torch.float16)
    if residual is not None:
        _expect(residual, "residual", torch.float16)
        residual_out = torch.empty_like(residual) if residual_out is None else residual_out
        _expect(residual_out, "residual_out", torch.float16)
    rows = x.numel() // dim if dim else 0
    code = lib().seventy_rms_norm(
        out.data_ptr(),
        residual_out.data_ptr() if residual is not None else None,
        x.data_ptr(),
        residual.data_ptr() if residual is not None else None,
        weight.data_ptr(),
        rows,
        dim,
        eps,
        _stream(x),
    )
    check("rms_norm", code)
    return out, (residual_out if residual is not None else None)


def nvfp4_dequantize(w: Nvfp4Weight, out: torch.Tensor | None = None) -> torch.Tensor:
    _expect(w.packed, "packed", torch.uint8)
    _expect(w.scales, "scales", torch.uint8)
    n, k = w.shape
    out = torch.empty((n, k), dtype=torch.float16, device=w.packed.device) if out is None else out
    _expect(out, "out", torch.float16)
    code = lib().seventy_nvfp4_dequantize(
        out.data_ptr(), w.packed.data_ptr(), w.scales.data_ptr(), w.global_scale, n, k, _stream(out)
    )
    check("nvfp4_dequantize", code)
    return out


_SMS: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SMS:
        _SMS[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SMS[index]


def nvfp4_gemm_config(w: GemmWeight, m: int, device: torch.device) -> tuple[int, int]:
    """(k splits, warps per block) for a weight and batch size (bench/bench_gemm.py --sweep compares the choices):
    about 1100 warps in flight up to 16 rows, about 900 above, and at least 4 (up to 16 rows) or 8 k steps per split."""
    tiles = w.n_padded // 32
    ksteps = w.k // 64
    small = m <= 16
    warps = 8 if small else 4
    splits = round((1088 if small else 900) / tiles)
    return max(1, min(splits, max(1, ksteps // (4 if small else 8)))), warps


def nvfp4_gemm(x: torch.Tensor, w: GemmWeight, splits: int | None = None, warps: int | None = None,
               out: torch.Tensor | None = None, workspace: torch.Tensor | None = None) -> torch.Tensor:
    _expect(x, "x", torch.float16)
    m, k = x.shape
    if k != w.k:
        raise ValueError(f"x has k = {k}, the weight has k = {w.k}")
    auto_splits, auto_warps = nvfp4_gemm_config(w, m, x.device)
    splits = auto_splits if splits is None else splits
    warps = auto_warps if warps is None else warps
    need = lib().seventy_nvfp4_gemm_workspace(m, w.n_padded, splits)
    if need and (workspace is None or workspace.numel() * workspace.element_size() < need):
        workspace = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device)
    out = torch.empty(m, w.n, dtype=torch.float16, device=x.device) if out is None else out
    code = lib().seventy_nvfp4_gemm(
        out.data_ptr(), x.data_ptr(), w.wpk.data_ptr(), w.wsc.data_ptr(), w.alpha.data_ptr(), m, w.n, w.n_padded,
        k, splits, warps, workspace.data_ptr() if need else None,
        workspace.numel() * workspace.element_size() if need else 0, _stream(x),
    )
    check("nvfp4_gemm", code)
    return out


def nvfp4_gemm_dequantize(w: GemmWeight, out: torch.Tensor | None = None) -> torch.Tensor:
    """The dense FP16 weight [n, k] of a repacked weight."""
    out = torch.empty(w.n, w.k, dtype=torch.float16, device=w.wpk.device) if out is None else out
    _expect(out, "out", torch.float16)
    code = lib().seventy_nvfp4_gemm_dequantize(out.data_ptr(), w.wpk.data_ptr(), w.wsc.data_ptr(), w.alpha.data_ptr(),
                                               w.n, w.n_padded, w.k, _stream(out))
    check("nvfp4_gemm_dequantize", code)
    return out


def gdn_conv(y: torch.Tensor, channels: int, conv_w: torch.Tensor, conv_state: torch.Tensor,
             query_start_t: torch.Tensor, context_lens_t: torch.Tensor, state_slots_t: torch.Tensor) -> torch.Tensor:
    """silu(causal depthwise convolution) of the first `channels` columns of y FP16 [T, ld], FP16 [T, channels],
    continuing each sequence from its history in conv_state (updated in place)."""
    _expect(y, "y", torch.float16)
    t = y.shape[0]
    out = torch.empty(t, channels, dtype=torch.float16, device=y.device)
    code = lib().seventy_gdn_conv(out.data_ptr(), conv_state.data_ptr(), y.data_ptr(), y.stride(0), conv_w.data_ptr(),
                                  query_start_t.data_ptr(), context_lens_t.data_ptr(), state_slots_t.data_ptr(),
                                  context_lens_t.numel(), t, channels, conv_w.shape[1], _stream(y))
    check("gdn_conv", code)
    return out


def gdn_gates(y: torch.Tensor, a_off: int, b_off: int, hv: int, a_log: torch.Tensor,
              dt_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """g = -exp(a_log) * softplus(a + dt_bias) and beta = sigmoid(b), FP32 [T, hv], from columns of y FP16."""
    _expect(y, "y", torch.float16)
    t = y.shape[0]
    g = torch.empty(t, hv, dtype=torch.float32, device=y.device)
    beta = torch.empty_like(g)
    code = lib().seventy_gdn_gates(g.data_ptr(), beta.data_ptr(), y.data_ptr(), y.stride(0), a_off, b_off,
                                   a_log.data_ptr(), dt_bias.data_ptr(), t, hv, _stream(y))
    check("gdn_gates", code)
    return g, beta


def gated_rms_norm(x: torch.Tensor, y: torch.Tensor, z_off: int, weight: torch.Tensor, eps: float,
                   sigmoid_gate: bool = False) -> torch.Tensor:
    """rms_norm(x) * weight * silu(z) (sigmoid(z) with sigmoid_gate) for x FP16 [T, hv, 128], z = columns
    z_off + h * 128 of y FP16 [T, ld]."""
    _expect(x, "x", torch.float16)
    t, hv, dv = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    code = lib().seventy_gated_rms_norm(out.data_ptr(), x.data_ptr(), y.data_ptr(), y.stride(0), z_off,
                                        weight.data_ptr(), t, hv, dv, eps, int(sigmoid_gate), _stream(x))
    check("gated_rms_norm", code)
    return out


def gdn_recurrent(
    y: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start: torch.Tensor,
    context_lens: torch.Tensor,
    state_slots: torch.Tensor,
    hk: int,
    hv: int,
    eps: float,
    out: torch.Tensor | None = None,
    commit: bool = True,
    commit_lens: torch.Tensor | None = None,
    sigmoid_gate: bool = False,
    tiled: int = 0,
) -> torch.Tensor | None:
    """Fused Gated DeltaNet decode/verify step; see seventy_gdn_recurrent in csrc/seventy.h. With commit_lens, the
    commit pass of speculative decoding: no outputs, the state takes the first commit_lens[b] rows. tiled > 0: value
    head h goes out at (h % tiled) * (hv / tiled) + h / tiled (a GGUF output projection kept in its blocks)."""
    _expect(y, "y", torch.float16)
    _expect(conv_state, "conv_state", torch.float16)
    _expect(state, "state", torch.float32)
    for name, t in (("conv_weight", conv_weight), ("a_log", a_log), ("dt_bias", dt_bias), ("norm_weight", norm_weight)):
        _expect(t, name, torch.float32)
    for name, t in (("query_start", query_start), ("context_lens", context_lens), ("state_slots", state_slots)):
        _expect(t, name, torch.int32)
    dk, dv = state.shape[2], state.shape[3]
    if commit_lens is None:
        out = torch.empty(y.shape[0], hv * dv, dtype=torch.float16, device=y.device) if out is None else out
    else:
        _expect(commit_lens, "commit_lens", torch.int32)
    code = lib().seventy_gdn_recurrent(
        out.data_ptr() if out is not None else None, conv_state.data_ptr(), state.data_ptr(), y.data_ptr(),
        y.shape[1], conv_weight.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), norm_weight.data_ptr(),
        query_start.data_ptr(), context_lens.data_ptr(), state_slots.data_ptr(),
        commit_lens.data_ptr() if commit_lens is not None else None, 1 if (commit or commit_lens is not None) else 0,
        context_lens.numel(), hk, hv, dk, dv, conv_weight.shape[1], eps, int(sigmoid_gate), tiled, _stream(y),
    )
    check("gdn_recurrent", code)
    return out


def gdn_commit_layers(
    y_all: torch.Tensor,
    conv_all: torch.Tensor,
    state_all: torch.Tensor,
    conv_weight_all: torch.Tensor,
    a_log_all: torch.Tensor,
    dt_bias_all: torch.Tensor,
    norm_all: torch.Tensor,
    query_start: torch.Tensor,
    context_lens: torch.Tensor,
    state_slots: torch.Tensor,
    commit_lens: torch.Tensor,
    hk: int,
    hv: int,
    eps: float,
) -> None:
    """The commit pass of gdn_recurrent for the first y_all.shape[0] Gated DeltaNet layers in one launch; see
    seventy_gdn_commit_layers in csrc/seventy.h. y_all: [layers, T, ld]; conv_all, state_all: the caches of all
    layers; the parameters stacked per layer: conv weights [layers, conv_dim, taps], a_log and dt_bias
    [layers, hv], norm [layers, dv]."""
    _expect(y_all, "y_all", torch.float16)
    _expect(conv_all, "conv_all", torch.float16)
    _expect(state_all, "state_all", torch.float32)
    for name, x in (("conv_weight_all", conv_weight_all), ("a_log_all", a_log_all), ("dt_bias_all", dt_bias_all),
                    ("norm_all", norm_all)):
        _expect(x, name, torch.float32)
    for name, x in (("query_start", query_start), ("context_lens", context_lens), ("state_slots", state_slots),
                    ("commit_lens", commit_lens)):
        _expect(x, name, torch.int32)
    layers, tokens, ld = y_all.shape
    dk, dv = state_all.shape[3], state_all.shape[4]
    if (conv_all.shape[0] < layers or state_all.shape[0] < layers or conv_weight_all.shape[0] < layers
            or a_log_all.shape != (layers, hv) or dt_bias_all.shape != (layers, hv) or norm_all.shape != (layers, dv)):
        raise ValueError("gdn_commit_layers: per-layer arrays do not match the layer count")
    code = lib().seventy_gdn_commit_layers(
        conv_all.data_ptr(), state_all.data_ptr(), y_all.data_ptr(), ld, tokens * ld, conv_all.stride(0),
        state_all.stride(0), conv_weight_all.data_ptr(), a_log_all.data_ptr(), dt_bias_all.data_ptr(),
        norm_all.data_ptr(), query_start.data_ptr(), context_lens.data_ptr(), state_slots.data_ptr(),
        commit_lens.data_ptr(), context_lens.numel(), layers, hk, hv, dk, dv, conv_weight_all.shape[2], eps,
        _stream(y_all),
    )
    check("gdn_commit_layers", code)


def _kv_args(k_cache, v_cache, k_scale, v_scale):
    if k_cache.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 KV caches need their scales")
        return k_scale.data_ptr(), v_scale.data_ptr(), 1
    if k_cache.dtype != torch.float16:
        raise ValueError(f"KV caches must be float16 or int8, not {k_cache.dtype}")
    return None, None, 0


def attn_prep(qkv: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor, positions: torch.Tensor,
              inv_freq: torch.Tensor, section: tuple[int, int, int], slots: torch.Tensor, k_cache: torch.Tensor,
              v_cache: torch.Tensor, hq: int, hkv: int, eps: float, k_scale: torch.Tensor | None = None,
              v_scale: torch.Tensor | None = None, rope_scale: float = 1.0, kv_split: int = 1,
              kv_part: int = 0) -> torch.Tensor:
    """Normed, rotated queries [T, hq, 256]; keys and values written to the caches at `slots` (int32 [T]).
    rope_scale multiplies cos and sin (YaRN's attention factor). With kv_split > 1, only the slots s with
    s % kv_split == kv_part, at row s // kv_split (seventy_attn_prep_split)."""
    _expect(qkv, "qkv", torch.float16)
    _expect(positions, "positions", torch.int64)
    _expect(slots, "slots", torch.int32)
    t = qkv.shape[0]
    q = torch.empty(t, hq, 256, dtype=torch.float16, device=qkv.device)
    ks, vs, kind = _kv_args(k_cache, v_cache, k_scale, v_scale)
    code = lib().seventy_attn_prep_split(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(), qkv.shape[1],
        q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), positions.shape[1], inv_freq.data_ptr(), rope_scale,
        section[1], section[2], 2 * inv_freq.numel(), slots.data_ptr(), t, hq, hkv, 256, eps, kv_split, kv_part,
        _stream(qkv),
    )
    check("attn_prep", code)
    return q


def decode_attention_splits(num_seqs: int, hkv: int, device: torch.device) -> int:
    """Context splits per sequence for the decode kernel: about two blocks per SM in total. (The verify kernel runs
    one block per SM, so it takes one split per SM.)"""
    return max(1, min(256, round(2 * _sm_count(device) / max(1, num_seqs * hkv))))


VERIFY_MIN_SPLIT_KEYS = 128


def decode_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                     block_tables: torch.Tensor, query_start: torch.Tensor, context_lens: torch.Tensor,
                     max_query_len: int, max_blocks: int, scale: float, k_scale: torch.Tensor | None = None,
                     v_scale: torch.Tensor | None = None, min_split_keys: int | None = None) -> torch.Tensor:
    """Gated attention output [T, hq * 256] for steps with few new tokens per sequence."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    if max_query_len > 1:
        splits = max(1, min(256, round(_sm_count(q.device) / max(1, context_lens.numel() * hkv))))
    else:
        splits = decode_attention_splits(context_lens.numel(), hkv, q.device)
    if max_blocks:
        splits = max(1, min(splits, max_blocks // 2))
    need = lib().seventy_decode_attention_workspace(t, hq, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    ks, vs, kind = _kv_args(k_cache, v_cache, k_scale, v_scale)
    common = (out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
              qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], query_start.data_ptr(),
              context_lens.data_ptr(), context_lens.numel(), t, max_query_len, block_size, hq, hkv, 256, splits)
    if max_query_len > 1:
        code = lib().seventy_verify_attention(*common, min_split_keys or VERIFY_MIN_SPLIT_KEYS, scale, ws.data_ptr(),
                                              ws.numel() * 4, _stream(q))
    else:
        code = lib().seventy_decode_attention(*common, scale, ws.data_ptr(), ws.numel() * 4, _stream(q))
    check("decode_attention", code)
    return out


def topk(x: torch.Tensor, k: int, id_offset: int = 0, ids: torch.Tensor | None = None
         ) -> tuple[torch.Tensor, torch.Tensor]:
    """(values FP32 [rows, k], ids int32 [rows, k]) of the k <= 64 largest values of each row of FP32 x [rows, n],
    by value descending and then id ascending (the first is the argmax with the smallest id). The id of element e is
    ids[row, e] (int32, negative ids skipped) or id_offset + e."""
    rows, n = x.shape
    if x.dtype != torch.float32 or x.stride(1) != 1 or (ids is not None and (ids.dtype != torch.int32
                                                                              or ids.stride(1) != 1)):
        raise ValueError("topk takes FP32 rows (and int32 ids) with unit column stride")
    values = torch.empty(rows, k, dtype=torch.float32, device=x.device)
    out_ids = torch.empty(rows, k, dtype=torch.int32, device=x.device)
    need = lib().seventy_topk_workspace(rows, n, k)
    ws = torch.empty(max(1, need // 4), dtype=torch.float32, device=x.device) if need else None
    code = lib().seventy_topk(values.data_ptr(), out_ids.data_ptr(), x.data_ptr(), x.stride(0),
                              ids.data_ptr() if ids is not None else None, ids.stride(0) if ids is not None else 0,
                              rows, n, k, id_offset, ws.data_ptr() if ws is not None else None, need, _stream(x))
    check("topk", code)
    return values, out_ids


def spec_accept(pred: torch.Tensor, vals: torch.Tensor, idx: torch.Tensor, drafts: torch.Tensor, q: torch.Tensor,
                cand: torch.Tensor, temp: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, min_p: torch.Tensor,
                u_accept: torch.Tensor, u_residual: torch.Tensor, stop: torch.Tensor, limit: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """device_accept_top followed by cut_at_stops (seventy/engine/spec.py) in one kernel: (accepted drafts after the
    cut int64 [B], new tokens int64 [B, k + 1])."""
    b, k1, top = vals.shape
    k = k1 - 1
    c = q.shape[-1]
    if drafts.stride(1) != 1:
        drafts = drafts.contiguous()
    n = torch.empty(b, dtype=torch.int64, device=vals.device)
    new = torch.empty(b, k1, dtype=torch.int64, device=vals.device)
    t = [pred.contiguous(), vals.contiguous(), idx.contiguous()]
    rest = [q.float().contiguous(), cand.contiguous(), temp.float().contiguous(), top_k.contiguous(),
            top_p.float().contiguous(), min_p.float().contiguous(), u_accept.float().contiguous(),
            u_residual.float().contiguous()]
    st, lim = stop.contiguous(), limit.contiguous()
    code = lib().seventy_spec_accept(n.data_ptr(), new.data_ptr(), *(x.data_ptr() for x in t), drafts.data_ptr(),
                                     drafts.stride(0), *(x.data_ptr() for x in rest), st.data_ptr(), st.shape[1],
                                     lim.data_ptr(), b, k, top, c, _stream(vals))
    check("spec_accept", code)
    return n, new


def drafter_walk(anchors: torch.Tensor, values: torch.Tensor, ids: torch.Tensor, hid: torch.Tensor,
                 pred: torch.Tensor, succ: torch.Tensor, temps: torch.Tensor, gumbel: torch.Tensor | None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """The DFlash2 selector walk (Drafter.walk) in one kernel: (tokens int64 [b, n], probs FP32 [b, n, k])."""
    b, n, k = ids.shape
    rank = pred.shape[1]
    tokens = torch.empty(b, n, dtype=torch.int64, device=ids.device)
    probs = torch.empty(b, n, k, dtype=torch.float32, device=ids.device)
    args = [anchors.contiguous(), values.float().contiguous(), ids.contiguous(), hid.float().contiguous(),
            pred.contiguous(), succ.contiguous(), temps.float().contiguous()]
    g = gumbel.float().contiguous() if gumbel is not None else None
    code = lib().seventy_drafter_walk(tokens.data_ptr(), probs.data_ptr(), *(a.data_ptr() for a in args),
                                      g.data_ptr() if g is not None else None, b, n, k, rank, _stream(ids))
    check("drafter_walk", code)
    return tokens, probs


_last_tiles: tuple = (None, None)


def prefill_tiles(query_start: list[int], device) -> torch.Tensor:
    """(sequence, first new token) of every 64-token query tile, int32 [tiles, 2]. The last result is kept, so the
    layers of one step copy it to the device once."""
    global _last_tiles
    key = (tuple(query_start), str(device))
    if _last_tiles[0] == key:
        return _last_tiles[1]
    tiles = [(b, q0) for b in range(len(query_start) - 1) for q0 in range(0, query_start[b + 1] - query_start[b], 64)]
    out = torch.tensor(tiles, dtype=torch.int32, device=device).view(-1, 2)
    _last_tiles = (key, out)
    return out


GROUPED_ROWS = 48
GROUPED_MIN_BLOCKS = 1024


_last_groups: tuple = (None, None)


def prefill_groups(query_start: list[int], context_lens: list[int], size: int, device) -> tuple[torch.Tensor, int]:
    """Groups of at most `size` new tokens per sequence for seventy_grouped_attention, int32 [3, groups + 1] on the
    device: block-table rows, first token rows (and the end), cached keys before the first token. The last result
    is kept, so the layers of one step copy it to the device once."""
    global _last_groups
    key = (tuple(query_start), tuple(context_lens), size, str(device))
    if _last_groups[0] == key:
        return _last_groups[1]
    rows, start, ctx = [], [0], []
    for b in range(len(query_start) - 1):
        q0, q1 = query_start[b], query_start[b + 1]
        for t in range(q0, q1, size):
            rows.append(b)
            ctx.append(context_lens[b] + t - q0)
            start.append(min(t + size, q1))
    rows.append(0)
    ctx.append(0)
    result = torch.tensor([rows, start, ctx], dtype=torch.int32).to(device), len(rows) - 1
    _last_groups = (key, result)
    return result


def grouped_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                      block_tables: torch.Tensor, query_start: list[int], context_lens: list[int], scale: float,
                      k_scale: torch.Tensor, v_scale: torch.Tensor, splits: int | None = None) -> torch.Tensor:
    """Gated causal attention output [T, hq * 256] for prefill steps over INT8 caches, on the verify kernel."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    size = GROUPED_ROWS // (hq // hkv)
    groups, n = prefill_groups(query_start, context_lens, size, q.device)
    if splits is None:
        splits = max(1, min(64, -(-GROUPED_MIN_BLOCKS // (n * hkv))))
    ws = torch.empty(t * hq * splits * 258 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_grouped_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
        qkv.data_ptr(), qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], groups[0].data_ptr(),
        groups[1].data_ptr(), groups[2].data_ptr(), n, t, size, block_size, hq, hkv, 256, splits,
        VERIFY_MIN_SPLIT_KEYS, scale, ws.data_ptr(), ws.numel() * 4, _stream(q),
    )
    check("grouped_attention", code)
    return out


PREFILL_MIN_SPLIT_TILES = 8
PREFILL_GROUPED_MAX_TOKENS = 4
PREFILL_SPLIT_OVERHEAD = 8.0


def prefill_splits(tiles: int, keys: int, device) -> int:
    """Key splits for seventy_prefill_attention: the count s that minimizes waves(tiles * s blocks) * (overhead +
    key tiles per split), with at least PREFILL_MIN_SPLIT_TILES key tiles of 32 per split. The overhead (Q staging,
    the epilogue and the merge, in key tiles) is PREFILL_SPLIT_OVERHEAD."""
    sms = _sm_count(device)
    key_tiles = -(-keys // 32)
    best, best_cost = 1, None
    for s in range(1, max(1, min(256, key_tiles // PREFILL_MIN_SPLIT_TILES)) + 1):
        cost = -(-tiles * s // sms) * (PREFILL_SPLIT_OVERHEAD + key_tiles / s)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


_last_prefill_tiles: tuple = (None, None)


def prefill_attention_tiles(query_start: list[int], hq: int, hkv: int, device) -> torch.Tensor:
    """The tiles of seventy_prefill_attention, int32 [tiles, 4] {sequence, first token, first head, heads << 8 |
    tokens}: 64 tokens of one head, and for the last tokens of a sequence (fewer than 64) the packed tiles of
    64 // (hq / hkv) tokens times the hq / hkv heads of a KV head, if they need fewer blocks. The last result is
    kept, so the layers of one step copy it to the device once."""
    global _last_prefill_tiles
    key = (tuple(query_start), hq, hkv, str(device))
    if _last_prefill_tiles[0] == key:
        return _last_prefill_tiles[1]
    g = hq // hkv
    per = 64 // g
    tiles = []
    for b in range(len(query_start) - 1):
        n = query_start[b + 1] - query_start[b]
        full = n // 64
        tiles += [(b, 64 * i, h, 1 << 8 | 64) for i in range(full) for h in range(hq)]
        rest, q0 = n - 64 * full, 64 * full
        if rest == 0:
            continue
        packed = -(-rest // per)
        if packed * hkv < hq:
            tiles += [(b, q0 + per * i, kh * g, g << 8 | min(per, rest - per * i)) for i in range(packed)
                      for kh in range(hkv)]
        else:
            tiles += [(b, q0, h, 1 << 8 | rest) for h in range(hq)]
    out = torch.tensor(tiles, dtype=torch.int32, device=device).view(-1, 4)
    _last_prefill_tiles = (key, out)
    return out


def prefill_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                      block_tables: torch.Tensor, query_start: list[int], query_start_t: torch.Tensor,
                      context_lens_t: torch.Tensor, context_lens: list[int], scale: float, k_scale: torch.Tensor,
                      v_scale: torch.Tensor, splits: int | None = None) -> torch.Tensor:
    """Gated causal attention output [T, hq * 256] for prefill steps over INT8 caches, on the split-D kernel, with
    the keys split as prefill_splits chooses."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    tiles = prefill_attention_tiles(query_start, hq, hkv, q.device)
    n = tiles.shape[0]
    if splits is None:
        keys = max(c + query_start[b + 1] - query_start[b] for b, c in enumerate(context_lens))
        splits = prefill_splits(n, keys, q.device)
    ws = torch.empty(t * hq * splits * 258 if splits > 1 else 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_prefill_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
        qkv.data_ptr(), qkv.shape[1], tiles.data_ptr(), n, block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), t, block_size, hq, hkv, 256, splits, 1, 0, 64, scale,
        ws.data_ptr() if splits > 1 else None, ws.numel() * 4 if splits > 1 else 0, _stream(q),
    )
    check("prefill_attention", code)
    return out


VERIFY_SPLITD = os.environ.get("SEVENTY_VERIFY_ATTN", "splitd") == "splitd"
VERIFY_MIN_SPLIT_TILES = 4
VERIFY_SPLITD_ROWS = 32
_split_context = os.environ.get("SEVENTY_VERIFY_SPLITD_CONTEXT")
VERIFY_SPLITD_CONTEXT = int(_split_context) if _split_context else None
_verify_tiles: dict = {}


def verify_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                     block_tables: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor,
                     tokens: int, scale: float, k_scale: torch.Tensor, v_scale: torch.Tensor) -> torch.Tensor:
    """Gated causal attention [T, hq * 256] over INT8 caches for steps with the same number of new tokens per
    sequence, at most 48 rows per KV head (speculative verify, and decode steps of one token per sequence, where it
    is faster than the decode kernel): seventy_verify_attention_hybrid. All sequences run on the split-D kernel when
    a KV head has more than VERIFY_SPLITD_ROWS query rows (hq / hkv times the tokens per sequence), else on the
    verify kernel, which is faster with fewer rows at every context length; SEVENTY_VERIFY_SPLITD_CONTEXT instead
    puts the sequences with at least that many cached keys on the split-D kernel. The number of key splits is fixed
    (about one block per SM), so the launch suits CUDA graphs. The tiles of a shape are made once and kept (graphs
    hold their addresses)."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    seqs = context_lens_t.numel()
    key = (seqs, tokens, hq, hkv, str(q.device))
    tiles = _verify_tiles.get(key)
    if tiles is None:
        tiles = _verify_tiles[key] = prefill_attention_tiles([i * tokens for i in range(seqs + 1)], hq, hkv,
                                                             q.device).clone()
    n = tiles.shape[0]
    splits = max(2, min(128, round(_sm_count(q.device) / max(1, n))))
    split_context = VERIFY_SPLITD_CONTEXT
    if split_context is None:
        split_context = 0 if hq // hkv * tokens > VERIFY_SPLITD_ROWS else 1 << 30
    ws = torch.empty(t * hq * splits * 258, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_verify_attention_hybrid(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
        qkv.data_ptr(), qkv.shape[1], tiles.data_ptr(), n, block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), seqs, t, tokens, block_size, hq, hkv, splits,
        VERIFY_MIN_SPLIT_TILES, 2 if splits >= 40 else 0, VERIFY_MIN_SPLIT_KEYS, split_context, scale,
        ws.data_ptr(), ws.numel() * 4, _stream(q),
    )
    check("verify_attention", code)
    return out


def flash_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    block_tables: torch.Tensor, query_start: list[int], query_start_t: torch.Tensor,
                    context_lens_t: torch.Tensor, scale: float, k_scale: torch.Tensor | None = None,
                    v_scale: torch.Tensor | None = None, context_lens: list[int] | None = None) -> torch.Tensor:
    """Gated causal attention output [T, hq * 256] for prefill steps. With INT8 caches and the host context lengths,
    it runs on the split-D kernel (prefill_attention), or on the verify kernel (grouped_attention) when no sequence
    has more than PREFILL_GROUPED_MAX_TOKENS new tokens. SEVENTY_PREFILL_ATTN=grouped always takes the verify kernel,
    SEVENTY_PREFILL_ATTN=tiles the per-head prefill kernel."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    mode = os.environ.get("SEVENTY_PREFILL_ATTN")
    fast = (k_cache.dtype == torch.int8 and context_lens is not None and hq % hkv == 0
            and block_size & (block_size - 1) == 0 and mode not in ("tiles", "wmma"))
    tiny = max(b - a for a, b in zip(query_start, query_start[1:])) <= PREFILL_GROUPED_MAX_TOKENS
    if fast and mode != "grouped" and not (tiny and hq // hkv <= GROUPED_ROWS):
        return prefill_attention(q, qkv, k_cache, v_cache, block_tables, query_start, query_start_t, context_lens_t,
                                 context_lens, scale, k_scale, v_scale)
    if fast and hq // hkv <= GROUPED_ROWS:
        return grouped_attention(q, qkv, k_cache, v_cache, block_tables, query_start, context_lens, scale, k_scale,
                                 v_scale)
    tiles = prefill_tiles(query_start, q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    ks, vs, kind = _kv_args(k_cache, v_cache, k_scale, v_scale)
    code = lib().seventy_flash_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
        qkv.shape[1], tiles.data_ptr(), tiles.shape[0], block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), block_size, hq, hkv, 256, scale, _stream(q),
    )
    check("flash_attention", code)
    return out


class DenseWeight:
    """An FP16 weight [n, k] repacked for seventy_dense_gemm: [n_padded / 32, k / 64, 32 lanes, 64 halves], with its
    own zeroed counters per 32-column tile for the k-split kernel (seventy_dense_gemm_wk: one call at a time per
    weight, on any stream)."""

    def __init__(self, w: torch.Tensor):
        if w.dtype != torch.float16 or w.dim() != 2 or w.shape[1] % 64:
            raise ValueError("dense GEMM weights must be FP16 [n, k] with k a multiple of 64")
        n, k = w.shape
        n_padded = -(-n // 32) * 32
        padded = torch.zeros(n_padded, k, dtype=w.dtype, device=w.device)
        padded[:n] = w
        lanes = torch.tensor([8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >= 16) for l in range(32)], device=w.device)
        tiles = padded.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        self.wpk, self.n, self.k, self.n_padded = tiles, n, k, n_padded
        self.counters = torch.zeros(n_padded // 32, dtype=torch.int32, device=w.device)


_LANES = [8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >= 16) for l in range(32)]


_UNPACK_INDEX: dict = {}


def dense_unpack(w: DenseWeight) -> torch.Tensor:
    """The FP16 weight [n, k] of a packed DenseWeight. The lane index stays on the device (safe in graph capture
    once made)."""
    inv = _UNPACK_INDEX.get(w.wpk.device)
    if inv is None:
        cpu = torch.empty(32, dtype=torch.long)
        cpu[torch.tensor(_LANES)] = torch.arange(32)
        inv = _UNPACK_INDEX[w.wpk.device] = cpu.to(w.wpk.device)
    rows = w.wpk.permute(0, 2, 1, 3)[:, inv].reshape(w.n_padded, w.k)
    return rows[: w.n]


class DenseWeightFP8:
    """An FP16 weight [n, k] quantized to FP8 E4M3 with one scale per output row (the speculative drafter only:
    lossy), packed for seventy_dense_gemm_fp8 as [n_padded / 32, k / 64, 32 lanes, 64 bytes] (the DenseWeight
    layout, one byte per value). col_scale: FP32 [n_padded], the row scale times 2^8 (the kernel's E4M3 decoding
    gives value * 2^-8). Rows are quantized in chunks, so a large weight needs little extra memory."""

    def __init__(self, w: torch.Tensor, chunk: int = 8192):
        if w.dtype != torch.float16 or w.dim() != 2 or w.shape[1] % 64:
            raise ValueError("dense GEMM weights must be FP16 [n, k] with k a multiple of 64")
        n, k = w.shape
        n_padded = -(-n // 32) * 32
        q = torch.zeros(n_padded, k, dtype=torch.uint8, device=w.device)
        scale = torch.zeros(n_padded, dtype=torch.float32, device=w.device)
        for r in range(0, n, chunk):
            part = w[r : r + chunk].float()
            s = part.abs().amax(-1) / 448.0
            q[r : r + part.shape[0]] = (part / s.clamp(min=1e-30)[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
            scale[r : r + part.shape[0]] = s
        lanes = torch.tensor(_LANES, device=w.device)
        self.wpk = q.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        self.col_scale = scale * 256.0
        self.n, self.k, self.n_padded = n, k, n_padded

    @classmethod
    def from_fp8(cls, values: torch.Tensor, row_scale: torch.Tensor) -> "DenseWeightFP8":
        """Pack FP8 E4M3 weights as stored ([n, k] bytes, uint8 or float8_e4m3fn) with one FP32 scale per row
        (W = value * row_scale): no rounding, so FP8 checkpoints keep their exact weights."""
        values = values.view(torch.uint8)
        n, k = values.shape
        if k % 64:
            raise ValueError("dense GEMM weights must have k a multiple of 64")
        n_padded = -(-n // 32) * 32
        q = torch.zeros(n_padded, k, dtype=torch.uint8, device=values.device)
        q[:n] = values
        scale = torch.zeros(n_padded, dtype=torch.float32, device=values.device)
        scale[:n] = row_scale.float().to(values.device)
        lanes = torch.tensor(_LANES, device=values.device)
        out = cls.__new__(cls)
        out.wpk = q.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        out.col_scale = scale * 256.0
        out.n, out.k, out.n_padded = n, k, n_padded
        return out

    @classmethod
    def from_dense(cls, w: "DenseWeight", chunk_tiles: int = 256) -> "DenseWeightFP8":
        """The FP8 version of a packed FP16 weight (unpacked one group of tiles at a time)."""
        inv = torch.empty(32, dtype=torch.long)
        inv[torch.tensor(_LANES)] = torch.arange(32)
        inv = inv.to(w.wpk.device)
        tiles = w.n_padded // 32
        parts = []
        for t in range(0, tiles, chunk_tiles):
            blk = w.wpk[t : t + chunk_tiles].permute(0, 2, 1, 3)[:, inv]
            parts.append(cls(blk.reshape(-1, w.k)))
        out = cls.__new__(cls)
        out.wpk = torch.cat([p.wpk for p in parts])
        out.col_scale = torch.cat([p.col_scale for p in parts])
        out.n, out.k, out.n_padded = w.n, w.k, w.n_padded
        return out

    def dequantize(self) -> torch.Tensor:
        """FP32 [n, k] of the quantized values (for tests)."""
        inv = torch.empty(32, dtype=torch.long)
        inv[torch.tensor(_LANES)] = torch.arange(32)
        q = self.wpk.permute(0, 2, 1, 3)[:, inv.to(self.wpk.device)].reshape(self.n_padded, self.k)
        vals = q.view(torch.float8_e4m3fn).float() * (self.col_scale / 256.0)[:, None]
        return vals[: self.n]


FP8_WK = os.environ.get("SEVENTY_DRAFTER_FP8_WK", "1") != "0"
_COUNTERS: dict = {}


def _tile_counters(device: torch.device, tiles: int) -> torch.Tensor:
    """The per-tile counters of seventy_dense_gemm_fp8_wk on a device: zero between calls, shared by all calls on
    the device (they run one after another on one stream)."""
    if tiles > 1 << 16:
        raise ValueError(f"dense_gemm_fp8_wk: {tiles} column tiles, at most {1 << 16}")
    c = _COUNTERS.get(device)
    if c is None:
        c = _COUNTERS[device] = torch.zeros(1 << 16, dtype=torch.int32, device=device)
    return c


DENSE_WK_SPLIT = os.environ.get("SEVENTY_DENSE_WK_SPLIT", "1") == "1"
"""FP16 weights of fewer than 100 column tiles (3200 columns) with at most 64 rows take seventy_dense_gemm_wk: 4 warps
per 32-column tile and k split over about 80 / tiles blocks (at most k / 256), the last block of a tile adding the
partials, no reduce kernel; the split follows the weight only, so each row's sums are the same for any number of
rows. Other shapes take the other dense_gemm kernels. 0: the other kernels everywhere (SEVENTY_DENSE_WK_SPLIT)."""


def fp8_wk_config(m: int, tiles: int, ksteps: int) -> tuple[int, int] | None:
    """(warps per block, k splits) for seventy_dense_gemm_fp8_wk, or None where the block-staged kernel
    (seventy_dense_gemm_fp8) is faster: from 32 rows up on wide weights, where the warp-split kernel reads the
    activations once per 32-column tile."""
    if m > 16 and (ksteps >= 200 or tiles >= 1000 or (m > 32 and tiles >= 200)):
        return None
    if tiles <= 64 and m > 16 and ksteps >= 12:
        return 4, 3
    return (8 if tiles <= 100 else 4 if tiles <= 200 else 2), 1


def dense_gemm(x: torch.Tensor, w: "DenseWeight | DenseWeightFP8", out_fp32: bool = True,
               row_scale: torch.Tensor | None = None, fp8_config: tuple[int, int] | None = None,
               out: torch.Tensor | None = None) -> torch.Tensor:
    """x [m <= 64, k] (FP16) @ w^T, FP32 accumulation, times row_scale[m] (FP32) when given. FP8 weights
    (DenseWeightFP8) use seventy_dense_gemm_fp8_wk with (warps, splits) from fp8_wk_config or fp8_config. out: FP16
    weights only, a [m, n] tensor (rows may be strided, as the columns of a wider output) in the dtype of out_fp32."""
    _expect(x, "x", torch.float16)
    m, k = x.shape
    if k != w.k:
        raise ValueError(f"x has k = {k}, the weight has k = {w.k}")
    if row_scale is not None:
        _expect(row_scale, "row_scale", torch.float32)
    tiles = w.n_padded // 32
    counters = getattr(w, "counters", None)
    if (DENSE_WK_SPLIT and not isinstance(w, DenseWeightFP8) and m <= 64 and tiles < 100 and k // 64 >= 4
            and counters is not None and counters.device == x.device):
        splits = max(1, min(round(80 / tiles), (k // 64) // 4))
        if out is not None and (out.stride(1) != 1 or tuple(out.shape) != (m, w.n)
                                or out.dtype != (torch.float32 if out_fp32 else torch.float16)):
            raise ValueError("dense_gemm: out must be [m, n] with unit column stride, in the output dtype")
        out = out if out is not None else torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16,
                                                      device=x.device)
        need = lib().seventy_dense_gemm_wk_workspace(m, w.n_padded, splits)
        ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
        check("dense_gemm_wk", lib().seventy_dense_gemm_wk(
            out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(), m, w.n, w.n_padded, k, splits, 4,
            ws.data_ptr() if ws is not None else None, need, counters.data_ptr(),
            row_scale.data_ptr() if row_scale is not None else None, out.stride(0), _stream(x)))
        return out
    small = m <= 16
    warps = 8 if small else 4
    splits = max(1, min(round((1088 if small else 900) / tiles), max(1, (k // 64) // (4 if small else 8))))
    if not isinstance(w, DenseWeightFP8) and tiles >= 100 and k // 64 >= 8:
        splits = 1
        if tiles >= 1000:
            warps = 8 if small else 2
        elif m > 32 and tiles >= 200:
            splits = max(1, min(round(900 / tiles), max(1, (k // 64) // 8)))
        else:
            warps = 2 if small or tiles >= 200 else 4
    if out is not None and (isinstance(w, DenseWeightFP8) or out.stride(1) != 1 or tuple(out.shape) != (m, w.n)
                            or out.dtype != (torch.float32 if out_fp32 else torch.float16)):
        raise ValueError("dense_gemm: out must be [m, n] with unit column stride, in the output dtype, FP16 weights")
    out = out if out is not None else torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16,
                                                  device=x.device)
    rs = row_scale.data_ptr() if row_scale is not None else None
    wk = fp8_config or (fp8_wk_config(m, tiles, k // 64) if isinstance(w, DenseWeightFP8) and FP8_WK else None)
    if isinstance(w, DenseWeightFP8) and wk is not None:
        warps, splits = wk
        need = lib().seventy_dense_gemm_fp8_wk_workspace(m, w.n_padded, splits)
        ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
        code = lib().seventy_dense_gemm_fp8_wk(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(),
                                               w.col_scale.data_ptr(), m, w.n, w.n_padded, k, splits, warps,
                                               ws.data_ptr() if ws is not None else None, need,
                                               _tile_counters(x.device, tiles).data_ptr(), rs, _stream(x))
        check("dense_gemm_fp8_wk", code)
        return out
    need = lib().seventy_dense_gemm_workspace(m, w.n_padded, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
    wsp = ws.data_ptr() if ws is not None else None
    if isinstance(w, DenseWeightFP8):
        code = lib().seventy_dense_gemm_fp8(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(),
                                            w.col_scale.data_ptr(), m, w.n, w.n_padded, k, splits, warps, wsp, need,
                                            rs, _stream(x))
        check("dense_gemm_fp8", code)
        return out
    code = lib().seventy_dense_gemm(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(), m, w.n,
                                    w.n_padded, k, splits, warps, wsp, need, rs, out.stride(0), _stream(x))
    check("dense_gemm", code)
    return out


def drafter_norm(x: torch.Tensor, weight: torch.Tensor, eps: float,
                 residual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """RMS norm of x (+ residual, FP32) with an FP32 weight: (FP16 output, the new FP32 residual or None)."""
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("drafter_norm takes FP16 or FP32 input")
    x = x.contiguous()
    rows, dim = x.shape
    out = torch.empty(rows, dim, dtype=torch.float16, device=x.device)
    res_out = torch.empty(rows, dim, dtype=torch.float32, device=x.device) if residual is not None else None
    if residual is not None:
        _expect(residual, "residual", torch.float32)
    code = lib().seventy_drafter_norm(out.data_ptr(), res_out.data_ptr() if res_out is not None else None,
                                      x.data_ptr(), 1 if x.dtype == torch.float32 else 0,
                                      residual.data_ptr() if residual is not None else None, weight.data_ptr(),
                                      rows, dim, eps, _stream(x))
    check("drafter_norm", code)
    return out, res_out


def drafter_conv(x: torch.Tensor, base: torch.Tensor, delta: torch.Tensor, group_size: int, block: int,
                 out_fp32: bool) -> torch.Tensor:
    """The two-tap grouped convolution (csrc/drafter.cu). base: FP32 [2, channels]; delta: FP32 [rows, 2, groups]
    (a row-strided view is fine)."""
    x = x.contiguous()
    rows, channels = x.shape
    groups = delta.shape[-1]
    if delta.stride(-1) != 1 or delta.stride(-2) != groups or delta.dtype != torch.float32:
        raise ValueError("delta must be FP32 [rows, 2, groups] with contiguous groups")
    base = base.contiguous()
    out = torch.empty(rows, channels, dtype=torch.float32 if out_fp32 else torch.float16, device=x.device)
    code = lib().seventy_drafter_conv(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(),
                                      1 if x.dtype == torch.float32 else 0, base.data_ptr(), delta.data_ptr(),
                                      delta.stride(0), rows, groups, group_size, block, _stream(x))
    check("drafter_conv", code)
    return out


def drafter_qk(q: torch.Tensor | None, kv: torch.Tensor, q_norm: torch.Tensor | None, k_norm: torch.Tensor,
               positions: torch.Tensor, slots: torch.Tensor, inv_freq: torch.Tensor, k_ring: torch.Tensor,
               v_ring: torch.Tensor, heads: int, kv_heads: int, eps: float) -> torch.Tensor | None:
    """Norm and rotary for the query heads (returned, FP16 [rows, heads, 128]) and the key heads, and K and V into
    the layer's rings [slots, ring, kv_heads, 128] at position % ring. q: FP32 [rows, heads * 128]; kv: FP32
    [rows, 2 * kv_heads * 128]; both may be row-strided views."""
    rows = kv.shape[0]
    d = 128
    ring = k_ring.shape[1]
    if kv.stride(-1) != 1 or (q is not None and q.stride(-1) != 1):
        raise ValueError("q and kv rows must be contiguous")
    positions = positions.to(torch.int64).contiguous()
    slots = slots.to(torch.int64).contiguous()
    q_out = torch.empty(rows, heads, d, dtype=torch.float16, device=kv.device) if q is not None else None
    code = lib().seventy_drafter_qk(q_out.data_ptr() if q_out is not None else None, k_ring.data_ptr(),
                                    v_ring.data_ptr(), q.data_ptr() if q is not None else None,
                                    q.stride(0) if q is not None else 0, kv.data_ptr(), kv.stride(0),
                                    q_norm.data_ptr() if q_norm is not None else None, k_norm.data_ptr(),
                                    positions.data_ptr(), slots.data_ptr(), inv_freq.data_ptr(), rows,
                                    heads if q is not None else 0, kv_heads, d, ring, eps, _stream(kv))
    check("drafter_qk", code)
    return q_out


def drafter_attention(q: torch.Tensor, k_ring: torch.Tensor, v_ring: torch.Tensor, slots: torch.Tensor,
                      starts: torch.Tensor, block: int, window: int, scale: float) -> torch.Tensor:
    """Block attention of the drafter over its rings: q FP16 [seqs * block, heads, 128] -> FP16
    [seqs * block, heads * 128]."""
    _expect(q, "q", torch.float16)
    rows, heads, d = q.shape
    seqs = rows // block
    kv_heads, ring = k_ring.shape[2], k_ring.shape[1]
    slots = slots.to(torch.int64).contiguous()
    starts = starts.to(torch.int64).contiguous()
    groups = lib().seventy_drafter_attention_groups(heads, kv_heads, block)
    splits = lib().seventy_drafter_attention_splits(seqs, groups, block, window)
    need = lib().seventy_drafter_attention_workspace(seqs, groups, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(rows, heads * d, dtype=torch.float16, device=q.device)
    code = lib().seventy_drafter_attention(out.data_ptr(), q.data_ptr(), k_ring.data_ptr(), v_ring.data_ptr(),
                                           slots.data_ptr(), starts.data_ptr(), seqs, heads, kv_heads, d, block,
                                           window, ring, scale, ws.data_ptr(), need, _stream(q))
    check("drafter_attention", code)
    return out


def silu_mul_scale(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(gate) * up of FP32 [rows, 2 * inter], scaled per row into the FP16 range: (FP16 [rows, inter], FP32
    scale [rows])."""
    _expect(gate_up, "gate_up", torch.float32)
    gate_up = gate_up.contiguous()
    rows, two = gate_up.shape
    out = torch.empty(rows, two // 2, dtype=torch.float16, device=gate_up.device)
    scale = torch.empty(rows, dtype=torch.float32, device=gate_up.device)
    check("silu_mul_scale", lib().seventy_silu_mul_scale(out.data_ptr(), scale.data_ptr(), gate_up.data_ptr(), rows,
                                                         two // 2, _stream(gate_up)))
    return out, scale


def loop_mix_norm(x: torch.Tensor, scale: torch.Tensor, gain: torch.Tensor, delta: torch.Tensor,
                  weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The mixer of a loop adapter in one launch: s = x * scale + gain * delta (FP32 math, rounded to FP16) and its RMS
    norm with weight. FP16 x [rows, dim]; FP32 scale, gain and weight [dim]; FP32 delta [rows, dim] (rows may be
    strided). Returns (norm, s) (seventy_loop_mix_norm)."""
    _expect(x, "x", torch.float16)
    for t, name in ((scale, "scale"), (gain, "gain"), (weight, "weight")):
        _expect(t, name, torch.float32)
    rows, dim = x.shape
    if any(t.numel() != dim for t in (scale, gain, weight)):
        raise ValueError("loop_mix_norm: scale, gain and weight need one value per column")
    if not delta.is_cuda or delta.dtype != torch.float32 or tuple(delta.shape) != (rows, dim) or delta.stride(1) != 1:
        raise ValueError("loop_mix_norm: delta must be FP32 [rows, dim] with contiguous rows on the GPU")
    out, s = torch.empty_like(x), torch.empty_like(x)
    check("loop_mix_norm", lib().seventy_loop_mix_norm(out.data_ptr(), s.data_ptr(), x.data_ptr(), scale.data_ptr(),
                                                       gain.data_ptr(), delta.data_ptr(), delta.stride(0),
                                                       weight.data_ptr(), rows, dim, eps, _stream(x)))
    return out, s


LORA_ROWS = 64
"""Most rows of lora_add (seventy_lora_add)."""

LORA_PARTS = 8
"""Most parts of one lora_add launch."""

LORA_RANK = 256
"""Most rank of one part of lora_add."""


class LoraParts:
    """The parts of one lora_add launch, up to LORA_PARTS: (first output column, first column of u, b) each, b FP16
    [r, n] contiguous on the GPU with r a multiple of 16 up to LORA_RANK and n and the column even. Holds the host
    arrays of seventy_lora_add (made once) and keeps the b tensors alive."""

    def __init__(self, parts: list[tuple[int, int, torch.Tensor]]):
        if not 1 <= len(parts) <= LORA_PARTS:
            raise ValueError(f"lora_add takes 1 to {LORA_PARTS} parts")
        for col, r0, b in parts:
            if not b.is_cuda or b.dtype != torch.float16 or not b.is_contiguous() or b.dim() != 2:
                raise ValueError("lora_add: each b must be a contiguous FP16 CUDA matrix")
            if b.shape[0] % 16 or b.shape[0] > LORA_RANK or b.shape[1] % 2 or col % 2 or col < 0 or r0 < 0:
                raise ValueError(f"lora_add: ranks must be multiples of 16 up to {LORA_RANK}, columns and widths "
                                 "even")
        n = len(parts)
        self.b = [b for _, _, b in parts]
        self.ptrs = (ctypes.c_void_p * n)(*[b.data_ptr() for b in self.b])
        self.cols = (ctypes.c_int * n)(*[col for col, _, _ in parts])
        self.ns = (ctypes.c_int * n)(*[b.shape[1] for b in self.b])
        self.r0s = (ctypes.c_int * n)(*[r0 for _, r0, _ in parts])
        self.rs = (ctypes.c_int * n)(*[b.shape[0] for b in self.b])
        self.count = n
        self.width = max(col + b.shape[1] for col, _, b in parts)
        self.rank = max(r0 + b.shape[0] for _, r0, b in parts)


def lora_add(y: torch.Tensor, u: torch.Tensor, parts: LoraParts) -> None:
    """y[:, col : col + n] += u[:, r0 : r0 + r] b in place for each part (col, r0, b) in one launch: FP16 y [rows, >=
    parts.width] and u [rows, >= parts.rank] (rows may be strided, as the columns of a wider tensor), up to LORA_ROWS
    rows (seventy_lora_add)."""
    for t, name in ((y, "y"), (u, "u")):
        if not t.is_cuda or t.dtype != torch.float16 or t.dim() != 2 or t.stride(1) != 1:
            raise ValueError(f"lora_add: {name} must be an FP16 CUDA matrix with contiguous rows")
    if y.shape[0] != u.shape[0] or y.shape[1] < parts.width or u.shape[1] < parts.rank:
        raise ValueError("lora_add: y or u is smaller than the parts")
    check("lora_add", lib().seventy_lora_add(y.data_ptr(), y.stride(0), u.data_ptr(), u.stride(0),
                                             ctypes.addressof(parts.ptrs), ctypes.addressof(parts.cols),
                                             ctypes.addressof(parts.ns), ctypes.addressof(parts.r0s),
                                             ctypes.addressof(parts.rs), parts.count, y.shape[0], _stream(y)))


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up of FP16 [rows, 2 * inter] = [gate | up] -> FP16 [rows, inter]."""
    _expect(gate_up, "gate_up", torch.float16)
    rows, two = gate_up.shape
    out = torch.empty(rows, two // 2, dtype=torch.float16, device=gate_up.device)
    check("silu_mul", lib().seventy_silu_mul(out.data_ptr(), gate_up.data_ptr(), rows, two // 2, _stream(gate_up)))
    return out


MOE_ROWS_PER_SLOT = int(os.environ.get("SEVENTY_MOE_ROWS", "2"))


def moe_max_slots(pairs: int, experts: int) -> int:
    """Slots of a plan of `pairs` pairs over `experts` local experts: whole slots of MOE_ROWS_PER_SLOT pairs, plus
    one partial slot per expert."""
    return max(1, -(-pairs // MOE_ROWS_PER_SLOT) + min(experts, pairs))


def moe_route(logits: torch.Tensor, k: int, renorm: bool,
              experts: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(expert ids int32 [tokens, k], weights FP32 [tokens, k]) of router logits FP32 [tokens, >= experts] (the first
    experts columns, default all; rows may be strided): the top k (ties: the lower id), weighted by the softmax over
    the k picked logits (renorm) or over all logits."""
    _expect(logits, "logits", torch.float32)
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    t = logits.shape[0]
    e = logits.shape[1] if experts is None else experts
    ids = torch.empty(t, k, dtype=torch.int32, device=logits.device)
    weights = torch.empty(t, k, dtype=torch.float32, device=logits.device)
    check("moe_route", lib().seventy_moe_route(logits.data_ptr(), logits.stride(0), t, e, k, int(renorm),
                                               ids.data_ptr(), weights.data_ptr(), _stream(logits)))
    return ids, weights


def moe_finish(y: torch.Tensor, ids: torch.Tensor, k: int, e0: int, e1: int, shared: torch.Tensor | None,
               gate: torch.Tensor | None, rows: torch.Tensor | None = None, norm: tuple | None = None):
    """The MoE output FP16 [tokens, dim] (seventy_moe_finish): sigmoid(gate[t]) * shared[t] (FP16 [tokens, dim];
    gate FP32 [tokens], may be strided) plus the rows of y (FP32 [tokens * k, dim], or with rows int32 [tokens * k]
    the row rows[pair]) of each token's picks of the local experts [e0, e1) (ids int32 [tokens * k]). norm (weight
    FP32 [dim], eps, residual FP16 [tokens, dim]): in the same launch, rms_norm of the output with the residual
    (seventy_moe_finish_norm, as ops.rms_norm): (the normed rows, the new residual)."""
    _expect(y, "y", torch.float32)
    _expect(ids, "ids", torch.int32)
    dim = y.shape[1]
    t = ids.numel() // k
    out = torch.empty(t, dim, dtype=torch.float16, device=y.device)
    if shared is not None:
        _expect(shared, "shared", torch.float16)
        shared = shared.contiguous()
    if norm is not None:
        weight, eps, residual = norm
        _expect(residual, "residual", torch.float16)
        _expect(weight, "weight", torch.float32)
        if not residual.is_contiguous() or tuple(residual.shape) != (t, dim):
            raise ValueError("moe_finish: the residual must be a contiguous [tokens, dim] tensor")
        residual_out = torch.empty_like(residual)
        check("moe_finish_norm", lib().seventy_moe_finish_norm(
            out.data_ptr(), residual_out.data_ptr(), residual.data_ptr(), y.data_ptr(), ids.contiguous().data_ptr(),
            rows.data_ptr() if rows is not None else None, t, k, e0, e1,
            shared.data_ptr() if shared is not None else None, gate.data_ptr() if gate is not None else None,
            gate.stride(0) if gate is not None else 0, dim, weight.contiguous().data_ptr(), eps, _stream(y)))
        return out, residual_out
    check("moe_finish", lib().seventy_moe_finish(
        out.data_ptr(), y.data_ptr(), ids.contiguous().data_ptr(), rows.data_ptr() if rows is not None else None, t,
        k, e0, e1,
        shared.data_ptr() if shared is not None else None, gate.data_ptr() if gate is not None else None,
        gate.stride(0) if gate is not None else 0, dim, _stream(y)))
    return out


class _ExpertCacheDev(ctypes.Structure):
    _fields_ = [("slot_of", ctypes.c_void_p), ("owner", ctypes.c_void_p), ("stamp", ctypes.c_void_p),
                ("clock", ctypes.c_void_p), ("host_index", ctypes.c_void_p), ("uses", ctypes.c_void_p),
                ("ptrs", ctypes.c_int64 * 4),
                ("host", ctypes.c_int64 * 4), ("pool", ctypes.c_int64 * 4), ("bytes", ctypes.c_int64 * 4),
                ("pool_size", ctypes.c_int32), ("pad", ctypes.c_int32)]


def expert_cache_struct(slot_of, owner, stamp, clock, host_index, uses, ptrs, hosts, pools, pool: int) -> torch.Tensor:
    """The device struct of an expert cache (ExpertCacheDev in csrc/moe.cu) as a uint8 GPU tensor: the state tensors
    (int32; uses may be None), and with pool > 0 the 4 pointer tables (int64 [experts]), the 4 host banks (pinned,
    [hosted, ...]) and the 4 slot banks ([pool, ...]) of gate_up wpk, gate_up wsc, down wpk, down wsc."""
    c = _ExpertCacheDev()
    if ctypes.sizeof(c) != lib().seventy_expert_cache_bytes():
        raise RuntimeError("the expert cache struct does not match the kernel library")
    c.slot_of, c.owner, c.stamp, c.clock, c.host_index = (t.data_ptr() for t in (slot_of, owner, stamp, clock,
                                                                                    host_index))
    c.uses = uses.data_ptr() if uses is not None else None
    for a in range(4 if pool else 0):
        per_expert = hosts[a][0].numel() * hosts[a].element_size()
        if per_expert % 16 or pools[a][0].numel() * pools[a].element_size() != per_expert:
            raise ValueError("expert arrays must have the same size in host memory and in the slots, a multiple of 16")
        c.ptrs[a], c.host[a], c.pool[a], c.bytes[a] = ptrs[a].data_ptr(), hosts[a].data_ptr(), pools[a].data_ptr(), \
            per_expert
    c.pool_size = pool
    raw = bytes(c)
    return torch.tensor(list(raw), dtype=torch.uint8).to(slot_of.device)


def moe_route_plan(logits: torch.Tensor, k: int, renorm: bool, experts: int, e0: int, e1: int, per: int | None = None,
                   cache=None) -> tuple:
    """moe_route and moe_plan in one launch (seventy_moe_route_plan, the same results): (ids int32 [tokens * k],
    weights FP32 [tokens, k], the plan of moe_plan)."""
    _expect(logits, "logits", torch.float32)
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    t = logits.shape[0]
    pairs = t * k
    per = per or MOE_ROWS_PER_SLOT
    dev = logits.device
    ids = torch.empty(pairs, dtype=torch.int32, device=dev)
    weights = torch.empty(t, k, dtype=torch.float32, device=dev)
    max_slots = max(1, -(-pairs // per) + min(e1 - e0, pairs))
    order = torch.empty(max(pairs, 1), dtype=torch.int32, device=dev)
    slots = torch.empty(3, max_slots, dtype=torch.int32, device=dev)
    num = torch.empty(1, dtype=torch.int32, device=dev)
    check("moe_route_plan", lib().seventy_moe_route_plan(
        logits.data_ptr(), logits.stride(0), t, experts, k, int(renorm), ids.data_ptr(), weights.data_ptr(), e0, e1,
        per, max_slots, order.data_ptr(), slots[0].data_ptr(), slots[1].data_ptr(), slots[2].data_ptr(),
        num.data_ptr(), cache.dev.data_ptr() if cache is not None else None, cache.pool if cache is not None else 0,
        _stream(logits)))
    return ids, weights, (order, slots[0], slots[1], slots[2], num, max_slots)


def moe_plan(ids: torch.Tensor, e0: int, e1: int, per: int | None = None, cache=None) -> tuple:
    """The pairs of the local experts [e0, e1) in ids (int32 [pairs] expert ids), sorted by expert, and their slots:
    (order, slot_expert, slot_start, slot_count, num_slots, max_slots), all on the GPU (csrc/moe.cu). cache: the
    layer's ExpertCache (seventy/model/moe.py), which the same kernel then updates and fills."""
    _expect(ids, "ids", torch.int32)
    pairs = ids.numel()
    per = per or MOE_ROWS_PER_SLOT
    max_slots = max(1, -(-pairs // per) + min(e1 - e0, pairs))
    dev = ids.device
    order = torch.empty(max(pairs, 1), dtype=torch.int32, device=dev)
    slots = torch.empty(3, max_slots, dtype=torch.int32, device=dev)
    num = torch.empty(1, dtype=torch.int32, device=dev)
    if cache is not None:
        check("moe_plan_cached", lib().seventy_moe_plan_cached(
            ids.contiguous().data_ptr(), pairs, e0, e1, per, max_slots, order.data_ptr(), slots[0].data_ptr(),
            slots[1].data_ptr(), slots[2].data_ptr(), num.data_ptr(), cache.dev.data_ptr(), cache.pool, _stream(ids)))
    else:
        check("moe_plan", lib().seventy_moe_plan(ids.contiguous().data_ptr(), pairs, e0, e1, per, max_slots,
                                                 order.data_ptr(), slots[0].data_ptr(), slots[1].data_ptr(),
                                                 slots[2].data_ptr(), num.data_ptr(), _stream(ids)))
    return order, slots[0], slots[1], slots[2], num, max_slots


def moe_gemm(x: torch.Tensor, row_div: int, weight: torch.Tensor, scales: torch.Tensor | None,
             alpha: torch.Tensor | None, plan: tuple, pairs: int, pair_weight: torch.Tensor | None = None,
             out: torch.Tensor | None = None, rows: int | None = None, compact: int = 0) -> torch.Tensor:
    """For every pair of the plan: x[pair / row_div] times its expert's weight (NVFP4 packed [E, n, k / 2] with
    scales [E, n, k / 16] and alpha [E, n], or FP16 [E, n, k]). FP16 [pairs, n], or FP32 [pairs, n] scaled by
    pair_weight. Rows of pairs outside the plan are left as they are in out (zeros when out is new). rows: pairs
    per slot of the plan (default MOE_ROWS_PER_SLOT). compact: bit 0, x rows in plan order; bit 1, out rows in plan
    order (then out needs only the plan's pairs, [plan pairs, n])."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    nvfp4 = weight.dtype == torch.uint8
    n = weight.shape[1]
    k = weight.shape[2] * (2 if nvfp4 else 1)
    if out is None:
        out = torch.zeros(pairs, n, dtype=torch.float32 if pair_weight is not None else torch.float16, device=x.device)
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    code = lib().seventy_moe_gemm(out.data_ptr(), x.data_ptr(), row_div, weight.data_ptr(),
                                  scales.data_ptr() if nvfp4 else None, alpha.data_ptr() if nvfp4 else None,
                                  int(nvfp4), n, k, order.data_ptr(), slot_expert.data_ptr(), slot_start.data_ptr(),
                                  slot_count.data_ptr(), num.data_ptr(), max_slots, rows or MOE_ROWS_PER_SLOT,
                                  pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x))
    check("moe_gemm", code)
    return out


def moe_mma(x: torch.Tensor, row_div: int, stack, plan: tuple, out: torch.Tensor, rows: int, warps: int = 4,
            pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None) -> torch.Tensor:
    """moe_gemm on the tensor cores (seventy_moe_mma): the experts of stack (ExpertStack after to_gemm) for the
    plan's slots of up to rows pairs (8, 16, 32 or 64), into out (FP16 [rows of out, n], or FP32 times pair_weight);
    compact as in moe_gemm. ptrs: the (wpk, wsc) pointer tables to read the experts through (default the stack's
    gemm_ptrs)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    g = stack.gemm
    e = stack.gemm_experts
    n_padded = g.alpha.numel() // e
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    ptrs = ptrs if ptrs is not None else stack.gemm_ptrs
    check("moe_mma", lib().seventy_moe_mma(
        out.data_ptr(), x.data_ptr(), row_div, g.wpk.data_ptr() if g.wpk.numel() else None,
        g.wsc.data_ptr() if g.wsc.numel() else None, g.alpha.data_ptr(),
        ptrs[0].data_ptr() if ptrs is not None else None, ptrs[1].data_ptr() if ptrs is not None else None,
        stack.gemm_strides[0], stack.gemm_strides[1], g.n, n_padded, g.k, order.data_ptr(), slot_expert.data_ptr(),
        slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, rows, warps,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


GGUF_TYPE_IDS = {"Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12,
                 "Q5_K": 13, "Q6_K": 14, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20,
                 "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "MXFP4": 39, "Q2_0": 42, "Q6_KP": 114,
                 "Q8_0P": 108, "IQ4_NLP": 120, "Q2_0P": 142, "Q8_0T": 208, "Q4_KT": 212, "Q5_KT": 213,
                 "Q6_KT": 214, "ROW_BF16": 30, "ROW_E4M3": 200}


def gguf_planar(rows: torch.Tensor, kind: str) -> torch.Tensor:
    """GGUF rows (uint8 [..., rows, bytes per row]) of a type in GGUF_PLANAR repacked for the exact kernel (type
    GGUF_PLANAR[kind]): the planes of GGUF_PLANES one after the other, the row padded to a multiple of 16 bytes.
    Lossless (gguf_unplanar)."""
    lead = rows.shape[:-1]
    flat = rows.reshape(-1, rows.shape[-1])
    size, planes = GGUF_PLANES[kind]
    n, width = flat.shape
    b = flat.view(n, width // size, size)
    out = torch.cat([b[:, :, a:z].reshape(n, -1) for a, z in planes], dim=1)
    pad = -out.shape[1] % 16
    out = torch.nn.functional.pad(out, (0, pad)) if pad else out.contiguous()
    return out.reshape(*lead, out.shape[-1])


Q8_0T_STEP = 2176
"""Bytes of one Q8_0T step (gguf_tile): 32 rows of 64 values and their 64 d."""


def _q8_0t_axes(n: int, k: int):
    """gguf_tile as axis orders: the values and the d of Q8_0 rows seen as [tile, qp, h, j, step, v, 16] and
    [tile, qp, h, j, step, block, 2] (row 32 tile + 8 qp + 4 h + j is lane 16 h + 4 qp + j of its tile: the row of A
    that the lane holds in mma.m8n8k4), and the orders that put them as [tile, step, v, lane, 16] and
    [tile, step, lane, block, 2]."""
    tiles, steps = n // 32, k // 64
    return ((tiles, 4, 2, 4, steps, 4, 16), (0, 4, 5, 2, 1, 3, 6), (tiles, 4, 2, 4, steps, 2, 2), (0, 4, 2, 1, 3, 5, 6))


def _inverse(order: tuple) -> tuple:
    return tuple(order.index(a) for a in range(len(order)))


def gguf_tile(rows: torch.Tensor, k: int) -> torch.Tensor:
    """Q8_0 rows (uint8 [n, k / 32 * 34], n a multiple of 32, k of 64) as the tiles of type Q8_0T (csrc/gguf_gemv.cu,
    gguf_q8t_kernel): per tile of 32 rows and step of 64 values, the 2048 bytes of values in the lanes' order, then
    the d of the two blocks of each lane. Same shape; lossless (gguf_untile)."""
    n = rows.shape[0]
    qv, qo, dv, do = _q8_0t_axes(n, k)
    b = rows.reshape(n, k // 32, 34)
    q = b[:, :, 2:].reshape(qv).permute(qo).reshape(n // 32, k // 64, 2048)
    d = b[:, :, :2].reshape(dv).permute(do).reshape(n // 32, k // 64, 128)
    return torch.cat((q, d), dim=2).reshape(n, k // 32 * 34)


def gguf_untile(rows: torch.Tensor, k: int, index: torch.Tensor | None = None) -> torch.Tensor:
    """The Q8_0 rows of Q8_0T tiles rows (gguf_tile); with index, only those rows, in that order."""
    n = rows.shape[0]
    qv, qo, dv, do = _q8_0t_axes(n, k)
    t = rows.reshape(n // 32, k // 64, Q8_0T_STEP)
    q = t[:, :, :2048].reshape(tuple(qv[a] for a in qo)).permute(_inverse(qo))
    d = t[:, :, 2048:].reshape(tuple(dv[a] for a in do)).permute(_inverse(do))
    if index is None:
        q, d = q.reshape(n, k // 32, 32), d.reshape(n, k // 32, 2)
    else:
        tile, r = index // 32, index % 32
        q = q[tile, r // 8, (r // 4) % 2, r % 4].reshape(-1, k // 32, 32)
        d = d[tile, r // 8, (r // 4) % 2, r % 4].reshape(-1, k // 32, 2)
    return torch.cat((d, q), dim=2).reshape(q.shape[0], k // 32 * 34)


GGUF_TILED = {"Q4_K": "Q4_KT", "Q5_K": "Q5_KT", "Q6_K": "Q6_KT"}
"""K-quant types of routed experts and dense weights that load as 32-row tiles (gguf_tile_k), and the tiled type
names."""
GGUF_TILED_CHUNKS = {"Q4_K": 9, "Q5_K": 11, "Q6_K": 13}
"""16-byte chunks per block of each type of GGUF_TILED (the first: d, dmin and the scales; Q5_K: then qh; Q6_K: the
scales, then 3 per unit, and the 2 bytes of d of each row after the chunks of the 32 rows)."""


def _kt_words(b: torch.Tensor) -> torch.Tensor:
    """b [..., chunks, 4, 4] (16-byte chunks as 4-byte words) with the bytes of each word of chunks 1 .. in the order
    0, 2, 1, 3 (the order is its own inverse)."""
    return torch.cat((b[..., :1, :, :], b[..., 1:, :, :][..., [0, 2, 1, 3]]), dim=-3)


def _q6_chunks(b: torch.Tensor) -> torch.Tensor:
    """Q6_K blocks b (uint8 [..., 210]) as the 13 chunks of a Q6_KT row block [..., 13, 16] (csrc/gguf_gemv.cu,
    GQ6_KT): the scales; per unit u = 2 n + j its ql bytes 64 n + 32 j .. + 31 (words in the byte order 0, 2, 1, 3)
    and the high bit pairs of its values (value l of run h in bits 2 (2 g + h) of byte 2 o + G of word w,
    l = 8 w + 4 G + 2 g + o)."""
    lead = b.shape[:-1]
    ql = b[..., :128].reshape(*lead, 2, 2, 2, 4, 4)[..., [0, 2, 1, 3]].reshape(*lead, 2, 2, 2, 16)
    qh = b[..., 128:192].reshape(*lead, 2, 1, 32)
    j = torch.tensor([0, 1], dtype=torch.uint8, device=b.device).view(2, 1)
    p0 = ((qh >> (2 * j)) & 3).reshape(*lead, 2, 2, 4, 2, 2, 2)
    p1 = ((qh >> (2 * j + 4)) & 3).reshape(*lead, 2, 2, 4, 2, 2, 2)
    packed = (p0[..., 0, :] | (p1[..., 0, :] << 2) | (p0[..., 1, :] << 4) | (p1[..., 1, :] << 6))
    packed = packed.transpose(-1, -2).reshape(*lead, 2, 2, 1, 16)
    units = torch.cat((ql, packed), dim=-2).reshape(*lead, 12, 16)
    return torch.cat((b[..., 192:208].reshape(*lead, 1, 16), units), dim=-2)


def _q6_blocks(c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """The Q6_K blocks [..., 210] of the chunks c [..., 13, 16] of _q6_chunks and the d bytes d [..., 2]."""
    lead = c.shape[:-2]
    units = c[..., 1:, :].reshape(*lead, 2, 2, 3, 16)
    ql = units[..., :2, :].reshape(*lead, 2, 2, 2, 4, 4)[..., [0, 2, 1, 3]].reshape(*lead, 128)
    packed = units[..., 2, :].reshape(*lead, 2, 2, 4, 2, 2).transpose(-1, -2)
    p0 = torch.stack((packed & 3, (packed >> 4) & 3), dim=-2).reshape(*lead, 2, 2, 32)
    p1 = torch.stack(((packed >> 2) & 3, packed >> 6), dim=-2).reshape(*lead, 2, 2, 32)
    qh = p0[..., 0, :] | (p0[..., 1, :] << 2) | (p1[..., 0, :] << 4) | (p1[..., 1, :] << 6)
    return torch.cat((ql, qh.reshape(*lead, 64), c[..., 0, :], d), dim=-1)


def gguf_tile_k(rows: torch.Tensor, kind: str) -> torch.Tensor:
    """Q4_K, Q5_K or Q6_K rows (uint8 [..., n, k / 256 * block bytes], n a multiple of 32) as the tiles of type
    GGUF_TILED[kind] (csrc/gguf_gemv.cu, GQ4_KT, GQ5_KT and GQ6_KT): per tile of 32 rows and block of 256 values, the
    16-byte chunks of the block one after the other, each as the chunks of the 32 rows in the order of the lanes that
    hold them (row 32 t + 8 qp + 4 h + j at lane 16 h + 4 qp + j), the bytes of each 4-byte word of qh and qs in the
    order 0, 2, 1, 3 (Q6_K: the chunks of _q6_chunks, then the d of the 32 rows in the same order). Same shape;
    lossless (gguf_untile_k)."""
    c = GGUF_TILED_CHUNKS[kind]
    n, width = rows.shape[-2:]
    if kind == "Q6_K":
        nb = width // 210
        blocks = rows.reshape(-1, n, nb, 210)
        b = _q6_chunks(blocks).reshape(-1, n // 32, 4, 2, 4, nb, c, 16).permute(0, 1, 5, 6, 3, 2, 4, 7)
        d = blocks[..., 208:].reshape(-1, n // 32, 4, 2, 4, nb, 2).permute(0, 1, 5, 3, 2, 4, 6)
        b = torch.cat((b.reshape(-1, n // 32, nb, c * 512), d.reshape(-1, n // 32, nb, 64)), dim=-1)
        return b.reshape(rows.shape)
    nb = width // (16 * c)
    b = _kt_words(rows.reshape(-1, n, nb, c, 4, 4))
    b = b.reshape(-1, n // 32, 4, 2, 4, nb, c, 16).permute(0, 1, 5, 6, 3, 2, 4, 7)
    return b.reshape(rows.shape)


def gguf_untile_k(rows: torch.Tensor, kind: str) -> tuple[torch.Tensor, str]:
    """The GGUF rows of rows tiled by gguf_tile_k (kind: the tiled type), and their GGUF type."""
    base = next(b for b, t in GGUF_TILED.items() if t == kind)
    c = GGUF_TILED_CHUNKS[base]
    n, width = rows.shape[-2:]
    if base == "Q6_K":
        nb = width // 210
        t = rows.reshape(-1, n // 32, nb, 6720)
        ch = t[..., : c * 512].reshape(-1, n // 32, nb, c, 2, 4, 4, 16).permute(0, 1, 5, 4, 6, 2, 3, 7)
        d = t[..., c * 512 :].reshape(-1, n // 32, nb, 2, 4, 4, 2).permute(0, 1, 4, 3, 5, 2, 6)
        out = _q6_blocks(ch.reshape(-1, n, nb, c, 16), d.reshape(-1, n, nb, 2))
        return out.reshape(rows.shape), base
    nb = width // (16 * c)
    b = rows.reshape(-1, n // 32, nb, c, 2, 4, 4, 16).permute(0, 1, 5, 4, 6, 2, 3, 7)
    return _kt_words(b.reshape(-1, n, nb, c, 4, 4)).reshape(rows.shape), base


def gguf_untile_k_gpu(rows: torch.Tensor, kind: str, k: int) -> tuple[torch.Tensor, str]:
    """gguf_untile_k of tiles [n, bytes] on the GPU in one launch (seventy_gguf_untile_k)."""
    out = torch.empty_like(rows)
    check("gguf_untile_k", lib().seventy_gguf_untile_k(out.data_ptr(), rows.data_ptr(), rows.shape[0], k,
                                                        GGUF_TYPE_IDS[kind], _stream(rows)))
    return out, next(b for b, t in GGUF_TILED.items() if t == kind)


def gguf_select(rows: torch.Tensor, kind: str, k: int, index: torch.Tensor) -> torch.Tensor:
    """The weight rows index (in that order) of GGUF rows of kind, in the same layout. Q8_0T tiles are taken apart
    and tiled again GGUF_SELECT_ROWS rows at a time; K-quant tiles (GGUF_TILED) are taken apart whole (index: a
    multiple of 32 rows)."""
    if kind in GGUF_TILED.values():
        base, (plain, _) = next(b for b, t in GGUF_TILED.items() if t == kind), gguf_untile_k_gpu(rows, kind, k)
        out = plain.index_select(0, index)
        del plain
        for r in range(0, out.shape[0], GGUF_SELECT_ROWS):
            out[r : r + GGUF_SELECT_ROWS] = gguf_tile_k(out[r : r + GGUF_SELECT_ROWS], base)
        return out
    if kind != "Q8_0T":
        return rows.index_select(0, index).contiguous()
    out = torch.empty(index.numel(), rows.shape[1], dtype=rows.dtype, device=rows.device)
    for r in range(0, index.numel(), GGUF_SELECT_ROWS):
        out[r : r + GGUF_SELECT_ROWS] = gguf_tile(gguf_untile(rows, k, index[r : r + GGUF_SELECT_ROWS]), k)
    return out


GGUF_SELECT_ROWS = 16384
"""gguf_select of Q8_0T rows: rows per part (a multiple of 32)."""


def gguf_unplanar(rows: torch.Tensor, kind: str, k: int) -> torch.Tensor:
    """The GGUF rows of rows (uint8 [..., rows, bytes]) repacked by gguf_planar (kind: the repacked type), and the
    original type."""
    base = next(b for b, p in GGUF_PLANAR.items() if p == kind)
    from .. import gguf

    size, planes = GGUF_PLANES[base]
    nb = k // gguf.BLOCKS[base][0]
    lead = rows.shape[:-1]
    flat = rows.reshape(-1, rows.shape[-1])
    n = flat.shape[0]
    parts, off = [None] * len(planes), 0
    for i, (a, z) in enumerate(planes):
        parts[i] = flat[:, off : off + nb * (z - a)].reshape(n, nb, z - a)
        off += nb * (z - a)
    order = sorted(range(len(planes)), key=lambda i: planes[i][0])
    out = torch.cat([parts[i] for i in order], dim=2).reshape(n, nb * size)
    return out.reshape(*lead, out.shape[-1]), base


def gguf_dequant(rows: torch.Tensor, kind: str, k: int) -> torch.Tensor:
    """FP16 [rows, k] of GGUF blocks rows (uint8 [rows, bytes per row] on the GPU, type kind) (seventy_gguf_dequant,
    which also reads Q8_0T tiles; the planar types (Q6_KP, ...) and the K-quant tiles (Q4_KT, ...) go back to their
    GGUF type first)."""
    if kind in GGUF_PLANAR.values():
        rows, kind = gguf_unplanar(rows, kind, k)
    elif kind in GGUF_TILED.values():
        rows, kind = gguf_untile_k_gpu(rows, kind, k) if rows.is_cuda else gguf_untile_k(rows, kind)
    out = torch.empty(rows.shape[0], k, dtype=torch.float16, device=rows.device)
    check("gguf_dequant", lib().seventy_gguf_dequant(out.data_ptr(), rows.data_ptr(), rows.shape[0], k,
                                                     GGUF_TYPE_IDS[kind], _stream(rows)))
    return out


GGUF_PLANAR = {"Q6_K": "Q6_KP", "Q8_0": "Q8_0P", "IQ4_NL": "IQ4_NLP", "Q2_0": "Q2_0P"}
"""GGUF types that the exact kernel reads faster repacked into planes (gguf_planar), and the repacked type names."""
GGUF_PLANES = {"Q6_K": (210, ((0, 128), (128, 192), (192, 208), (208, 210))),
               "Q8_0": (34, ((2, 34), (0, 2))), "IQ4_NL": (18, ((2, 18), (0, 2))), "Q2_0": (18, ((2, 18), (0, 2)))}
"""Per type of GGUF_PLANAR: (bytes per block, the byte ranges of a block in plane order). A repacked row holds plane
by plane the ranges of all its blocks, padded to a multiple of 16 bytes (the kernel's GQ6_KP and GPlanarHeadD traits
read them)."""
GGUF_MMVQ_TYPE_IDS = {k: v for k, v in GGUF_TYPE_IDS.items()
                      if k not in GGUF_PLANAR.values() and k not in GGUF_TILED.values() and k != "Q8_0T"
                      and not k.startswith("ROW_")}


def gguf_q8_1(x: torch.Tensor) -> torch.Tensor:
    """The Q8_1 blocks (uint8 [rows, k / 32 * 36]) of FP16 x [rows, k] (k a multiple of 32), for gguf_mmvq
    (seventy_gguf_q8_1)."""
    _expect(x, "x", torch.float16)
    rows, k = x.shape
    out = torch.empty(rows, k // 32 * 36, dtype=torch.uint8, device=x.device)
    check("gguf_q8_1", lib().seventy_gguf_q8_1(out.data_ptr(), x.data_ptr(), rows, x.stride(0), k, _stream(x)))
    return out


def gguf_mmvq(xq: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple | None = None,
              row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
              ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """GGUF weights times Q8_1 activation rows xq (gguf_q8_1) on the int8 dot product (seventy_gguf_mmvq). Without a
    plan: weight uint8 [n, bytes per row], xq of 1 to 8 rows, out FP16 [rows, >= n]. With the plan of moe_plan
    (slots of up to 8 pairs): as gguf_moe, weight [experts, n, bytes per row] or the pointer table ptrs."""
    n = weight.shape[-2] if plan is not None else weight.shape[0]
    stride = weight.stride(0) if plan is not None else 0
    if plan is None:
        cols = xq.shape[0]
        code = lib().seventy_gguf_mmvq(out.data_ptr(), out.stride(0), xq.data_ptr(), 1, k, n, cols,
                                       GGUF_MMVQ_TYPE_IDS[kind], None, weight.data_ptr(), 0, None, None, None, None,
                                       None, 1, None, 0, _stream(xq))
    else:
        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        code = lib().seventy_gguf_mmvq(
            out.data_ptr(), out.stride(0), xq.data_ptr(), row_div, k, n, 0, GGUF_MMVQ_TYPE_IDS[kind],
            ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), stride, order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
            pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(xq))
    check("gguf_mmvq", code)
    return out


def gguf_mmvq_rows(xq: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor,
                   plan: tuple | None = None, row_div: int = 1, pair_weight: torch.Tensor | None = None,
                   compact: int = 0, ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """gguf_mmvq with whole warps per weight row (seventy_gguf_mmvq_rows): the same arguments and output."""
    n = weight.shape[-2] if plan is not None else weight.shape[0]
    if plan is None:
        code = lib().seventy_gguf_mmvq_rows(out.data_ptr(), out.stride(0), xq.data_ptr(), 1, k, n, xq.shape[0],
                                            GGUF_MMVQ_TYPE_IDS[kind], None, weight.data_ptr(), 0, None, None, None,
                                            None, None, 1, None, 0, _stream(xq))
    else:
        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        code = lib().seventy_gguf_mmvq_rows(
            out.data_ptr(), out.stride(0), xq.data_ptr(), row_div, k, n, 0, GGUF_MMVQ_TYPE_IDS[kind],
            ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
            pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(xq))
    check("gguf_mmvq_rows", code)
    return out


def gguf_gate_up(xq: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, kind: str, k: int, plan: tuple, pairs: int,
                 row_div: int, gate_ptrs: torch.Tensor | None = None, up_ptrs: torch.Tensor | None = None):
    """The Q8_1 blocks [pairs, inter / 32 * 36] of silu(gate) * up of a plan's experts (seventy_gguf_gate_up): gate
    and up uint8 [experts, inter, bytes per row] of one GGUF type, xq the Q8_1 rows of the tokens."""
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    inter = gate.shape[-2]
    hq = torch.empty(pairs, inter // 32 * 36, dtype=torch.uint8, device=xq.device)
    check("gguf_gate_up", lib().seventy_gguf_gate_up(
        hq.data_ptr(), xq.data_ptr(), row_div, k, inter, GGUF_MMVQ_TYPE_IDS[kind],
        gate_ptrs.data_ptr() if gate_ptrs is not None else None, gate.data_ptr(),
        up_ptrs.data_ptr() if up_ptrs is not None else None, up.data_ptr(), gate.stride(0), order.data_ptr(),
        slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, _stream(xq)))
    return hq


def gguf_moe_gemm(x: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple,
                  row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
                  ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """The prefill form of gguf_gemv with a plan (moe_plan_large, slots of up to 64 pairs): the same arguments and
    output, on the tiled tensor-core kernel (seventy_gguf_moe_gemm)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    check("gguf_moe_gemm", lib().seventy_gguf_moe_gemm(
        out.data_ptr(), out.stride(0), x.data_ptr(), row_div, k, weight.shape[-2], GGUF_TYPE_IDS[kind],
        ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
        slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


def gguf_gemv_swiglu(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, kind: str, k: int, out: torch.Tensor,
                     plan: tuple, row_div: int = 1, compact: int = 0, gate_ptrs: torch.Tensor | None = None,
                     up_ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """silu(x gate^T) * (x up^T) of a plan's experts in one launch of the exact kernel (seventy_gguf_gemv_swiglu):
    gate and up uint8 [experts, n, bytes per row] of one GGUF type, out FP16 [pairs, n] (as gguf_gemv into the two
    halves of one row, then silu_mul, bit for bit)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    n = gate.shape[-2]
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    check("gguf_gemv_swiglu", lib().seventy_gguf_gemv_swiglu(
        out.data_ptr(), out.stride(0), x.data_ptr(), row_div, k, n, 0, GGUF_TYPE_IDS[kind],
        gate_ptrs.data_ptr() if gate_ptrs is not None else None, gate.data_ptr(),
        up_ptrs.data_ptr() if up_ptrs is not None else None, up.data_ptr(), gate.stride(0), order.data_ptr(),
        slot_expert.data_ptr(), slot_start.data_ptr(),
        slot_count.data_ptr(), num.data_ptr(), max_slots, compact, _stream(x)))
    return out


def gguf_gemv_fits(kind: str, k: int) -> bool:
    """Whether the exact GGUF kernel (gguf_gemv) takes weights of kind with rows of k values."""
    return kind in GGUF_TYPE_IDS and bool(lib().seventy_gguf_gemv_type(GGUF_TYPE_IDS[kind], k))


def gguf_gemv(x: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple | None = None,
              row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
              ptrs: torch.Tensor | None = None, rows: int = 8) -> torch.Tensor:
    """GGUF weights times FP16 activation rows x [*, k], exact (seventy_gguf_gemv): the arguments and the output of
    gguf_mmvq, with x itself instead of its Q8_1 blocks; without a plan, out may also be FP32 (logits). rows: pairs per
    slot of the plan, 8 or 32 (prefill, moe_plan_large)."""
    if rows > 8:
        compact |= 8
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    n = weight.shape[-2] if plan is not None else weight.shape[0]
    if plan is None:
        code = lib().seventy_gguf_gemv(out.data_ptr(), out.stride(0), x.data_ptr(), 1, k, n, x.shape[0],
                                       GGUF_TYPE_IDS[kind], None, weight.data_ptr(), 0, None, None, None, None, None,
                                       1, None, 4 if out.dtype == torch.float32 else 0, _stream(x))
    else:
        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        code = lib().seventy_gguf_gemv(
            out.data_ptr(), out.stride(0), x.data_ptr(), row_div, k, n, 0, GGUF_TYPE_IDS[kind],
            ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
            pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x))
    check("gguf_gemv", code)
    return out


def row_top_conf(logits: torch.Tensor, counters: torch.Tensor, blocks: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """(argmax int32 [rows] (ties: the lower index), its softmax probability FP32 [rows]) of logits FP32 [rows, n]
    (rows may be strided) in one launch (seventy_row_top_conf). counters: int32 [>= rows] zeros, made before any
    graph capture, that the call leaves at zero."""
    _expect(logits, "logits", torch.float32)
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    rows, n = logits.shape
    if counters.numel() < rows:
        raise ValueError(f"row_top_conf takes {counters.numel()} rows at most here, not {rows}")
    dev = logits.device
    idx = torch.empty(rows, dtype=torch.int32, device=dev)
    conf = torch.empty(rows, dtype=torch.float32, device=dev)
    part = torch.empty(rows, blocks, 3, dtype=torch.float32, device=dev)
    check("row_top_conf", lib().seventy_row_top_conf(idx.data_ptr(), conf.data_ptr(), part.data_ptr(),
                                                     counters.data_ptr(), logits.data_ptr(), logits.stride(0), rows,
                                                     n, blocks, _stream(logits)))
    return idx, conf


def gguf_gather(ids: torch.Tensor, h0: int, h1: int, rows: torch.Tensor, row_base: int, dim: int,
                kind: str) -> torch.Tensor:
    """FP16 [tokens, (h1 - h0) * dim] rows ids[:, h0:h1] - row_base of a GGUF table rows (uint8 [rows, bytes], for
    example in pinned host memory) (seventy_gguf_gather)."""
    t = ids.shape[0]
    out = torch.empty(t, (h1 - h0) * dim, dtype=torch.float16, device=ids.device)
    check("gguf_gather", lib().seventy_gguf_gather(out.data_ptr(), ids.data_ptr(), ids.shape[1], h0, h1, t,
                                                   rows.data_ptr(), row_base, dim, GGUF_TYPE_IDS[kind], _stream(ids)))
    return out


def gguf_moe(x: torch.Tensor, row_div: int, weight: torch.Tensor, kind: str, k: int, plan: tuple, out: torch.Tensor,
             pair_weight: torch.Tensor | None = None, compact: int = 0,
             ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """moe_gemm for experts in a GGUF format (seventy_gguf_moe): weight uint8 [experts, n, bytes per row] (or the
    pointer table ptrs of each expert's rows), the plan of moe_plan with slots of up to 8 pairs; out FP16 [rows, >= n]
    (its row stride is kept), or FP32 [pairs, n] times pair_weight."""
    _expect(x, "x", torch.float16)
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    n = weight.shape[1]
    check("gguf_moe", lib().seventy_gguf_moe(
        out.data_ptr(), out.stride(0), x.contiguous().data_ptr(), row_div, k, n, GGUF_TYPE_IDS[kind],
        ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
        slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


def moe_plan_large(ids: torch.Tensor, e0: int, e1: int, per: int) -> tuple:
    """moe_plan for any number of pairs, with PyTorch on the GPU (no host synchronization): the local pairs in
    order of (local expert, pair), slots of at most per pairs, and rows int32 [pairs] (each local pair's position in
    the order, -1 for other pairs). Returns (plan, rows, local pairs upper bound = pairs)."""
    pairs = ids.numel()
    dev = ids.device
    experts = e1 - e0
    ids = ids.long()
    local = (ids >= e0) & (ids < e1)
    le = torch.where(local, ids - e0, torch.full_like(ids, experts))
    order = torch.argsort(le * pairs + torch.arange(pairs, device=dev)).int()
    counts = torch.bincount(le, minlength=experts + 1)[:experts]
    per_e = (counts + per - 1) // per
    slot_end = torch.cumsum(per_e, 0)
    off = torch.cumsum(counts, 0) - counts
    max_slots = max(1, -(-pairs // per) + min(experts, pairs))
    s = torch.arange(max_slots, device=dev)
    e = torch.searchsorted(slot_end, s, right=True).clamp(max=max(experts - 1, 0))
    j = s - (slot_end[e] - per_e[e])
    start = off[e] + j * per
    count = torch.clamp(counts[e] - j * per, 0, per)
    num = slot_end[-1:].int() if experts else torch.zeros(1, dtype=torch.int32, device=dev)
    rows = torch.full((pairs,), -1, dtype=torch.int32, device=dev)
    rows[order.long()] = torch.arange(pairs, dtype=torch.int32, device=dev)
    rows = torch.where(local, rows, torch.full_like(rows, -1))
    plan = (order, e.int(), start.int(), count.int(), num, max_slots)
    return plan, rows, counts.sum()


def hc_norm(h: torch.Tensor, weight: torch.Tensor, hc: int, eps: float) -> torch.Tensor:
    """RMS norm of each of the hc streams of h FP32 [rows, hc * hidden], times weight FP32 [hc * hidden]: FP16."""
    _expect(h, "h", torch.float32)
    h = h.contiguous()
    rows = h.shape[0]
    out = torch.empty(h.shape, dtype=torch.float16, device=h.device)
    check("hc_norm", lib().seventy_hc_norm(out.data_ptr(), h.data_ptr(), weight.data_ptr(), rows, hc,
                                           h.shape[1] // hc, eps, _stream(h)))
    return out


def hc_act(d: torch.Tensor, rank: int, hc: int, inject: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(silu(d[:, :rank] / hc) FP16, 2 sigmoid(d[:, rank:rank + hc] / hc) FP32 or None) of d FP32 [rows, >= rank]."""
    _expect(d, "d", torch.float32)
    d = d.contiguous()
    rows = d.shape[0]
    s = torch.empty(rows, rank, dtype=torch.float16, device=d.device)
    w = torch.empty(rows, hc, dtype=torch.float32, device=d.device) if inject else None
    check("hc_act", lib().seventy_hc_act(s.data_ptr(), w.data_ptr() if w is not None else None, d.data_ptr(), rows,
                                         rank, hc, d.shape[1], _stream(d)))
    return s, w


def hc_combine(u: torch.Tensor, n: torch.Tensor, hc: int) -> torch.Tensor:
    """mean over streams of sigmoid(u) * n (u FP32, n FP16 [rows, hc * hidden]): FP16 [rows, hidden]."""
    _expect(u, "u", torch.float32)
    _expect(n, "n", torch.float16)
    rows, width = n.shape
    x = torch.empty(rows, width // hc, dtype=torch.float16, device=n.device)
    check("hc_combine", lib().seventy_hc_combine(x.data_ptr(), u.contiguous().data_ptr(), n.contiguous().data_ptr(),
                                                 rows, hc, width // hc, _stream(n)))
    return x


HC_ROWS = 3
"""Most rows the model sends to hc_down and hc_up_combine (they take up to 8): above it cuBLAS is faster (measured
with cold weights on the V100)."""


_HC_WORK: dict = {}


def hc_split_work(device: torch.device, c_used: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The workspace and zeroed counters of the sliced hc_down (seventy_hc_down_split) on device, shared by the
    hyper-connections of the device (one stream at a time) and grown to fit c_used rows of k values. Call it when
    the model loads: a CUDA graph capture must not make it."""
    device = torch.device(device)
    need = lib().seventy_hc_split_workspace(c_used, k)
    groups = (c_used + 7) // 8
    have = _HC_WORK.get(device)
    if have is None or have[0].numel() * 4 < need or have[1].numel() < groups:
        _HC_WORK[device] = (torch.empty(need // 4 + 4, dtype=torch.float32, device=device),
                            torch.zeros(max(groups, 64), dtype=torch.int32, device=device))
    return _HC_WORK[device]


def hc_down(h: torch.Tensor, norm: torch.Tensor, first: torch.Tensor, c_used: int, rank: int, hc: int,
            eps: float, work: tuple[torch.Tensor, torch.Tensor] | None = None
            ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """The norm, the first product and the act step of a hyper-connection in one launch (seventy_hc_down): of the
    streams h FP32 [rows, hc * hidden] (1 to HC_ROWS rows) with the norm weight FP32 [hc * hidden] (already 1 + w) and
    the first c_used rows of first (FP16 [>= c_used, hc * hidden], row-major), (s = silu(d / hc) FP32 [rows, rank],
    2 sigmoid(d / hc) FP32 [rows, hc] or None, the stream scales rs FP32 [rows, hc]). work (hc_split_work, up to 8
    rows): the weight rows in slices over more blocks (seventy_hc_down_split), the same values up to the order of
    the FP32 sums."""
    _expect(h, "h", torch.float32)
    _expect(first, "first", torch.float16)
    h = h.contiguous()
    rows, k = h.shape
    rs = torch.empty(rows, hc, dtype=torch.float32, device=h.device)
    s = torch.empty(rows, rank, dtype=torch.float32, device=h.device)
    w = torch.empty(rows, hc, dtype=torch.float32, device=h.device) if c_used > rank else None
    if work is not None:
        ws, counters = work
        check("hc_down_split", lib().seventy_hc_down_split(
            rs.data_ptr(), s.data_ptr(), w.data_ptr() if w is not None else None, h.data_ptr(), norm.data_ptr(),
            first.data_ptr(), rows, k, k // hc, c_used, rank, hc, eps, ws.data_ptr(), ws.numel() * 4,
            counters.data_ptr(), _stream(h)))
        return s, w, rs
    check("hc_down", lib().seventy_hc_down(rs.data_ptr(), s.data_ptr(), w.data_ptr() if w is not None else None,
                                           h.data_ptr(), norm.data_ptr(), first.data_ptr(), rows, k, k // hc, c_used,
                                           rank, hc, eps, _stream(h)))
    return s, w, rs


def hc_up_combine(s: torch.Tensor, up: torch.Tensor, h: torch.Tensor, norm: torch.Tensor, rs: torch.Tensor,
                  hc: int) -> torch.Tensor:
    """The second product and the combine step of a hyper-connection in one launch (seventy_hc_up_combine): the mean
    over streams of sigmoid(up s) times the normalized streams (h rs norm, FP32), FP16 [rows, hidden], for s FP32
    [rows, rank], up FP16 [hc * hidden, rank] (row-major) and rs from hc_down."""
    _expect(s, "s", torch.float32)
    _expect(up, "up", torch.float16)
    rows, rank = s.shape
    hidden = up.shape[0] // hc
    x = torch.empty(rows, hidden, dtype=torch.float16, device=s.device)
    check("hc_up_combine", lib().seventy_hc_up_combine(x.data_ptr(), s.contiguous().data_ptr(), up.data_ptr(),
                                                       h.contiguous().data_ptr(), norm.data_ptr(), rs.data_ptr(), rows,
                                                       rank, hc, hidden, _stream(s)))
    return x


def hc_inject(h: torch.Tensor, y: torch.Tensor, w: torch.Tensor, hc: int) -> torch.Tensor:
    """h FP32 [rows, hc * hidden] += y FP16 [rows, hidden] times w FP32 [rows, hc] per stream, in place."""
    _expect(h, "h", torch.float32)
    _expect(y, "y", torch.float16)
    rows = h.shape[0]
    check("hc_inject", lib().seventy_hc_inject(h.data_ptr(), y.contiguous().data_ptr(), w.contiguous().data_ptr(), rows,
                                               hc, h.shape[1] // hc, _stream(h)))
    return h


def qsa_pool(pooled: torch.Tensor, raw: torch.Tensor, ring: torch.Tensor, state_slots_t: torch.Tensor,
             positions: torch.Tensor, block_tables: torch.Tensor, query_start_t: torch.Tensor,
             context_lens_t: torch.Tensor, tokens: int, k_norm: torch.Tensor, inv_freq: torch.Tensor,
             section: tuple[int, int, int], rotary_dim: int, compress: int, block_size: int, eps: float,
             rope_scale: float = 1.0) -> None:
    """The pooled keys of the blocks that the step's new tokens complete, from the step's raw keys FP16 [tokens,
    128] and the sequences' rings FP16 [slots, ring_len, 128]; then the rings take the step's raw keys
    (seventy_qsa_pool)."""
    _expect(raw, "raw", torch.float16)
    bt = block_tables.contiguous()
    raw = raw.contiguous()
    check("qsa_pool", lib().seventy_qsa_pool(
        pooled.data_ptr(), raw.data_ptr(), ring.data_ptr(), ring.shape[1], state_slots_t.data_ptr(),
        positions.data_ptr(), bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(), context_lens_t.data_ptr(),
        context_lens_t.numel(), tokens, k_norm.data_ptr(), inv_freq.data_ptr(), rope_scale, section[1], section[2],
        rotary_dim, compress, block_size, eps, _stream(raw)))


def rope_cos_sin(positions: torch.Tensor, axis: torch.Tensor, inv_freq: torch.Tensor, scale: float
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """The indexer's rotary tables (cos, sin FP32 [T, half]) of positions int64 [3, T] (rows of any stride): the angle
    float(positions[axis[j], t]) * inv_freq[j] (axis int64, inv_freq FP32 [half]), cos and sin times scale, in one
    kernel (seventy_rope_cos_sin), as torch.cos / torch.sin of that FP32 angle."""
    if positions.dtype != torch.int64 or positions.stride(1) != 1:
        positions = positions.long().contiguous()
    t, half = positions.shape[1], inv_freq.shape[0]
    cos = torch.empty(t, half, dtype=torch.float32, device=positions.device)
    sin = torch.empty_like(cos)
    check("rope_cos_sin", lib().seventy_rope_cos_sin(
        cos.data_ptr(), sin.data_ptr(), positions.data_ptr(), positions.stride(0), axis.data_ptr(),
        inv_freq.float().contiguous().data_ptr(), scale, t, half, _stream(positions)))
    return cos, sin


def qsa_index_prep(qk: torch.Tensor, q_norm: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int,
                   eps: float, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(indexer queries FP16 [tokens, heads, 128] (RMS norm times q_norm, rotated with cos/sin [tokens, half]), raw
    keys FP16 [tokens, 128] (the last 128 values)) from the projection qk FP32 [tokens, (heads + 1) * 128] times scale
    (seventy_qsa_index_prep)."""
    _expect(qk, "qk", torch.float32)
    t = qk.shape[0]
    dim = qk.shape[1] // (heads + 1)
    out = torch.empty(t, heads, dim, dtype=torch.float16, device=qk.device)
    raw = torch.empty(t, dim, dtype=torch.float16, device=qk.device)
    half = cos.shape[-1]
    cos, sin = cos.float().contiguous(), sin.float().contiguous()
    check("qsa_index_prep", lib().seventy_qsa_index_prep(
        out.data_ptr(), raw.data_ptr(), qk.data_ptr(), qk.stride(0), q_norm.data_ptr(), None, cos.data_ptr(),
        sin.data_ptr(), t, heads, dim, half, eps, scale, _stream(qk)))
    return out, raw


def qsa_select_prefill(q: torch.Tensor, keys: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor,
                       compress: int, top: int, row0: int) -> torch.Tensor:
    """qsa_select for the rows row0 .. row0 + rows - 1 of one sequence (prefill), with the scores of the tensor-core
    score kernel (seventy_qsa_prefill_scores; with more than 4 heads or another dim, cuBLAS per head): keys FP16
    [blocks, dim] are the sequence's pooled block keys (all blocks the rows can see), and each block's score is sum
    over heads of relu(q_h . key) / sqrt(dim) from FP16 tensor-core products with FP32 sums."""
    _expect(q, "q", torch.float16)
    rows, heads, dim = q.shape
    width = top * compress + compress - 1
    sel = torch.empty(rows, width, dtype=torch.int32, device=q.device)
    nb = keys.shape[0]
    if nb > top and heads <= 4 and dim == 128:
        scores = torch.empty(rows, nb, dtype=torch.float32, device=q.device)
        check("qsa_prefill_scores", lib().seventy_qsa_prefill_scores(
            scores.data_ptr(), nb, q.contiguous().data_ptr(), heads, keys.contiguous().data_ptr(), nb, rows,
            1.0 / math.sqrt(dim), _stream(q)))
        ld = nb
    elif nb > top:
        scores = torch.zeros(rows, nb, dtype=torch.float32, device=q.device)
        for h in range(heads):
            scores.add_(torch.relu(torch.mm(q[:, h], keys.T, out_dtype=torch.float32)))
        scores.mul_(1.0 / math.sqrt(dim))
        ld = nb
    else:
        scores = torch.zeros(1, dtype=torch.float32, device=q.device)
        ld = 1
    check("qsa_select_scores", lib().seventy_qsa_select_scores(
        sel.data_ptr(), width, scores.data_ptr(), ld, query_start_t.data_ptr(), context_lens_t.data_ptr(),
        context_lens_t.numel(), row0, rows, compress, top, _stream(q)))
    return sel


def qsa_select(q: torch.Tensor, pooled: torch.Tensor, block_tables: torch.Tensor, query_start_t: torch.Tensor,
               context_lens_t: torch.Tensor, compress: int, top: int, max_blocks: int,
               block_size: int, row0: int = 0) -> torch.Tensor:
    """Positions int32 [rows, top * compress + compress - 1] (-1: none) that each query row attends to
    (seventy_qsa_select), from the indexer queries q FP16 [rows, heads, dim] of the step's rows row0 ..
    row0 + rows - 1."""
    _expect(q, "q", torch.float16)
    q = q.contiguous()
    rows, heads, _ = q.shape
    width = top * compress + compress - 1
    sel = torch.empty(rows, width, dtype=torch.int32, device=q.device)
    ld = max(1, max_blocks)
    scores = torch.empty(rows, ld, dtype=torch.float32, device=q.device)
    bt = block_tables.contiguous()
    check("qsa_select", lib().seventy_qsa_select(
        sel.data_ptr(), width, scores.data_ptr(), ld, q.data_ptr(), heads, pooled.data_ptr(), bt.data_ptr(),
        bt.shape[1], query_start_t.data_ptr(), context_lens_t.data_ptr(), context_lens_t.numel(), row0, rows, compress,
        top, block_size, _stream(q)))
    return sel


QSA_SPLIT_POSITIONS = 32
QSA_BLOCKS = 160
QSA_STEP_ROWS = 8
QSA_STEP_POSITIONS = 64
"""Steps of up to QSA_STEP_ROWS rows (decode, verify, MTP) split each row's selection into parts of
QSA_STEP_POSITIONS entries whatever the number of rows, so that a row's attention sums are the same in any such step
(a speculative verify then gives the tokens of plain greedy decoding)."""


def qsa_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache, v_cache, k_scale, v_scale, sel: torch.Tensor,
                  block_tables: torch.Tensor, query_start_t: torch.Tensor, scale: float,
                  splits: int | None = None, row0: int = 0, kv_split: int = 1, kv_part: int = 0,
                  merge=None) -> torch.Tensor:
    """Attention of each query row of q FP16 [rows, hq, 256] over its selected positions sel, times sigmoid of the
    gate in qkv: FP16 [rows, hq * 256] (seventy_qsa_attention, then seventy_attention_combine). By default a row's
    selection splits into parts of QSA_STEP_POSITIONS entries in steps of up to QSA_STEP_ROWS rows, else of
    QSA_SPLIT_POSITIONS entries while the launch has fewer than QSA_BLOCKS blocks.
    With a split KV cache (kv_split > 1): attention over the rank's share of the positions only, and the result is
    merge(workspace, qkv, rows, hq, splits), which merges the shares of the group's ranks."""
    _expect(q, "q", torch.float16)
    rows, hq, d = q.shape
    hkv = k_cache.shape[2]
    if splits is None:
        entries = -(-sel.shape[1] // kv_split)
        if rows <= QSA_STEP_ROWS:
            splits = max(1, -(-entries // QSA_STEP_POSITIONS))
        else:
            splits = max(1, min(-(-entries // QSA_SPLIT_POSITIONS), -(-QSA_BLOCKS // (rows * hkv))))
    ws = torch.empty(rows * hq * splits * (d + 2), dtype=torch.float32, device=q.device)
    po = ws[: rows * hq * splits * d]
    pml = ws[rows * hq * splits * d :]
    bt = block_tables.contiguous()
    int8 = k_cache.dtype == torch.int8
    check("qsa_attention", lib().seventy_qsa_attention(
        po.data_ptr(), pml.data_ptr(), q.contiguous().data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        k_scale.data_ptr() if int8 else None, v_scale.data_ptr() if int8 else None, sel.data_ptr(), sel.shape[1],
        bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(), query_start_t.numel() - 1, row0, rows,
        k_cache.shape[1] * kv_split, hq, hkv, splits, scale, kv_split, kv_part, _stream(q)))
    if merge is not None:
        return merge(ws, qkv, rows, hq, splits)
    out = torch.empty(rows, hq * d, dtype=torch.float16, device=q.device)
    check("attention_combine", lib().seventy_attention_combine(out.data_ptr(), ws.data_ptr(), qkv.data_ptr(),
                                                               qkv.stride(0), rows, hq, splits, _stream(q)))
    return out


def attention_partial(ws: torch.Tensor, rows: int, hq: int, splits: int) -> torch.Tensor:
    """One part FP32 [rows, hq, 260] per row and head from a split attention workspace (seventy_attention_partial):
    the output sums relative to the part's maximum, the maximum, the sum of the exponentials, 2 unused values."""
    part = torch.empty(rows, hq, 260, dtype=torch.float32, device=ws.device)
    check("attention_partial", lib().seventy_attention_partial(part.data_ptr(), ws.data_ptr(), rows, hq, splits,
                                                               _stream(ws)))
    return part


def attention_merge(parts: torch.Tensor, qkv: torch.Tensor, own0: int, own: int) -> torch.Tensor:
    """The output FP16 [rows, own * 256] of the heads own0 .. own0 + own - 1 from the parts of every rank of a KV
    split group (parts FP32 [group, rows, hq, 260], attention_partial), times sigmoid of the gate in qkv."""
    g, rows, hq, _ = parts.shape
    out = torch.empty(rows, own * 256, dtype=torch.float16, device=parts.device)
    check("attention_merge", lib().seventy_attention_merge(out.data_ptr(), parts.data_ptr(), g, qkv.data_ptr(),
                                                           qkv.stride(0), rows, hq, own0, own, _stream(parts)))
    return out


def ple_ids(tokens: torch.Tensor, state: torch.Tensor, slots_t: torch.Tensor, query_start_t: torch.Tensor,
            context_lens_t: torch.Tensor, n: int, heads_per: int, mult: torch.Tensor, sizes: torch.Tensor,
            offsets: torch.Tensor, eos: int) -> torch.Tensor:
    """Table rows int64 [tokens, (n - 1) * heads_per] of the step's tokens (seventy_ple_ids)."""
    t = tokens.numel()
    ids = torch.empty(t, (n - 1) * heads_per, dtype=torch.int64, device=tokens.device)
    check("ple_ids", lib().seventy_ple_ids(ids.data_ptr(), tokens.contiguous().data_ptr(), state.data_ptr(),
                                           slots_t.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(),
                                           context_lens_t.numel(), t, n, heads_per, mult.data_ptr(), sizes.data_ptr(),
                                           offsets.data_ptr(), eos, _stream(tokens)))
    return ids


def ple_gather(ids: torch.Tensor, h0: int, h1: int, packed: torch.Tensor, scales: torch.Tensor, row_base: int,
               dim: int, global_scale: float) -> torch.Tensor:
    """FP16 [tokens, (h1 - h0) * dim] rows of heads h0 .. h1 - 1 from NVFP4 tables in pinned host memory."""
    t = ids.shape[0]
    out = torch.empty(t, (h1 - h0) * dim, dtype=torch.float16, device=ids.device)
    check("ple_gather", lib().seventy_ple_gather(out.data_ptr(), ids.data_ptr(), ids.shape[1], h0, h1, t,
                                                 packed.data_ptr(), scales.data_ptr(), row_base, dim, global_scale,
                                                 _stream(ids)))
    return out


class PleStager:
    """A PLE n-gram table that stays in its files (csrc/ple_stage.cu): segments (first row, rows, the numpy array of
    the segment's rows as mapped from its file, the file path and the file offset of its first row), row_bytes bytes
    per row; mode "mapped" reads rows from the mappings (page cache), "stream" with pread (no page cache)."""

    def __init__(self, mode: str, segments: list[tuple[int, int, int, str, int]], row_bytes: int):
        n = len(segments)
        first = torch.tensor([s[0] for s in segments], dtype=torch.int64)
        rows = torch.tensor([s[1] for s in segments], dtype=torch.int64)
        maps = (ctypes.c_uint64 * n)(*[s[2] for s in segments])
        offsets = torch.tensor([s[4] for s in segments], dtype=torch.int64)
        paths = b"".join(s[3].encode() + b"\0" for s in segments)
        self.mode = mode
        self.handle = lib().seventy_ple_stager_new({"mapped": 1, "stream": 2}[mode], n, first.data_ptr(),
                                                   rows.data_ptr(), ctypes.addressof(maps), offsets.data_ptr(),
                                                   paths, row_bytes)
        if not self.handle:
            raise RuntimeError(f"the n-gram table cannot be read from its files ({mode})")

    def stage(self, ids: torch.Tensor, ids_host: torch.Tensor, h0: int, h1: int, staging: torch.Tensor,
              copy_ids: bool) -> None:
        """Enqueue the copy of ids (int64 [tokens, heads] on the GPU) to ids_host (pinned, when copy_ids) and the read
        of their rows of heads h0 .. h1 - 1 into staging (pinned, row t * (h1 - h0) + h - h0) (seventy_ple_stage)."""
        check("ple_stage", lib().seventy_ple_stage(self.handle, ids.data_ptr(), ids_host.data_ptr(), ids.shape[1], h0,
                                                   h1, ids.shape[0], staging.data_ptr(), int(copy_ids), _stream(ids)))

    def failed(self) -> bool:
        """True once a row was outside the table or a read failed since the last call."""
        return bool(lib().seventy_ple_stager_failed(self.handle))


def ple_gate(key: torch.Tensor, value: torch.Tensor, h: torch.Tensor, norm_key: torch.Tensor,
             norm_query: torch.Tensor, norm_conv: torch.Tensor, hc: int, eps: float
             ) -> tuple[torch.Tensor, torch.Tensor]:
    """(gated, normed) FP32 [rows, hc * hidden] of the PLE block (seventy_ple_gate): key FP16 [rows, hc * hidden],
    value FP16 [rows, hidden], streams h FP32 [rows, hc * hidden], the norm weights FP32 [hc * hidden] (1 + w)."""
    _expect(key, "key", torch.float16)
    _expect(value, "value", torch.float16)
    _expect(h, "h", torch.float32)
    rows, width = h.shape
    hidden = width // hc
    if key.shape != (rows, width) or value.shape != (rows, hidden) or any(
            n.numel() != width for n in (norm_key, norm_query, norm_conv)):
        raise ValueError("ple_gate: key [rows, hc * hidden], value [rows, hidden], norms [hc * hidden]")
    gated = torch.empty(rows, width, dtype=torch.float32, device=h.device)
    normed = torch.empty_like(gated)
    check("ple_gate", lib().seventy_ple_gate(gated.data_ptr(), normed.data_ptr(), key.contiguous().data_ptr(),
                                             value.contiguous().data_ptr(), h.contiguous().data_ptr(),
                                             norm_key.contiguous().data_ptr(), norm_query.contiguous().data_ptr(),
                                             norm_conv.contiguous().data_ptr(), rows, hc, hidden, eps, _stream(h)))
    return gated, normed


def ple_conv(x: torch.Tensor, xn: torch.Tensor, state: torch.Tensor, w: torch.Tensor, slots_t: torch.Tensor,
             query_start_t: torch.Tensor, context_lens_t: torch.Tensor, taps: int, dil: int) -> torch.Tensor:
    """x + silu(dilated causal convolution of xn) per sequence (seventy_ple_conv), FP32."""
    out = torch.empty_like(x)
    check("ple_conv", lib().seventy_ple_conv(out.data_ptr(), x.contiguous().data_ptr(), xn.contiguous().data_ptr(),
                                             state.data_ptr(), w.data_ptr(), slots_t.data_ptr(),
                                             query_start_t.data_ptr(), context_lens_t.data_ptr(),
                                             context_lens_t.numel(), x.shape[0], x.shape[1], taps, dil, _stream(x)))
    return out


def ple_state(tok_state: torch.Tensor, conv_state: torch.Tensor, tokens: torch.Tensor, xn: torch.Tensor,
              slots_t: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor, eos: int,
              lens: torch.Tensor | None = None) -> None:
    """The token and convolution states of the sequences after the step (seventy_ple_state); with lens (int32 [b]),
    after only the first lens[b] new tokens of each sequence (a speculative verify's accepted rows)."""
    n1 = tok_state.shape[1]
    hist, channels = conv_state.shape[1], conv_state.shape[2]
    if lens is not None:
        lens = lens.int().contiguous()
    check("ple_state", lib().seventy_ple_state(tok_state.data_ptr(), conv_state.data_ptr(),
                                               tokens.contiguous().data_ptr(), xn.contiguous().data_ptr(),
                                               slots_t.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(),
                                               lens.data_ptr() if lens is not None else None,
                                               context_lens_t.numel(), n1, channels, hist, eos, _stream(xn)))


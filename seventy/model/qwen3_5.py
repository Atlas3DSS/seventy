"""The text model of the qwen3_5 architecture (Qwen3.8-27B and the dense Qwen3.8 distills): Gated DeltaNet layers
and gated full-attention layers in one residual stream.

Weights are loaded as this rank's tensor-parallel shard:
- Attention: query heads, KV heads and the o_proj input columns split over the ranks. When the heads do not split
  evenly (3 GPUs), a rank computes all query heads of the KV heads it keeps and adds only its own query heads to
  the output (parallel.HeadSplit); neighbouring ranks then keep some KV heads twice.
- Gated DeltaNet: key heads, value heads (with their convolution channels, z, a and b rows) and the out_proj
  input columns split over the ranks, in the same way (value heads share key heads as query heads share KV heads).
- MLP: the intermediate size split over the ranks, in parts of whole 64-column units.
- Embedding and LM head: the vocabulary split over the ranks, in parts of whole 64-row units.
"""

from __future__ import annotations

import math
import os

import torch

from .. import ops
from ..checkpoint import Checkpoint
from ..config import ModelConfig, TextConfig
from ..engine.cache import ModelCache
from ..engine.spec import merge_top
from ..engine.step import StepInput
from ..ops import gdn_prefill, kernels
from ..rope import frequencies
from ..parallel import MLP_ALIGN, SINGLE, VOCAB_ALIGN, Parallel
from ..upload import to_device

RECURRENT_MAX_TOKENS = 32
FINAL = -1
GDN_COMMIT_LAYERS = os.environ.get("SEVENTY_GDN_COMMIT", "layers") != "loop"
from .layers import ACTIVE_LORA, Linear, Source, _to_dtype
from .loop import loop_cd


def gguf_head(ckpt, module: str, v0: int, v1: int, dtype, device):
    """The LM head rows v0 .. v1 kept in their GGUF blocks (a Linear for the exact GGUF kernel, see
    Linear.gguf_logits), or None when the checkpoint is not GGUF, the head is not block-quantized or the kernel does
    not take its type."""
    kind = ckpt.gguf_type(module) if hasattr(ckpt, "gguf_type") else None
    if (kind is None or kind not in kernels.GGUF_TYPE_IDS or torch.device(device).type != "cuda"
            or dtype != torch.float16 or not kernels.gguf_gemv_fits(kind, ckpt.shape(f"{module}.weight")[1])):
        return None
    lin = Linear(ckpt, [Source(module, ((v0, v1),))], dtype, device)
    return lin if lin.gguf is not None else None


def _norm_weight(ckpt: Checkpoint, name: str, device, offset: float) -> torch.Tensor:
    return (ckpt.tensor(name).float() + offset).to(device)


LOGIT_ROWS = 64
"""Model.logits with host (prompt logprobs) computes the logits of this many rows at a time on the GPU."""


class AttentionLayer:
    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense,
                 quantize: bool = False):
        d = cfg.head_dim
        split = par.heads(cfg.num_heads, cfg.num_kv_heads)
        if cfg.exp is None:
            split = split.narrow()
        (h0, h1), (k0, k1), (o0, o1) = split.heads, split.kv, split.own
        self.heads, self.kv_heads, self.head_dim = h1 - h0, k1 - k0, d
        self.own = split.local_own if split.partial else None
        self.qkv = Linear(
            ckpt,
            [
                Source(f"{p}.q_proj", ((2 * d * h0, 2 * d * h1),)),
                Source(f"{p}.k_proj", ((d * k0, d * k1),)),
                Source(f"{p}.v_proj", ((d * k0, d * k1),)),
            ],
            dtype, device, keep_dense=keep_dense, quantize=quantize,
        )
        self.o_proj = Linear(ckpt, [Source(f"{p}.o_proj")], dtype, device, cols=(d * o0, d * o1),
                             keep_dense=keep_dense, quantize=quantize)
        self.q_norm = _norm_weight(ckpt, f"{p}.q_norm.weight", device, 1.0)
        self.k_norm = _norm_weight(ckpt, f"{p}.k_norm.weight", device, 1.0)
        self.eps = cfg.rms_norm_eps
        self.scale = 1.0 / math.sqrt(d)
        self.par = par
        self.section = cfg.mrope_section
        self.rope_scale = 1.0

    def __call__(self, x, step: StepInput, cache: ModelCache, layer: int, rope, slots):
        t, d = x.shape[0], self.head_dim
        qkv = self.qkv(x)
        if qkv.is_cuda and d == 256:
            ks, vs = cache.k_scale.get(layer), cache.v_scale.get(layer)
            q = kernels.attn_prep(qkv, self.q_norm, self.k_norm, step.positions, self.inv_freq, self.section,
                                  step.kv_slots_t, cache.k[layer], cache.v[layer], self.heads, self.kv_heads, self.eps,
                                  ks, vs, rope_scale=self.rope_scale)
            n = step.max_query_len
            if (kernels.VERIFY_SPLITD and ks is not None and step.num_seqs > 0
                    and step.query_start[-1] == n * step.num_seqs and (self.heads // self.kv_heads) * n <= 48):
                o = kernels.verify_attention(q, qkv, cache.k[layer], cache.v[layer], step.block_tables,
                                             step.query_start_t, step.context_lens_t, n, self.scale, ks, vs)
            elif (self.heads // self.kv_heads) * n <= 64:
                o = kernels.decode_attention(q, qkv, cache.k[layer], cache.v[layer], step.block_tables,
                                             step.query_start_t, step.context_lens_t, step.max_query_len,
                                             step.max_blocks, self.scale, ks, vs)
            else:
                o = kernels.flash_attention(q, qkv, cache.k[layer], cache.v[layer], step.block_tables,
                                            step.query_start, step.query_start_t, step.context_lens_t, self.scale,
                                            ks, vs, step.context_lens)
            return self.o_proj(self._owned(o))
        qg = qkv[:, : 2 * d * self.heads].view(t, self.heads, 2, d)
        q = qg[:, :, 0].contiguous()
        gate = qg[:, :, 1].reshape(t, self.heads * d)
        k = qkv[:, 2 * d * self.heads : 2 * d * self.heads + d * self.kv_heads].contiguous()
        v = qkv[:, 2 * d * self.heads + d * self.kv_heads :].reshape(t, self.kv_heads, d)
        q = ops.rms_norm(q.view(-1, d), self.q_norm, self.eps)[0].view(t, self.heads, d)
        k = ops.rms_norm(k.view(-1, d), self.k_norm, self.eps)[0].view(t, self.kv_heads, d)
        cos, sin = rope
        q = ops.apply_rotary(q, cos, sin)
        k = ops.apply_rotary(k, cos, sin)
        ks, vs = cache.k_scale.get(layer), cache.v_scale.get(layer)
        ops.write_kv(cache.k[layer], cache.v[layer], k, v, slots, ks, vs)
        o = ops.paged_attention(q, cache.k[layer], cache.v[layer], step.query_start, step.context_lens,
                                step.block_tables, self.scale, ks, vs)
        o = ops.sigmoid_gate(o.reshape(t, self.heads * d), gate)
        return self.o_proj(self._owned(o))

    def _owned(self, o: torch.Tensor) -> torch.Tensor:
        """The output columns of this rank's own query heads (all computed heads when the heads split evenly)."""
        if self.own is None:
            return o
        d = self.head_dim
        return o.view(o.shape[0], -1)[:, self.own[0] * d : self.own[1] * d].contiguous()


class GatedDeltaNetLayer:
    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense):
        dk, dv = cfg.gdn_k_dim, cfg.gdn_v_dim
        split = par.heads(cfg.gdn_v_heads, cfg.gdn_k_heads)
        (a0, a1), (b0, b1), (o0, o1) = split.kv, split.heads, split.own
        ks = cfg.gdn_key_size
        self.hk, self.hv, self.dk, self.dv = a1 - a0, b1 - b0, dk, dv
        self.own = split.local_own if split.partial else None
        qkv_rows = ((a0 * dk, a1 * dk), (ks + a0 * dk, ks + a1 * dk), (2 * ks + b0 * dv, 2 * ks + b1 * dv))
        self.in_proj = Linear(
            ckpt,
            [
                Source(f"{p}.in_proj_qkv", qkv_rows),
                Source(f"{p}.in_proj_z", ((b0 * dv, b1 * dv),)),
                Source(f"{p}.in_proj_b", ((b0, b1),)),
                Source(f"{p}.in_proj_a", ((b0, b1),)),
            ],
            dtype, device, keep_dense=keep_dense,
        )
        self.out_proj = Linear(ckpt, [Source(f"{p}.out_proj")], dtype, device, cols=(o0 * dv, o1 * dv),
                               keep_dense=keep_dense)
        self.tiled_out = cfg.gdn_v_heads // cfg.gdn_k_heads if self.out_proj.gguf_native else 0
        if self.tiled_out:
            self.out_proj.tiled = (self.tiled_out, (o1 - o0) // self.tiled_out, dv)
        conv = ckpt.tensor(f"{p}.conv1d.weight").squeeze(1)
        self.conv_weight = torch.cat([conv[r0:r1] for r0, r1 in qkv_rows]).float().to(device)
        self.a_log = ckpt.tensor(f"{p}.A_log")[b0:b1].float().to(device)
        self.dt_bias = ckpt.tensor(f"{p}.dt_bias")[b0:b1].float().to(device)
        self.norm = _norm_weight(ckpt, f"{p}.norm.weight", device, 0.0)
        self.eps = cfg.rms_norm_eps
        self.par = par
        self.sigmoid_gate = cfg.exp is not None

    def __call__(self, x, step: StepInput, cache: ModelCache, layer: int, rope, slots, stash=None,
                 slot: int | None = None):
        """slot: this layer visit's place in stash["y_all"] (default the layer's own, gdn_index)."""
        t = x.shape[0]
        key, val = self.hk * self.dk, self.hv * self.dv
        y_all = stash.get("y_all") if stash is not None else None
        y = self.in_proj(x, out=y_all[self.gdn_index if slot is None else slot] if y_all is not None else None)
        if y.is_cuda and step.max_query_len <= RECURRENT_MAX_TOKENS:
            tiled = self.tiled_out if self.own is None else 0
            o = kernels.gdn_recurrent(y, self.conv_weight, cache.conv[layer], cache.state[layer], self.a_log,
                                      self.dt_bias, self.norm, step.query_start_t, step.context_lens_t,
                                      step.state_slots_t, self.hk, self.hv, self.eps, commit=stash is None,
                                      sigmoid_gate=self.sigmoid_gate, tiled=tiled)
            if stash is not None:
                stash[layer] = y
            return self.out_proj(o if tiled else self._owned(o))
        conv_dim = 2 * key + val
        fast = y.is_cuda and y.dtype == torch.float16 and self.dv == 128
        if fast:
            qkv = kernels.gdn_conv(y, conv_dim, self.conv_weight, cache.conv[layer], step.query_start_t,
                                   step.context_lens_t, step.state_slots_t)
        else:
            qkv = ops.causal_conv1d(y[:, :conv_dim].contiguous(), self.conv_weight, cache.conv[layer],
                                    step.query_start, step.context_lens, step.state_slots)
        z = y[:, conv_dim : conv_dim + val]
        b = y[:, conv_dim + val : conv_dim + val + self.hv]
        a = y[:, conv_dim + val + self.hv :]
        q = qkv[:, :key].view(t, self.hk, self.dk)
        k = qkv[:, key : 2 * key].view(t, self.hk, self.dk)
        v = qkv[:, 2 * key :].view(t, self.hv, self.dv)
        if fast:
            g, beta = kernels.gdn_gates(y, conv_dim + val + self.hv, conv_dim + val, self.hv, self.a_log, self.dt_bias)
        else:
            g, beta = ops.gdn_gates(a, b, self.a_log, self.dt_bias)
        if v.is_cuda:
            o = gdn_prefill.gated_delta_rule(q, k, v, g, beta, cache.state[layer], step.query_start,
                                             step.query_start_t, step.context_lens_t, step.state_slots_t)
        else:
            o = ops.gated_delta_rule(q, k, v, g, beta, cache.state[layer], step.query_start, step.context_lens,
                                     step.state_slots)
        if fast:
            o = kernels.gated_rms_norm(o.view(t, self.hv, self.dv), y, conv_dim, self.norm, self.eps,
                                       self.sigmoid_gate)
        else:
            o = ops.gated_rms_norm(o.reshape(t * self.hv, self.dv), z.reshape(t * self.hv, self.dv), self.norm,
                                   self.eps, self.sigmoid_gate)
        return self.out_proj(self._owned(o.view(t, val)))

    def _owned(self, o: torch.Tensor) -> torch.Tensor:
        """The output columns of this rank's own value heads (all computed heads when the heads split evenly), in
        the order of the output projection's input: with tiled_out (a GGUF output projection kept in its blocks, see
        GGUFCheckpoint.gguf_part) value head r of key group g at r * groups + g."""
        dv = self.dv
        if self.own is not None:
            o = o.view(o.shape[0], -1)[:, self.own[0] * dv : self.own[1] * dv]
        if self.tiled_out:
            t = o.shape[0]
            return o.reshape(t, -1, self.tiled_out, dv).transpose(1, 2).reshape(t, -1)
        return o.contiguous() if self.own is not None else o


class MLP:
    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense,
                 quantize: bool = False):
        i0, i1 = par.span(cfg.intermediate_size, MLP_ALIGN)
        self.gate_up = Linear(ckpt, [Source(f"{p}.gate_proj", ((i0, i1),)), Source(f"{p}.up_proj", ((i0, i1),))],
                              dtype, device, keep_dense=keep_dense, quantize=quantize)
        self.down = Linear(ckpt, [Source(f"{p}.down_proj")], dtype, device, cols=(i0, i1), keep_dense=keep_dense,
                           quantize=quantize)
        self.par = par

    def __call__(self, x):
        return self.down(ops.silu_mul(self.gate_up(x)))


class Layer:
    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, index: int, par: Parallel, dtype, device, keep_dense):
        p = f"{ckpt.text_prefix}layers.{index}"
        self.kind = cfg.layer_types[index]
        if self.kind == "full_attention":
            self.mixer = AttentionLayer(cfg, ckpt, f"{p}.self_attn", par, dtype, device, keep_dense)
        else:
            self.mixer = GatedDeltaNetLayer(cfg, ckpt, f"{p}.linear_attn", par, dtype, device, keep_dense)
        if cfg.is_moe:
            from .moe import MoE

            self.mlp = MoE(cfg, ckpt, f"{p}.mlp", par, dtype, device, keep_dense)
        else:
            self.mlp = MLP(cfg, ckpt, f"{p}.mlp", par, dtype, device, keep_dense)
        self.input_norm = _norm_weight(ckpt, f"{p}.input_layernorm.weight", device, 1.0)
        self.post_norm = _norm_weight(ckpt, f"{p}.post_attention_layernorm.weight", device, 1.0)


EMBED_HOST = os.environ.get("SEVENTY_EMBED_HOST", "1") == "1"
"""A GGUF model's block-quantized embedding table stays in page-locked host memory (SEVENTY_EMBED_HOST): a step
reads only its tokens' rows, through the same pointer, and the GPU memory goes to the KV cache."""


def load_embedding(ckpt, module: str, v0: int, v1: int, dtype: torch.dtype, device) -> tuple:
    """(embed, embed_gguf): this rank's rows v0 .. v1 - 1 of the embedding table in dtype, or, for a GGUF checkpoint
    whose table is block-quantized and a GPU in FP16, (None, (its rows in GGUF blocks, type, hidden size)) for
    kernels.gguf_gather, which dequantizes the rows of the tokens of each step: in page-locked host memory with
    EMBED_HOST, else on the GPU."""
    part = None
    if hasattr(ckpt, "gguf_part") and torch.device(device).type == "cuda" and dtype == torch.float16:
        part = ckpt.gguf_part(module, rows=(v0, v1))
    if part is not None and part[2] % 8 == 0 and part[2] // 8 <= 1024:
        data, kind, dim = part
        if EMBED_HOST:
            from .. import pinned

            rows = pinned.empty(data.shape)
            rows.numpy()[:] = data
            return None, (rows, kind, dim)
        return None, (to_device(torch.from_numpy(data), device), kind, dim)
    return to_device(_to_dtype(ckpt.rows(f"{module}.weight", v0, v1), dtype), device), None


CONF_ROWS = 64
"""Most rows of head_top_conf's one-launch path."""


class Qwen35TextModel:
    vocab_order = None
    """None, or (positions -> local token index, local token index -> position, positions -> token id int32) of a
    permuted LM head shard (permute_head)."""

    def __init__(
        self,
        cfg: ModelConfig,
        ckpt: Checkpoint,
        device: torch.device | str,
        dtype: torch.dtype = torch.float16,
        par: Parallel = SINGLE,
        layers: int | None = None,
        keep_dense: bool = False,
    ):
        t = cfg.text
        self.cfg, self.par, self.dtype, self.device = t, par, dtype, torch.device(device)
        p = ckpt.text_prefix
        v0, v1 = par.span(t.vocab_size, VOCAB_ALIGN)
        self.vocab_span = (v0, v1)
        self._conf_counters = (torch.zeros(CONF_ROWS, dtype=torch.int32, device=device)
                               if torch.device(device).type == "cuda" else None)
        self.vocab_parts = [Parallel(r, par.size).span(t.vocab_size, VOCAB_ALIGN) for r in range(par.size)]
        self.embed, self.embed_gguf = load_embedding(ckpt, f"{p}embed_tokens", v0, v1, dtype, device)
        count = t.num_layers if layers is None else layers
        self.layers = [Layer(t, ckpt, i, par, dtype, device, keep_dense) for i in range(count)]
        from .moe import link_prefill_stage

        self.prefill_stage = link_prefill_stage([layer.mlp for layer in self.layers])
        inv_freq, self.rope_scale = frequencies(t)
        for layer in self.layers:
            if layer.kind == "full_attention":
                layer.mixer.inv_freq = inv_freq.to(device)
                layer.mixer.rope_scale = self.rope_scale
        self._gdn_and_loop(ckpt, device, dtype, t.hidden_size)
        self.final_norm = _norm_weight(ckpt, f"{p}norm.weight", device, 1.0)
        head = "lm_head.weight" if not t.tie_word_embeddings else f"{p}embed_tokens.weight"
        self.lm_head_packed = gguf_head(ckpt, head[: -len(".weight")], v0, v1, dtype, device)
        self.lm_head = None
        if self.lm_head_packed is not None:
            pass
        elif not t.tie_word_embeddings and ckpt.is_nvfp4("lm_head"):
            nv = Linear(ckpt, [Source("lm_head", ((v0, v1),))], dtype, device, keep_dense=self.device.type != "cuda")
            self.lm_head = nv.dense
            self.lm_head_packed = nv.gemm
        else:
            self.lm_head = to_device(_to_dtype(ckpt.linear_part(head[: -len(".weight")], rows=(v0, v1)), dtype), device)
        if self.lm_head is not None and self.device.type == "cuda" and dtype == torch.float16:
            from ..ops.kernels import DenseWeight
            from .layers import DENSE_Q8

            q8 = Linear.dense_q8(self.lm_head) if DENSE_Q8 else None
            self.lm_head_packed = q8 if q8 is not None else DenseWeight(self.lm_head)
            self.lm_head = None
            torch.cuda.empty_cache()
        self.inv_freq = inv_freq.to(device)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        v0, v1 = self.vocab_span
        if self.embed_gguf is not None:
            from ..ops import kernels

            rows, kind, dim = self.embed_gguf
            local = (ids - v0).clamp(0, v1 - v0 - 1).long().reshape(-1, 1)
            out = kernels.gguf_gather(local, 0, 1, rows, 0, dim, kind)
            if self.par.size == 1:
                return out
            return self.par.all_reduce(out * ((ids >= v0) & (ids < v1))[:, None].to(self.dtype))
        if self.par.size == 1:
            return self.embed[ids]
        inside = (ids >= v0) & (ids < v1)
        rows = self.embed[(ids - v0).clamp(0, v1 - v0 - 1)] * inside[:, None].to(self.dtype)
        return self.par.all_reduce(rows)

    def head(self, x: torch.Tensor, weight=None, permuted: bool = False) -> torch.Tensor:
        """This rank's FP32 logits [rows, vocab shard] of hidden states x (weight: another copy of the LM head shard,
        a DenseWeight, DenseWeightFP8 or NVFP4 GemmWeight, such as the MTP drafter's NVFP4 copy; a GGUF head is a
        Linear in its blocks, see gguf_head). The logits of a permuted head (permute_head) come in token order, or
        in the head's row order with permuted."""
        from ..ops.kernels import dense_gemm

        from ..nvfp4 import GemmWeight

        w = self.lm_head_packed if weight is None else weight
        x = x.contiguous()
        if not x.shape[0]:
            return torch.empty(0, w.n if isinstance(w, GemmWeight) else w.out_features if isinstance(w, Linear)
                               else w.n, dtype=torch.float32, device=x.device)
        if isinstance(w, GemmWeight):
            out = torch.cat([kernels.nvfp4_gemm(x[i : i + 64], w).float() for i in range(0, x.shape[0], 64)])
        elif isinstance(w, Linear):
            out = w.gguf_logits(x)
        else:
            out = torch.cat([dense_gemm(x[i : i + 64], w) for i in range(0, x.shape[0], 64)])
        if weight is None and self.vocab_order is not None and not permuted:
            out = out.index_select(1, self.vocab_order[1])
        return out

    def permute_head(self, first: torch.Tensor) -> int:
        """Put the rows of the LM head shard for the local token indices first (sorted, of this rank's shard) before
        the others, so that a drafter reads them as a prefix of the head (head_prefix) without a copy. head and
        local_logits keep the token order (they map the rows back); head_top and head_top_conf map their ids. An NVFP4
        GemmWeight or GGUF head only; returns the number of rows put first."""
        from ..nvfp4 import GemmWeight, gemm_rows

        w = self.lm_head_packed
        n = w.n if isinstance(w, GemmWeight) else w.out_features
        dev = first.device
        mask = torch.zeros(n, dtype=torch.bool, device=dev)
        mask[first] = True
        order = torch.cat((first, torch.nonzero(~mask).reshape(-1)))
        inv = torch.empty_like(order)
        inv[order] = torch.arange(n, device=dev)
        if isinstance(w, GemmWeight):
            self.lm_head_packed = gemm_rows(w, order)
        else:
            rows, kind, k = w.gguf[0]
            self.lm_head_packed = Linear.from_gguf(kernels.gguf_select(rows, kind, k, order), kind, k)
        self.vocab_order = (order, inv, (order + self.vocab_span[0]).int())
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return int(first.numel())

    def head_prefix(self, rows: int):
        """(a view of the first rows of the permuted LM head shard, at least rows (whole 32-row tiles of an NVFP4 head
        or a tiled GGUF head), their token ids) for a drafter (permute_head)."""
        from ..nvfp4 import GemmWeight

        w, order = self.lm_head_packed, self.vocab_order[0]
        if isinstance(w, GemmWeight):
            t = -(-rows // 32)
            n = min(32 * t, w.n)
            view = GemmWeight(wpk=w.wpk[:t], wsc=w.wsc[:t], alpha=w.alpha[: 32 * t], n=n, k=w.k)
        else:
            part, kind, k = w.gguf[0]
            tiled = kind == "Q8_0T" or kind in kernels.GGUF_TILED.values()
            n = min(32 * -(-rows // 32), part.shape[0]) if tiled else rows
            view = Linear.from_gguf(part[:n], kind, k)
        return view, order[:n] + self.vocab_span[0]

    def local_logits(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's FP32 logits [rows, vocab shard] of final hidden states (FP16 products, FP32 accumulation)."""
        if self.lm_head_packed is not None:
            return self.head(x)
        out = torch.empty(x.shape[0], self.lm_head.shape[0], dtype=torch.float32, device=x.device)
        xf = x.float()
        for s in range(0, self.lm_head.shape[0], 32768):
            out[:, s : s + 32768] = xf @ self.lm_head[s : s + 32768].float().T
        return out

    def logits(self, x: torch.Tensor, host: bool = False) -> torch.Tensor:
        """FP32 logits [rows, vocab] of final hidden states (FP16 products, FP32 accumulation and output). host (the
        logits of whole prompts, for prompt logprobs): more than LOGIT_ROWS rows on the GPU go LOGIT_ROWS at a time
        into pinned host memory (rank 0; the other ranks return None), so the GPU holds the logits of LOGIT_ROWS rows
        at most."""
        if host and x.is_cuda and x.shape[0] > LOGIT_ROWS:
            from .. import pinned

            out = None
            for r0 in range(0, x.shape[0], LOGIT_ROWS):
                part = self._gathered_logits(x[r0 : r0 + LOGIT_ROWS])
                if self.par.rank == 0:
                    if out is None:
                        need = x.shape[0] * part.shape[1]
                        buf = getattr(self, "_host_logits", None)
                        if buf is None or buf.numel() < need:
                            buf = self._host_logits = pinned.empty(need, dtype=torch.float32)
                        out = buf[:need].view(x.shape[0], part.shape[1])
                    out[r0 : r0 + part.shape[0]].copy_(part, non_blocking=True)
            torch.cuda.current_stream(x.device).synchronize()
            return out
        return self._gathered_logits(x)

    def _gathered_logits(self, x: torch.Tensor) -> torch.Tensor:
        out = self.local_logits(x)
        if self.par.size == 1:
            return out
        widest = max(b - a for a, b in self.vocab_parts)
        if out.shape[-1] < widest:
            out = torch.nn.functional.pad(out, (0, widest - out.shape[-1]))
        parts = self.par.all_gather(out)
        return torch.cat([p[:, : b - a] for p, (a, b) in zip(parts, self.vocab_parts)], dim=-1)

    def head_top(self, x: torch.Tensor, k: int, weight=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(argmax, top k logits, their token ids) of final hidden states x, from each rank's vocabulary shard: only
        the shards' top k values and ids (one all-gather) cross the ranks, not the full logits. weight: as head."""
        perm = weight is None and self.vocab_order is not None
        if perm:
            local = self.head(x, permuted=True)
        else:
            local = self.local_logits(x) if weight is None else self.head(x, weight)
        kk = min(k, local.shape[-1])
        if not local.is_cuda or kk > 64:
            v, i = torch.topk(local, kk, dim=-1)
            i = self.vocab_order[2][i] if perm else (i + self.vocab_span[0]).int()
            if self.par.size == 1:
                return merge_top([v], [i], kk)
        else:
            v, i = kernels.topk(local, kk, id_offset=0 if perm else self.vocab_span[0])
            if perm:
                i = self.vocab_order[2][i.long()]
            if self.par.size == 1:
                return i[:, 0].long(), v, i.long()
        parts = self.par.all_gather(torch.cat((v, i.view(torch.float32)), dim=-1))
        if not local.is_cuda or kk > 64:
            return merge_top([p[:, :kk] for p in parts], [p[:, kk:].view(torch.int32) for p in parts], kk)
        vals = torch.cat([p[:, :kk] for p in parts], dim=-1)
        ids = torch.cat([p[:, kk:].view(torch.int32) for p in parts], dim=-1)
        v, i = kernels.topk(vals, kk, ids=ids)
        return i[:, 0].long(), v, i.long()

    def head_top_conf(self, x: torch.Tensor, weight=None, ids: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """(argmax token ids, their softmax probability FP32) of final hidden states x: each rank's vocabulary shard
        gives its max logit, the sum of exp(logit - max) and its argmax; one all-gather of those combines them. On one
        GPU, up to CONF_ROWS rows in one launch (kernels.row_top_conf).
        weight: as head; with ids (the token ids of weight's rows, a draft vocabulary) the softmax is over those
        tokens."""
        local = self.local_logits(x) if weight is None else self.head(x, weight)
        if self.par.size == 1 and local.is_cuda and local.shape[0] <= CONF_ROWS:
            from ..ops import kernels

            if getattr(self, "_conf_counters", None) is None or self._conf_counters.device != local.device:
                raise RuntimeError("head_top_conf: the counters are made with the model (conf_counters)")
            i, conf = kernels.row_top_conf(local, self._conf_counters)
            i = i.long()
            return (ids[i] if ids is not None else i + self.vocab_span[0]), conf
        m, i = local.max(dim=-1)
        z = torch.exp(local - m[:, None]).sum(dim=-1)
        i = (ids[i] if ids is not None else i + self.vocab_span[0]).float()
        if self.par.size == 1:
            return i.long(), 1.0 / z
        parts = self.par.all_gather(torch.stack((m, z, i), dim=-1))
        ms, zs, ids = (torch.stack([q[:, j] for q in parts], dim=-1) for j in range(3))
        top = ms.max(dim=-1).values
        total = (zs * torch.exp(ms - top[:, None])).sum(dim=-1)
        best = ms.argmax(dim=-1)
        return ids.gather(1, best[:, None])[:, 0].long(), 1.0 / total

    @torch.inference_mode()
    def forward(
        self, step: StepInput, cache: ModelCache, capture: tuple[int, ...] = (), stash: dict | None = None,
        top: int = 0,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one step. Returns the logits of step.logit_rows (or, with top, head_top of those rows), and the
        output hidden states (all rows) of the layers listed in capture; FINAL in capture adds the final-normed
        hidden states of all rows (the LM head's input) as captured[FINAL].

        With stash (a dict, speculative verify): Gated DeltaNet layers leave their state unchanged and keep their
        in_proj outputs in stash; commit() then writes the state for the accepted rows."""
        t = self.cfg
        h = self.embed_tokens(step.token_ids)
        for start, rows in step.embeds.items():
            h[start : start + rows.shape[0]] = rows.to(h.dtype)
        if h.is_cuda:
            rope = slots = None
        else:
            cos, sin = ops.rotary_cos_sin(step.positions, self.inv_freq, t.mrope_section)
            rope = (cos * self.rope_scale, sin * self.rope_scale)
            slots = ops.kv_slots(step.query_start, step.context_lens, step.block_tables, step.block_size)
        residual = h
        x = ops.rms_norm(h, self.layers[0].input_norm, t.rms_norm_eps)[0]
        captured = {}
        if stash is not None and self.gdn_params is not None and GDN_COMMIT_LAYERS:
            stash["y_all"] = torch.empty(len(self.gdn_slot), h.shape[0], self.gdn[0].in_proj.out_features,
                                         dtype=torch.float16, device=h.device)
        if self.loop is None:
            for i, layer in enumerate(self.layers):
                x, residual = self._layer(i, i, x, residual, step, cache, rope, slots, stash, capture, captured)
        else:
            x, residual = self._looped(x, residual, step, cache, rope, slots, stash, capture, captured)
        if FINAL in capture:
            captured[FINAL] = x
        if top:
            return self.head_top(x[step.logit_rows], top), captured
        return self.logits(x[step.logit_rows], host=step.all_logits), captured

    def _gdn_and_loop(self, ckpt: Checkpoint, device, dtype, width: int) -> None:
        """The Gated DeltaNet layers (gdn, each one's gdn_index, their visits and the stacked parameters of the visits,
        gdn_params) and the loop adapter of a looped model (loop; width: the stream width the adapter must have)."""
        self.gdn = [layer.mixer for layer in self.layers if layer.kind != "full_attention"]
        self.gdn_params = None
        for j, m in enumerate(self.gdn):
            m.gdn_index = j
        lp = self.cfg.loop
        self.gdn_visits = [(i, i) for i, layer in enumerate(self.layers) if layer.kind != "full_attention"]
        if lp is not None:
            self.gdn_visits += [(lp.visit_index(p, i), i) for p in range(1, lp.passes)
                                for i in range(lp.core_start, lp.core_end) if self.layers[i].kind != "full_attention"]
        self.gdn_slot = {ci: j for j, (ci, _) in enumerate(self.gdn_visits)}
        """The Gated DeltaNet layer visits (cache index, layer) in the order of the cache's states and of a verify
        step's stash (one per layer, and in a looped model then the extra passes'), and each visit's place there."""
        if self.gdn and self.device.type == "cuda":
            stacked = []
            for name in ("conv_weight", "a_log", "dt_bias", "norm"):
                both = torch.stack([getattr(m, name) for m in self.gdn])
                for j, m in enumerate(self.gdn):
                    setattr(m, name, both[j])
                if lp is not None:
                    index = torch.tensor([self.layers[i].mixer.gdn_index for _, i in self.gdn_visits], device=device)
                    both = both.index_select(0, index)
                stacked.append(both)
            self.gdn_params = tuple(stacked)
        self.loop = None
        if lp is not None:
            from .loop import LoopAdapter

            if any(getattr(self.layers[i], "ple", None) is not None for i in range(lp.core_start, len(self.layers))):
                raise ValueError("the loop adapter's core or coda layers include a PLE layer")
            self.loop = LoopAdapter(lp, self.layers, device, dtype, width=width)

    def _layer(self, i: int, ci: int, x, residual, step: StepInput, cache: ModelCache, rope, slots, stash, capture,
               captured: dict):
        """Layer i on x (normed) with its residual stream: the mixer (with the cache and state of index ci), the MLP
        and the next layer's input norm (or the final norm). Returns (the normed input of the next layer, the
        stream)."""
        t, layer = self.cfg, self.layers[i]
        if stash is not None and layer.kind != "full_attention":
            x = layer.mixer(x, step, cache, ci, rope, slots, stash, self.gdn_slot[ci])
        else:
            x = layer.mixer(x, step, cache, ci, rope, slots)
        full = self.loop is not None or i in capture
        x, residual = self.par.reduce_norm(x, layer.post_norm, t.rms_norm_eps, residual)
        nxt = self.layers[i + 1].input_norm if i + 1 < len(self.layers) else self.final_norm
        if self.par.size == 1 and getattr(layer.mlp, "fuses_norm", False):
            x, residual = layer.mlp(x, norm=(nxt, t.rms_norm_eps, residual))
        else:
            x = layer.mlp(x)
            x, residual = self.par.reduce_norm(x, nxt, t.rms_norm_eps, residual, full_residual=full)
        if i in capture:
            captured[i] = residual.clone()
        return x, residual

    def _looped(self, x, residual, step: StepInput, cache: ModelCache, rope, slots, stash, capture, captured: dict):
        """The layers of a looped model (seventy/model/loop.py): the prelude, the core layers in every pass (each
        pass after the first from its entry, through its mixers if it has them, with its own caches and low-rank
        terms), LoopCD and the coda (with its low-rank terms; a PEFT adapter's also act in the prelude and the first
        pass). Core layers capture their last pass."""
        lp, ad, eps = self.cfg.loop, self.loop, self.cfg.rms_norm_eps
        core = range(lp.core_start, lp.core_end)
        last = lp.passes - 1
        try:
            for i in range(lp.core_start):
                ACTIVE_LORA.clear()
                ACTIVE_LORA.update(ad.terms.get((None, i), {}))
                x, residual = self._layer(i, i, x, residual, step, cache, rope, slots, stash, capture, captured)
            anchor = residual.clone()
            for i in core:
                ACTIVE_LORA.clear()
                ACTIVE_LORA.update(ad.terms.get((0, i), {}))
                x, residual = self._layer(i, i, x, residual, step, cache, rope, slots, stash,
                                          capture if last == 0 else (), captured)
            m = ref = residual.clone()
            for p in range(1, lp.passes):
                ref, stream = m, ad.entries[p - 1](anchor, m)
                mixers = ad.mixers[p - 1]
                state = mixers.prepare(m) if mixers is not None else None
                for j, i in enumerate(core):
                    if mixers is not None:
                        x, stream = mixers.mix(j, stream, state, self.layers[i].input_norm, eps)
                    else:
                        x = ops.rms_norm(stream, self.layers[i].input_norm, eps)[0]
                    ACTIVE_LORA.clear()
                    ACTIVE_LORA.update(ad.terms.get((p, i), {}))
                    x, stream = self._layer(i, lp.visit_index(p, i), x, stream, step, cache, rope, slots, stash,
                                            capture if p == last else (), captured)
                m = stream.clone()
            h = loop_cd(m, ref, ad.omega) if ad.omega and lp.passes >= 3 else m
            x, residual = ops.rms_norm(h, self.layers[lp.core_end].input_norm, eps)[0], h
            for i in range(lp.core_end, len(self.layers)):
                ACTIVE_LORA.clear()
                ACTIVE_LORA.update(ad.terms.get((None, i), {}))
                x, residual = self._layer(i, i, x, residual, step, cache, rope, slots, stash, capture, captured)
        finally:
            ACTIVE_LORA.clear()
        return x, residual

    @torch.inference_mode()
    def commit(self, step: StepInput, cache: ModelCache, stash: dict, commit_lens: torch.Tensor) -> None:
        """After a speculative verify step: write each Gated DeltaNet layer's state as if only the first
        commit_lens[b] new tokens of every sequence had run. With the in_proj outputs of all layers in one buffer
        (stash["y_all"]), one launch commits every layer."""
        y_all = stash.get("y_all")
        if y_all is not None and len(stash) == len(self.gdn_slot) + 1:
            m = self.gdn[0]
            kernels.gdn_commit_layers(y_all, cache.conv_all, cache.state_all, *self.gdn_params, step.query_start_t,
                                      step.context_lens_t, step.state_slots_t, commit_lens, m.hk, m.hv, m.eps)
            return
        for ci, i in self.gdn_visits:
            m = self.layers[i].mixer
            kernels.gdn_recurrent(stash[ci], m.conv_weight, cache.conv[ci], cache.state[ci], m.a_log, m.dt_bias,
                                  m.norm, step.query_start_t, step.context_lens_t, step.state_slots_t, m.hk, m.hv,
                                  m.eps, commit_lens=commit_lens)

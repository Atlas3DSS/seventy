"""The model's per-sequence memory: a paged KV cache for the attention layers, and a slot of Gated DeltaNet
convolution and recurrent state per sequence for the linear-attention layers. Qwen4-Exp models also keep, per KV
cache token, the token's rotary positions and per block of indexer_compress tokens the pooled QSA indexer key of
each attention layer, and per slot the last tokens and convolution inputs of each PLE layer and the last IDX_RING
raw indexer keys of each attention layer (csrc/qsa.cu, qsa_pool). On the CPU the raw indexer keys stay per token
(idx_k), for the reference path.

Each kind of memory is one stacked tensor over its layers, so copying a state slot or a KV block (for the prefix
cache) is one copy for all layers. The per-layer dictionaries are views into the stacks.
"""

from __future__ import annotations

import torch

from ..config import TextConfig
from ..parallel import SINGLE, Parallel
from ..split import kv_groups

IDX_RING = 32


class ModelCache:
    def __init__(
        self,
        cfg: TextConfig,
        num_blocks: int,
        block_size: int,
        num_slots: int,
        dtype: torch.dtype,
        device: torch.device | str,
        par: Parallel = SINGLE,
        kv_dtype: torch.dtype | None = None,
        extra_attention_layers: tuple[int, ...] = (),
        kv_split: int = 1,
    ):
        """kv_dtype: the attention KV cache format, torch.int8 (with per-token, per-head FP32 scales) or the activation
        dtype. Default: int8 on CUDA, the activation dtype elsewhere.

        One extra block (index num_blocks) and one extra state slot (index num_slots) take the writes of padding
        rows in CUDA-graph steps.

        extra_attention_layers: layer indices past the model's layers with a KV cache of their own (the MTP
        drafter's attention layer), in the same blocks as the model's attention layers. A looped model (cfg.loop)
        also keeps the KV cache and the states of its layers in the extra passes (cfg.loop_attention_visits,
        cfg.loop_linear_visits), after the others.

        kv_split: the ranks of each group that shares a KV head (split.kv_groups, memory.kv_split) keep one share of
        its tokens each: this rank, index kv_part of its group, keeps the keys and values of slots s with
        s % kv_split == kv_part, at row s // kv_split (blocks of block_size // kv_split rows). The pooled indexer
        keys and the positions stay per token on every rank."""
        device = torch.device(device)
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.num_slots = num_slots
        self.scratch_block = num_blocks
        self.scratch_slot = num_slots
        self.kv_dtype = kv_dtype or (torch.int8 if device.type == "cuda" else dtype)
        kv_heads = par.heads(cfg.num_heads, cfg.num_kv_heads).num_kv
        self.kv_split, self.kv_part = kv_split, 0
        if kv_split > 1:
            groups = kv_groups(cfg.num_heads, cfg.num_kv_heads, par.size)
            group = next(g for g in groups if par.rank in g)
            if len(group) != kv_split or block_size % kv_split:
                raise ValueError(f"a KV split of {kv_split} does not fit groups {groups} and blocks of {block_size}")
            self.kv_part = group.index(par.rank)
        gdn = par.heads(cfg.gdn_v_heads, cfg.gdn_k_heads)
        hk, hv = gdn.num_kv, gdn.num_heads
        conv_dim = 2 * hk * cfg.gdn_k_dim + hv * cfg.gdn_v_dim
        attn = tuple(cfg.attention_layers) + tuple(extra_attention_layers) + cfg.loop_attention_visits
        linear = tuple(cfg.linear_layers) + cfg.loop_linear_visits
        na, nl = len(attn), len(linear)
        kv_shape = (na, num_blocks + 1, block_size // kv_split, kv_heads, cfg.head_dim)
        self.k_all = torch.zeros(kv_shape, dtype=self.kv_dtype, device=device)
        self.v_all = torch.zeros(kv_shape, dtype=self.kv_dtype, device=device)
        self.k_scale_all = self.v_scale_all = None
        if self.kv_dtype == torch.int8:
            self.k_scale_all = torch.zeros(kv_shape[:-1], dtype=torch.float32, device=device)
            self.v_scale_all = torch.zeros(kv_shape[:-1], dtype=torch.float32, device=device)
        self.conv_all = torch.zeros(nl, num_slots + 1, conv_dim, cfg.conv_kernel - 1, dtype=dtype, device=device)
        self.state_all = torch.zeros(nl, num_slots + 1, hv, cfg.gdn_k_dim, cfg.gdn_v_dim, dtype=torch.float32,
                                     device=device)
        self.k = {layer: self.k_all[i] for i, layer in enumerate(attn)}
        self.v = {layer: self.v_all[i] for i, layer in enumerate(attn)}
        self.k_scale: dict[int, torch.Tensor] = {}
        self.v_scale: dict[int, torch.Tensor] = {}
        if self.k_scale_all is not None:
            self.k_scale = {layer: self.k_scale_all[i] for i, layer in enumerate(attn)}
            self.v_scale = {layer: self.v_scale_all[i] for i, layer in enumerate(attn)}
        self.conv = {layer: self.conv_all[i] for i, layer in enumerate(linear)}
        self.state = {layer: self.state_all[i] for i, layer in enumerate(linear)}
        self.slot_peers: list = []
        self.idx_all = self.pooled_all = self.positions = self.ple_tokens = self.ple_conv = self.idx_ring_all = None
        self.idx_k: dict[int, torch.Tensor] = {}
        self.idx_ring: dict[int, torch.Tensor] = {}
        self.pooled: dict[int, torch.Tensor] = {}
        e = cfg.exp
        if e is not None:
            kdt = torch.float16 if device.type == "cuda" else dtype
            if device.type == "cuda":
                self.idx_ring_all = torch.zeros(na, num_slots + 1, IDX_RING, e.indexer_head_dim, dtype=kdt,
                                                device=device)
                self.idx_ring = {layer: self.idx_ring_all[i] for i, layer in enumerate(attn)}
            else:
                self.idx_all = torch.zeros(na, num_blocks + 1, block_size, e.indexer_head_dim, dtype=kdt,
                                           device=device)
                self.idx_k = {layer: self.idx_all[i] for i, layer in enumerate(attn)}
            self.pooled_all = torch.zeros(na, num_blocks + 1, block_size // e.indexer_compress,
                                          e.indexer_head_dim, dtype=kdt, device=device)
            self.pooled = {layer: self.pooled_all[i] for i, layer in enumerate(attn)}
            self.positions = torch.zeros(num_blocks + 1, block_size, 3, dtype=torch.int32, device=device)
            self.ple_tokens = torch.zeros(num_slots + 1, e.ngram_size - 1, dtype=torch.long, device=device)
            history = (e.ple_conv_kernel - 1) * e.ngram_size
            self.ple_conv = torch.zeros(len(e.ple_layers), num_slots + 1, history, e.hc_count * cfg.hidden_size,
                                        dtype=torch.float32, device=device)

    def copy_slot(self, src: int, dst: int) -> None:
        """Copy the Gated DeltaNet state and convolution history of every layer from one slot to another."""
        self.state_all[:, dst].copy_(self.state_all[:, src])
        self.conv_all[:, dst].copy_(self.conv_all[:, src])
        if self.ple_tokens is not None:
            self.ple_tokens[dst].copy_(self.ple_tokens[src])
            self.ple_conv[:, dst].copy_(self.ple_conv[:, src])
        if self.idx_ring_all is not None:
            self.idx_ring_all[:, dst].copy_(self.idx_ring_all[:, src])
        for peer in self.slot_peers:
            peer.copy_slot(src, dst)

    def copy_block(self, src: int, dst: int) -> None:
        """Copy one KV block (all attention layers, keys, values and scales)."""
        self.k_all[:, dst].copy_(self.k_all[:, src])
        self.v_all[:, dst].copy_(self.v_all[:, src])
        if self.k_scale_all is not None:
            self.k_scale_all[:, dst].copy_(self.k_scale_all[:, src])
            self.v_scale_all[:, dst].copy_(self.v_scale_all[:, src])
        if self.idx_all is not None:
            self.idx_all[:, dst].copy_(self.idx_all[:, src])
        if self.pooled_all is not None:
            self.pooled_all[:, dst].copy_(self.pooled_all[:, src])
            self.positions[dst].copy_(self.positions[src])

    def apply(self, copies: list[tuple[str, int, int]]) -> None:
        for kind, src, dst in copies:
            if kind == "slot":
                self.copy_slot(src, dst)
            else:
                self.copy_block(src, dst)

    def nbytes(self) -> int:
        tensors = [self.k_all, self.v_all, self.conv_all, self.state_all]
        if self.k_scale_all is not None:
            tensors += [self.k_scale_all, self.v_scale_all]
        tensors += [t for t in (self.idx_all, self.idx_ring_all, self.pooled_all, self.positions, self.ple_tokens,
                                self.ple_conv) if t is not None]
        return sum(t.numel() * t.element_size() for t in tensors)

"""The model's per-sequence memory: a paged KV cache for the attention layers, and a slot of Gated DeltaNet
convolution and recurrent state per sequence for the linear-attention layers. Qwen4-Exp models also keep, per KV
cache token, the token's rotary positions and per block of indexer_compress tokens the pooled QSA indexer key of
each attention layer, and per slot the last tokens and convolution inputs of each PLE layer and the last IDX_RING
raw indexer keys of each attention layer (csrc/qsa.cu, qsa_pool). On the CPU the raw indexer keys stay per token
(idx_k), for the reference path.

Each kind of memory is one stacked tensor over its layers, so copying a state slot or a KV block (for the prefix
cache) is one copy for all layers. The per-layer dictionaries are views into the stacks.

Host tier (allocate_host): page-locked host copies of KV blocks and state slots, for prefix-cache entries that leave
the GPU (scheduler.HostTier). A host block or slot holds the same data as a GPU block or slot, all layers together,
with the block or slot index first, so that consecutive host blocks are one contiguous copy.
"""

from __future__ import annotations

import torch

from ..config import TextConfig
from ..parallel import SINGLE, Parallel
from ..split import kv_groups

IDX_RING = 32
HOST_COPY_BYTES = 64 << 20
"""Most bytes of KV blocks one gather or scatter on the GPU moves for a host copy (the size of its staging tensor)."""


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
        self.host_block_data: list[torch.Tensor] = []
        self.host_slot_data: list[torch.Tensor] = []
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

    def block_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """(tensor, dimension of the block index) of every tensor with data per KV block."""
        out = [(self.k_all, 1), (self.v_all, 1)]
        if self.k_scale_all is not None:
            out += [(self.k_scale_all, 1), (self.v_scale_all, 1)]
        if self.idx_all is not None:
            out.append((self.idx_all, 1))
        if self.pooled_all is not None:
            out += [(self.pooled_all, 1), (self.positions, 0)]
        return out

    def slot_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """(tensor, dimension of the slot index) of every tensor with data per state slot, the drafter's included."""
        out = [(self.conv_all, 1), (self.state_all, 1)]
        if self.ple_tokens is not None:
            out += [(self.ple_tokens, 0), (self.ple_conv, 1)]
        if self.idx_ring_all is not None:
            out.append((self.idx_ring_all, 1))
        for peer in self.slot_peers:
            out += peer.slot_tensors()
        return out

    @staticmethod
    def _bytes_per(tensors: list[tuple[torch.Tensor, int]]) -> int:
        return sum(t.numel() // t.shape[d] * t.element_size() for t, d in tensors)

    def bytes_per_block(self) -> int:
        """Bytes of one KV block, all layers (one host block)."""
        return self._bytes_per(self.block_tensors())

    def bytes_per_slot(self) -> int:
        """Bytes of one state slot, all layers and the drafter's ring (one host slot)."""
        return self._bytes_per(self.slot_tensors())

    def allocate_host(self, blocks: int, slots: int) -> None:
        """Host blocks and slots for the host tier of the prefix cache, page-locked on CUDA (seventy.pinned)."""
        from .. import pinned

        cuda = self.k_all.device.type == "cuda"

        def host(t: torch.Tensor, d: int, n: int) -> torch.Tensor:
            shape = (n,) + tuple(t.select(d, 0).shape)
            return pinned.empty(shape, t.dtype) if cuda and n else torch.empty(shape, dtype=t.dtype)

        self.host_block_data = [host(t, d, blocks) for t, d in self.block_tensors()]
        self.host_slot_data = [host(t, d, slots) for t, d in self.slot_tensors()]

    def _runs(self, gpu: list[int], host: list[int]):
        """(start in the lists, end) of runs of consecutive host indices."""
        start = 0
        for i in range(1, len(host) + 1):
            if i == len(host) or host[i] != host[i - 1] + 1:
                yield start, i
                start = i

    def _chunks(self, n: int):
        per = max(1, HOST_COPY_BYTES // max(1, self.bytes_per_block()))
        for a in range(0, n, per):
            yield a, min(n, a + per)

    def spill_blocks(self, gpu: list[int], host: list[int]) -> None:
        """Copy GPU blocks to host blocks (asynchronous on the current stream)."""
        dev = self.k_all.device
        for a, b in self._chunks(len(gpu)):
            idx = torch.tensor(gpu[a:b], dtype=torch.long, device=dev)
            for (t, d), h in zip(self.block_tensors(), self.host_block_data):
                staged = t.index_select(d, idx).movedim(d, 0).contiguous()
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    h[host[a + i] : host[a + i] + j - i].copy_(staged[i:j], non_blocking=True)

    def fetch_blocks(self, host: list[int], gpu: list[int]) -> None:
        """Copy host blocks to GPU blocks (asynchronous on the current stream)."""
        dev = self.k_all.device
        for a, b in self._chunks(len(gpu)):
            idx = torch.tensor(gpu[a:b], dtype=torch.long, device=dev)
            for (t, d), h in zip(self.block_tensors(), self.host_block_data):
                staged = torch.empty((b - a,) + tuple(t.select(d, 0).shape), dtype=t.dtype, device=dev)
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    staged[i:j].copy_(h[host[a + i] : host[a + i] + j - i], non_blocking=True)
                t.index_copy_(d, idx, staged.movedim(0, d))

    def spill_slot(self, slot: int, host: int) -> None:
        for (t, d), h in zip(self.slot_tensors(), self.host_slot_data):
            h[host].copy_(t.select(d, slot).contiguous(), non_blocking=True)

    def fetch_slot(self, host: int, slot: int) -> None:
        for (t, d), h in zip(self.slot_tensors(), self.host_slot_data):
            t.select(d, slot).copy_(h[host].to(t.device, non_blocking=True))

    def apply(self, copies: list[tuple]) -> None:
        """Make the copies of a plan, in order: ("slot" | "block", src, dst) on the GPU; ("spill", GPU blocks, host
        blocks), ("fetch", host blocks, GPU blocks), ("spill_slot", slot, host slot) and ("fetch_slot", host slot,
        slot) between the GPU and the host tier."""
        for kind, src, dst in copies:
            if kind == "slot":
                self.copy_slot(src, dst)
            elif kind == "block":
                self.copy_block(src, dst)
            elif kind == "spill":
                self.spill_blocks(src, dst)
            elif kind == "fetch":
                self.fetch_blocks(src, dst)
            elif kind == "spill_slot":
                self.spill_slot(src, dst)
            elif kind == "fetch_slot":
                self.fetch_slot(src, dst)
            else:
                raise ValueError(f"unknown cache copy {kind!r}")

    def nbytes(self) -> int:
        tensors = [self.k_all, self.v_all, self.conv_all, self.state_all]
        if self.k_scale_all is not None:
            tensors += [self.k_scale_all, self.v_scale_all]
        tensors += [t for t in (self.idx_all, self.idx_ring_all, self.pooled_all, self.positions, self.ple_tokens,
                                self.ple_conv) if t is not None]
        return sum(t.numel() * t.element_size() for t in tensors)

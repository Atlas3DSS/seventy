"""The mixture-of-experts MLP of the qwen3_5_moe architecture (Qwen3.6-35B-A3B) and of Qwen3.8 Flash-Next.

A router picks experts_per_token of num_experts experts for each token: a softmax over all experts in FP32, the top
k, and the k weights divided by their sum (unless norm_topk_prob is false). Each expert is a SwiGLU MLP of width
moe_intermediate_size. A shared SwiGLU expert, scaled by sigmoid(shared_expert_gate(x)), adds to every token.

Tensor parallel: each rank keeps a contiguous part of the routed experts (expert parallel, split.balanced) and adds,
for every token, the weighted outputs of the picked experts that it keeps. The shared expert splits its columns over
the ranks like a dense MLP. Both are partial sums, which meet in the all-reduce after the MLP, as for a dense MLP.

Expert weights come per expert (experts.E.gate_proj, up_proj, down_proj: NVFP4 of compressed-tensors or ModelOpt,
or dense) or fused, as the BF16 checkpoints of Qwen store them (experts.gate_up_proj [E, 2 x width, hidden] and
experts.down_proj [E, hidden, width]). The rank stacks its experts: gate_up [E, 2 x width, hidden] (gate rows,
then up rows) and down [E, hidden, width], as NVFP4 (packed values, block scales, and alpha = 1 / global scale per
row) or as FP16 (FP32 on the CPU).

On the GPU, steps of up to SMALL_TOKENS tokens run on the grouped kernels of csrc/moe.cu (plan, gate_up, SwiGLU,
down), with no host synchronization, so they fit in CUDA graphs. Larger steps (prefill) and the CPU run one dense
product per picked expert.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from .. import gguf, nvfp4, ops, pinned
from ..checkpoint import Checkpoint
from ..config import TextConfig
from ..parallel import MLP_ALIGN, Parallel
from ..split import balanced
from ..upload import to_device
from .layers import ACTIVE_LORA, Linear, Source, _to_dtype, side_stream

SMALL_TOKENS = 64
FUSED_ROUTE_TOKENS = 8
"""Steps of up to this many tokens route and plan in one launch (kernels.moe_route_plan, the same result); more
tokens route on more blocks first (one block plans)."""
LARGE_ROWS = 8
EXPERT_OFFLOAD = 0.0
GGUF_INT8 = os.environ.get("SEVENTY_GGUF_INT8", "0") == "1"
"""GGUF experts of a decode step: by default on the exact tensor-core kernel (csrc/gguf_gemv.cu); with
SEVENTY_GGUF_INT8=1 (engine option --gguf-int8) on llama.cpp's int8 products (csrc/gguf_mmvq.cu: gate, up, SwiGLU
and the Q8_1 blocks of its output in one launch, then down); types neither has on the FP32 kernel of csrc/gguf.cu."""
MTP_EXPERTS = os.environ.get("SEVENTY_MTP_EXPERTS", "model")
"""GGUF MTP drafter's routed experts: "model" keeps the checkpoint's type; "q2_0" (engine option --mtp-experts q2_0)
requantizes them to Q2_0 at load (requantize_q2_0): about a quarter of Q8_0's memory. The drafter only proposes
tokens that the model verifies, so this changes how many drafts are accepted, never the output."""
GGUF_TILE_EXPERTS = 16
"""GGUF experts of the exact kernel that load as 32-row tiles (Q4_K, Q5_K: kernels.gguf_tile_k) are tiled in place,
this many experts at a time (the size of the extra GPU memory while loading)."""
EXPERT_POOL = 8
"""GPU slots per layer and rank for copies of offloaded experts (ExpertCache), taken from the GPU share
(memory.expert_pool)."""
EXPERT_PROFILE: dict[str, list[int]] | None = None
"""Expert use per MoE layer prefix: the layer's expert ids, most used first. The most used stay in GPU memory when
experts are offloaded (default: by index)."""
EXPERT_COUNT = False
"""Count each expert's (token, expert) pairs on the GPU, for save_profile."""
PROFILE_VERSION = 1


def profile_key(cfg: TextConfig) -> dict:
    """What an expert profile must match: the model family and the shape of its experts and router (quantizations of
    one model match)."""
    return {"family": "qwen4_exp" if cfg.exp is not None else "qwen3_5_moe", "layers": cfg.num_layers,
            "experts": cfg.num_experts, "top_k": cfg.experts_per_token, "hidden": cfg.hidden_size}


def load_profile(path, cfg: TextConfig) -> dict[str, list[int]] | None:
    """The expert ranking of a profile file (save_profile, or the built-in files in seventy/profiles) for cfg: per MoE
    layer prefix, the expert ids by count, most used first. None when the file is missing or is for another model."""
    import json
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    if data.get("version") != PROFILE_VERSION or data.get("key") != profile_key(cfg):
        return None
    if "ranking" in data:
        return {k: list(v) for k, v in data["ranking"].items()}
    return {k: sorted(range(len(v)), key=lambda e: (-v[e], e)) for k, v in data["counts"].items()}


def builtin_profile(cfg: TextConfig) -> dict[str, list[int]] | None:
    """The built-in expert profile for cfg's model (seventy/profiles/*.json), if one matches."""
    from pathlib import Path

    for f in sorted((Path(__file__).resolve().parent.parent / "profiles").glob("*.json")):
        found = load_profile(f, cfg)
        if found is not None:
            return found
    return None


def save_profile(path, cfg: TextConfig, mlps: list) -> None:
    """Add this rank's expert counts (the MoE layers of mlps that count) to the profile file at path, under a file
    lock, so that the ranks of a run (each with its own experts) and later runs add up. A file for another model is
    replaced."""
    import fcntl
    import json
    import os
    from pathlib import Path

    counted = [m for m in mlps if isinstance(m, MoE) and m.cache is not None and m.cache.uses is not None]
    if not counted:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{p}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(p.read_text()) if p.is_file() else {}
        if data.get("version") != PROFILE_VERSION or data.get("key") != profile_key(cfg) or "counts" not in data:
            data = {"version": PROFILE_VERSION, "key": profile_key(cfg), "counts": {}}
        for m in counted:
            row = data["counts"].setdefault(m.prefix, [0] * cfg.num_experts)
            for i, c in enumerate(m.cache.uses.tolist()):
                row[m.e0 + i] += int(c)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(data, separators=(",", ":")))
        os.replace(tmp, p)


class ExpertStack:
    """The rank's experts of one projection, stacked: NVFP4 (packed, scales, alpha) or dense (weight)."""

    def __init__(self, packed=None, scales=None, alpha=None, weight=None):
        self.packed, self.scales, self.alpha, self.weight = packed, scales, alpha, weight

    gemm = None
    gemm_ptrs = None
    host = None

    @property
    def nvfp4(self) -> bool:
        return self.packed is not None or self.gemm is not None

    def to_gemm(self, resident: list[int] | None = None, pool: int = 0) -> None:
        """Repack the NVFP4 experts for seventy_moe_mma (each expert like a GemmWeight: wpk, wsc, alpha with the
        experts first) and drop the plain packed form. resident: the experts that stay in GPU memory (default all);
        the others go to pinned host memory (expert offload), and `pool` more GPU slots after the resident ones take
        copies of host experts (ExpertCache). With host experts, the kernel finds every expert's weights through the
        pointer tables gemm_ptrs, which point into the GPU bank or into host memory."""
        experts, n, half_k = self.packed.shape
        k = half_k * 2
        dev = self.packed.device
        resident = list(range(experts)) if resident is None else sorted(resident)
        keep = set(resident)
        hosted = [e for e in range(experts) if e not in keep]
        pool = pool if hosted else 0
        first = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(self.packed[0], self.scales[0], 1.0)])
        wpk = torch.empty((len(resident) + pool, *first.wpk.shape), dtype=torch.uint8, device=dev)
        wsc = torch.empty((len(resident) + pool, *first.wsc.shape), dtype=torch.uint8, device=dev)
        self.bank_index = {e: i for i, e in enumerate(resident)}
        self.host_index = {e: i for i, e in enumerate(hosted)}
        if hosted:
            self.host = (pinned.empty((len(hosted), *first.wpk.shape)), pinned.empty((len(hosted), *first.wsc.shape)))
        alpha = torch.zeros(experts, first.alpha.numel(), dtype=torch.float32, device=dev)
        for e in range(experts):
            g = first if e == 0 else nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(self.packed[e], self.scales[e], 1.0)])
            if e in keep:
                wpk[self.bank_index[e]], wsc[self.bank_index[e]] = g.wpk, g.wsc
            else:
                self.host[0][self.host_index[e]].copy_(g.wpk)
                self.host[1][self.host_index[e]].copy_(g.wsc)
            alpha[e, :n] = self.alpha[e] * nvfp4.GEMM_ALPHA_SHIFT
        self.gemm = nvfp4.GemmWeight(wpk, wsc, alpha.view(-1), n, k)
        self.gemm_experts = experts
        self.gemm_strides = (first.wpk.numel() // 16, first.wsc.numel() // 4)
        self.pool = pool
        self.on_gpu = len(resident)
        if hosted:
            self.gemm_ptrs = (
                torch.tensor([self._where(e)[0].data_ptr() for e in range(experts)], dtype=torch.int64, device=dev),
                torch.tensor([self._where(e)[1].data_ptr() for e in range(experts)], dtype=torch.int64, device=dev))
        self.packed = self.scales = self.alpha = None

    def _where(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(wpk, wsc) of expert e after to_gemm: in the GPU bank, or for an offloaded expert its copy in pinned host
        memory (which a pool slot may also hold)."""
        if e in self.bank_index:
            return self.gemm.wpk[self.bank_index[e]], self.gemm.wsc[self.bank_index[e]]
        i = self.host_index[e]
        return self.host[0][i], self.host[1][i]

    @property
    def n(self) -> int:
        """Output features of each expert."""
        if self.gemm is not None:
            return self.gemm.n
        return (self.packed if self.packed is not None else self.weight).shape[1]

    def dense(self, e: int, dtype) -> torch.Tensor:
        """Expert e's weight [n, k] in dtype."""
        if not self.nvfp4:
            return self.weight[e].to(dtype)
        if self.gemm is not None:
            from ..ops import kernels

            g = self.gemm
            n_padded = g.alpha.numel() // self.gemm_experts
            wpk, wsc = (t.to(g.alpha.device) for t in self._where(e))
            one = nvfp4.GemmWeight(wpk, wsc, g.alpha[e * n_padded : (e + 1) * n_padded], g.n, g.k)
            return kernels.nvfp4_gemm_dequantize(one)[: g.n].to(dtype)
        w = nvfp4.Nvfp4Weight(self.packed[e], self.scales[e], 1.0)
        if self.packed.is_cuda:
            values = ops.nvfp4_dequantize(w).float()
        else:
            values = nvfp4.dequantize(w, torch.float32)
        return (values * self.alpha[e][:, None]).to(dtype)


def _stack_nvfp4(experts: int, pieces, device) -> ExpertStack:
    """The NVFP4 stack of `experts` experts; pieces(e) gives the NVFP4 pieces (same k) of expert e's rows, in
    order. Each piece goes straight into one host tensor per part, which is copied to the device once."""
    packed = scales = alpha = None
    for e in range(experts):
        row = 0
        for p in pieces(e):
            if packed is None:
                n = sum(q.shape[0] for q in pieces(e))
                packed = torch.empty(experts, n, p.packed.shape[1], dtype=torch.uint8)
                scales = torch.empty(experts, n, p.scales.shape[1], dtype=torch.uint8)
                alpha = torch.empty(experts, n, dtype=torch.float32)
            r = p.shape[0]
            packed[e, row : row + r] = p.packed
            scales[e, row : row + r] = p.scales
            alpha[e, row : row + r] = 1.0 / p.global_scale
            row += r
    return ExpertStack(packed=to_device(packed, device), scales=to_device(scales, device),
                       alpha=to_device(alpha, device))


class ExpertCache:
    """The GPU slots of one MoE layer's offloaded experts on one rank: `pool` slots after the resident experts in
    each stack's GPU bank, managed on the GPU by the plan of each decode step (seventy_moe_plan_cached, csrc/moe.cu):
    an offloaded expert that a step uses takes the least recently used slot that the step does not use, is copied
    there from host memory once, and is read from the slot until another expert takes it. The pointer tables of the
    stacks always point to the copy the products read. warm: offloaded experts to put in the slots first (in order).
    Prefill steps read the experts that are not in a slot from host memory."""

    def __init__(self, gate_up: ExpertStack, down: ExpertStack, warm: list[int], count: bool = False):
        from ..ops.kernels import expert_cache_struct

        dev = gate_up.gemm.wpk.device
        experts, pool, base = gate_up.gemm_experts, gate_up.pool, gate_up.on_gpu
        slot_of = [-2 if e in gate_up.bank_index else -1 for e in range(experts)]
        owner = [-1] * pool
        for s, e in enumerate(warm[:pool]):
            owner[s], slot_of[e] = e, s
            for stack in (gate_up, down):
                i = stack.host_index[e]
                stack.gemm.wpk[base + s].copy_(stack.host[0][i])
                stack.gemm.wsc[base + s].copy_(stack.host[1][i])
                stack.gemm_ptrs[0][e] = stack.gemm.wpk[base + s].data_ptr()
                stack.gemm_ptrs[1][e] = stack.gemm.wsc[base + s].data_ptr()
        self.pool = pool
        self.slot_of = torch.tensor(slot_of, dtype=torch.int32, device=dev)
        self.owner = torch.tensor(owner or [-1], dtype=torch.int32, device=dev)
        self.stamp = torch.zeros(max(pool, 1), dtype=torch.int32, device=dev)
        self.clock = torch.zeros(1, dtype=torch.int32, device=dev)
        self.host_index = torch.tensor([gate_up.host_index.get(e, -1) for e in range(experts)], dtype=torch.int32,
                                       device=dev)
        self.uses = torch.zeros(experts, dtype=torch.int32, device=dev) if count else None
        arrays = [(gate_up, 0), (gate_up, 1), (down, 0), (down, 1)]
        banks = [(s.gemm.wpk, s.gemm.wsc)[a] for s, a in arrays]
        self.dev = expert_cache_struct(
            self.slot_of, self.owner, self.stamp, self.clock, self.host_index, self.uses,
            [s.gemm_ptrs[a] if pool else None for s, a in arrays], [s.host[a] if pool else None for s, a in arrays],
            [b[base:] for b in banks], pool)

    def residents(self) -> list[int]:
        """The offloaded experts now in a slot (slot order; -1: empty slot)."""
        return self.owner.tolist()[: self.pool]

    def count_prefill(self, ids: torch.Tensor, e0: int) -> None:
        """Add the local (token, expert) pairs of a prefill step (ids: global expert ids) to uses."""
        if self.uses is None:
            return
        local = ids.reshape(-1).long() - e0
        local = local[(local >= 0) & (local < self.uses.numel())]
        self.uses += torch.bincount(local, minlength=self.uses.numel()).to(torch.int32)


class PrefillStage:
    """Two GPU banks for the offloaded experts of the MoE layers in prefill steps (MoE._large): before a layer's
    expert products, its experts in host memory are in one bank (bank = the layer's index among the offloaded
    layers % 2), copied on a copy stream (cudaMemcpyAsync of each host bank) while the layer before computes; after
    them the next layer's copy starts into the other bank. The products then read every offloaded expert from the
    bank (pointer tables per layer and bank, stage_ptrs), not from host memory once per 64-row slot. The banks are
    allocated with the model, so the KV cache budget counts them."""

    def __init__(self, layers: list["MoE"]):
        self.layers = layers
        dev = layers[0].device
        arrays = [(lambda m, a=a: (m.gate_up, m.down)[a // 2].host[a % 2]) for a in range(4)]
        sizes = [max(get(m).numel() for m in layers) for get in arrays]
        self.banks = [[torch.empty(n, dtype=torch.uint8, device=dev) for n in sizes] for _ in range(2)]
        self.held: list[int | None] = [None, None]
        self.ready: list[torch.cuda.Event | None] = [None, None]
        self.free: list[torch.cuda.Event | None] = [None, None]
        self.stream = torch.cuda.Stream(dev)
        for i, m in enumerate(layers):
            m.stage, m.stage_index = self, i
            m.stage_ptrs = []
            for b in range(2):
                tables = []
                for j, stack in enumerate((m.gate_up, m.down)):
                    pair = []
                    for half in range(2):
                        t = stack.gemm_ptrs[half].clone()
                        bank = self.banks[b][2 * j + half]
                        per = stack.host[half][0].numel()
                        for e, h in stack.host_index.items():
                            t[e] = bank.data_ptr() + h * per
                        pair.append(t)
                    tables.append(tuple(pair))
                m.stage_ptrs.append(tables)

    def _copy(self, i: int, b: int) -> None:
        m = self.layers[i]
        if self.free[b] is not None:
            self.stream.wait_event(self.free[b])
        with torch.cuda.stream(self.stream):
            for a in range(4):
                src = (m.gate_up, m.down)[a // 2].host[a % 2].view(-1)
                self.banks[b][a][: src.numel()].copy_(src, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self.ready[b], self.held[b] = ev, i

    def acquire(self, m: "MoE") -> int:
        """The bank with m's offloaded experts, once the current stream waits for their copy."""
        i = m.stage_index
        b = i % 2
        if self.held[b] != i:
            self._copy(i, b)
        torch.cuda.current_stream(m.device).wait_event(self.ready[b])
        return b

    def release(self, m: "MoE", b: int) -> None:
        """After m's products on the current stream: bank b is free once they finish; start the next layer's copy."""
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(m.device))
        self.free[b] = ev
        j = (m.stage_index + 1) % len(self.layers)
        if j % 2 != b and self.held[j % 2] != j:
            self._copy(j, j % 2)


def link_prefill_stage(mlps: list) -> PrefillStage | None:
    """The PrefillStage of a model's MoE layers with offloaded experts (None without)."""
    staged = [m for m in mlps if isinstance(m, MoE) and m.gate_up.host is not None and m.gate_up.gemm is not None]
    return PrefillStage(staged) if staged else None


SIDE_STREAM = os.environ.get("SEVENTY_SIDE_STREAM", "1") == "1"
"""Decode steps run each MoE layer's shared expert on a side stream beside the routed experts (SEVENTY_SIDE_STREAM)."""


def requantize_q2_0(w: torch.Tensor, kind: str, k: int, chunk: int = 32) -> torch.Tensor:
    """GGUF expert blocks w (uint8 [experts, rows, bytes per row] on the GPU, type kind, rows of k values) as Q2_0
    blocks (uint8 [experts, rows, k / 64 * 18]): each block of 64 values gets the FP16 scale d with the least squared
    error over the grid {-1, 0, 1, 2} * d among 17 scales from max|x| / 2 to max|x|, and codes q + 1 four to a byte, as
    Strata quantizes its MTP drafter (github.com/Niko1221/Strata, MIT License, terminal/tools/mtp_pack.py q2_0)."""
    from ..ops import kernels

    experts, rows = w.shape[0], w.shape[1]
    out = torch.empty(experts, rows, k // 64 * 18, dtype=torch.uint8, device=w.device)
    factors = torch.linspace(0.5, 1.0, 17, device=w.device)
    for e0 in range(0, experts, chunk):
        e1 = min(experts, e0 + chunk)
        x = kernels.gguf_dequant(w[e0:e1].reshape(-1, w.shape[2]), kind, k).float().reshape(-1, 64)
        amax = x.abs().amax(dim=1, keepdim=True)
        best_err = torch.full_like(amax, float("inf"))
        best_d = torch.zeros_like(amax)
        for f in factors:
            d = amax * f
            inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
            q = torch.clamp(torch.round(x * inv), -1, 2)
            err = ((q * d - x) ** 2).sum(dim=1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_d = torch.where(better, d, best_d)
        d16 = best_d.half()
        d = d16.float()
        inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
        codes = (torch.clamp(torch.round(x * inv), -1, 2) + 1).to(torch.uint8).reshape(-1, 16, 4)
        packed = codes[:, :, 0] | (codes[:, :, 1] << 2) | (codes[:, :, 2] << 4) | (codes[:, :, 3] << 6)
        blocks = torch.cat((d16.view(torch.uint8).reshape(-1, 2), packed), dim=1)
        out[e0:e1] = blocks.reshape(e1 - e0, rows, -1)
    return out


class MoE:
    stage = None
    stage_index = -1
    stage_ptrs = None
    gguf = None

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense):
        self.cfg, self.par, self.dtype, self.device = cfg, par, dtype, torch.device(device)
        self.prefix = p
        self.top_k = cfg.experts_per_token
        self.e0, self.e1 = balanced(cfg.num_experts, par.size, par.rank)
        self.router = to_device(ckpt.tensor(f"{p}.gate.weight").float(), device)
        self.shared_gate = to_device(ckpt.tensor(f"{p}.shared_expert_gate.weight").float(), device)
        s0, s1 = par.span(cfg.shared_expert_intermediate_size, MLP_ALIGN)
        sp = f"{p}.shared_expert"
        self.shared_gate_up = Linear(ckpt, [Source(f"{sp}.gate_proj", ((s0, s1),)),
                                            Source(f"{sp}.up_proj", ((s0, s1),))], dtype, device, keep_dense=keep_dense)
        self.shared_down = Linear(ckpt, [Source(f"{sp}.down_proj")], dtype, device, cols=(s0, s1),
                                  keep_dense=keep_dense)
        local = range(self.e0, self.e1)
        ep = f"{p}.experts"
        self.gguf = None
        self.cache = None
        if hasattr(ckpt, "experts"):
            self._load_gguf(ckpt.experts(ep), device)
        elif f"{ep}.gate_up_proj" in ckpt:
            gate_up = _to_dtype(ckpt._slice(f"{ep}.gate_up_proj")[self.e0 : self.e1], dtype)
            down = _to_dtype(ckpt._slice(f"{ep}.down_proj")[self.e0 : self.e1], dtype)
            self.gate_up = ExpertStack(weight=to_device(gate_up, device))
            self.down = ExpertStack(weight=to_device(down, device))
        elif ckpt.is_nvfp4(f"{ep}.{self.e0}.gate_proj"):
            n = self.e1 - self.e0
            gate_up = _stack_nvfp4(n, lambda e: [ckpt.nvfp4_part(f"{ep}.{self.e0 + e}.{m}_proj")
                                                 for m in ("gate", "up")], device)
            down = _stack_nvfp4(n, lambda e: [ckpt.nvfp4_part(f"{ep}.{self.e0 + e}.down_proj")], device)
            self.gate_up, self.down = gate_up, down
        else:
            gate_up = torch.stack([_to_dtype(torch.cat((ckpt.linear_part(f"{ep}.{e}.gate_proj"),
                                                        ckpt.linear_part(f"{ep}.{e}.up_proj"))), dtype) for e in local])
            down = torch.stack([_to_dtype(ckpt.linear_part(f"{ep}.{e}.down_proj"), dtype) for e in local])
            self.gate_up = ExpertStack(weight=to_device(gate_up, device))
            self.down = ExpertStack(weight=to_device(down, device))
        if self.gguf is not None:
            pass
        elif keep_dense and self.gate_up.nvfp4:
            n = self.e1 - self.e0
            self.gate_up = ExpertStack(weight=torch.stack([self.gate_up.dense(e, dtype) for e in range(n)]))
            self.down = ExpertStack(weight=torch.stack([self.down.dense(e, dtype) for e in range(n)]))
        elif self.device.type == "cuda" and dtype == torch.float16 and self.gate_up.packed is not None:
            n = self.e1 - self.e0
            offload = EXPERT_OFFLOAD if not p.startswith("mtp.") else 0.0
            hosted = int(round(n * offload))
            if hosted:
                pool = max(0, min(EXPERT_POOL, n - hosted - 1))
                prefer = self._preference(p)
                resident = prefer[: n - hosted - pool]
                for stack in (self.gate_up, self.down):
                    stack.to_gemm(resident, pool)
                if pool or EXPERT_COUNT:
                    self.cache = ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in set(resident)],
                                             count=EXPERT_COUNT)
            else:
                for stack in (self.gate_up, self.down):
                    stack.to_gemm()
                if EXPERT_COUNT and not p.startswith("mtp."):
                    self.cache = ExpertCache(self.gate_up, self.down, [], count=True)
            torch.cuda.empty_cache()
        self.width = cfg.moe_intermediate_size
        self.gates = None
        self.gate_scale = 1.0
        if self.device.type == "cuda" and dtype == torch.float16:
            self.use_fp16_gates()

    def _load_gguf(self, experts: dict, device) -> None:
        """Routed experts in GGUF blocks (gguf.GGUFCheckpoint.experts): this rank's experts e0 .. e1 - 1 of each of
        gate, up and down as uint8 [experts, rows, bytes per row] on the device, with their GGUF type and k. On the
        exact kernel, the types of kernels.GGUF_TILED (Q4_K, Q5_K, Q6_K) load as 32-row tiles and the other
        types of kernels.GGUF_PLANAR repacked into planes."""
        import numpy as np

        self.gguf = {}
        for name, t in experts.items():
            k, n, total = t.dims
            rows = t.data.reshape(total, n, -1)[self.e0 : self.e1]
            w = to_device(torch.from_numpy(np.ascontiguousarray(rows)), device)
            if (MTP_EXPERTS == "q2_0" and self.prefix.startswith("mtp.") and t.type != "Q2_0" and k % 64 == 0
                    and w.is_cuda):
                self.gguf[name] = (requantize_q2_0(w, t.type, k), "Q2_0", k)
                del w
                torch.cuda.empty_cache()
            else:
                self.gguf[name] = (w, t.type, k)
        self.gate_up = self.down = ExpertStack()
        from ..ops import kernels

        (_, gkind, _), (_, ukind, _) = self.gguf["gate"], self.gguf["up"]
        self.gguf_int8 = GGUF_INT8 and gkind == ukind and all(
            kind in kernels.GGUF_MMVQ_TYPE_IDS and k % (256 if gguf.BLOCKS[kind][0] == 256 else 32) == 0
            for _, kind, k in self.gguf.values())
        self.gguf_exact = not self.gguf_int8 and torch.device(device).type == "cuda" and all(
            kernels.gguf_gemv_fits(kind, k) for _, kind, k in self.gguf.values())
        self.gguf_ptrs = {}
        if self.gguf_exact:
            for name, (w, kind, k) in list(self.gguf.items()):
                if kind in kernels.GGUF_TILED and w.shape[1] % 32 == 0 and kernels.gguf_gemv_fits(
                        kernels.GGUF_TILED[kind], k):
                    for a in range(0, w.shape[0], GGUF_TILE_EXPERTS):
                        w[a : a + GGUF_TILE_EXPERTS] = kernels.gguf_tile_k(w[a : a + GGUF_TILE_EXPERTS], kind)
                    self.gguf[name] = (w, kernels.GGUF_TILED[kind], k)
                elif kind in kernels.GGUF_PLANAR:
                    self.gguf[name] = (kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind], k)
                    del w
            torch.cuda.empty_cache()
            offload = EXPERT_OFFLOAD if not self.prefix.startswith("mtp.") else 0.0
            local = self.e1 - self.e0
            hosted = int(round(local * offload))
            if hosted and torch.device(device).type == "cuda":
                self._offload_gguf(hosted)

    def _offload_gguf(self, hosted: int) -> None:
        """Expert offload of GGUF experts (exact kernel): the most used experts (_preference) stay in a GPU bank per
        projection with EXPERT_POOL slots after them; the others go to pinned host memory, and each projection gets a
        pointer table (gguf_ptrs) to every expert's weights. Two stand-in stacks, (gate, up) and (down, a 16-byte
        placeholder), present the banks as ExpertStack does, so that ExpertCache (decode) and PrefillStage (prefill)
        handle them as NVFP4 experts."""
        from types import SimpleNamespace

        local = self.e1 - self.e0
        pool = max(0, min(EXPERT_POOL, local - hosted - 1))
        prefer = self._preference(self.prefix)
        resident = sorted(prefer[: local - hosted - pool])
        keep = set(resident)
        off = [e for e in range(local) if e not in keep]
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        banks, hosts, ptrs = {}, {}, {}
        first = next(iter(self.gguf.values()))[0]
        placeholder = torch.zeros(local, 1, 16, dtype=torch.uint8, device=first.device)
        for name in ("gate", "up", "down", "pad"):
            w = self.gguf[name][0] if name != "pad" else placeholder
            bank = torch.empty((len(resident) + pool, *w.shape[1:]), dtype=torch.uint8, device=w.device)
            if resident:
                bank[: len(resident)] = w[torch.tensor(resident, device=w.device)]
            host = pinned.empty((len(off), *w.shape[1:]))
            host.copy_(w[torch.tensor(off, device=w.device)].cpu())
            table = [(bank[bank_index[e]] if e in keep else host[host_index[e]]).data_ptr() for e in range(local)]
            banks[name], hosts[name] = bank, host
            ptrs[name] = torch.tensor(table, dtype=torch.int64, device=w.device)
            if name != "pad":
                self.gguf[name] = (bank, *self.gguf[name][1:])
            del w
        torch.cuda.empty_cache()

        def stack(a, b):
            return SimpleNamespace(gemm=SimpleNamespace(wpk=banks[a], wsc=banks[b]), gemm_ptrs=(ptrs[a], ptrs[b]),
                                   host=(hosts[a], hosts[b]), host_index=host_index, bank_index=bank_index,
                                   gemm_experts=local, pool=pool, on_gpu=len(resident), nvfp4=False)

        self.gate_up, self.down = stack("gate", "up"), stack("down", "pad")
        self.gguf_ptrs = {name: ptrs[name] for name in ("gate", "up", "down")}
        if pool or EXPERT_COUNT:
            self.cache = ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in keep],
                                     count=EXPERT_COUNT)

    def _shared_side(self, x: torch.Tensor):
        """(the shared expert's output, join) for a decode step on the GPU: with SIDE_STREAM the shared expert runs on
        the device's side stream, beside the router and the routed experts on the current stream (in a CUDA graph two
        branches); join(shared) makes the current stream wait for it and returns it. Else both on the current stream."""
        if not (SIDE_STREAM and x.is_cuda):
            return self.shared_down(ops.silu_mul(self.shared_gate_up(x))), lambda v: v
        cur = torch.cuda.current_stream(x.device)
        side = side_stream(x.device, 3)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))

        def join(v):
            cur.wait_stream(side)
            if not torch.cuda.is_current_stream_capturing():
                v.record_stream(cur)
            return v

        return shared, join

    def _gguf_call(self, x: torch.Tensor, norm: tuple | None = None):
        """The MoE output with GGUF experts: up to SMALL_TOKENS tokens on the grouped GGUF kernels (GGUF_INT8): gate
        and up into the two halves of one row, SwiGLU, down with the pair weights, moe_finish; prefill on the exact
        tiled kernel (gguf_moe_gemm) with slots of 64 pairs in plan order (moe_plan_large, as _large), or (other
        types) one expert at a time, dequantized to FP16, on cuBLAS."""
        from ..ops import kernels

        t, k, n = x.shape[0], self.top_k, self.cfg.num_experts
        (gw, gkind, hidden), (uw, ukind, _), (dw, dkind, width) = (self.gguf[m] for m in ("gate", "up", "down"))
        if t <= SMALL_TOKENS:
            shared, join = self._shared_side(x)
            logits, gate = self._logits(x)
            ids, weights, plan = self._route_plan(logits, 8)
            y = torch.empty(t * k, dw.shape[1], dtype=torch.float32, device=x.device)
            if self.gguf_int8:
                aq = kernels.gguf_gate_up(kernels.gguf_q8_1(x), gw, uw, gkind, hidden, plan, t * k, k)
                kernels.gguf_mmvq_rows(aq, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1))
                return kernels.moe_finish(y, ids, k, self.e0, self.e1, join(shared), gate, norm=norm)
            if self.gguf_exact and gkind == ukind:
                gp = self.gguf_ptrs
                a = torch.empty(t * k, gw.shape[1], dtype=torch.float16, device=x.device)
                kernels.gguf_gemv_swiglu(x, gw, uw, gkind, hidden, a, plan, row_div=k, gate_ptrs=gp.get("gate"),
                                         up_ptrs=gp.get("up"))
                kernels.gguf_gemv(a, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1), ptrs=gp.get("down"))
                return kernels.moe_finish(y, ids, k, self.e0, self.e1, join(shared), gate, norm=norm)
            h = torch.empty(t * k, 2 * gw.shape[1], dtype=torch.float16, device=x.device)
            if self.gguf_exact:
                gp = self.gguf_ptrs
                kernels.gguf_gemv(x, gw, gkind, hidden, h[:, : gw.shape[1]], plan, row_div=k, ptrs=gp.get("gate"))
                kernels.gguf_gemv(x, uw, ukind, hidden, h[:, gw.shape[1] :], plan, row_div=k, ptrs=gp.get("up"))
                kernels.gguf_gemv(ops.silu_mul(h), dw, dkind, width, y, plan, pair_weight=weights.reshape(-1),
                                  ptrs=gp.get("down"))
            else:
                kernels.gguf_moe(x, k, gw, gkind, hidden, plan, h[:, : gw.shape[1]])
                kernels.gguf_moe(x, k, uw, ukind, hidden, plan, h[:, gw.shape[1] :])
                kernels.gguf_moe(ops.silu_mul(h), 1, dw, dkind, width, plan, y, pair_weight=weights.reshape(-1))
            return kernels.moe_finish(y, ids, k, self.e0, self.e1, join(shared), gate, norm=norm)
        if self.gguf_exact:
            logits, gate = self._logits(x)
            ids, weights = kernels.moe_route(logits, k, self.cfg.norm_topk_prob, experts=n)
            shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
            ids = ids.reshape(-1)
            plan, rows, local = kernels.moe_plan_large(ids, self.e0, self.e1, 64)
            if self.cache is not None:
                self.cache.count_prefill(ids, self.e0)
            m = max(1, int(local))
            bank = self.stage.acquire(self) if self.stage is not None else None
            gp = self.gguf_ptrs
            ptrs = ((self.stage_ptrs[bank][0][0], self.stage_ptrs[bank][0][1], self.stage_ptrs[bank][1][0])
                    if bank is not None else (gp.get("gate"), gp.get("up"), gp.get("down")))
            h = torch.empty(m, 2 * gw.shape[1], dtype=torch.float16, device=x.device)
            kernels.gguf_moe_gemm(x, gw, gkind, hidden, h[:, : gw.shape[1]], plan, row_div=k, compact=2, ptrs=ptrs[0])
            kernels.gguf_moe_gemm(x, uw, ukind, hidden, h[:, gw.shape[1] :], plan, row_div=k, compact=2, ptrs=ptrs[1])
            y = torch.empty(m, dw.shape[1], dtype=torch.float32, device=x.device)
            kernels.gguf_moe_gemm(ops.silu_mul(h), dw, dkind, width, y, plan, pair_weight=weights.reshape(-1),
                                  compact=3, ptrs=ptrs[2])
            if bank is not None:
                self.stage.release(self, bank)
            return kernels.moe_finish(y, ids, k, self.e0, self.e1, shared, gate, rows=rows, norm=norm)
        out = self._shared(x)
        ids, weights = self.route(x)
        ids, weights = ids.reshape(-1).long(), weights.reshape(-1)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        local = ids - self.e0
        mine = torch.nonzero((local >= 0) & (local < gw.shape[0])).reshape(-1)
        order = mine[torch.argsort(local[mine], stable=True)]
        counts = torch.bincount(local[order], minlength=gw.shape[0]).tolist()
        start = 0
        for e, c in enumerate(counts):
            if not c:
                continue
            pairs = order[start : start + c]
            start += c
            rows = pairs // k
            xe = x[rows]
            g = xe @ kernels.gguf_dequant(gw[e], gkind, hidden).T
            u = xe @ kernels.gguf_dequant(uw[e], ukind, hidden).T
            ye = ops.silu_mul(torch.cat((g, u), dim=1)) @ kernels.gguf_dequant(dw[e], dkind, width).T
            out.index_add_(0, rows, ye.float() * weights[pairs, None])
        return out.to(x.dtype)

    def _preference(self, p: str) -> list[int]:
        """This rank's local experts, the ones to keep in GPU memory first: by EXPERT_PROFILE for layer p (most used
        first, then the others by index), else by index."""
        n = self.e1 - self.e0
        ranked = [e - self.e0 for e in (EXPERT_PROFILE or {}).get(p, []) if self.e0 <= e < self.e1]
        seen = set(ranked)
        return ranked + [e for e in range(n) if e not in seen]

    def use_fp16_gates(self) -> bool:
        """Keep the router and the shared expert's gate (FP32 [E, H] and [1, H]) as FP16 times 2^e when that is
        exact (BF16 weights whose range fits), for the one-product route of _small. Returns whether it is."""
        from ..ops.kernels import DenseWeight

        both = torch.cat((self.router.float(), self.shared_gate.float()))
        top = both.abs().max().item()
        e = math.floor(math.log2(32768.0 / top)) if top > 0 else 0
        scaled = both * 2.0**e
        if not torch.equal(scaled.half().float(), scaled):
            return False
        self.gates = DenseWeight(scaled.half())
        self.gate_scale = 2.0**-e
        self.gate_rows = torch.full((SMALL_TOKENS,), self.gate_scale, device=both.device)
        n = self.router.shape[0]
        self.router, self.shared_gate = scaled[:n].half(), scaled[n:].half()
        torch.cuda.empty_cache()
        return True

    def set_router(self, weight: torch.Tensor) -> None:
        """Replace the router weight (FP32 [E, H], a loop adapter's), then keep it as FP16 times 2^e again when that
        is exact (use_fp16_gates), else FP32 with an FP32 shared expert's gate."""
        if tuple(weight.shape) != tuple(self.router.shape):
            raise ValueError(f"router weight {tuple(weight.shape)} for a router of {tuple(self.router.shape)}")
        self.shared_gate = self.shared_gate.float() * self.gate_scale
        self.router = weight.float().to(self.router.device)
        self.gates, self.gate_scale = None, 1.0
        if self.device.type == "cuda" and self.dtype == torch.float16:
            self.use_fp16_gates()
            torch.cuda.empty_cache()

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(expert ids [tokens, k] int64, or int32 from the kernel, weights [tokens, k] FP32) of each token. The router
        weights are FP32, or FP16 times 2^e (gate_scale = 2^-e) when that holds the BF16 weights exactly (with
        self.gates); the logits are FP32 either way."""
        if self.router.dtype == torch.float16 and x.dtype == torch.float16 and x.is_cuda:
            logits = torch.mm(x, self.router.T, out_dtype=torch.float32)
        else:
            logits = x.float() @ self.router.float().T
        if self.gate_scale != 1.0:
            logits = logits * self.gate_scale
        self._router_term(x, logits)
        if logits.is_cuda:
            from ..ops import kernels

            return kernels.moe_route(logits, self.top_k, self.cfg.norm_topk_prob)
        probs = torch.softmax(logits, dim=-1)
        weights, ids = torch.topk(probs, self.top_k, dim=-1)
        if not self.cfg.norm_topk_prob:
            return ids, weights
        return ids, weights / weights.sum(dim=-1, keepdim=True)

    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        if self.shared_gate.dtype == torch.float16 and x.dtype == torch.float16 and x.is_cuda:
            g = torch.mm(x, self.shared_gate.T, out_dtype=torch.float32)
        else:
            g = x.float() @ self.shared_gate.float().T
        return shared.float() * torch.sigmoid(g * self.gate_scale)

    fuses_norm = True
    """With norm, __call__ also applies the next RMS norm (one GPU: the MoE output is complete)."""

    def __call__(self, x: torch.Tensor, norm: tuple | None = None):
        """This rank's partial sum of the MoE output (the all-reduce after the MLP completes it). norm (weight, eps,
        residual), on one GPU: (the RMS norm of the output plus residual, that sum) as ops.rms_norm, on the GPU in
        the launch of moe_finish."""
        t = x.shape[0]
        if not t:
            out = x.new_zeros(0, x.shape[1])
        elif self.gguf is not None and x.is_cuda:
            out = self._gguf_call(x, norm)
        elif x.is_cuda and x.dtype == torch.float16 and (t <= SMALL_TOKENS or self.gate_up.gemm is not None):
            out = self._small(x, norm) if t <= SMALL_TOKENS else self._large(x, norm)
        else:
            shared = self._shared(x)
            ids, weights = self.route(x)
            out = self._loop(x, ids, weights, shared).to(x.dtype)
        if norm is not None and not isinstance(out, tuple):
            out = ops.rms_norm(out, norm[0], norm[1], norm[2])
        return out

    def _logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(router logits FP32 [t, >= E] (strided), the shared expert's gate logit FP32 [t] (strided)) on the GPU:
        one dense GEMM of the FP16 gates up to SMALL_TOKENS tokens, else cuBLAS with FP32 sums; FP32 weights when
        FP16 would not hold them exactly."""
        if self.gates is not None and x.shape[0] <= SMALL_TOKENS:
            from ..ops import kernels

            lg = kernels.dense_gemm(x, self.gates, row_scale=self.gate_rows[: x.shape[0]])
            self._router_term(x, lg)
            return lg, lg[:, self.cfg.num_experts]
        if self.router.dtype == torch.float16:
            logits = torch.mm(x, self.router.T, out_dtype=torch.float32) * self.gate_scale
            gate = torch.mm(x, self.shared_gate.T, out_dtype=torch.float32) * self.gate_scale
        else:
            logits = x.float() @ self.router.T
            gate = x.float() @ self.shared_gate.T
        self._router_term(x, logits)
        return logits, gate[:, 0]

    def _router_term(self, x: torch.Tensor, logits: torch.Tensor) -> None:
        """Adds the active loop adapter's low-rank term of this router (model.layers.ACTIVE_LORA) to its logits."""
        term = ACTIVE_LORA.get(id(self)) if ACTIVE_LORA else None
        if term is not None:
            term.apply(x, logits)

    def _small(self, x: torch.Tensor, norm: tuple | None = None):
        """Up to SMALL_TOKENS tokens on the GPU, without host synchronization: the logits (_logits: with FP16 gates
        one product gives the router logits and the shared expert's gate logit; the BF16 weights times a power of
        two are exact in FP16, the tensor-core products are exact and the sums FP32, and the output scale 2^-e is
        exact), the route, the plan and the two grouped expert products, then moe_finish adds the gated shared
        expert."""
        from ..ops import kernels

        t, k, n = x.shape[0], self.top_k, self.cfg.num_experts
        logits, gate = self._logits(x)
        per = self._per(False)
        ids, weights, plan = self._route_plan(logits, per)
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        pairs = t * k
        h = torch.empty(pairs, self.gate_up.n, dtype=torch.float16, device=x.device)
        self._experts(x, k, self.gate_up, plan, per, h)
        a = ops.silu_mul(h)
        y = torch.empty(pairs, x.shape[1], dtype=torch.float32, device=x.device)
        self._experts(a, 1, self.down, plan, per, y, pair_weight=weights.reshape(-1))
        return kernels.moe_finish(y, ids, k, self.e0, self.e1, shared, gate, norm=norm)

    def _large(self, x: torch.Tensor, norm: tuple | None = None):
        """More than SMALL_TOKENS tokens on the GPU (prefill) with repacked NVFP4 experts: the same grouped expert
        products as _small with slots of 64 pairs, on rows in plan order (only this rank's pairs; one host
        synchronization for their number). FP16 experts (BF16 checkpoints) take _loop: cuBLAS per expert."""
        from ..ops import kernels

        k, n = self.top_k, self.cfg.num_experts
        logits, gate = self._logits(x)
        ids, weights = kernels.moe_route(logits, k, self.cfg.norm_topk_prob, experts=n)
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        ids = ids.reshape(-1)
        per = self._per(True)
        plan, rows, local = kernels.moe_plan_large(ids, self.e0, self.e1, per)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        m = max(1, int(local))
        bank = self.stage.acquire(self) if self.stage is not None else None
        ptrs = self.stage_ptrs[bank] if bank is not None else (None, None)
        h = torch.empty(m, self.gate_up.n, dtype=torch.float16, device=x.device)
        self._experts(x, k, self.gate_up, plan, per, h, compact=2, ptrs=ptrs[0])
        a = ops.silu_mul(h)
        y = torch.empty(m, x.shape[1], dtype=torch.float32, device=x.device)
        self._experts(a, 1, self.down, plan, per, y, pair_weight=weights.reshape(-1), compact=3, ptrs=ptrs[1])
        if bank is not None:
            self.stage.release(self, bank)
        return kernels.moe_finish(y, ids, k, self.e0, self.e1, shared, gate, rows=rows, norm=norm)

    def _route_plan(self, logits: torch.Tensor, per: int) -> tuple:
        """(ids [tokens * top_k], weights [tokens, top_k], the plan with slots of per pairs) of router logits: in one
        launch up to FUSED_ROUTE_TOKENS tokens, else moe_route then moe_plan (the same result)."""
        from ..ops import kernels

        k, n = self.top_k, self.cfg.num_experts
        if logits.shape[0] <= FUSED_ROUTE_TOKENS:
            return kernels.moe_route_plan(logits, k, self.cfg.norm_topk_prob, n, self.e0, self.e1, per,
                                          cache=self.cache)
        ids, weights = kernels.moe_route(logits, k, self.cfg.norm_topk_prob, experts=n)
        ids = ids.reshape(-1)
        return ids, weights, kernels.moe_plan(ids, self.e0, self.e1, per, cache=self.cache)

    def _per(self, large: bool) -> int:
        """Pairs per slot of a plan: for the tensor-core kernel (experts after to_gemm) 8 (small batches, one 8-row
        tile) or 64 (prefill); for moe_gemm MOE_ROWS_PER_SLOT or LARGE_ROWS."""
        from ..ops import kernels

        if self.gate_up.gemm is not None:
            return 64 if large else 8
        return LARGE_ROWS if large else kernels.MOE_ROWS_PER_SLOT

    @staticmethod
    def _experts(x: torch.Tensor, row_div: int, stack: ExpertStack, plan: tuple, per: int, out: torch.Tensor,
                 pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None) -> torch.Tensor:
        """The grouped product of one projection of the plan's pairs into out: seventy_moe_mma for repacked NVFP4
        experts (ptrs: pointer tables to use instead of the stack's), else seventy_moe_gemm."""
        from ..ops import kernels

        if stack.gemm is not None:
            return kernels.moe_mma(x, row_div, stack, plan, out, per, warps=4, pair_weight=pair_weight,
                                   compact=compact, ptrs=ptrs)
        w = stack.packed if stack.packed is not None else stack.weight
        return kernels.moe_gemm(x, row_div, w, stack.scales, stack.alpha, plan, out.shape[0], pair_weight=pair_weight,
                                out=out, rows=per, compact=compact)

    def _loop(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """One dense product per picked local expert (prefill and the CPU)."""
        t = x.shape[0]
        flat = ids.reshape(-1).long()
        token = torch.arange(t, device=x.device).repeat_interleave(self.top_k)
        mine = (flat >= self.e0) & (flat < self.e1)
        local = flat[mine] - self.e0
        token, weight = token[mine], weights.reshape(-1)[mine]
        order = torch.argsort(local, stable=True)
        local, token, weight = local[order], token[order], weight[order]
        counts = torch.bincount(local, minlength=self.e1 - self.e0).tolist()
        start = 0
        for e, n in enumerate(counts):
            if not n:
                continue
            rows = token[start : start + n]
            h = F.linear(x[rows], self.gate_up.dense(e, x.dtype))
            y = F.linear(ops.silu_mul(h), self.down.dense(e, x.dtype))
            out.index_add_(0, rows, y.float() * weight[start : start + n, None])
            start += n
        return out

"""The memory model shared by the engine and the control panel (no PyTorch import).

Per GPU, the engine gives the KV cache and the state slots what is left of utilization x total after loading
(weights, the drafter, and other memory in use: CUDA context, NCCL and all-reduce buffers) and after the activation
reserve, which also holds the CUDA graph pools. The panel predicts the same numbers before a start, from the
checkpoint sizes and from what earlier starts measured.
"""

from __future__ import annotations

import functools

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .config import ModelConfig

from .split import MLP_ALIGN, VOCAB_ALIGN, balanced, kv_groups, max_head_split

KV_DTYPES = ("int8", "fp16")
UNEVEN_MAX_GPUS = 4
"""Uneven splits (split.balanced, split.HeadSplit) are tested on up to 4 GPUs; with more GPUs, every count must
split evenly."""


def kv_split(cfg: ModelConfig, tp: int, block_size: int) -> int:
    """How many ranks share each KV head and keep one share of its tokens each (1: every rank keeps all tokens of
    its KV heads). Qwen4-Exp models on more GPUs than KV heads split when the ranks form equal groups per KV head
    (split.kv_groups) and the group size divides the indexer's block of tokens and the cache block, unless
    SEVENTY_KV_SPLIT=0. Rank i of a group keeps the tokens at cache slots s with s % group == i."""
    t = cfg.text
    if t.exp is None or tp < 2 or os.environ.get("SEVENTY_KV_SPLIT", "1") == "0":
        return 1
    groups = kv_groups(t.num_heads, t.num_kv_heads, tp)
    if groups is None:
        return 1
    g = len(groups[0])
    return g if t.exp.indexer_compress % g == 0 and block_size % g == 0 else 1


def kv_bytes_per_block(cfg: ModelConfig, block_size: int, kv_dtype: str, tp: int = 1, extra_layers: int = 0,
                       split: int = 1) -> int:
    """Bytes of one KV block on one rank: K and V of the local KV heads of every full-attention layer, and of
    extra_layers more (the MTP drafter's attention layer), as INT8 values plus one FP32 scale per token and head,
    or FP16, for one share of the block's tokens when split ranks share the KV heads (kv_split). Qwen4-Exp models
    add the token's rotary positions and the FP16 pooled indexer key of every attention layer per block of
    indexer_compress tokens (on every rank)."""
    t = cfg.text
    per_vec = t.head_dim + 4 if kv_dtype == "int8" else 2 * t.head_dim
    kv_heads = max_head_split(t.num_heads, t.num_kv_heads, tp)[0]
    layers = len(t.attention_layers) + len(t.loop_attention_visits) + extra_layers
    kv = layers * 2 * (block_size // split) * kv_heads * per_vec
    if t.exp is not None:
        e = t.exp
        per_layer = e.indexer_head_dim * 2
        kv += block_size * 3 * 4 + (len(t.attention_layers) + len(t.loop_attention_visits) + extra_layers) * (
            per_layer * (block_size // e.indexer_compress))
    return kv


HOST_CACHE_SHARE = 0.25
"""Share of the available host memory (MemAvailable) the host tier of the prefix cache takes by default."""
HOST_SLOT_SHARE = 0.2
"""Share of the host tier for state slots (one per entry); the rest is KV blocks."""
ENTRY_SHARE = 0.1
"""With the host tier, the largest share of each GPU's memory for the KV cache and the states that the default
prefix-cache entries take (down to one entry per stream); the other entries wait in host memory."""


def _unescape_mountinfo(field: bytes) -> str:
    """Decode Linux procfs mountinfo octal escapes as filesystem paths preserving raw bytes."""
    raw = re.sub(br"\\([0-7]{3})", lambda m: bytes([int(m.group(1), 8)]), field)
    return os.fsdecode(raw)


def _strip_mount_root(rel: str, mount_root: str) -> str | None:
    """Path of `rel` relative to `mount_root` (both stripped of leading/trailing '/'), or None if outside it."""
    if not mount_root:
        return rel
    if rel == mount_root:
        return ""
    if rel.startswith(mount_root + "/"):
        return rel[len(mount_root) + 1 :]
    return None


def _cgroup_mounts(mountinfo: str) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Return ([(v2_mountpoint, v2_mount_root), ...], [(v1_mem_mountpoint, v1_mount_root), ...]) from mountinfo."""
    v2: list[tuple[Path, str]] = []
    v1: list[tuple[Path, str]] = []
    try:
        for line in Path(mountinfo).read_bytes().split(b"\n"):
            head, sep, tail = line.partition(b" - ")
            if not sep:
                continue
            hfields = [f for f in head.split(b" ") if f]
            tfields = [f for f in tail.split(b" ") if f]
            if len(hfields) < 5 or len(tfields) < 3:
                continue
            mroot = _unescape_mountinfo(hfields[3]).strip("/")
            mpoint = Path(_unescape_mountinfo(hfields[4]))
            fstype = tfields[0]
            opts = tfields[2].split(b",")
            if fstype == b"cgroup2":
                v2.append((mpoint, mroot))
            elif fstype == b"cgroup" and b"memory" in opts:
                v1.append((mpoint, mroot))
    except OSError:
        pass
    return v2, v1


def _read_cgroup_stat(stat_path: Path, key: str) -> int:
    """Return the named integer counter from a cgroup memory.stat file (0 when missing or unreadable)."""
    try:
        for line in stat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == key:
                return max(0, int(parts[1]))
    except (OSError, ValueError):
        pass
    return 0


def _walk_cgroup_v2_memory(root: Path, rel: str) -> int | None:
    """Return the tightest remaining cgroup v2 memory headroom along rel..root, or None when unlimited.

    Subtracts memory.stat inactive_file from memory.current via limit - max(0, current - inactive_file) because
    the kernel counts reclaimable file pages in memory.current and reclaims them before an OOM kill.
    """
    best: int | None = None
    cur = root / rel if rel else root
    while True:
        try:
            raw_max = (cur / "memory.max").read_text().strip()
            if raw_max != "max":
                limit = int(raw_max)
                try:
                    used = int((cur / "memory.current").read_text().strip())
                except (OSError, ValueError):
                    used = 0
                reclaimable = _read_cgroup_stat(cur / "memory.stat", "inactive_file")
                avail = max(0, limit - max(0, used - reclaimable))
                best = avail if best is None else min(best, avail)
        except (OSError, ValueError):
            pass
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    return best


def _walk_cgroup_v1_memory(mem_root: Path, rel: str) -> int | None:
    """Return the tightest remaining cgroup v1 memory headroom along rel..mem_root, or None when unlimited.

    Subtracts memory.stat total_inactive_file from memory.usage_in_bytes via
    limit - max(0, current - total_inactive_file) to match kernel working-set / reclaimable page-cache semantics.
    """
    best: int | None = None
    cur = mem_root / rel if rel else mem_root
    while True:
        try:
            limit = int((cur / "memory.limit_in_bytes").read_text().strip())
            if 0 <= limit < (1 << 60):
                try:
                    used = int((cur / "memory.usage_in_bytes").read_text().strip())
                except (OSError, ValueError):
                    used = 0
                reclaimable = _read_cgroup_stat(cur / "memory.stat", "total_inactive_file")
                avail = max(0, limit - max(0, used - reclaimable))
                best = avail if best is None else min(best, avail)
        except (OSError, ValueError):
            pass
        if cur == mem_root or cur == cur.parent:
            break
        cur = cur.parent
    return best


def _cgroup_memory_available(cgroup: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup",
                             mountinfo: str | None = None) -> int | None:
    """Remaining host memory (bytes) allowed by this process's cgroup v2 or v1 memory limit, or None when unlimited.
    Resolves subtree mounts via mountinfo when present; if a finite limit is readable but current usage cannot be read,
    usage defaults to 0 so the finite limit itself still acts as an upper bound."""
    root = Path(cgroup)
    v2_rel = ""
    v1_rel = ""
    try:
        for line in Path(proc_cgroup).read_bytes().split(b"\n"):
            parts = line.split(b":", 2)
            if len(parts) != 3:
                continue
            hid, ctrls, path = parts
            clean = os.fsdecode(path).strip("/")
            if hid == b"0" and ctrls == b"":
                v2_rel = clean
            elif b"memory" in ctrls.split(b","):
                v1_rel = clean
    except OSError:
        pass
    mi = mountinfo if mountinfo is not None else ("/proc/self/mountinfo" if cgroup == "/sys/fs/cgroup" else None)
    v2_mounts, v1_mounts = _cgroup_mounts(mi) if mi is not None else ([], [])
    best: int | None = None
    if v2_mounts:
        for mpoint, mroot in v2_mounts:
            vis = _strip_mount_root(v2_rel, mroot)
            if vis is not None:
                cand = _walk_cgroup_v2_memory(mpoint, vis)
                if cand is not None:
                    best = cand if best is None else min(best, cand)
    else:
        best = _walk_cgroup_v2_memory(root, v2_rel)
    if best is not None:
        return best
    if v1_mounts:
        for mpoint, mroot in v1_mounts:
            vis = _strip_mount_root(v1_rel, mroot)
            if vis is not None:
                cand = _walk_cgroup_v1_memory(mpoint, vis)
                if cand is not None:
                    best = cand if best is None else min(best, cand)
        return best
    return _walk_cgroup_v1_memory(root / "memory", v1_rel)


def available_host_memory(cgroup: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup",
                          meminfo: str = "/proc/meminfo",
                          mountinfo: str | None = None) -> int | None:
    """Host memory available to this process in bytes: MemAvailable of /proc/meminfo, capped by any cgroup v2 or v1
    memory limit (as distributed.usable_cpus caps CPU threads to a cgroup quota). Returns None only when neither
    /proc/meminfo nor a cgroup limit can be read; a measured zero returns 0."""
    host: int | None = None
    try:
        raw_meminfo = Path(meminfo).read_text(encoding="utf-8", errors="surrogateescape")
        fields = dict(row.split(":", 1) for row in raw_meminfo.splitlines() if ":" in row)
        host = max(0, int(fields["MemAvailable"].split()[0]) * 1024)
    except (OSError, KeyError, ValueError):
        pass
    cg = _cgroup_memory_available(cgroup, proc_cgroup, mountinfo)
    if host is None:
        return cg
    if cg is None:
        return host
    return min(host, cg)


def available_host_bytes(cgroup: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup",
                         meminfo: str = "/proc/meminfo",
                         mountinfo: str | None = None) -> int:
    """Host memory available to this process in bytes (0 when unknown or exhausted)."""
    avail = available_host_memory(cgroup, proc_cgroup, meminfo, mountinfo)
    return 0 if avail is None else avail


def host_tier(host_cache_gib: float | None, prefix_cache: bool, tp: int, per_block: int, per_slot: int,
              max_blocks: int) -> tuple[int, int]:
    """(host blocks, host slots) of each rank for the host tier of the prefix cache: host_cache_gib GiB of host
    memory for all ranks together, or by default HOST_CACHE_SHARE of the available memory; at most max_blocks
    blocks. (0, 0) without a prefix cache, with 0 GiB, or when less than two slots fit."""
    if not prefix_cache or host_cache_gib == 0:
        return 0, 0
    if host_cache_gib is not None:
        total = int(host_cache_gib * 2**30)
    else:
        total = int(available_host_bytes() * HOST_CACHE_SHARE)
    per_rank = total // max(1, tp)
    slots = int(per_rank * HOST_SLOT_SHARE) // max(1, per_slot)
    if slots < 2:
        return 0, 0
    blocks = min(max_blocks, (per_rank - slots * per_slot) // max(1, per_block))
    return (blocks, slots) if blocks > 0 else (0, 0)


def prefix_entries(max_num_seqs: int, prefix_cache: bool, cache_entries: int = 0, room: int = 0, per_slot: int = 0,
                   host: bool = False) -> int:
    """State slots the prefix cache keeps on the GPUs besides the running streams: cache_entries, or by default three
    per stream. With the host tier (host), the default is smaller, down to one per stream, when those states would
    take more than ENTRY_SHARE of room (each GPU's bytes for the KV cache and all states; per_slot bytes each): the
    other entries wait in host memory, and one that comes back costs a copy of a few milliseconds, while the KV cache
    gets the memory for longer contexts. Without room or per_slot: three per stream."""
    if not prefix_cache:
        return 0
    if cache_entries:
        return cache_entries
    n = 3 * max_num_seqs
    if host and room > 0 and per_slot > 0:
        n = max(max_num_seqs, min(n, int(room * ENTRY_SHARE) // per_slot))
    return n


def state_bytes_per_slot(cfg: ModelConfig, tp: int = 1, extra_layers: int = 0) -> int:
    """Bytes of one Gated DeltaNet state slot on one rank: the FP32 recurrent state and the FP16 convolution
    state of every linear-attention layer (Qwen4-Exp: also the PLE tokens and convolution inputs and the ring of raw
    indexer keys) (of the fullest rank when the heads do not split evenly)."""
    t = cfg.text
    hk, hv = max_head_split(t.gdn_v_heads, t.gdn_k_heads, tp)
    conv = 2 * hk * t.gdn_k_dim + hv * t.gdn_v_dim
    state = (len(t.linear_layers) + len(t.loop_linear_visits)) * (hv * t.gdn_k_dim * t.gdn_v_dim * 4
                                                                   + conv * (t.conv_kernel - 1) * 2)
    if t.exp is not None:
        from .engine.cache import IDX_RING

        e = t.exp
        state += (e.ngram_size - 1) * 8
        state += len(e.ple_layers) * (e.ple_conv_kernel - 1) * e.ngram_size * e.hc_count * t.hidden_size * 4
        state += (len(t.attention_layers) + len(t.loop_attention_visits) + extra_layers) * IDX_RING * (
            e.indexer_head_dim * 2)
    return state


@dataclass(frozen=True)
class DrafterShape:
    layers: int
    kv_heads: int
    head_dim: int
    ring: int
    heads: int = 0
    intermediate: int = 0

    @staticmethod
    def from_checkpoint(path: str | Path) -> "DrafterShape":
        raw = json.loads((Path(path) / "config.json").read_text())
        window = int(raw.get("sliding_window") or 2048)
        block = int(raw["dflash_config"]["block_size"])
        return DrafterShape(
            layers=int(raw["num_hidden_layers"]),
            kv_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"]),
            ring=-(-(window + block) // 16) * 16,
            heads=int(raw["num_attention_heads"]),
            intermediate=int(raw.get("intermediate_size") or 0),
        )


EXP_BASES = ("qwen4", "flash-next")
"""Name parts of the base models of drafters for Qwen4-Exp models (their features come from Qwen4ExpTextModel.tap)."""


def drafter_base(path: str | Path) -> str | None:
    """The first base_model of a drafter's model card (the front matter of its README.md), or None."""
    try:
        lines = (Path(path) / "README.md").read_text(errors="replace").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for k, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            return None
        if line.startswith("base_model:"):
            value = line.split(":", 1)[1].strip()
            if value:
                return value.strip("'\"[]") or None
            for item in lines[k + 1 :]:
                if item.strip().startswith("- "):
                    return item.strip()[2:].strip().strip("'\"") or None
                if item.strip():
                    return None
    return None


def drafter_for_exp(base: str | None) -> bool | None:
    """Whether a drafter's base model is a Qwen4-Exp model (EXP_BASES), or None when its card names none."""
    return None if base is None else any(part in base.lower() for part in EXP_BASES)


def drafter_problems(cfg: ModelConfig, path: str | Path) -> list[str]:
    """Why a DFlash2 drafter (its config.json) does not fit a target model: drafters read the hidden states of
    certain target layers (dflash_config.target_layer_ids), with the target's hidden size (of a Qwen4-Exp model, one
    value per position of its hidden size for each layer: Qwen4ExpTextModel.tap)."""
    try:
        raw = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return ["the drafter's config.json cannot be read"]
    t, out = cfg.text, []
    base = drafter_base(path)
    family = drafter_for_exp(base)
    if family is not None and family != (t.exp is not None):
        out.append(f"the drafter is for {base}, a model of another architecture")
    hidden = raw.get("hidden_size")
    if hidden is not None and int(hidden) != t.hidden_size:
        out.append(f"the drafter is for a model of hidden size {hidden}; this model's is {t.hidden_size}")
    layers = (raw.get("dflash_config") or {}).get("target_layer_ids") or []
    if layers and max(layers) >= t.num_layers:
        out.append(f"the drafter reads layer {max(layers)}; this model has {t.num_layers} layers")
    return out


def split_problems(cfg: ModelConfig, tp: int, drafter: DrafterShape | None = None) -> list[str]:
    """Why the model (and its drafter) cannot be split over tp GPUs (empty when it can). On up to UNEVEN_MAX_GPUS
    GPUs, counts that do not split evenly split into parts of whole units (split.balanced): each GPU needs at least
    one query head, and the MLP and the vocabulary need sizes that are multiples of their units."""
    t = cfg.text
    if tp > UNEVEN_MAX_GPUS:
        return _even_split_problems(cfg, tp, drafter)
    problems = []
    heads = [("attention heads", t.num_heads), ("Gated DeltaNet value heads", t.gdn_v_heads)]
    if cfg.vision is not None:
        heads.append(("vision heads", cfg.vision.num_heads))
    if drafter is not None and drafter.heads:
        heads.append(("drafter attention heads", drafter.heads))
    problems += [f"{total} {what} do not split over {tp} GPUs" for what, total in heads if total < tp]
    if t.is_moe:
        heads.append(("experts", t.num_experts))
    sizes = [("MLP columns", t.intermediate_size, MLP_ALIGN), ("vocabulary rows", t.vocab_size, VOCAB_ALIGN)]
    if t.is_moe:
        sizes.append(("shared expert columns", t.shared_expert_intermediate_size, MLP_ALIGN))
    if drafter is not None and drafter.intermediate:
        sizes.append(("drafter MLP columns", drafter.intermediate, MLP_ALIGN))
    for what, total, align in sizes:
        try:
            balanced(total, tp, 0, align)
        except ValueError:
            problems.append(f"{total} {what} do not split over {tp} GPUs (not a multiple of {align})")
    return problems


def _even_split_problems(cfg: ModelConfig, tp: int, drafter: DrafterShape | None) -> list[str]:
    """Why the model cannot be split evenly over tp GPUs: the rule for more than UNEVEN_MAX_GPUS GPUs."""
    t = cfg.text
    problems = [f"{total} {what} do not split over {tp} GPUs"
                for what, total in (("attention KV heads", t.num_kv_heads), ("attention heads", t.num_heads),
                                    ("Gated DeltaNet value heads", t.gdn_v_heads),
                                    ("Gated DeltaNet key heads", t.gdn_k_heads), ("vocabulary rows", t.vocab_size),
                                    ("MLP columns", t.intermediate_size))
                if total % tp]
    if cfg.vision is not None and (cfg.vision.num_heads % tp or cfg.vision.intermediate_size % tp):
        problems.append(f"the vision tower does not split over {tp} GPUs")
    if drafter is not None and drafter.kv_heads % tp:
        problems.append(f"the drafter's {drafter.kv_heads} KV heads do not split over {tp} GPUs")
    return problems


def drafter_bytes_per_slot(shape: DrafterShape, tp: int = 1) -> int:
    """Bytes of one slot's drafter context ring on one rank (FP16 K and V of the KV heads of the fullest rank)."""
    kv = max_head_split(shape.heads, shape.kv_heads, tp)[0] if shape.heads else -(-shape.kv_heads // tp)
    return 2 * shape.layers * shape.ring * kv * shape.head_dim * 2


def _shard_files(path: Path) -> list[Path]:
    index = path / "model.safetensors.index.json"
    if index.is_file():
        return [path / f for f in index_files(index)]
    return sorted(path.glob("*.safetensors"))


def index_files(index: Path) -> tuple[str, ...]:
    """The file names that a safetensors index names, read once per version of the index."""
    st = index.stat()
    return _index_files(str(index), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=256)
def _index_files(index: str, size: int, mtime: int) -> tuple[str, ...]:
    """The file names of a safetensors index; cached by path, size and time of change."""
    return tuple(sorted(set(json.loads(Path(index).read_text())["weight_map"].values())))


def _gguf_tensors(path: Path) -> list[tuple[str, int, int]]:
    """(checkpoint-like name, values, bytes) of the tensors of a folder's GGUF files: routed experts as
    *.mlp.experts.* (those of an MTP file as mtp.*), the PLE table as *.ngram_embedding.shard_0, the vision
    projector's tensors as model.visual.*."""
    from .gguf import folder_files, header, model_files, vision_file

    out = []
    _, mtp = model_files(path)
    vision = vision_file(path)
    for f in folder_files(path):
        prefix = "mtp." if f in mtp else "model.visual." if f == vision else ""
        if f.name.startswith("mmproj") and f != vision:
            continue
        for name, dims, _, nbytes in header(f).tensors:
            like = (f"{prefix}{name}.mlp.experts." if "_exps" in name
                    else "per_layer.ngram_embedding.shard_0" if name.startswith("per_layer_token_embd") else name)
            values = 1
            for d in dims:
                values *= d
            out.append((like, values, nbytes))
    return out


def _tensor_bytes(path: str | Path, keep) -> int:
    """Bytes of the tensors whose names keep(name) accepts, from the headers of the checkpoint's files (GGUF files:
    _gguf_tensors)."""
    if any(Path(path).glob("*.gguf")) and not _shard_files(Path(path)):
        return sum(size for name, _, size in _gguf_tensors(Path(path)) if keep(name))
    total = 0
    for f in _shard_files(Path(path)):
        try:
            st = f.stat()
            sizes = _shard_sizes(str(f), st.st_size, st.st_mtime_ns)
        except (OSError, ValueError):
            continue
        total += sum(b for name, b in sizes if keep(name))
    return total


@functools.lru_cache(maxsize=4096)
def _shard_sizes(path: str, size: int, mtime: int) -> tuple[tuple[str, int], ...]:
    """(tensor name, bytes) of one safetensors file, from its header; cached by path, size and time of change."""
    import struct

    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    return tuple((name, m["data_offsets"][1] - m["data_offsets"][0]) for name, m in header.items()
                 if name != "__metadata__")


def activation_estimate(cfg: ModelConfig, tp: int, prefill_budget: int = 8192, max_image_pixels: int | None = None,
                        vision: bool = True, dflash2: bool = False, graphs: bool = True) -> int:
    """An estimate, before a first start, of the memory the engine keeps free on each GPU (the engine measures it
    when it starts: Engine._measure_reserve). Fitted to measured starts with a margin: the prompt step holds the
    logits of LOGIT_ROWS rows over the whole vocabulary (FP32, twice, on rank 0; prompt logprobs take them
    LOGIT_ROWS at a time), the hidden states of the
    step (12 bytes a value; Qwen4-Exp models also their hc_count residual streams in FP32, 3 copies) and, with
    DFlash2, the captured features of 5 layers (with a loop adapter, loop_activation_bytes); the vision tower holds
    about 0.062 GiB per megapixel at a width of 1152 (16.8 MP: 1.0 GiB on one GPU), and its q, k, v and attention
    output (about 55 %) split over the GPUs, its residual stream does not; the CUDA graphs take up to a quarter GiB;
    and a tenth (at least 512 MiB) is kept for the allocator."""
    t = cfg.text
    from .model.qwen3_5 import LOGIT_ROWS

    prompt = LOGIT_ROWS * t.vocab_size * 8 + prefill_budget * t.hidden_size * 12
    if t.exp is not None:
        prompt += prefill_budget * t.hidden_size * t.exp.hc_count * 12
    if dflash2:
        prompt += prefill_budget * t.hidden_size * 5 * 2
    prompt += loop_activation_bytes(cfg, prefill_budget)
    image = 0
    if vision and cfg.vision is not None:
        pixels = max_image_pixels or 16777216
        per_mp = 0.062 * 2**30 * cfg.vision.hidden_size / 1152
        image = int(per_mp * pixels / 1e6 * (0.45 + 0.55 / tp))
        image = max(image, prompt + pixels // 1024 * 2 * t.hidden_size)
    activations = max(prompt, image)
    return activations + (256 << 20 if graphs else 0) + max(512 << 20, activations // 10)


def vision_bytes(path: str | Path) -> int:
    """Bytes of the vision tower's tensors (model.visual.*) in a checkpoint's files: the GPU memory that --no-vision
    leaves for the KV cache (split over the GPUs like the tower)."""
    return _tensor_bytes(path, lambda name: name.startswith("model.visual."))


def loop_activation_bytes(cfg: ModelConfig, rows: int) -> int:
    """The extra memory of a prompt step of rows tokens with a loop adapter (seventy/model/loop.py): four FP16 copies
    of the residual stream (the anchor, the last two passes' outputs and the stream), the FP32 product of the mixers
    (their ranks from the adapter's header) and the FP32 temporaries of one piece of loop.CHUNK_ROWS rows."""
    lp = cfg.text.loop
    if lp is None:
        return 0
    from .model.loop import CHUNK_ROWS

    hidden = cfg.text.hidden_size
    try:
        st = Path(lp.adapter).stat()
        sizes = _shard_sizes(str(lp.adapter), st.st_size, st.st_mtime_ns)
    except (OSError, ValueError):
        sizes = ()
    mixer_row = sum(b for name, b in sizes if name.endswith(".mixer.mix_a")) // hidden
    return rows * (hidden * 2 * 4 + mixer_row) + min(rows, CHUNK_ROWS) * hidden * 4 * 8


def loop_adapter_bytes(cfg: ModelConfig) -> int:
    """GPU bytes of a model's loop adapter (config.LoopSpec) on each rank, from the header of its FP32 file: the entry,
    the mixers and the routers' low-rank terms stay FP32, the other low-rank terms are FP16 (their A once, the B of
    the core layers for each extra pass), counted whole on every rank. A PEFT adapter: its low-rank terms in FP16,
    once for all passes (its routers replace the model's)."""
    lp = cfg.text.loop
    if lp is None:
        return 0
    try:
        st = Path(lp.adapter).stat()
        sizes = _shard_sizes(str(lp.adapter), st.st_size, st.st_mtime_ns)
    except (OSError, ValueError):
        return 0
    if Path(lp.adapter).name == "adapter_model.safetensors":
        return sum(b for _, b in sizes) // 2
    total = 0
    for name, b in sizes:
        if ".mixer.mix_" in name or name.startswith("workspace_entry.entry_") or ".mlp.gate.lora_" in name:
            total += b
        elif name.startswith("core_steps.") and name.endswith(".lora_b"):
            total += b // 2 * (lp.passes - 1)
        elif name.endswith((".lora_a", ".lora_b")):
            total += b // 2
    return total


HOST_TABLE = ".ngram_embedding.shard_"
"""The name part of the tensors that stay in host memory: the n-gram embedding tables of Qwen4-Exp checkpoints."""


NGRAM_MODES = ("auto", "preload", "mapped", "stream")
"""How the GPUs reach the n-gram table of a Qwen4-Exp model (--ngram-table): preload copies it into pinned host
memory when the model loads; mapped reads the rows that a step needs from the mapped checkpoint file (the page
cache keeps them while memory is free); stream reads them from the file for each step and keeps none of them in
memory; auto preloads when the table takes at most NGRAM_PRELOAD_SHARE of the available host memory, else maps."""
NGRAM_PRELOAD_SHARE = 0.5


def ngram_mode(setting: str | None, table_bytes: int, available: int | None = None) -> str:
    """The n-gram table mode (preload, mapped or stream) of setting (one of NGRAM_MODES; None: auto) for a table of
    table_bytes, with available bytes of host memory (default: MemAvailable now)."""
    setting = setting or "auto"
    if setting not in NGRAM_MODES:
        raise ValueError(f"the n-gram table mode must be one of {', '.join(NGRAM_MODES)}, not {setting}")
    if setting != "auto":
        return setting
    if available is None:
        available = available_host_bytes()
    return "preload" if table_bytes <= available * NGRAM_PRELOAD_SHARE else "mapped"


def host_table_bytes(path: str | Path) -> int:
    """Bytes of the tensors that stay in host memory (HOST_TABLE), from the headers of the checkpoint's files."""
    return _tensor_bytes(path, lambda name: HOST_TABLE in name)


def fp8_growth_of(sizes: dict[str, int]) -> int:
    """fp8_growth from the bytes of each tensor (name: bytes)."""
    suffix = "_scale_inv"
    return sum(sizes.get(name[: -len(suffix)], 0) - b for name, b in sizes.items() if name.endswith(suffix))


def expert_pool() -> int:
    """GPU slots per MoE layer and GPU for offloaded experts (the expert cache, seventy/model/moe.py), out of the GPU
    share of --expert-offload: SEVENTY_EXPERT_POOL, default 8."""
    return int(os.environ.get("SEVENTY_EXPERT_POOL", "8"))


def expert_host_share(cfg: ModelConfig, tp: int, offload: float) -> float:
    """The share of a MoE model's routed experts in host memory with --expert-offload offload: the offloaded ones
    and those that take turns in the GPU slots of the expert cache (expert_pool)."""
    t = cfg.text
    per_gpu = max(1, t.num_experts // tp) if t.is_moe else 1
    hosted = round(per_gpu * offload)
    if hosted == 0:
        return 0.0
    pool = max(0, min(expert_pool(), per_gpu - hosted - 1))
    return (hosted + pool) / per_gpu


def can_offload(cfg: ModelConfig, path: str | Path) -> bool:
    """Whether --expert-offload works for a checkpoint: the NVFP4 or GGUF routed experts of a mixture-of-experts
    model (GGUF: with the exact products, not --gguf-int8)."""
    from .config import is_gguf_folder

    if not cfg.text.is_moe:
        return False
    return is_gguf_folder(path) or cfg.quant.method in ("nvfp4", "modelopt")


def offload_split(path: str | Path, cfg: ModelConfig, tp: int, offload: float) -> tuple[int, int]:
    """(bytes on the GPUs of all ranks together, bytes of experts in host memory) with --expert-offload offload: the
    GPUs keep the checkpoint less the offloaded share of the routed experts, plus two prefill banks of one layer's
    host experts (moe.PrefillStage); host memory keeps the offloaded experts and copies of those that take turns in
    the GPU slots (expert_host_share). Tables that always stay in host memory (host_table_bytes) are not counted."""
    total = checkpoint_bytes(path)
    if offload <= 0 or not cfg.text.is_moe:
        return total, 0
    routed = routed_expert_bytes(path)
    host = int(routed * expert_host_share(cfg, tp, offload))
    return total - int(routed * offload) + 2 * host // max(1, cfg.text.num_layers), host


PROBE_VERSION = 2
"""The format of seventy.probe's measurement; the panel measures again when its stored one has another version."""


def probe_weights(probe: dict, offload: float = 0.0, vision: bool = True, mtp: bool = False,
                  mtp_experts: str = "model") -> tuple[int, int]:
    """(bytes of the weights on the GPU of rank 0, bytes of experts in host memory on all ranks) from a measurement
    of seventy.probe, with --expert-offload offload: each MoE layer keeps on the GPU the experts that are not
    offloaded (resident ones and expert_pool slots, moe.MoE), the FP32 row factors of all its experts (alpha), and
    the two prefill banks of one layer's host experts (moe.PrefillStage); host memory keeps the offloaded experts
    and the copies of those in the slots. vision and
    mtp: count the vision tower and the MTP layer (the probe measures both when the model has them); mtp_experts
    q2_0: the MTP layer with its experts in Q2_0 (--mtp-experts q2_0, GGUF models; the probe's mtp_q2_0). With the
    probe's per-layer scales (GGUF models), each layer's other tensors and experts scale from the measured layer of
    its kind."""
    n = probe.get("experts_per_rank") or 0
    hosted = round(n * offload) if n else 0
    pool = max(0, min(expert_pool(), n - hosted - 1)) if hosted else 0
    drafter = (probe.get("mtp_q2_0") or probe["mtp"]) if mtp_experts == "q2_0" else probe["mtp"]
    gpu = probe["base"] + (probe["vision"] if vision else 0) + (drafter if mtp else 0)
    bank = host = 0
    layers = probe.get("kinds") or [k for k, c in probe["count"].items() for _ in range(c)]
    for i, kind in enumerate(layers):
        stack, alpha = probe["experts"][kind], probe.get("alpha", {}).get(kind, 0)
        e = probe["expert_scale"][i] if "expert_scale" in probe else 1.0
        o = probe["other_scale"][i] if "other_scale" in probe else 1.0
        per = (stack - alpha) * e / n if n else 0.0
        gpu += int((probe["layer"][kind] - stack) * o + stack * e - per * hosted)
        host += int(per * (hosted + pool))
        bank = max(bank, int(per * (hosted + pool)))
    return gpu + 2 * bank, host * probe["tp"]


def routed_expert_bytes(path: str | Path) -> int:
    """Bytes of the routed experts of a MoE checkpoint (*.mlp.experts.*, also the MTP layer's), from the headers of
    its files: the part that --expert-offload can keep in host memory."""
    from .config import is_gguf_folder

    if is_gguf_folder(path):
        return _tensor_bytes(path, lambda name: ".mlp.experts." in name and not name.startswith("mtp."))
    return _tensor_bytes(path, lambda name: ".mlp.experts." in name)


def gguf_gpu_bytes(tensors) -> tuple[int, int]:
    """(GPU bytes, host bytes) of GGUF tensors (name, dims, type) as the engine keeps them: routed experts, the
    output head and the block-quantized projections in their blocks (as stored), the PLE table and a block-quantized
    embedding table in host memory, and the rest at FP16 (norms and F32, F16 or BF16 tensors). Without an output head
    (tied embeddings) the head is a second copy of the embedding table."""
    from .gguf import BLOCKS

    gpu = host = 0
    names = set()
    for name, dims, kind in tensors:
        names.add(name)
        values = 1
        for d in dims:
            values *= d
        per, size = BLOCKS.get(kind, (1, 2))
        stored = values // per * size
        blocked_table = (name == "token_embd.weight" and kind not in ("F32", "F16", "BF16") and dims[0] % 8 == 0
                         and dims[0] <= 8192)
        if name.startswith("per_layer_token_embd") or blocked_table:
            host += stored
        elif "_exps" in name or (kind not in ("F32", "F16", "BF16") and len(dims) == 2):
            gpu += stored
        else:
            gpu += 2 * values
    if "output.weight" not in names:
        for n, d, kind in tensors:
            if n == "token_embd.weight":
                per, size = BLOCKS.get(kind, (1, 2))
                gpu += d[0] * d[1] // per * size
    return gpu, host


def fp8_growth(path: str | Path) -> int:
    """Bytes that the GPUs hold beyond the files for the block-scaled FP8 weights of a checkpoint (the weights with a
    weight_scale_inv tensor): the engine keeps these weights in FP16, at two bytes a value, and not their scales."""
    sizes: dict[str, int] = {}
    for f in _shard_files(Path(path)):
        try:
            st = f.stat()
            sizes.update(_shard_sizes(str(f), st.st_size, st.st_mtime_ns))
        except (OSError, ValueError):
            continue
    return fp8_growth_of(sizes)


def checkpoint_bytes(path: str | Path) -> int:
    """Total size of a checkpoint's safetensors files (the files of its index, which may be in a subfolder), less
    the tensors that stay in host memory (host_table_bytes), plus the growth of block-scaled FP8 weights to FP16
    (fp8_growth). A GGUF folder: what gguf_gpu_bytes counts on the GPUs for its model files (not a separate MTP
    file)."""
    files = _shard_files(Path(path))
    if not files and any(Path(path).glob("*.gguf")):
        from .gguf import header, model_files, vision_file

        main, _ = model_files(path)
        vision = vision_file(path)
        tensors = [(n, dims, kind) for f in main for n, dims, kind, _ in header(f).tensors]
        tensors += [(f"model.visual.{n}", dims, kind) for n, dims, kind, _ in header(vision).tensors] if vision else []
        return gguf_gpu_bytes(tensors)[0]
    total = sum(f.stat().st_size for f in files if f.is_file())
    return total - host_table_bytes(path) + fp8_growth(path) if total else total


def tied_head_bytes(cfg: ModelConfig, tp: int = 1) -> int:
    """Bytes on one rank of the output head that the checkpoint files do not hold. With tied embeddings
    (tie_word_embeddings), the files store the embedding once, and the engine keeps the head as its own FP16 copy of
    the rank's vocab rows: about 1.2 GiB for a 2560-wide model with a 248K vocabulary on one GPU."""
    t = cfg.text
    if not t.tie_word_embeddings:
        return 0
    v0, v1 = balanced(t.vocab_size, tp, 0, VOCAB_ALIGN)
    return (v1 - v0) * t.hidden_size * 2


def kv_shortage(free: int, state: int, streams: int, entries: int) -> str:
    """Why the engine cannot start: free is what one rank has after the weights, the drafter, the other memory in
    use and the activation reserve; state is what the state slots of the streams and the prefix-cache entries take
    from it. The message names the options that free memory."""
    gib = 2**30
    if free <= 0:
        why = (f"the weights and the activation reserve take {-free / gib:.1f} GiB more than the budget of the "
               f"smallest GPU (--gpu-memory-utilization)")
    else:
        why = (f"{free / gib:.1f} GiB is left after the weights and the activation reserve, and the state of "
               f"{streams} streams and {entries} prefix-cache entries takes {state / gib:.1f} GiB of it")
    return (f"not enough GPU memory for the KV cache: {why}. Use fewer streams (--max-num-seqs), no prefix cache "
            f"(--no-prefix-cache), more GPUs (--gpus), or for a mixture-of-experts model a part of the experts in "
            f"host memory (--expert-offload)")


@dataclass(frozen=True)
class Plan:
    """What one rank holds and how many KV tokens fit."""

    used: int
    reserve: int
    state: int
    kv_per_block: int
    blocks: int
    block_size: int

    @property
    def kv_tokens(self) -> int:
        return self.blocks * self.block_size


def plan(cfg: ModelConfig, gpu_bytes: int, used: int, tp: int, slots: int, block_size: int = 16,
         kv_dtype: str = "int8", utilization: float = 1.0, reserve: int | None = None,
         drafter: DrafterShape | None = None, max_model_len: int | None = None, extra_layers: int = 0) -> Plan:
    """The KV blocks left on the tightest rank, as the engine computes them. gpu_bytes: the memory CUDA reports;
    used: what is in use after loading (weights, drafter, other); slots: state slots including prefix-cache
    entries (the scratch slot is added here); reserve: the activation reserve that the engine measures (None:
    activation_estimate with the default settings); extra_layers: attention layers in the KV cache besides the
    model's (1 for the MTP drafter)."""
    if reserve is None:
        reserve = activation_estimate(cfg, tp, dflash2=drafter is not None)
    per_slot = state_bytes_per_slot(cfg, tp) + (drafter_bytes_per_slot(drafter, tp) if drafter else 0)
    state = (slots + 1) * per_slot
    per_block = kv_bytes_per_block(cfg, block_size, kv_dtype, tp, extra_layers, kv_split(cfg, tp, block_size))
    free = int(gpu_bytes * utilization) - used - reserve - state
    blocks = max(0, free // per_block)
    if max_model_len:
        blocks = min(blocks, -(-max_model_len // block_size) * slots)
    return Plan(used, reserve, state, per_block, blocks, block_size)

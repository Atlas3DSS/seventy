"""What a start would give: memory per GPU and the KV cache size, before the engine starts. No PyTorch.

The memory CUDA reports per GPU, the weights, the drafter and the other memory in use after loading come from what
an earlier start with the same model, drafter, GPU count, GPU memory size and KV format measured (profiles.json in
the panel home, written when the engine is ready). Without one: the checkpoint sizes divided over the GPUs, and fixed
guesses for the CUDA context and communication buffers. The rest is seventy.memory, the model the engine itself uses.
The MTP drafter (draft_model "mtp") is part of the model's checkpoint and adds one attention layer to the KV cache.
GPUs with different memory sizes can run one engine: every GPU gets the KV cache of the smallest GPU, and the plan
shows that GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import memory
from ..config import UnsupportedModel, has_mtp, kernel_problems, load_config
from .hardware import Inventory, gpu_set_problems, nvlink_full
from .supervisor import Settings

CUDA_HIDDEN = 288 << 20
OVERHEAD_GUESS = {1: 640 << 20}
OVERHEAD_GUESS_TP = 1 << 30


def gpu_memory(inv: Inventory, ids: list[int]) -> int:
    """The memory size (NVML) of the smallest GPU in ids: the GPU that sets the KV cache size."""
    known = {g.id: g for g in inv.gpus}
    return min(known[i].memory_total for i in ids)


def profile_key(s: Settings, gpu_bytes: int) -> str:
    draft = s.draft_model if s.draft_model in (None, "", "mtp") else str(Path(s.draft_model).resolve())
    key = [str(Path(s.model).resolve()), draft or None, len(s.gpus), s.kv_cache_dtype, gpu_bytes]
    if not s.vision:
        key.append("no vision")
    if s.expert_offload > 0:
        key += ["expert offload", round(s.expert_offload, 3)]
    return json.dumps(key)


class Profiles:
    def __init__(self, home: Path):
        self.path = Path(home) / "profiles.json"

    def load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def get(self, s: Settings, gpu_bytes: int) -> dict | None:
        """What a start of s measured on GPUs whose smallest has gpu_bytes of memory (NVML)."""
        return self.load().get(profile_key(s, gpu_bytes))

    def put(self, s: Settings, gpu_bytes: int, measured: dict) -> None:
        data = self.load()
        data[profile_key(s, gpu_bytes)] = measured
        self.path.write_text(json.dumps(data, indent=1))


def reserve_settings(s: Settings) -> list:
    """The settings that the activation reserve depends on (besides those of the profile key)."""
    return [s.prefill_budget, s.max_image_pixels, s.vision, s.cuda_graphs, s.max_num_seqs]


def reserve_for(s: Settings, cfg, tp: int, drafter, measured: dict | None) -> int:
    """The memory the engine keeps free on each GPU: what the last start with the same settings measured, else the
    estimate of memory.activation_estimate (the engine measures it again when it starts)."""
    if measured and measured.get("reserve") and measured.get("reserve_for") == reserve_settings(s):
        return int(measured["reserve"])
    return memory.activation_estimate(cfg, tp, s.prefill_budget, s.max_image_pixels, s.vision,
                                      dflash2=drafter is not None, graphs=s.cuda_graphs)


def plan(s: Settings, inv: Inventory, profiles: Profiles | None = None) -> dict:
    errors, warnings = list(gpu_set_problems(inv, s.gpus)), []
    tp = max(1, len(s.gpus))
    out: dict = {"ok": False, "errors": errors, "warnings": warnings, "tp": tp}
    try:
        cfg = load_config(s.model)
    except (OSError, ValueError) as e:
        reasons = e.reasons if isinstance(e, UnsupportedModel) else [str(e)]
        errors.extend(reasons)
        return out
    errors.extend(kernel_problems(cfg))
    t = cfg.text
    drafter = None
    mtp = s.draft_model == "mtp"
    if mtp and not has_mtp(s.model):
        errors.append("the model has no MTP layer; choose a DFlash2 drafter or none")
    if mtp and not 1 <= s.mtp_tokens <= 7:
        errors.append("the MTP drafter drafts 1 to 7 tokens per step")
    if s.draft_model and not mtp:
        errors.extend(memory.drafter_problems(cfg, s.draft_model))
        try:
            drafter = memory.DrafterShape.from_checkpoint(s.draft_model)
        except (OSError, ValueError, KeyError) as e:
            errors.append(f"the drafter cannot be read: {e}")
    errors.extend(memory.split_problems(cfg, tp, drafter))
    if s.kv_cache_dtype not in memory.KV_DTYPES:
        errors.append(f"KV cache format must be one of {', '.join(memory.KV_DTYPES)}")
    max_len = s.max_model_len or t.max_context
    if max_len > t.max_context:
        errors.append(f"the model allows at most {t.max_context} tokens of context")
    offload = s.expert_offload
    if offload and not memory.can_offload(cfg, s.model):
        errors.append("only the NVFP4 routed experts of a mixture-of-experts model can stay in host memory; set "
                      "Experts in host memory to 0")
    if not 0 <= offload <= 0.95:
        errors.append("Experts in host memory is a share from 0 to 95 %")
    if errors:
        return out
    known = {g.id: g for g in inv.gpus}
    nvml_bytes = gpu_memory(inv, s.gpus)
    measured = profiles.get(s, nvml_bytes) if profiles else None
    reserve = reserve_for(s, cfg, tp, drafter, measured)
    if measured and "overhead" in measured:
        gpu_bytes = int(measured.get("gpu_total", nvml_bytes - CUDA_HIDDEN))
        weights = int(measured["weights"]) + int(measured.get("drafter", 0))
        overhead = int(measured["overhead"])
        graphs = int(measured.get("graphs", 0))
    else:
        measured = None
        gpu_bytes = nvml_bytes - CUDA_HIDDEN
        gpu_total, _ = memory.offload_split(s.model, cfg, tp, offload)
        weights = gpu_total // tp + memory.tied_head_bytes(cfg, tp)
        if not s.vision:
            weights -= memory.vision_bytes(s.model) // tp
        if s.draft_model and not mtp:
            weights += memory.checkpoint_bytes(s.draft_model) // tp
        overhead = OVERHEAD_GUESS.get(tp, OVERHEAD_GUESS_TP)
        graphs = None
    slots = s.max_num_seqs + memory.prefix_entries(s.max_num_seqs, s.prefix_cache)
    p = memory.plan(cfg, gpu_bytes, weights + overhead, tp, slots, 16, s.kv_cache_dtype, s.gpu_memory_utilization,
                    reserve, drafter, max_len, int(mtp))
    out.update({
        "ok": p.blocks * 16 >= min(max_len, 1024),
        "measured": bool(measured),
        "gpu_bytes": gpu_bytes,
        "budget": int(gpu_bytes * s.gpu_memory_utilization),
        "weights": weights,
        "overhead": overhead,
        "graphs": graphs,
        "reserve": reserve,
        "reserve_measured": bool(measured and measured.get("reserve_for") == reserve_settings(s)),
        "state": p.state,
        "kv": p.blocks * p.kv_per_block,
        "kv_tokens": p.kv_tokens,
        "max_model_len": max_len,
        "nvlink_full": nvlink_full(inv, s.gpus) if tp > 1 else None,
    })
    table = memory.host_table_bytes(s.model)
    _, host_experts = memory.offload_split(s.model, cfg, tp, offload)
    out.update({"host_table": table, "host_experts": host_experts, "ram_available": inv.ram_available})
    if inv.ram_available and table + host_experts > inv.ram_available - (4 << 30):
        errors.append(f"host memory: the n-gram tables and the experts in host memory need "
                      f"{(table + host_experts) / 2**30:.1f} GiB, but {inv.ram_available / 2**30:.1f} GiB is free; "
                      f"keep fewer experts in host memory")
    if not out["ok"]:
        errors.append("the GPUs have no room left for a KV cache with these settings; use fewer streams, no "
                      "prefix cache, or more GPUs")
    elif p.kv_tokens < max_len:
        warnings.append(f"the KV cache holds {p.kv_tokens:,} tokens, less than one request at the maximum context "
                        f"({max_len:,}); long requests will wait or be cut")
    elif p.kv_tokens < max_len * s.max_num_seqs:
        warnings.append(f"{s.max_num_seqs} streams at full context need {max_len * s.max_num_seqs:,} tokens; the KV cache "
                        f"holds {p.kv_tokens:,}, so long requests share it (the newest may wait)")
    sizes = sorted({known[i].memory_total for i in s.gpus})
    if len(sizes) > 1:
        listed = " and ".join(f"{b / 2**30:.0f} GiB" for b in sizes)
        warnings.append(f"the GPUs have different memory sizes ({listed}); every GPU gets the KV cache of the smallest "
                        f"one, so the larger GPUs keep memory unused (this plan shows the smallest GPU)")
    if tp > 1 and not out["nvlink_full"]:
        warnings.append("not every GPU pair has NVLink; tensor parallel will be slower")
    if inv.ram_available and inv.ram_available < 16 << 30:
        warnings.append(f"only {inv.ram_available / 2**30:.0f} GiB of RAM is available; loading may be slow")
    return out

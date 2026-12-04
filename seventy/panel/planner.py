"""What a start would give: memory per GPU and the KV cache size, before the engine starts. No PyTorch.

The memory CUDA reports per GPU, the weights, the drafter and the other memory in use after loading come from what
an earlier start with the same model, drafter, GPU count, GPU memory size and KV format measured (profiles.json in
the panel home, written when the engine is ready). Without one, the weights come from a probe (seventy.probe: the
engine's loader builds one layer of each kind on one GPU, probes.json), scaled to the model and the share of experts
in host memory by memory.probe_weights; until the probe has run, from the checkpoint sizes divided over the GPUs.
The CUDA context and communication buffers are fixed guesses until a start measures them. The rest is
seventy.memory, the model the engine itself uses.
The MTP drafter (draft_model "mtp") is part of the model's checkpoint and adds one attention layer to the KV cache.
GPUs with different memory sizes can run one engine: every GPU gets the KV cache of the smallest GPU, and the plan
shows that GPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from .. import memory
from ..config import UnsupportedModel, has_mtp, kernel_problems, load_config
from .hardware import Inventory, gpu_set_problems, nvlink_full
from .supervisor import Settings

CUDA_HIDDEN = 288 << 20
OVERHEAD_GUESS = {1: 640 << 20}
OVERHEAD_GUESS_TP = 1280 << 20
"""The memory outside the weights after loading (CUDA context, NCCL and peer-to-peer buffers, libraries) before a
start measures it: the largest that starts on 4 V100s measured (0.82 to 1.25 GiB), so that a first plan does not
promise memory the engine will not have."""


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
    if s.yarn_factor and s.yarn_factor > 1:
        key += ["yarn", s.yarn_factor]
    if s.loop_adapter and s.loop_passes > 1:
        key += ["loop", s.loop_passes]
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


class Probes:
    """Measurements of seventy.probe, one per model folder and GPU count, in probes.json of the panel home. run()
    measures in the background, in a process of its own on one GPU (it takes a few seconds to a minute and up to a few
    GiB of that GPU's memory, which the process gives back when it ends)."""

    def __init__(self, home: Path):
        self.path = Path(home) / "probes.json"
        self.running: set[str] = set()
        self.failed: dict[str, str] = {}
        self.lock = threading.Lock()

    @staticmethod
    def key(model: str, tp: int) -> str:
        return json.dumps([str(Path(model).resolve()), tp])

    def load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def get(self, model: str, tp: int) -> dict | None:
        """The stored measurement of model on tp GPUs in the current format (memory.PROBE_VERSION), else None."""
        got = self.load().get(self.key(model, tp))
        return got if got and got.get("version") == memory.PROBE_VERSION else None

    def status(self, model: str, tp: int) -> str:
        """"measured", "running", "failed: why" or "none"."""
        k = self.key(model, tp)
        if k in self.running:
            return "running"
        if k in self.failed:
            return "failed: " + self.failed[k]
        return "measured" if self.get(model, tp) else "none"

    def run(self, model: str, tp: int, gpu: int) -> None:
        """Start a probe of model for tp GPUs on GPU gpu, unless one has run, runs or failed."""
        k = self.key(model, tp)
        with self.lock:
            if k in self.running or k in self.failed or self.get(model, tp):
                return
            self.running.add(k)
        threading.Thread(target=self._run, args=(model, tp, gpu, k), daemon=True, name="probe").start()

    def _run(self, model: str, tp: int, gpu: int, k: str) -> None:
        env = {n: v for n, v in os.environ.items()
               if n not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES")}
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                   PYTHONPATH=str(Path(memory.__file__).resolve().parent.parent))
        try:
            r = subprocess.run([sys.executable, "-m", "seventy.probe", model, str(tp), "--mtp"], env=env,
                               capture_output=True, text=True, timeout=900)
            lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            if r.returncode or not lines:
                tail = (r.stderr.strip().splitlines() or ["no output"])[-1]
                raise RuntimeError(tail[:300])
            result = json.loads(lines[-1])
            with self.lock:
                data = self.load()
                data[k] = result
                self.path.write_text(json.dumps(data, indent=1))
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            self.failed[k] = str(e)
        finally:
            self.running.discard(k)


def reserve_settings(s: Settings) -> list:
    """The settings that the activation reserve depends on (besides those of the profile key)."""
    return [s.prefill_budget, s.max_image_pixels, s.vision, s.cuda_graphs, s.max_num_seqs, s.activation_reserve]


def reserve_for(s: Settings, cfg, tp: int, drafter, measured: dict | None) -> int:
    """The memory the engine keeps free on each GPU: what the last start with the same settings measured, else the
    estimate of memory.activation_estimate (the engine measures it again when it starts); a reserve set by hand is
    used as it is."""
    if s.activation_reserve is not None:
        return int(s.activation_reserve * 2**30)
    if measured and measured.get("reserve") and measured.get("reserve_for") == reserve_settings(s):
        return int(measured["reserve"])
    return memory.activation_estimate(cfg, tp, s.prefill_budget, s.max_image_pixels, s.vision,
                                      dflash2=drafter is not None, graphs=s.cuda_graphs)


def plan(s: Settings, inv: Inventory, profiles: Profiles | None = None, probes: Probes | None = None) -> dict:
    errors, warnings = list(gpu_set_problems(inv, s.gpus)), []
    tp = max(1, len(s.gpus))
    out: dict = {"ok": False, "errors": errors, "warnings": warnings, "tp": tp}
    if s.yarn_factor is not None and not 1 <= s.yarn_factor <= 8:
        errors.append("the YaRN factor is from 1 (off) to 8")
        return out
    loop = (s.loop_adapter, s.loop_passes) if s.loop_adapter and s.loop_passes > 1 else None
    try:
        cfg = load_config(s.model, yarn_factor=s.yarn_factor if s.yarn_factor and s.yarn_factor > 1 else None,
                          loop=loop)
    except (OSError, ValueError, KeyError) as e:
        reasons = e.reasons if isinstance(e, UnsupportedModel) else [str(e)]
        errors.extend(reasons)
        return out
    errors.extend(kernel_problems(cfg))
    t = cfg.text
    drafter = None
    mtp = s.draft_model == "mtp"
    if mtp and not has_mtp(s.model):
        errors.append("the model has no MTP layer; choose a DFlash2 drafter or none")
    if mtp and s.mtp_tokens is not None and not 1 <= s.mtp_tokens <= 7:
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
    if s.ngram_table not in memory.NGRAM_MODES:
        errors.append(f"the n-gram table mode must be one of {', '.join(memory.NGRAM_MODES)}")
    max_len = s.max_model_len or t.max_context
    if max_len > t.max_context:
        errors.append(f"the model allows at most {t.max_context} tokens of context")
    offload = s.expert_offload
    if offload and not memory.can_offload(cfg, s.model):
        errors.append("only the NVFP4 or GGUF routed experts of a mixture-of-experts model can stay in host memory; "
                      "set Experts in host memory to 0")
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
        probe = probes.get(s.model, tp) if probes else None
        if probe:
            weights, host_experts = memory.probe_weights(probe, offload, s.vision, mtp, s.mtp_experts)
        else:
            gpu_total, host_experts = memory.offload_split(s.model, cfg, tp, offload)
            weights = gpu_total // tp + memory.tied_head_bytes(cfg, tp)
            if not s.vision:
                weights -= memory.vision_bytes(s.model) // tp
        if s.draft_model and not mtp:
            weights += memory.checkpoint_bytes(s.draft_model) // tp
        weights += memory.loop_adapter_bytes(cfg)
        overhead = OVERHEAD_GUESS.get(tp, OVERHEAD_GUESS_TP)
        graphs = None
    per_slot = memory.state_bytes_per_slot(cfg, tp) + (memory.drafter_bytes_per_slot(drafter, tp) if drafter else 0)
    room = int(gpu_bytes * s.gpu_memory_utilization) - weights - overhead - reserve
    slots = s.max_num_seqs + memory.prefix_entries(s.max_num_seqs, s.prefix_cache, s.cache_entries, room, per_slot,
                                                   s.host_cache_gib != 0)
    p = memory.plan(cfg, gpu_bytes, weights + overhead, tp, slots, 16, s.kv_cache_dtype, s.gpu_memory_utilization,
                    reserve, drafter, max_len, int(mtp))
    out.update({
        "ok": p.blocks * 16 >= min(max_len, 1024),
        "measured": bool(measured),
        "weights_source": "start" if measured else ("probe" if probes and probes.get(s.model, tp) else "estimate"),
        "probe": probes.status(s.model, tp) if probes else "none",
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
    if measured or not (probes and probes.get(s.model, tp)):
        _, host_experts = memory.offload_split(s.model, cfg, tp, offload)
    host_cache = 0
    if s.prefix_cache and s.host_cache_gib is None and inv.ram_available:
        host_cache = int(max(0, inv.ram_available - table - host_experts) * memory.HOST_CACHE_SHARE)
    elif s.prefix_cache and s.host_cache_gib:
        host_cache = int(s.host_cache_gib * 2**30)
    mode = memory.ngram_mode(s.ngram_table, table, inv.ram_available or None) if table else None
    if mode not in (None, "preload"):
        table = 0
    out.update({"host_table": table, "host_experts": host_experts, "host_cache": host_cache,
                "ram_available": inv.ram_available, "ngram_mode": mode})
    if inv.ram_available and table + host_experts > inv.ram_available - (4 << 30):
        errors.append(f"host memory: the n-gram tables and the experts in host memory need "
                      f"{(table + host_experts) / 2**30:.1f} GiB, but {inv.ram_available / 2**30:.1f} GiB is free; "
                      f"keep fewer experts in host memory, or read the n-gram table from its file")
    elif inv.ram_available and table + host_experts + host_cache > inv.ram_available - (4 << 30):
        errors.append(f"host memory: the prefix cache in host memory ({host_cache / 2**30:.1f} GiB) and the rest "
                      f"need more than the {inv.ram_available / 2**30:.1f} GiB that is free; give it less")
    if not out["ok"]:
        more = ", more experts in host memory" if memory.can_offload(cfg, s.model) else ""
        errors.append(f"the GPUs have no room left for a KV cache with these settings; use fewer streams, fewer "
                      f"prompt tokens per step, no prefix cache{more}, or more GPUs")
    elif p.kv_tokens < max_len:
        warnings.append(f"the KV cache holds {p.kv_tokens:,} tokens, less than one request at the maximum context "
                        f"({max_len:,}); long requests will wait or be cut")
    elif p.kv_tokens < max_len * s.max_num_seqs:
        warnings.append(f"{s.max_num_seqs} streams at full context need {max_len * s.max_num_seqs:,} tokens; the KV "
                        f"cache holds {p.kv_tokens:,}, so long requests share it (the newest may wait)")
    if s.activation_reserve is not None:
        need = memory.activation_estimate(cfg, tp, s.prefill_budget, s.max_image_pixels, s.vision,
                                          dflash2=drafter is not None, graphs=s.cuda_graphs)
        if reserve < need:
            warnings.append(f"the activation reserve set by hand ({reserve / 2**30:.2f} GiB) is less than the "
                            f"{need / 2**30:.2f} GiB that these settings need by estimate; a full prompt step or "
                            f"the largest image can run out of GPU memory and stop the engine")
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

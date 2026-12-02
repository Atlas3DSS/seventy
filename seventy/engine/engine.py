"""The engine: requests in, tokens out. Rank 0 of tensor parallel runs here and drives the other ranks' worker
processes.

Images: a request's images (seventy.multimodal.PromptImages) are encoded by the vision tower on every rank just
before the first prefill chunk that reaches their tokens, and released once prefill has passed them."""

from __future__ import annotations

import faulthandler
import gc
import itertools
import os
import pickle
import signal
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

from .. import memory, upload
from ..config import load_config
from ..parallel import Parallel
from . import distributed
from .cache import ModelCache
from .runner import ModelRunner
from .sampling import RowState, SamplingParams, TokenLogprobs, logprobs_of, sample
from .scheduler import Plan, Request, Scheduler, Status, Work


@dataclass
class EngineConfig:
    model: str
    device: str = "cuda"
    max_num_seqs: int = 8
    max_model_len: int = 262144
    block_size: int = 16
    gpu_memory_utilization: float = 1.0
    prefill_budget: int = 8192
    kv_dtype: str = "int8"
    activation_reserve_gib: float | None = None
    tensor_parallel: int = 1
    cuda_graphs: bool = True
    prefix_cache: bool = True
    cache_entries: int = 0
    draft_model: str | None = None
    mtp_tokens: int | None = None
    yarn_factor: float | None = None
    expert_offload: float = 0.0
    expert_profile: str | None = None
    vision: bool = True
    max_image_pixels: int | None = None


@dataclass
class RequestOutput:
    id: str
    new_tokens: list[int]
    finished: bool
    finish_reason: str | None
    new_logprobs: list[TokenLogprobs] = field(default_factory=list)
    prompt_logprobs: list[TokenLogprobs | None] | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0


def display_name(path: str | Path) -> str:
    """owner/name for a Hugging Face cache snapshot folder, else the folder name."""
    for part in Path(path).parts:
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/")
    return Path(path).name


def _stage(name: str, detail: str = "") -> None:
    """A startup progress line for the control panel (see seventy.panel.supervisor)."""
    print(f"seventy-stage: {name} {detail}".rstrip(), flush=True)


def _gpu_label(index: int) -> str:
    """The GPU id as the user gave it in --gpus (CUDA_VISIBLE_DEVICES), for the CUDA device index."""
    ids = [s.strip() for s in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if s.strip()]
    return ids[index] if index < len(ids) else str(index)


def _check_gpus(devices: list[int]) -> None:
    """Stop on GPUs other than the V100 (compute capability 7.0), as the control panel does: the kernel library
    holds sm_70 code only, and seventy is tested only on V100 GPUs."""
    for i in devices:
        p = torch.cuda.get_device_properties(i)
        if (p.major, p.minor) != (7, 0):
            raise RuntimeError(f"GPU {_gpu_label(i)} ({p.name}) has compute capability {p.major}.{p.minor}; seventy "
                               f"runs only on V100 GPUs (compute capability 7.0)")


def make_drafter(spec: str, model_path: str, model, device, dtype, par):
    """The drafter of a draft spec: "mtp:K" (the model's own MTP layer, K tokens) or a DFlash2 checkpoint folder."""
    if spec.startswith("mtp:"):
        if getattr(model.cfg, "exp", None) is not None:
            from ..model.mtp_exp import ExpMtpDrafter

            return ExpMtpDrafter(model_path, model, device, dtype, par=par, tokens=int(spec[4:]))
        from ..model.mtp import MtpDrafter

        return MtpDrafter(model_path, model, device, dtype, par=par, tokens=int(spec[4:]))
    from ..model.dflash2 import Drafter

    return Drafter(spec, model, device, dtype, par=par)


def _available_host_memory() -> int:
    """MemAvailable of /proc/meminfo in bytes (0 when unknown)."""
    try:
        fields = dict(row.split(":", 1) for row in Path("/proc/meminfo").read_text().splitlines() if ":" in row)
        return int(fields["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return 0


def _check_weights_fit(config: EngineConfig, devices: list[int], cfg) -> None:
    """Stop before loading when the checkpoint files divided over the GPUs are larger than the smallest GPU: the
    load would end in a CUDA out-of-memory error. The weights take about the size of the checkpoint files, less the
    experts kept in host memory (--expert-offload), plus the copy of the output head of a model with tied
    embeddings. With offload, host memory holds the offloaded experts and the ones that take turns in the GPU slots
    (memory.expert_host_share), and each GPU keeps two banks of its host experts for prefill (moe.PrefillStage)."""
    offload = getattr(config, "expert_offload", 0.0)
    if not 0.0 <= offload <= 1.0:
        raise RuntimeError(f"--expert-offload is a share of the experts from 0 to 1, not {offload}")
    need, host = memory.offload_split(config.model, cfg, len(devices), offload)
    if not getattr(config, "vision", True):
        need -= memory.vision_bytes(config.model)
    if offload > 0:
        table = memory.host_table_bytes(config.model)
        free = _available_host_memory()
        if free and host + table > free:
            raise RuntimeError(f"--expert-offload {offload} keeps about {host / 2**30:.1f} GiB of "
                               f"experts in host memory (and the model's n-gram tables take {table / 2**30:.1f} GiB), "
                               f"but {free / 2**30:.1f} GiB is available; use a smaller share")
    if config.draft_model and config.draft_model != "mtp":
        need += memory.checkpoint_bytes(config.draft_model)
    per_gpu = need // len(devices) + memory.tied_head_bytes(cfg, len(devices))
    total = min(torch.cuda.get_device_properties(i).total_memory for i in devices)
    if per_gpu > total:
        dflash2 = config.draft_model and config.draft_model != "mtp"
        what = "the model and the drafter need" if dflash2 else "the model needs"
        raise RuntimeError(f"{what} about {per_gpu / 2**30:.1f} GiB per GPU on {len(devices)} GPU(s), but the "
                           f"smallest GPU has {total / 2**30:.1f} GiB; use more GPUs (--gpus)")


def default_mtp_tokens(model: str) -> int:
    """Drafts per step of the MTP drafter when --mtp-tokens is not given: 5 for Qwen4-Exp models (Flash-Next: on
    the Coder IQ1_M, 6% more decode speed on repetitive output than 4 and the same on open-ended output), else 4."""
    try:
        return 5 if load_config(Path(model)).text.exp is not None else 4
    except Exception:
        return 4


class Engine:
    @staticmethod
    def _draft_spec(config: EngineConfig) -> str | None:
        """What the ranks build the drafter from: "mtp:K" for the model's MTP layer, else the drafter folder."""
        if config.draft_model == "mtp":
            return f"mtp:{config.mtp_tokens or default_mtp_tokens(config.model)}"
        return config.draft_model

    def __init__(self, config: EngineConfig):
        self.config = config
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        tp = config.tensor_parallel
        distributed.share_cpus(tp)
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0 if tp > 1 else torch.cuda.current_device())
        path = Path(config.model)
        self.model_config = load_config(path, yarn_factor=config.yarn_factor)
        if self.device.type == "cuda":
            devices = [self.device.index] if tp == 1 else list(range(tp))
            _check_gpus(devices)
            _check_weights_fit(config, devices, self.model_config)
        if self.device.type == "cuda" and tp > 1 and not distributed.peer_access(tp):
            print("seventy: not every pair of these GPUs has peer-to-peer access (NVLink or PCIe P2P); every "
                  "all-reduce uses NCCL, which is slower", flush=True)
        torch.cuda.set_device(self.device)
        kv_dtype = torch.int8 if config.kv_dtype == "int8" else torch.float16
        self.workers, peers = [], []
        self._store = distributed.master_store(tp) if tp > 1 else None
        port = self._store.port if self._store is not None else 0
        if tp > 1:
            _stage("workers", f"starting {tp - 1} tensor-parallel worker processes")
            ctx = mp.get_context("spawn")
            for rank in range(1, tp):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker_entry, daemon=True,
                                args=(rank, tp, port, "nccl", f"cuda:{rank}", str(path), "float16",
                                      config.gpu_memory_utilization, child, None, self._draft_spec(config),
                                      config.yarn_factor, config.expert_offload, config.expert_profile,
                                      config.vision))
                p.start()
                child.close()
                self.workers.append(p)
                peers.append(parent)
            distributed.init(0, tp, port, "nccl", self._store)
        if self.device.type == "cuda":
            distributed.bind_numa(self.device, tp)
        from .worker import load_shard

        _stage("weights", f"loading {display_name(path)} on {tp} GPU(s)")
        _, self.model = load_shard(str(path), 0, tp, self.device, torch.float16, yarn_factor=config.yarn_factor,
                                   expert_offload=config.expert_offload, expert_profile=config.expert_profile,
                                   vision=config.vision)
        torch.cuda.synchronize()
        weights = torch.cuda.memory_allocated(self.device)
        self.drafter = None
        if config.draft_model:
            _stage("drafter", "loading the MTP layer" if config.draft_model == "mtp"
                   else f"loading {display_name(config.draft_model)}")
            self.drafter = make_drafter(self._draft_spec(config), str(path), self.model, self.device, torch.float16,
                                        self.model.par)
        torch.cuda.synchronize()
        drafter_bytes = torch.cuda.memory_allocated(self.device) - weights
        upload.release()
        for conn, proc in zip(peers, self.workers):
            _expect(conn, "loaded", proc)
        self._peers = peers
        self._kv_dtype = kv_dtype
        if config.activation_reserve_gib is None:
            reserve, measured = self._measure_reserve()
        else:
            reserve, measured = int(config.activation_reserve_gib * 2**30), {}
        budgets = [distributed.memory_budget(self.device, config.gpu_memory_utilization, reserve)]
        for conn, proc in zip(peers, self.workers):
            conn.send(("budget", reserve))
            budgets.append(tuple(_expect(conn, "budget", proc)))
        budget_min, tightest_total = min(budgets)
        slots = config.max_num_seqs
        entries = memory.prefix_entries(config.max_num_seqs, config.prefix_cache, config.cache_entries)
        total_slots = slots + entries
        mtp = config.draft_model == "mtp"
        split = memory.kv_split(self.model_config, tp, config.block_size)
        per_block = memory.kv_bytes_per_block(self.model_config, config.block_size, config.kv_dtype, tp,
                                              extra_layers=int(mtp), split=split)
        ring = self.drafter.ring_bytes_per_slot() if self.drafter is not None else 0
        state = (total_slots + 1) * (memory.state_bytes_per_slot(self.model_config, tp, extra_layers=int(mtp)) + ring)
        num_blocks = (budget_min - state) // per_block
        need = -(-config.max_model_len // config.block_size)
        if num_blocks < min(need, 64):
            raise RuntimeError(memory.kv_shortage(budget_min, state, slots, entries))
        num_blocks = min(num_blocks, need * total_slots)
        _stage("cache", f"{num_blocks * config.block_size} KV tokens on each GPU")
        graphs = self._build(num_blocks, total_slots, entries, config.cuda_graphs)
        self.memory = {"gpu_total": tightest_total,
                       "weights": weights, "drafter": drafter_bytes, "kv": num_blocks * per_block, "state": state,
                       "graphs": graphs, "budget_min": budget_min, "reserve": reserve, **measured}
        if self.workers:
            import threading

            threading.Thread(target=self._watch_workers, daemon=True, name="worker-watch").start()

    def _build(self, num_blocks: int, total_slots: int, entries: int, graphs: bool) -> int:
        """The KV cache, state slots, runner, CUDA graphs and scheduler on every rank, for num_blocks blocks and
        total_slots slots (entries of them prefix-cache entries). The graphs have the buckets of the configured
        streams (max_num_seqs), also on a small cache. Returns the memory the graphs took on this GPU."""
        config, tp = self.config, self.config.tensor_parallel
        kv_name = "int8" if self._kv_dtype == torch.int8 else "float16"
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("init", num_blocks, config.block_size, total_slots, kv_name)))
        mtp = config.draft_model == "mtp"
        self.cache = ModelCache(self.model_config.text, num_blocks, config.block_size, total_slots, torch.float16,
                                self.device, par=Parallel(0, tp), kv_dtype=self._kv_dtype,
                                extra_attention_layers=(self.model_config.text.num_layers,) if mtp else (),
                                kv_split=memory.kv_split(self.model_config, tp, config.block_size))
        if self.drafter is not None:
            self.drafter.allocate(total_slots)
            self.cache.slot_peers.append(self.drafter)
        for conn, proc in zip(self._peers, self.workers):
            _expect(conn, "ok", proc)
        self.runner = ModelRunner(self.model, self.cache, self.device, self._peers, self.drafter)
        slots = config.max_num_seqs
        need = -(-config.max_model_len // config.block_size)
        before_graphs = torch.cuda.memory_reserved(self.device)
        if graphs:
            _stage("graphs", "capturing CUDA graphs")
        if graphs and self.drafter is not None:
            from .graphs import spec_buckets

            limit = max(1, min(slots, 64 // self.drafter.cfg.block))
            margin = self.drafter.table_margin(config.block_size) if self.runner.mtp else 0
            self.runner.capture_spec(need + margin, spec_buckets(limit))
        if graphs and self.drafter is None:
            from .graphs import BUCKETS

            buckets = tuple(b for b in BUCKETS if b <= max(1, slots))
            if slots not in buckets and slots <= 64:
                buckets += (slots,)
            self.runner.capture(need, buckets)
        torch.cuda.synchronize(self.device)
        graph_bytes = max(0, torch.cuda.memory_reserved(self.device) - before_graphs)
        self.scheduler = Scheduler(num_blocks, config.block_size, total_slots, config.max_model_len,
                                   prefill_budget=config.prefill_budget, max_running=min(slots, total_slots),
                                   cache_entries=entries)
        self.eos = tuple(self.model_config.text.eos_token_ids)
        self._ids = itertools.count()
        self.requests: dict[str, Request] = {}
        self.stats = {"steps": 0, "prompt_tokens": 0, "generated_tokens": 0, "preemptions": 0, "cache_hits": 0,
                      "cache_hit_tokens": 0, "verify_steps": 0, "drafted_tokens": 0, "accepted_tokens": 0,
                      "images": 0, "accepted_at": [0] * (self.drafter.cfg.block - 1 if self.drafter else 0)}
        return graph_bytes

    def _teardown(self) -> None:
        """Free what _build made, on every rank."""
        self.runner.graphs = None
        self.runner.spec_graphs = None
        if self.drafter is not None:
            self.drafter.release_slots()
        self.cache = self.runner = self.scheduler = None
        self.requests = {}
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("free",)))
        for conn, proc in zip(self._peers, self.workers):
            _expect(conn, "ok", proc)
        gc.collect()
        torch.cuda.empty_cache()

    def _peak_reset(self) -> None:
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("peak_reset",)))
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_base = torch.cuda.memory_allocated(self.device)

    def _peak(self) -> int:
        """The largest rise of allocated memory above the last _peak_reset on any rank."""
        torch.cuda.synchronize(self.device)
        peaks = [torch.cuda.max_memory_allocated(self.device) - self._peak_base]
        for conn, proc in zip(self._peers, self.workers):
            conn.send_bytes(pickle.dumps(("peak",)))
            peaks.append(_expect(conn, "peak", proc))
        return max(peaks)

    def _measure_reserve(self) -> tuple[int, dict]:
        """The memory each GPU keeps free for activations and CUDA graphs, measured as vLLM does with a profile
        run: on a small cache, one prompt step of the whole prefill budget through the real step (prompt_logprobs
        rows with logits for every token, the drafter), and the vision tower on two image sizes, extrapolated to the
        largest image the server takes (its activations grow with the pixels). The CUDA graphs of the configured
        buckets are captured once to measure them. Reserve = the larger of the vision peak and the image embeddings
        plus the prompt step, plus the graphs, plus a margin of a tenth (at least 512 MiB) for the allocator: after
        a few prompts, 400 MiB of free memory can be in pieces too small for one prompt step's tensors."""
        from .sampling import SamplingParams
        from .scheduler import PROMPT_LOGPROBS_CHUNK

        config = self.config
        _stage("memory", "measuring the activation memory")
        budget = config.prefill_budget
        blocks = -(-(budget + 64) // config.block_size) + 8
        graphs = self._build(blocks, 2, 0, config.cuda_graphs)
        vision, embeddings = self._vision_peak() if self.vision else (0, 0)
        first = min(PROMPT_LOGPROBS_CHUNK, budget)
        token = min(1000, self.model_config.text.vocab_size - 1)
        self._peak_reset()
        self.add_request([token] * first, SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True,
                                                         prompt_logprobs=1))
        if budget > first:
            self.add_request([token] * (budget - first), SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True))
        while self.has_work():
            self.step()
        prompt = self._peak()
        self._teardown()
        activations = max(vision, embeddings + prompt)
        margin = max(512 << 20, activations // 10)
        reserve = activations + graphs + margin
        gib = lambda b: f"{b / 2**30:.2f}"
        _stage("memory", f"keeping {gib(reserve)} GiB free on each GPU: prompt step {gib(prompt)} GiB, largest image "
                         f"{gib(vision)} GiB, CUDA graphs {gib(graphs)} GiB, margin {gib(margin)} GiB")
        return reserve, {"activations_prompt": prompt, "activations_vision": vision, "graphs_measured": graphs,
                         "margin": margin}

    def _vision_peak(self) -> tuple[int, int]:
        """(peak bytes of the vision tower for the largest image the server takes, bytes of its embeddings), from
        two measured sizes (32 and 64 merged patches a side, about 1 and 4 megapixels: below that, fixed costs bend
        the line; above, the peak grows with the pixels). A limit below 1 megapixel keeps the 1-megapixel peak."""
        from .. import multimodal

        settings = multimodal.ImageSettings.from_model(self.config.model)
        largest = max(self.config.max_image_pixels or settings.max_pixels, settings.factor ** 2)
        side = settings.factor
        points = []
        for n in (32, 64):
            pixels = np.zeros((n * side, n * side, 3), dtype=np.uint8)
            self._peak_reset()
            self.runner.encode("profile", pixels)
            kept = self.runner.images["profile"].numel() * self.runner.images["profile"].element_size()
            points.append(((n * side) ** 2, self._peak(), kept))
            self.runner.release(["profile"])
        (x1, y1, k1), (x2, y2, k2) = points
        slope = max(0.0, (y2 - y1) / (x2 - x1))
        peak = int(y1 + slope * max(0, largest - x1))
        embeddings = int(max(k1, k2 * largest / x2))
        return peak, embeddings

    def _watch_workers(self) -> None:
        """A dead tensor-parallel worker leaves rank 0 waiting in a collective forever: end the process instead,
        so whoever runs it (the API process, the panel) sees the failure."""
        import time

        while not getattr(self, "_closing", False):
            for p in self.workers:
                if not p.is_alive() and not getattr(self, "_closing", False):
                    print(f"seventy: tensor-parallel worker {p.name} exited with code {p.exitcode}; stopping",
                          flush=True)
                    os._exit(70)
            time.sleep(1.0)

    @property
    def kv_capacity_tokens(self) -> int:
        return self.cache.num_blocks * self.cache.block_size

    @property
    def vision(self) -> bool:
        return getattr(self.model, "vision", None) is not None

    def add_request(self, prompt: list[int], params: SamplingParams, request_id: str | None = None,
                    images=None) -> str:
        """images: seventy.multimodal.PromptImages of an expanded prompt, or None."""
        params.check()
        rid = request_id or f"req-{next(self._ids)}"
        if rid in self.requests:
            raise ValueError(f"request id {rid!r} is in use")
        prompt = list(prompt)
        if images is not None and images.images:
            if not self.vision:
                raise ValueError("this model has no vision tower; images are not supported")
            pads = {self.model_config.image_token_id, self.model_config.video_token_id}
            for off, n in images.spans:
                if off < 0 or off + n > len(prompt) or len(set(prompt[off : off + n])) != 1 or prompt[off] not in pads:
                    raise ValueError("image spans do not match the prompt's image and video tokens")
            if images.positions.shape != (3, len(prompt)):
                raise ValueError("image positions do not match the prompt")
        else:
            images = None
        gen = torch.Generator()
        gen.manual_seed(params.seed if params.seed is not None else torch.randint(0, 2**62, ()).item())
        r = Request(rid, prompt, params, generator=gen, images=images,
                    cache_key=images.cache_key(prompt) if images is not None else None)
        self.scheduler.add(r)
        self.requests[rid] = r
        return rid

    def abort(self, request_id: str) -> None:
        r = self.requests.get(request_id)
        self.scheduler.abort(request_id)
        if r is not None:
            self._release_images(r, everything=True)
        self.requests.pop(request_id, None)

    def _encode_images(self, work: list[Work]) -> None:
        for w in work:
            r = w.request
            for _, i, _, _ in r.image_rows(w.start, w.count):
                key = f"{r.id}/{i}"
                if key not in self.runner.images:
                    self.runner.encode(key, r.images.images[i].pixels)
                    self.stats["images"] += 1

    def _release_images(self, r: Request, everything: bool = False) -> None:
        if r.images is None:
            return
        keys = [f"{r.id}/{i}" for i, (off, n) in enumerate(r.images.spans)
                if (everything or r.status is Status.FINISHED or r.computed >= off + n)
                and f"{r.id}/{i}" in self.runner.images]
        self.runner.release(keys)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def _stop_reason(self, r: Request, token: int) -> str | None:
        p = r.params
        if len(r.output) >= p.min_tokens:
            if not p.ignore_eos and token in self.eos:
                return "stop"
            if token in p.stop_token_ids:
                return "stop"
        if len(r.output) >= p.max_tokens:
            return "length"
        if r.length >= self.config.max_model_len:
            return "length"
        return None

    def _sample(self, work: list[Work], logits: torch.Tensor, outputs: dict[str, RequestOutput]) -> None:
        rows, owners, row = [], [], 0
        for w in work:
            r = w.request
            n = w.count if w.logits == "all" else (1 if w.logits == "last" else 0)
            if w.logits == "all" and r.params.prompt_logprobs is not None:
                targets = r.token_range(w.start + 1, w.start + w.count + 1)
                k = len(targets)
                if k:
                    lps = logprobs_of(logits[row : row + k], torch.tensor(targets, device=self.device),
                                      r.params.prompt_logprobs)
                    if not r.prompt_logprobs:
                        r.prompt_logprobs = [None]
                    r.prompt_logprobs += lps[: max(0, len(r.prompt) - len(r.prompt_logprobs))]
            r.computed = w.start + w.count
            if r.computed == r.length and n:
                rows.append(row + n - 1)
                owners.append(r)
            row += n
        if not owners:
            return
        states = [RowState(r.params, r.prompt, r.output, r.generator) for r in owners]
        tokens, lps = sample(logits[rows].to(self.device), states, self.eos)
        for r, t, lp in zip(owners, tokens, lps):
            r.output.append(t)
            if lp is not None:
                r.logprobs.append(lp)
            out = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
            out.new_tokens.append(t)
            if lp is not None:
                out.new_logprobs.append(lp)
            reason = self._stop_reason(r, t)
            if reason:
                self.scheduler.finish(r, reason)

    def step(self) -> list[RequestOutput]:
        plan: Plan = self.scheduler.schedule()
        outputs: dict[str, RequestOutput] = {}
        if plan.copies:
            self.runner.copy(plan.copies)
        if plan.decode:
            if self.drafter is not None:
                self._spec_decode(plan.decode, outputs)
            else:
                self._sample(plan.decode, self.runner.run_decode(plan.decode), outputs)
        if plan.prefill:
            self.stats["prompt_tokens"] += sum(w.count for w in plan.prefill)
            self._encode_images(plan.prefill)
            logits = self.runner.run(plan.prefill, capture=self.drafter is not None)
            if self.drafter is not None:
                self._prefill_context(plan.prefill)
            self._sample(plan.prefill, logits, outputs)
            for w in plan.prefill:
                self._release_images(w.request)
            if self.drafter is not None:
                self._draft_after_prefill(plan.prefill)
        self._check_collectives()
        self.stats["steps"] += 1
        self.stats["cache_hits"] = self.scheduler.cache.hits
        self.stats["cache_hit_tokens"] = self.scheduler.cache.hit_tokens
        self.stats["preemptions"] = self.scheduler.preempted
        result = []
        for rid, out in outputs.items():
            r = self.requests[rid]
            self.stats["generated_tokens"] += len(out.new_tokens)
            out.finished = r.status is Status.FINISHED
            out.finish_reason = r.finish_reason
            out.prompt_tokens, out.output_tokens = len(r.prompt), len(r.output)
            if out.finished:
                out.prompt_logprobs = r.prompt_logprobs or None
                self.requests.pop(rid, None)
            result.append(out)
        return result

    def _check_collectives(self) -> None:
        """Stop when a wait of the peer-to-peer all-reduce gave up on any rank (seventy.engine.allreduce): its sums
        are wrong from then on."""
        custom = self.model.par.custom
        problem = custom.failure() if custom is not None else None
        if problem:
            raise RuntimeError(f"the peer-to-peer all-reduce stopped: {problem}. Peer writes between these GPUs do "
                               "not arrive reliably. Start seventy again with SEVENTY_CUSTOM_ALLREDUCE=0 to use NCCL")

    def _draft_after_prefill(self, work: list[Work]) -> None:
        """First drafts of the sequences whose prompt this prefill step finished."""
        done = lambda w: w.request.status is Status.RUNNING and w.request.computed == w.request.length - 1
        if not self.runner.mtp:
            self._draft([w.request for w in work if done(w)])
            return
        rows, picked, row = [], [], 0
        for w in work:
            if done(w):
                rows.append(row + w.count - 1)
                picked.append(w)
            row += w.count
        if not picked:
            return
        rs = [w.request for w in picked]
        d = self.runner.mtp_first(rows, [r.last_token for r in rs], [w.start + w.count - 1 for w in picked],
                                  [r.blocks for r in rs], [r.rope_delta for r in rs], [r.slot for r in rs])
        self._keep_drafts(rs, d)

    def _keep_drafts(self, requests: list[Request], d) -> None:
        tokens = d.tokens.tolist()
        probs, cands = d.probs.cpu(), d.candidates.cpu()
        for i, r in enumerate(requests):
            r.draft, r.draft_q, r.draft_cand = tokens[i], probs[i], cands[i]
        self.stats["drafted_tokens"] += sum(len(t) for t in tokens)

    def _prefill_context(self, work: list[Work]) -> None:
        """Drafter context for the prefill rows within the drafter's window of the sequence end. With the MTP
        drafter: its keys and values of every prefill row (the token after each row; the last prompt row waits for
        the first draft)."""
        if self.runner.mtp:
            tokens = []
            for w in work:
                r = w.request
                stop = min(w.start + w.count + 1, r.length)
                nxt = r.token_range(w.start + 1, stop) if stop > w.start + 1 else []
                tokens += list(nxt) + [0] * (w.count - len(nxt))
            self.runner.mtp_prefill(tokens)
            return
        window = self.drafter.cfg.window
        rows, positions, slots, row = [], [], [], 0
        for w in work:
            first = max(w.start, w.request.length - window)
            for i in range(w.count):
                if w.start + i >= first:
                    rows.append(row + i)
                    positions.append(w.start + i)
                    slots.append(w.request.slot)
            row += w.count
        self.runner.context(rows, positions, slots)

    def _draft(self, requests: list[Request]) -> None:
        if not requests:
            return
        d = self.runner.draft([r.last_token for r in requests], [r.computed for r in requests],
                              [r.slot for r in requests], [r.params.temperature for r in requests],
                              [r.generator for r in requests])
        tokens = d.tokens.tolist()
        probs, cands = d.probs.cpu(), d.candidates.cpu()
        for i, r in enumerate(requests):
            r.draft, r.draft_q, r.draft_cand = tokens[i], probs[i], cands[i]
        self.stats["drafted_tokens"] += sum(len(t) for t in tokens)

    def _count_accepted(self, n: int) -> None:
        """Count n accepted drafts of one verify row, in total and at each draft position (0 .. n - 1)."""
        self.stats["accepted_tokens"] += n
        at = self.stats["accepted_at"]
        for j in range(min(n, len(at))):
            at[j] += 1

    def _stops(self, r: Request) -> tuple[list[int], int]:
        """A request's stop tokens and the most tokens it may still emit."""
        p = r.params
        stop = ([] if p.ignore_eos else list(self.eos)) + [t for t in p.stop_token_ids if t not in self.eos]
        limit = min(p.max_tokens - len(r.output), self.config.max_model_len - r.length)
        return stop, max(1, limit)

    def _spec_rows(self, work: list[Work]) -> list[dict] | None:
        from .spec import STOP_SLOTS
        from .spec_graphs import eligible

        g = self.runner.spec_graphs
        k = self.drafter.cfg.block - 1
        if g is None or g.bucket(len(work)) is None:
            return None
        rows = []
        for w in work:
            r = w.request
            p = r.params
            stop, limit = self._stops(r)
            if (not (len(r.draft) == k or (g.conf and 0 <= len(r.draft) <= k)) or not eligible(p)
                    or len(r.output) < p.min_tokens or len(stop) > STOP_SLOTS):
                return None
            row = {"tokens": [r.last_token] + r.draft, "start": w.start, "delta": r.rope_delta, "slot": r.slot,
                   "table": r.blocks, "table_key": (r.id, r.blocks_epoch),
                   "temp": p.temperature, "top_k": p.top_k if p.temperature > 0 else 1, "top_p": p.top_p,
                   "min_p": p.min_p, "q": r.draft_q, "cand": r.draft_cand, "stop": stop, "limit": limit}
            if p.temperature > 0:
                gen = r.generator
                row["u_accept"] = torch.rand(k, generator=gen)
                row["u_residual"] = torch.rand(k + 1, generator=gen)
                row["gumbel"] = -torch.log(-torch.log(torch.rand(k, g.top, generator=gen).clamp(1e-20, 1.0)))
            rows.append(row)
        return rows

    def _spec_decode(self, work: list[Work], outputs: dict[str, RequestOutput]) -> None:
        from .spec import accept, cut_host

        rows = self._spec_rows(work)
        if rows is not None and self.runner.spec_graphs.conf:
            k = self.drafter.cfg.block - 1
            for row in rows:
                d = len(row["tokens"]) - 1
                if d < k:
                    row["q"] = torch.cat((row["q"], torch.ones(k - d, *row["q"].shape[1:])))
                    row["cand"] = torch.cat((row["cand"], torch.zeros(k - d, *row["cand"].shape[1:],
                                                                      dtype=row["cand"].dtype)))
            drafted = sum(len(row["tokens"]) - 1 for row in rows)
            ns, news, drafts = self.runner.spec_conf(rows)
            self.stats["verify_steps"] += len(work)
            self.stats["drafted_tokens"] += drafted
            for i, w in enumerate(work):
                r, n = w.request, ns[i]
                self._count_accepted(n)
                r.computed = w.start + n + 1
                d = drafts[i]
                r.draft = d
                r.draft_q = torch.ones(len(d), 1)
                r.draft_cand = torch.tensor(d, dtype=torch.long)[:, None]
                o = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
                reason = None
                for j, t in enumerate(news[i][: n + 1]):
                    r.output.append(t)
                    o.new_tokens.append(t)
                    reason = self._stop_reason(r, t)
                    if reason:
                        if j < n:
                            r.cacheable = False
                        break
                if reason:
                    self.scheduler.finish(r, reason)
            return
        if rows is not None:
            out = self.runner.spec_step(rows)
            ns, news = out["n"].tolist(), out["new"].tolist()
            drafts, probs, cands = out["drafts"].tolist(), out["probs"].cpu(), out["cand"].cpu()
            self.stats["verify_steps"] += len(work)
            for i, w in enumerate(work):
                r, n = w.request, ns[i]
                self._count_accepted(n)
                r.computed = w.start + n + 1
                r.draft, r.draft_q, r.draft_cand = drafts[i], probs[i], cands[i]
                o = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
                reason = None
                for j, t in enumerate(news[i][: n + 1]):
                    r.output.append(t)
                    o.new_tokens.append(t)
                    reason = self._stop_reason(r, t)
                    if reason:
                        if j < n:
                            r.cacheable = False
                        break
                if reason:
                    self.scheduler.finish(r, reason)
            g = self.runner.spec_graphs
            unverified = self.drafter.cfg.block - g.rows[g.bucket(len(work))]
            self.stats["drafted_tokens"] += sum(len(d) for d in drafts) - len(work) * unverified
            return
        logits = self.runner.verify(work)
        lens, rows, positions, slots, results, row = [], [], [], [], [], 0
        for w in work:
            r = w.request
            n_rows = w.count if w.logits == "all" else 1
            L = logits[row : row + n_rows]
            state = RowState(r.params, r.prompt, r.output, r.generator)
            if r.draft and n_rows == 1 + len(r.draft):
                n, new = accept(L, r.draft, r.draft_q.to(L.device), r.draft_cand.to(L.device), state, self.eos)
            else:
                n, new = 0, sample(L[-1:], [state], self.eos)[0]
            stop, limit = self._stops(r)
            n = cut_host(n, new, set(stop), limit)
            new = new[: n + 1]
            results.append((w, n, new, L))
            lens.append(n + 1)
            rows += list(range(row, row + n + 1))
            positions += list(range(w.start, w.start + n + 1))
            slots += [r.slot] * (n + 1)
            row += n_rows
        self.runner.accept(lens, rows, positions, slots)
        self.stats["verify_steps"] += len(work)
        mtp_drafts = self._mtp_after_verify(results) if self.runner.mtp else None
        survivors = []
        for w, n, new, L in results:
            r = w.request
            self._count_accepted(n)
            r.computed = w.start + n + 1
            r.draft, r.draft_q, r.draft_cand = [], None, None
            out = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
            lp_rows = logprobs_of(L[: len(new)], torch.tensor(new, device=L.device), r.params.logprobs or 0) \
                if r.params.logprobs is not None else [None] * len(new)
            reason = None
            for i, (t, lp) in enumerate(zip(new, lp_rows)):
                r.output.append(t)
                out.new_tokens.append(t)
                if lp is not None:
                    lp.top = lp.top[: r.params.logprobs]
                    r.logprobs.append(lp)
                    out.new_logprobs.append(lp)
                reason = self._stop_reason(r, t)
                if reason:
                    if i < n:
                        r.cacheable = False
                    break
            if reason:
                self.scheduler.finish(r, reason)
            else:
                survivors.append(r)
        if mtp_drafts is None:
            self._draft(survivors)
            return
        keep = {r.id for r in survivors}
        tokens = mtp_drafts.tokens.tolist()
        probs, cands = mtp_drafts.probs.cpu(), mtp_drafts.candidates.cpu()
        for i, (w, _, _, _) in enumerate(results):
            r = w.request
            if r.id in keep:
                r.draft, r.draft_q, r.draft_cand = tokens[i], probs[i], cands[i]
                self.stats["drafted_tokens"] += len(tokens[i])

    def _mtp_after_verify(self, results):
        """MTP drafts after a verify step outside the CUDA graphs, for every sequence of the step (results: work,
        accepted drafts, new tokens, logits)."""
        row_tokens, last_rows, positions, row = [], [], [], 0
        for w, n, new, L in results:
            rows = L.shape[0]
            row_tokens += [new[i] if i < len(new) else 0 for i in range(rows)]
            last_rows.append(row + n)
            positions.append(w.start + n + 1)
            row += rows
        rs = [w.request for w, _, _, _ in results]
        return self.runner.mtp_verify(row_tokens, last_rows, positions, [r.blocks for r in rs],
                                      [r.rope_delta for r in rs], [r.slot for r in rs])

    def close(self) -> None:
        """Stop the workers. Every rank tears its process group down at the same time (NCCL needs that). With
        --expert-profile, every rank first adds its expert counts to the profile file."""
        self._closing = True
        if self.config.expert_profile:
            from ..model import moe

            torch.cuda.synchronize(self.device)
            moe.save_profile(self.config.expert_profile, self.model_config.text,
                             [layer.mlp for layer in self.model.layers])
        self.runner.close()
        self.runner.graphs = None
        self.runner.spec_graphs = None
        distributed.shutdown()
        for p in self.workers:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[list[int]]:
        """Run prompts to completion (offline use and tests). Returns the generated tokens of each prompt."""
        ids = [self.add_request(p, SamplingParams(**vars(params))) for p in prompts]
        done: dict[str, list[int]] = {i: [] for i in ids}
        while self.has_work():
            for out in self.step():
                done[out.id] += out.new_tokens
        return [done[i] for i in ids]


def _worker_entry(*args):
    from .worker import worker_main

    worker_main(*args)


def _expect(conn, kind: str, proc=None, timeout: float = 900.0):
    waited = 0.0
    while not conn.poll(5.0):
        waited += 5.0
        if proc is not None and not proc.is_alive():
            raise RuntimeError(f"tensor-parallel worker {proc.name} exited with code {proc.exitcode}")
        if waited >= timeout:
            raise RuntimeError(f"no {kind!r} message from a tensor-parallel worker after {timeout:.0f} s")
    try:
        msg = conn.recv()
    except EOFError:
        raise RuntimeError("a tensor-parallel worker closed its pipe") from None
    if msg[0] == "error":
        raise RuntimeError(f"a tensor-parallel worker failed:\n{msg[1]}")
    if msg[0] != kind:
        raise RuntimeError(f"unexpected worker message {msg[0]!r}, wanted {kind!r}")
    return msg[1]

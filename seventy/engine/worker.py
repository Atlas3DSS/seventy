"""A tensor-parallel worker: holds one shard of the model and its caches on one GPU, and runs the steps that
rank 0 sends. All ranks run every step together, because the model's collectives need every rank."""

from __future__ import annotations

import faulthandler
import os
import pickle
import signal
import traceback
from pathlib import Path

import torch

from ..checkpoint import Checkpoint
from .. import memory, upload
from ..config import load_config
from ..model import moe
from ..model.qwen3_5 import Qwen35TextModel
from ..parallel import Parallel
from . import distributed
from .cache import ModelCache
from .graphs import DecodeGraphs
from .runner import ModelRunner


def load_shard(model_path: str, rank: int, size: int, device, dtype, layers=None, yarn_factor: float | None = None,
               expert_offload: float = 0.0, expert_profile: str | None = None, vision: bool = True,
               loop: tuple[str, int] | None = None):
    """This rank's shard of the model, with the peer-to-peer all-reduce when the start check passes on every rank.
    expert_offload: the share of each rank's routed NVFP4 experts kept in pinned host memory (moe.EXPERT_OFFLOAD),
    the most used first in GPU memory by expert_profile (a file of moe.save_profile; the ranks count the experts'
    use for it) or by the built-in profile of the model, else by index. vision=False: no vision tower (text only;
    its memory goes to the KV cache). loop: (loop adapter, passes) for recurrent depth (config.loop_spec).
    With tensor parallel, it ends with a first NCCL all-reduce: NCCL then makes its communicator (and its buffers
    in GPU memory) before the caller measures the memory that is left for the KV cache. Ranks that may split a KV
    head's tokens (memory.kv_split) without the peer-to-peer merge also get an NCCL group per KV head."""
    cfg = load_config(Path(model_path), yarn_factor=yarn_factor, loop=loop)
    moe.EXPERT_OFFLOAD = expert_offload
    moe.EXPERT_POOL = memory.expert_pool()
    moe.EXPERT_COUNT = bool(expert_profile)
    moe.EXPERT_PROFILE = None
    if expert_offload > 0:
        moe.EXPERT_PROFILE = (moe.load_profile(expert_profile, cfg.text) if expert_profile else None) or \
            moe.builtin_profile(cfg.text)
    with Checkpoint(Path(model_path)) as ckpt:
        if cfg.text.exp is not None:
            from ..model.qwen4_exp import Qwen4ExpTextModel

            model = Qwen4ExpTextModel(cfg, ckpt, device, dtype, par=Parallel(rank, size), layers=layers)
        else:
            model = Qwen35TextModel(cfg, ckpt, device, dtype, par=Parallel(rank, size), layers=layers)
        model.vision = None
        prefix = "model.visual."
        if vision and cfg.vision is not None and torch.device(device).type == "cuda" and ckpt.names(prefix):
            from ..model.vision import VisionTower

            model.vision = VisionTower(cfg.vision, ckpt, device, par=Parallel(rank, size), prefix=prefix)
    if (size > 1 and torch.device(device).type == "cuda" and os.environ.get("SEVENTY_CUSTOM_ALLREDUCE", "1") != "0"
            and distributed.peer_access(size)):
        import dataclasses

        from .allreduce import CustomAllReduce

        custom = CustomAllReduce(rank, size, torch.device(device), dim=cfg.text.hidden_size)
        if custom.usable:
            model.par = dataclasses.replace(model.par, custom=custom)
        elif rank == 0:
            print(f"seventy: the GPUs report peer access, but the peer-to-peer all-reduce check failed "
                  f"({custom.problem}); every all-reduce uses NCCL without peer-to-peer transfers "
                  f"(NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE')}), which is slower", flush=True)
    if size > 1 and torch.device(device).type == "cuda":
        from ..split import kv_groups

        groups = kv_groups(cfg.text.num_heads, cfg.text.num_kv_heads, size) if cfg.text.exp is not None else None
        if (groups is not None and os.environ.get("SEVENTY_KV_SPLIT", "1") != "0"
                and (model.par.custom is None or len(groups[0]) > 2)):
            import dataclasses

            made = [torch.distributed.new_group(list(g)) for g in groups]
            mine = next(m for g, m in zip(groups, made) if rank in g)
            model.par = dataclasses.replace(model.par, kv_group=mine)
            torch.distributed.all_reduce(torch.zeros(1, device=device), group=mine)
        torch.distributed.all_reduce(torch.zeros(1, device=device))
    return cfg, model


def _watch_parent() -> None:
    """End this worker when rank 0's process is gone (it may be waiting in a collective that never completes)."""
    import threading
    import time

    parent = os.getppid()

    def watch():
        while True:
            time.sleep(1.0)
            if os.getppid() != parent:
                os._exit(71)

    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


def worker_main(rank: int, size: int, port: int, backend: str, device_name: str, model_path: str, dtype_name: str,
                utilization: float, conn, layers=None, draft_path: str | None = None,
                yarn_factor: float | None = None, expert_offload: float = 0.0,
                expert_profile: str | None = None, vision: bool = True, loop: tuple[str, int] | None = None) -> None:
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _watch_parent()
    distributed.share_cpus(size)
    try:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        device = torch.device(device_name)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            distributed.bind_numa(device, size)
        distributed.init(rank, size, port, backend)
        dtype = getattr(torch, dtype_name)
        cfg, model = load_shard(model_path, rank, size, device, dtype, layers, yarn_factor=yarn_factor,
                                expert_offload=expert_offload, expert_profile=expert_profile, vision=vision, loop=loop)
        drafter = None
        if draft_path:
            from .engine import make_drafter

            drafter = make_drafter(draft_path, model_path, model, device, dtype, model.par)
        mtp = bool(draft_path) and draft_path.startswith("mtp:")
        upload.release()
        conn.send(("loaded", None))
        cache = runner = graphs = None
        base = 0
        while True:
            msg = pickle.loads(conn.recv_bytes())
            if msg[0] == "budget":
                conn.send(("budget", distributed.memory_budget(device, utilization, msg[1]) if device.type == "cuda"
                           else (1 << 40, 1 << 40)))
                continue
            if msg[0] in ("init", "free"):
                graphs = None
                if runner is not None:
                    runner.spec_graphs = None
                cache = runner = None
                if drafter is not None:
                    drafter.release_slots()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if msg[0] == "free":
                conn.send(("ok", None))
                continue
            if msg[0] == "init":
                _, num_blocks, block_size, slots, kv_name, host = msg
                cache = ModelCache(cfg.text, num_blocks, block_size, slots, dtype, device, par=Parallel(rank, size),
                                   kv_dtype=getattr(torch, kv_name),
                                   extra_attention_layers=(cfg.text.num_layers,) if mtp else (),
                                   kv_split=memory.kv_split(cfg, size, block_size))
                if drafter is not None:
                    drafter.allocate(slots)
                    cache.slot_peers.append(drafter)
                if host[0]:
                    cache.allocate_host(*host)
                runner = ModelRunner(model, cache, device, (), drafter)
                conn.send(("ok", None))
                continue
            if msg[0] == "peak_reset":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                base = torch.cuda.memory_allocated(device)
                continue
            if msg[0] == "peak":
                torch.cuda.synchronize(device)
                conn.send(("peak", torch.cuda.max_memory_allocated(device) - base))
                continue
            if msg[0] == "exit":
                graphs = None
                if runner is not None:
                    runner.spec_graphs = None
                if expert_profile:
                    torch.cuda.synchronize()
                    moe.save_profile(expert_profile, cfg.text, [layer.mlp for layer in model.layers])
                break
            if msg[0] == "step":
                runner.run_payload(msg[1], msg[2])
            elif msg[0] == "verify":
                runner.verify_payload(msg[1])
            elif msg[0] == "accept":
                runner.accept(*msg[1:])
            elif msg[0] == "context":
                runner.context(*msg[1:], send=False)
            elif msg[0] == "draft":
                runner.draft(msg[1], msg[2], msg[3], [0.0] * len(msg[1]), [None] * len(msg[1]))
            elif msg[0] == "mtp_prefill":
                runner.mtp_prefill(msg[1], send=False)
            elif msg[0] == "mtp_first":
                runner.mtp_first(*msg[1:], send=False)
            elif msg[0] == "mtp_verify":
                runner.mtp_verify(*msg[1:], send=False)
            elif msg[0] == "decode":
                graphs.run(msg[1], msg[2])
            elif msg[0] == "copy":
                cache.apply(msg[1])
            elif msg[0] == "encode":
                runner.encode_local(msg[1], msg[2])
            elif msg[0] == "release":
                runner.release_local(msg[1])
            elif msg[0] == "spec":
                runner.spec_graphs.run_packed(*msg[1])
            elif msg[0] == "capture_spec":
                from .spec_graphs import SpecGraphs

                runner.spec_graphs = SpecGraphs(model, drafter, cache, device, msg[1], tuple(msg[2]))
                runner.spec_graphs.capture()
                conn.send(("captured", None))
            elif msg[0] == "capture":
                graphs = DecodeGraphs(model, cache, device, msg[1], tuple(msg[2]))
                graphs.capture()
                conn.send(("captured", None))
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
        raise
    finally:
        distributed.shutdown()

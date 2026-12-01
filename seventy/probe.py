"""The GPU memory of a model's weights on one rank, measured before the engine starts.

The control panel plans the KV cache before it starts the engine. The size of the checkpoint files divided by the
GPUs is not the memory the weights take: some weights are copied on every GPU (the hyper-connections and the router
of Qwen4-Exp models, an indexer, the KV heads of tensor-parallel ranks that share a head), some formats grow on the
GPU (NVFP4 scales that the checkpoint compresses, FP8 weights that the engine keeps in FP16, GGUF tensors that it
dequantizes), and the MTP layer's experts never leave the GPU. As llama.cpp sizes its buffers with a dry run of its
loader, probe() builds what rank 0 builds (the first layers up to one of each kind, the embeddings and the output
head, the vision tower, the MTP layer) with the engine's own loader on one GPU, and measures each part.
memory.probe_weights scales the measurement to all layers and to a share of experts in host memory.

  python -m seventy.probe MODEL TP [--no-vision] [--mtp]   (prints the measurement as JSON)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch


def _cuda_bytes(obj, seen: set) -> int:
    """Bytes of the GPU storages reachable from obj (attributes, lists, tuples, dicts), each storage counted once."""
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda:
            return 0
        key = ("storage", obj.untyped_storage().data_ptr())
        if key in seen:
            return 0
        seen.add(key)
        return obj.untyped_storage().nbytes()
    if isinstance(obj, (list, tuple)):
        return sum(_cuda_bytes(x, seen) for x in obj)
    if isinstance(obj, dict):
        return sum(_cuda_bytes(x, seen) for x in obj.values())
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return sum(_cuda_bytes(v, seen) for v in vars(obj).values())
    return 0


def layer_kind(cfg, i: int) -> str:
    """The kind of layer i for the probe: its mixer type, and "+ple" for a Qwen4-Exp layer with n-gram embeddings."""
    exp = getattr(cfg.text, "exp", None)
    return cfg.text.layer_types[i] + ("+ple" if exp is not None and i in exp.ple_layers else "")


def build_rank0(model_path: str, tp: int, layers: int | None = None, vision: bool = True, offload: float = 0.0,
                device: str = "cuda:0"):
    """(model, bytes it allocated on device): rank 0's shard of model_path for tp GPUs, built as the engine builds it
    (worker.load_shard) without the process group, with the first `layers` layers (None: all) and the share
    `offload` of the routed experts in host memory."""
    from . import memory
    from .checkpoint import Checkpoint
    from .config import load_config
    from .model import moe
    from .model.qwen3_5 import Qwen35TextModel
    from .parallel import Parallel

    cfg = load_config(Path(model_path))
    moe.EXPERT_OFFLOAD, moe.EXPERT_POOL, moe.EXPERT_COUNT = offload, memory.expert_pool(), False
    moe.EXPERT_PROFILE = moe.builtin_profile(cfg.text) if offload > 0 else None
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    torch.empty(1, device=dev)
    torch.cuda.synchronize(dev)
    start = torch.cuda.memory_allocated(dev)
    with Checkpoint(Path(model_path)) as ckpt:
        if cfg.text.exp is not None:
            from .model.qwen4_exp import Qwen4ExpTextModel

            model = Qwen4ExpTextModel(cfg, ckpt, dev, torch.float16, par=Parallel(0, tp), layers=layers)
        else:
            model = Qwen35TextModel(cfg, ckpt, dev, torch.float16, par=Parallel(0, tp), layers=layers)
        model.vision = None
        if vision and cfg.vision is not None and ckpt.names("model.visual."):
            from .model.vision import VisionTower

            model.vision = VisionTower(cfg.vision, ckpt, dev, par=Parallel(0, tp), prefix="model.visual.")
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    return model, torch.cuda.memory_allocated(dev) - start


def probe(model_path: str, tp: int, vision: bool = True, mtp: bool = False, device: str = "cuda:0") -> dict:
    """Rank 0's GPU bytes of model_path split over tp GPUs, measured by building the first k layers, up to one of each
    kind (layer_kind), with the engine's loader, without experts in host memory. A layer's bytes are what the
    allocator gives for it, which is more than its tensors (a large block whose rest is under 1 MiB is not split):
    a second build of 2k layers gives the allocated bytes of k layers, which the tensors of each kind divide. Returns
    base (embeddings, head and the other model parts), vision, mtp (the MTP layer as a drafter, when asked and
    present; for GGUF models also mtp_q2_0, with its experts in Q2_0 as --mtp-experts q2_0 stores them), per layer kind its bytes, its routed experts' bytes and the routed experts per rank, and the count of
    each kind in the model."""
    from .config import has_mtp, is_gguf_folder, load_config
    from .engine.engine import make_drafter

    cfg = load_config(Path(model_path))
    count = len(cfg.text.layer_types)
    kinds = [layer_kind(cfg, i) for i in range(count)]
    first = {}
    for i, k in enumerate(kinds):
        first.setdefault(k, i)
    layers = max(first.values()) + 1
    dev = torch.device(device)
    more = min(count, 2 * layers)
    total_more = None
    if more > layers:
        model, total_more = build_rank0(model_path, tp, more, vision, 0.0, device)
        seen: set = set()
        walked = [_cuda_bytes(layer, seen) for layer in model.layers]
        del model
        gc.collect()
        torch.cuda.empty_cache()
    model, total = build_rank0(model_path, tp, layers, vision, 0.0, device)
    seen = set()
    vision_bytes = _cuda_bytes(model.vision, seen) if model.vision is not None else 0
    per_kind, experts, alpha, per_rank = {}, {}, {}, 0
    for i, layer in enumerate(model.layers):
        per_kind.setdefault(kinds[i], _cuda_bytes(layer, seen))
    for k, i in first.items():
        mlp = getattr(model.layers[i], "mlp", None)
        stacks = 0
        if mlp is not None and getattr(mlp, "gate_up", None) is not None and getattr(mlp, "e1", None) is not None:
            stacks = _cuda_bytes((mlp.gate_up, mlp.down), set())
            per_rank = mlp.e1 - mlp.e0
        experts[k] = stacks
        alpha[k] = sum(s.gemm.alpha.nbytes for s in (mlp.gate_up, mlp.down) if getattr(s, "gemm", None) is not None) \
            if stacks else 0
    if total_more is not None and sum(walked[layers:]):
        scale = (total_more - total) / sum(walked[layers:])
        per_kind = {k: int(v * scale) for k, v in per_kind.items()}
    built = sum(per_kind[kinds[i]] for i in range(layers))
    base = total - vision_bytes - built
    mtp_bytes = mtp_q2_0 = 0
    if mtp and has_mtp(model_path):
        torch.cuda.synchronize(dev)
        before = torch.cuda.memory_allocated(dev)
        drafter = make_drafter("mtp:3", str(model_path), model, dev, torch.float16, model.par)
        torch.cuda.synchronize(dev)
        mtp_bytes = torch.cuda.memory_allocated(dev) - before
        del drafter
        if is_gguf_folder(Path(model_path)):
            from .model import moe

            gc.collect()
            torch.cuda.empty_cache()
            kept, moe.MTP_EXPERTS = moe.MTP_EXPERTS, "q2_0"
            try:
                before = torch.cuda.memory_allocated(dev)
                drafter = make_drafter("mtp:3", str(model_path), model, dev, torch.float16, model.par)
                torch.cuda.synchronize(dev)
                mtp_q2_0 = torch.cuda.memory_allocated(dev) - before
                del drafter
            finally:
                moe.MTP_EXPERTS = kept
    return {"tp": tp, "vision": vision_bytes, "base": base, "mtp": mtp_bytes, "mtp_q2_0": mtp_q2_0,
            "layer": per_kind, "experts": experts,
            "alpha": alpha, "experts_per_rank": per_rank, "count": {k: kinds.count(k) for k in first},
            "layers_built": layers}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m seventy.probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("tp", type=int)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    a = ap.parse_args(argv)
    from .hub import resolve

    print(json.dumps(probe(resolve(a.model), a.tp, not a.no_vision, a.mtp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

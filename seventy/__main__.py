"""Command line: `seventy <command>`."""

from __future__ import annotations

import argparse
import platform
import sys

from . import __version__

def cmd_info(args: argparse.Namespace) -> int:
    import os

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import torch

    from .ops import _lib

    print(f"seventy {__version__}")
    print(f"python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    try:
        from .panel.hardware import driver_version

        print(f"NVIDIA driver {driver_version()}")
    except Exception as e:
        print(f"NVIDIA driver: not found ({type(e).__name__}: {e})")
    if not torch.cuda.is_available():
        print("GPUs: none visible")
    else:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            note = "" if (p.major, p.minor) == (7, 0) else " (not a V100: seventy does not run on this GPU)"
            print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, sm{p.major}{p.minor}{note}")
        n = torch.cuda.device_count()
        if n > 1:
            missing = [f"{a}-{b}" for a in range(n) for b in range(a + 1, n)
                       if not (torch.cuda.can_device_access_peer(a, b) and torch.cuda.can_device_access_peer(b, a))]
            if missing:
                print(f"GPU peer access: none for {', '.join(missing)} (tensor parallel over these GPUs uses NCCL for "
                      f"every all-reduce, which is slower)")
            else:
                print("GPU peer access: all pairs (as the driver reports; the engine checks peer writes when it "
                      "starts)")
    if _lib.available():
        print(f"kernels: {_lib.path()} (ABI {_lib.ABI_VERSION})")
    else:
        try:
            _lib.lib()
        except Exception as e:
            print(f"kernels: not available: {e}")
    return 0


def cmd_check_model(args: argparse.Namespace) -> int:
    from .config import UnsupportedModel, is_gguf_folder, kernel_problems, load_config

    try:
        cfg = load_config(args.path)
        reasons = kernel_problems(cfg)
    except UnsupportedModel as e:
        reasons = e.reasons
    if reasons:
        print("seventy cannot serve this model:")
        for reason in reasons:
            print(f"  - {reason}")
        return 1
    t = cfg.text
    weights, vision = cfg.quant.method, "yes" if cfg.vision else "no"
    if is_gguf_folder(args.path):
        from collections import Counter
        from pathlib import Path

        from .gguf import folder_files, header

        kinds = Counter()
        for f in folder_files(args.path):
            for _, _, kind, nbytes in header(f).tensors:
                kinds[kind] += nbytes
        weights = "GGUF (most bytes in " + ", ".join(k for k, _ in kinds.most_common(3)) + ")"
        vision = "yes (the vision projector file)" if cfg.vision else "no (no vision projector file, mmproj-*.gguf)"
    print(f"{cfg.architecture}: {t.num_layers} layers ({len(t.linear_layers)} Gated DeltaNet, "
          f"{len(t.attention_layers)} attention), hidden {t.hidden_size}, weights {weights}, vision {vision}")
    return 0


def _gpu_problems(tp: int) -> list[str]:
    """Why the first tp visible GPUs cannot run the engine, from NVML (no CUDA context in this process). Empty
    when they can, or when NVML or the GPU ids are not available (the engine then finds the problems itself)."""
    import os

    from .panel.hardware import gpu_set_problems, inventory

    inv = inventory()
    if inv.error is not None:
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        ids = list(range(tp))
    else:
        parts = [p.strip() for p in visible.split(",") if p.strip()]
        if not all(p.isdigit() for p in parts):
            return []
        ids = [int(p) for p in parts]
        if len(ids) < tp:
            return [f"tensor parallel {tp} needs {tp} GPUs, but only {len(ids)} are given"]
        ids = ids[:tp]
    return gpu_set_problems(inv, ids)


def cmd_engine(args: argparse.Namespace) -> int:
    """Start the engine and its API server. The PyTorch allocator uses expandable segments (less fragmentation, so the
    measured activation reserve holds), and NCCL does not register the buffers of collectives in CUDA graphs
    (NCCL_GRAPH_REGISTER=0): with expandable segments, the registered all-gather of a replayed decode graph on 2 GPUs
    wrote past its buffer (compute-sanitizer memcheck, Flash-Next GGUF without a drafter)."""
    import json
    import os

    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("NCCL_GRAPH_REGISTER", "0")
    if args.gguf_int8:
        os.environ["SEVENTY_GGUF_INT8"] = "1"
    if args.dense_q8:
        os.environ["SEVENTY_DENSE_Q8"] = "1"
    os.environ["SEVENTY_NGRAM_TABLE"] = args.ngram_table
    if args.mtp_experts != "model":
        os.environ["SEVENTY_MTP_EXPERTS"] = args.mtp_experts
    from . import memory
    from .api.server import ServerConfig, run
    from .config import UnsupportedModel, has_mtp, kernel_problems, load_config, loop_default_passes
    from .engine.engine import EngineConfig
    from .hub import ModelNotFound, resolve, resolve_loop_adapter, served_name

    tp = args.tensor_parallel or (len(args.gpus.split(",")) if args.gpus else 1)
    problems = _gpu_problems(tp)
    if problems:
        print("seventy cannot start on these GPUs:\n" + "\n".join(f"  - {p}" for p in problems), file=sys.stderr)
        return 1
    try:
        model = resolve(args.model)
        draft_model = (resolve(args.draft_model, "drafter") if args.draft_model and args.draft_model != "mtp"
                       else args.draft_model)
        loop_adapter = resolve_loop_adapter(args.loop_adapter) if args.loop_adapter else None
    except ModelNotFound as e:
        print(f"seventy: {e}", file=sys.stderr)
        return 1
    passes = args.loop_passes or (loop_default_passes(loop_adapter) if loop_adapter else 1)
    try:
        cfg = load_config(model, yarn_factor=args.yarn_factor,
                          loop=(loop_adapter, passes) if loop_adapter and passes > 1 else None)
        reasons = kernel_problems(cfg)
    except UnsupportedModel as e:
        reasons = e.reasons
    except (OSError, ValueError, KeyError) as e:
        reasons = [f"the loop adapter {args.loop_adapter}: {e}"]
    if reasons:
        print("seventy cannot serve this model:\n" + "\n".join(f"  - {r}" for r in reasons))
        return 1
    if draft_model == "mtp":
        if not has_mtp(model):
            print("seventy: --draft-model mtp needs a checkpoint with an MTP layer (mtp.* tensors)", file=sys.stderr)
            return 1
    if draft_model and draft_model != "mtp":
        bad = memory.drafter_problems(cfg, draft_model)
        if bad:
            print("seventy: this drafter does not fit the model:\n" + "\n".join(f"  - {p}" for p in bad),
                  file=sys.stderr)
            return 1
    shape = memory.DrafterShape.from_checkpoint(draft_model) if draft_model and draft_model != "mtp" else None
    problems = memory.split_problems(cfg, tp, shape)
    if problems:
        print(f"seventy cannot split the model over {tp} GPUs:\n" + "\n".join(f"  - {p}" for p in problems),
              file=sys.stderr)
        return 1
    engine = EngineConfig(
        model=model, max_num_seqs=args.max_num_seqs,
        max_model_len=min(args.max_model_len or cfg.text.max_context, cfg.text.max_context),
        gpu_memory_utilization=args.gpu_memory_utilization, prefill_budget=args.prefill_budget,
        activation_reserve_gib=args.activation_reserve,
        kv_dtype=args.kv_cache_dtype, tensor_parallel=tp, cuda_graphs=not args.no_cuda_graphs,
        draft_model=draft_model, mtp_tokens=args.mtp_tokens, prefix_cache=not args.no_prefix_cache,
        cache_entries=args.cache_entries, host_cache_gib=args.host_cache_gib, yarn_factor=args.yarn_factor,
        expert_offload=args.expert_offload, expert_profile=args.expert_profile, vision=not args.no_vision,
        max_image_pixels=args.max_image_pixels,
        loop_adapter=loop_adapter, loop_passes=passes,
    )
    server = ServerConfig(
        engine=engine, served_model_name=args.served_model_name or served_name(args.model, model),
        api_key=args.api_key or os.environ.get("SEVENTY_API_KEY") or None,
        default_chat_template_kwargs=json.loads(args.default_chat_template_kwargs or "{}"),
        max_tokens_default=args.max_tokens_default, max_image_pixels=args.max_image_pixels,
        max_images_per_request=args.max_images_per_request, max_videos_per_request=args.max_videos_per_request,
    )
    run(server, args.host, args.port)
    return 0


def cmd_panel(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .panel.app import run

    run(args.host, args.port, Path(args.home) if args.home else None, args.require_token)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="seventy", description=__doc__)
    parser.add_argument("--version", action="version", version=f"seventy {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show versions, GPUs and the kernel library").set_defaults(fn=cmd_info)
    check = sub.add_parser("check-model", help="check whether seventy can serve a checkpoint folder")
    check.add_argument("path")
    check.set_defaults(fn=cmd_check_model)
    eng = sub.add_parser("engine", help="serve a model with an OpenAI-compatible API")
    eng.add_argument("--model", required=True,
                     help="checkpoint folder, or a Hugging Face model ID (downloaded into the Hugging Face cache)")
    eng.add_argument("--draft-model", help="drafter for speculative decoding: a DFlash2 folder or model ID, or mtp "
                     "(the model's own MTP layer)")
    eng.add_argument("--mtp-tokens", type=int, default=None,
                     help="tokens that the MTP drafter drafts per step (default 3 for Qwen4 MoE models, else 4)")
    eng.add_argument("--mtp-experts", choices=("model", "q2_0"), default="model",
                     help="GGUF models: q2_0 stores the MTP drafter's experts in 2 bits (about a quarter of the memory "
                          "of 8 bits). The output does not change; fewer drafts may be accepted")
    eng.add_argument("--served-model-name", help="the model name in the API (default: the name part of the model ID, "
                     "or the folder name)")
    eng.add_argument("--host", default="127.0.0.1")
    eng.add_argument("--port", type=int, default=8000)
    eng.add_argument("--api-key", help="require this key (also SEVENTY_API_KEY)")
    eng.add_argument("--gpus", help="GPU ids to use, for example 0,1,2,3 (default: all visible)")
    eng.add_argument("--tensor-parallel", type=int, help="GPUs to split the model over (default: the number of --gpus)")
    eng.add_argument("--max-model-len", type=int,
                     help="longest context (default and limit: the model's, times --yarn-factor with it)")
    eng.add_argument("--yarn-factor", type=float,
                     help="extend the context with YaRN by this factor over the checkpoint's trained length "
                          "(for example 2: 262,144 -> 524,288 tokens); a checkpoint whose config has YaRN needs none")
    eng.add_argument("--loop-adapter",
                     help="a loop adapter (recurrent depth: the model's core layers run several times for each token), "
                          "a file, folder or Hugging Face model ID, for example sliderforthewin/Looped-Qwen3.8-27B for "
                          "Qwen3.8-27B or sliderforthewin/Looped-Qwen3.8-Flash-Next for Qwen3.8 Flash-Next")
    eng.add_argument("--loop-passes", type=int,
                     help="passes of the core layers with --loop-adapter (default: the adapter's own, 3 for "
                          "Looped-Qwen3.8-27B and 2 for Looped-Qwen3.8-Flash-Next; 1: the model as it is)")
    eng.add_argument("--max-num-seqs", type=int, default=8)
    eng.add_argument("--expert-offload", type=float, default=0.0,
                     help="share (0 to 1) of each GPU's routed experts (NVFP4 mixture-of-experts models) kept in "
                          "pinned host memory: frees GPU memory for the KV cache or for a model that does not fit. "
                          "The most used experts stay on the GPU, and a few GPU slots per layer take turns holding "
                          "the others; decoding is slower when the router picks experts that are in host memory")
    eng.add_argument("--expert-profile", default=None, metavar="FILE",
                     help="expert use counts: with --expert-offload, the most used experts in FILE stay on the GPU "
                          "(else the built-in profile of the model, if there is one); the engine adds the counts of "
                          "this run to FILE when it stops")
    eng.add_argument("--gguf-int8", action="store_true",
                     help="GGUF models: multiply the weights with activations rounded to 8 bits, as llama.cpp does "
                          "(faster on some shapes, slightly less exact); by default the products are exact")
    eng.add_argument("--dense-q8", action="store_true",
                     help="keep the dense BF16 and FP16 weights in 8-bit blocks (Q8_0, as GGUF Q8_0 files): half "
                          "their memory and faster decoding, slightly less exact")
    eng.add_argument("--ngram-table", choices=["auto", "preload", "mapped", "stream"], default="auto",
                     help="Qwen4-Exp models: how the GPUs reach the n-gram table: preload (a copy in pinned host "
                          "memory, fastest), mapped (rows read from the model file as used; the page cache keeps "
                          "them while memory is free), stream (rows read from the file for each step, almost no "
                          "memory); auto (default): preload when the table takes at most half of the free host "
                          "memory, else mapped")
    eng.add_argument("--gpu-memory-utilization", type=float, default=1.0,
                     help="share of each GPU's memory that seventy may use (default 1.0: all of it; the engine keeps "
                          "the activation memory it measured at start free). Lower it only to leave memory to other "
                          "programs on the same GPUs")
    eng.add_argument("--prefill-budget", type=int, default=8192, help="prompt tokens per engine step")
    eng.add_argument("--activation-reserve", type=float, default=None,
                     help="GiB of each GPU kept free for activations and CUDA graphs (default: measured at start with "
                          "a prompt step of the whole prefill budget, the largest image and the CUDA graphs)")
    eng.add_argument("--kv-cache-dtype", choices=("int8", "fp16"), default="int8")
    eng.add_argument("--no-cuda-graphs", action="store_true")
    eng.add_argument("--no-prefix-cache", action="store_true")
    eng.add_argument("--no-vision", action="store_true",
                     help="do not load the vision tower: text only (requests with images or videos are refused), and "
                          "its GPU memory goes to the KV cache")
    eng.add_argument("--cache-entries", type=int, default=0,
                     help="prefix-cache entries (state slots) besides the running streams (default: three per stream)")
    eng.add_argument("--host-cache-gib", type=float, default=None,
                     help="host memory (GiB, all GPUs together) for prefix-cache entries that leave the GPUs, so "
                          "that they come back instead of being computed again (default: a quarter of the "
                          "available memory; 0: off)")
    eng.add_argument("--default-chat-template-kwargs", help='JSON, for example {"enable_thinking": false}')
    eng.add_argument("--max-tokens-default", type=int)
    eng.add_argument("--max-image-pixels", type=int,
                     help="resize larger images down to this many pixels (default: the checkpoint's limit)")
    eng.add_argument("--max-images-per-request", type=int, default=20)
    eng.add_argument("--max-videos-per-request", type=int, default=1)
    eng.set_defaults(fn=cmd_engine)
    pan = sub.add_parser("panel", help="the control panel: start, watch and stop the engine from a browser")
    pan.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens the panel to the network")
    pan.add_argument("--require-token", action="store_true",
                     help="every request needs the UI token, which the panel prints in its URL (for a network that "
                          "other people use)")
    pan.add_argument("--port", type=int, default=8270)
    pan.add_argument("--home", help="settings, logs and history (default: $XDG_STATE_HOME/seventy)")
    pan.set_defaults(fn=cmd_panel)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

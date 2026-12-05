"""Checkpoints on this machine and downloads from the Hugging Face Hub. No PyTorch.

A folder is a target model when seventy.config accepts its config.json, and a drafter when its architecture is
DFlash2DraftModel. A target's details tell whether it holds an MTP layer (the drafter option "mtp"). Folders come from
the Hugging Face cache (models--*/snapshots/*) and from folders the user adds.
Downloads use huggingface_hub with the endpoint from the panel settings or HF_ENDPOINT (default: the public Hub).
check_remote applies the same checks to a Hub repository before its download, from config.json and the file list.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..api.qwen4_chat import tokenizer_path
from ..config import (UnsupportedModel, has_mtp, is_gguf_folder, kernel_problems, load_config, mtp_tokens_default,
                      names_have_mtp, parse_config)
from ..memory import (HOST_TABLE, can_offload, checkpoint_bytes, drafter_base, drafter_for_exp, fp8_growth_of,
                      index_files, plan, prefix_entries, split_problems, tied_head_bytes, vision_bytes)


def hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return home / "hub"


@dataclass
class ModelInfo:
    path: str
    name: str
    kind: str
    ok: bool
    size: int
    reasons: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


GPU_COUNTS = (1, 2, 3, 4, 8)


def fits(cfg, size: int, gpu_bytes: int, gpu_count: int) -> list[int]:
    """The GPU counts of this machine (up to gpu_count GPUs of gpu_bytes, as NVML reports) whose memory holds the
    weights (size bytes, no drafter, plus the head copy of tied embeddings) and a KV cache of at least 1024 tokens
    with the default settings: the memory model and the guesses of the panel's plan before a first start."""
    from .planner import CUDA_HIDDEN, OVERHEAD_GUESS, OVERHEAD_GUESS_TP
    from ..memory import activation_estimate

    out = []
    for n in GPU_COUNTS:
        if n > gpu_count or split_problems(cfg, n):
            continue
        slots = 8 + prefix_entries(8, True)
        used = size // n + tied_head_bytes(cfg, n) + OVERHEAD_GUESS.get(n, OVERHEAD_GUESS_TP)
        p = plan(cfg, gpu_bytes - CUDA_HIDDEN, used, n, slots, 16,
                 "int8", 1.0, activation_estimate(cfg, n), None, cfg.text.max_context)
        if p.blocks * 16 >= 1024:
            out.append(n)
    return out


def classify(raw: dict, where: str, name: str, size: int, tokenizer: bool, mtp: bool | None = None,
             generation: dict | None = None, gpu_bytes: int = 0, gpu_count: int = 0,
             base: str | None = None) -> ModelInfo:
    """Whether seventy can serve a checkpoint, from its config.json and facts about its files: the size of its
    safetensors files, whether it has tokenizer.json, and whether it holds an MTP layer (None: not known). The same
    rules for a folder on this machine and for a repository on the Hub before its download. With gpu_bytes and
    gpu_count (the smallest GPU and the number of GPUs of this machine), details["fits"] lists the GPU counts whose
    memory holds the weights. base: the base model of a drafter's model card (memory.drafter_base); details["exp"]
    tells whether the drafter is for a Qwen4-Exp model (None: not known)."""
    if "DFlash2DraftModel" in (raw.get("architectures") or []):
        d = raw.get("dflash_config") or {}
        rec = next((r for r in RECOMMENDED_DRAFTERS if r["repo"].split("/")[-1] == name.split("/")[-1]), {})
        return ModelInfo(where, name, "drafter", size > 0, size, [] if size else ["no safetensors files"],
                         {"block_size": d.get("block_size"), "target_layers": d.get("target_layer_ids"),
                          "layers": raw.get("num_hidden_layers"), "hidden": raw.get("hidden_size"), "base": base,
                          "exp": drafter_for_exp(base), "default_with": rec.get("default_with"),
                          "note": rec.get("note")})
    try:
        cfg = parse_config(raw, generation=generation)
    except UnsupportedModel as e:
        return ModelInfo(where, name, "target", False, size, list(e.reasons))
    reasons = kernel_problems(cfg)
    if not size:
        reasons.append("no safetensors files")
    if not tokenizer:
        reasons.append("no tokenizer.json")
    t = cfg.text
    return ModelInfo(where, name, "target", not reasons, size, reasons, {
        "architecture": cfg.architecture, "layers": t.num_layers, "hidden": t.hidden_size,
        "weights": cfg.quant.method, "vision": cfg.vision is not None,
        "max_context": t.max_context, "kv_heads": t.num_kv_heads, "mtp": mtp, "moe": t.is_moe,
        "experts": t.num_experts if t.is_moe else 0,
        "mtp_tokens": mtp_tokens_default(cfg.architecture),
        "streams": cfg.text.exp.hc_count if cfg.text.exp is not None else 1,
        "gpu_counts": [n for n in GPU_COUNTS if not split_problems(cfg, n)],
        "fits": fits(cfg, size, gpu_bytes, gpu_count) if gpu_bytes and size else None,
    })


def check(path: str | Path) -> ModelInfo:
    """What a folder holds and whether seventy can serve it (kind: target, drafter or unknown)."""
    p = Path(path)
    name = _name(p)
    cfg_file = p / "config.json"
    if not cfg_file.is_file():
        return ModelInfo(str(p), name, "unknown", False, 0, ["the folder has no config.json"])
    try:
        raw = json.loads(cfg_file.read_text())
        gen_file = p / "generation_config.json"
        generation = json.loads(gen_file.read_text()) if gen_file.is_file() else None
    except (OSError, ValueError) as e:
        return ModelInfo(str(p), name, "unknown", False, 0, [f"config.json cannot be read: {e}"])
    gguf = is_gguf_folder(p)
    if gguf:
        raw = {k: v for k, v in raw.items() if k != "quantization_config"}
    info = classify(raw, str(p), name, checkpoint_bytes(p), tokenizer_path(p).is_file(), has_mtp(p), generation,
                    base=drafter_base(p))
    if gguf and info.details:
        from ..gguf import vision_file

        info.details.update(weights="gguf", vision=bool(info.details.get("vision")) and vision_file(p) is not None)
    if info.details and info.details.get("vision"):
        info.details["vision_bytes"] = vision_bytes(p)
    if info.details:
        try:
            cfg = load_config(p)
            info.details["moe"] = cfg.text.is_moe
            info.details["offload"] = can_offload(cfg, p)
        except (OSError, ValueError):
            pass
    missing = missing_files(p)
    if missing:
        info.ok = False
        info.reasons = list(info.reasons) + [f"{len(missing)} weight files of the index are missing (an unfinished "
                                             f"download?), for example {missing[0]}"]
    return info


def missing_files(p: Path) -> list[str]:
    """The weight files that model.safetensors.index.json of folder p names and the folder does not have."""
    index = p / "model.safetensors.index.json"
    if not index.is_file():
        return []
    try:
        names = index_files(index)
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return [n for n in names if not (p / n).is_file()]


def check_expert_profile(path: str, model: str) -> dict:
    """Whether path can be the expert profile of model (--expert-profile): a profile of this model (its counts order
    the experts, and each run adds its counts), or a new file in a folder that can be written (the engine makes it
    with the run's counts when it stops). A file that is not a profile would stop the engine at start, and a profile of
    another model would be replaced. Returns {"ok", "message", "path" (absolute, as the engine takes it)}."""
    from ..model.moe import PROFILE_VERSION, profile_key

    if not path.strip():
        return {"ok": False, "message": "enter the path of a profile file", "path": ""}
    p = Path(path.strip()).expanduser().absolute()
    out = lambda ok, message: {"ok": ok, "message": message, "path": str(p)}
    try:
        cfg = load_config(model)
    except (OSError, ValueError) as e:
        return out(False, f"the model cannot be read: {e}")
    if not cfg.text.is_moe:
        return out(False, "this model has no routed experts")
    if p.is_dir():
        return out(False, "this is a folder: give the path of a file")
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            return out(False, f"not an expert profile ({type(e).__name__})")
        if not isinstance(data, dict) or data.get("version") != PROFILE_VERSION:
            return out(False, "not an expert profile of this version of seventy")
        if data.get("key") != profile_key(cfg.text):
            return out(False, "a profile of another model: the engine would replace it with this model's counts")
        rows = data.get("counts", data.get("ranking"))
        width = cfg.text.num_experts
        if not isinstance(rows, dict) or any(not isinstance(v, list) or len(v) != width for v in rows.values()):
            return out(False, "the profile's rows do not have one value for each expert")
        uses = sum(sum(v) for v in data.get("counts", {}).values())
        return out(True, f"a profile of this model, {len(rows)} layers" + (f", {uses:,} expert uses" if uses else ""))
    if not p.parent.is_dir():
        return out(False, f"the folder {p.parent} does not exist")
    if not os.access(p.parent, os.W_OK):
        return out(False, f"the folder {p.parent} cannot be written")
    return out(True, "a new file: the engine makes it with the counts of the run when it stops")


def check_remote(repo: str, revision: str | None = None, endpoint: str | None = None,
                 token: str | None = None, gpu_bytes: int = 0, gpu_count: int = 0) -> ModelInfo:
    """Whether seventy can serve a Hub repository, before its download: the file list, config.json and, for the MTP
    layer, model.safetensors.index.json or the header of a single model.safetensors. Nothing is written to the
    Hugging Face cache."""
    from huggingface_hub import HfApi, HfFileSystem

    repo = repo.strip()
    if repo.count("/") != 1 or any(c.isspace() for c in repo):
        raise ValueError("a repository id looks like owner/name")
    info = HfApi(endpoint=endpoint or None, token=token or None).model_info(repo, revision=revision,
                                                                             files_metadata=True)
    files = {s.rfilename: s.size or 0 for s in info.siblings or []}
    size = sum(v for k, v in files.items() if k.endswith(".safetensors"))
    if any(k.endswith(".gguf") for k in files) and not any(k.endswith(".safetensors") for k in files):
        return check_gguf_remote(repo, info, files, revision, endpoint, token, gpu_bytes, gpu_count)
    if "config.json" not in files:
        return ModelInfo(repo, repo, "unknown", False, size, ["the repository has no config.json"])
    fs = HfFileSystem(endpoint=endpoint or None, token=token or None)
    base = f"{repo}@{revision}" if revision else repo
    raw = json.loads(fs.read_text(f"{base}/config.json"))
    mtp = None
    if "model.safetensors.index.json" in files:
        names = json.loads(fs.read_text(f"{base}/model.safetensors.index.json")).get("weight_map", {})
        mtp = names_have_mtp(names)
        if any(HOST_TABLE in n or n.endswith("_scale_inv") for n in names):
            try:
                size = _remote_gpu_bytes(fs, base, files, set(names.values()))
            except (OSError, ValueError, KeyError):
                pass
    elif "model.safetensors" in files:
        with fs.open(f"{base}/model.safetensors", "rb", block_size=0) as f:
            n = int.from_bytes(f.read(8), "little")
            mtp = names_have_mtp(json.loads(f.read(n))) if 0 < n < 1 << 28 else None
    tokenizer = "tokenizer.json" in files or "tokenizer-compat/tokenizer.json" in files
    card = getattr(info, "card_data", None)
    bases = getattr(card, "base_model", None) if card is not None else None
    base = bases if isinstance(bases, str) else (list(bases)[0] if bases else None)
    return classify(raw, repo, repo, size, tokenizer, mtp, gpu_bytes=gpu_bytes, gpu_count=gpu_count, base=base)


def _remote_gpu_bytes(fs, base: str, files: dict, shards: set[str]) -> int:
    """The bytes on the GPUs of a safetensors repository on the Hub whose GPUs do not hold its tensors as stored:
    the size of its files less the tensors that stay in host memory (memory.HOST_TABLE) plus the growth of its
    block-scaled FP8 weights to FP16 (memory.fp8_growth_of), from the headers of its files, as
    memory.checkpoint_bytes counts a folder. If a header cannot be read, the check keeps the size of the files."""
    from concurrent.futures import ThreadPoolExecutor

    def header(name: str) -> dict:
        with fs.open(f"{base}/{name}", "rb", block_size=0) as f:
            n = int.from_bytes(f.read(8), "little")
            return json.loads(f.read(n))

    sizes: dict[str, int] = {}
    with ThreadPoolExecutor(4) as pool:
        for h in pool.map(header, sorted(shards)):
            sizes.update((k, m["data_offsets"][1] - m["data_offsets"][0]) for k, m in h.items() if k != "__metadata__")
    host = sum(b for k, b in sizes.items() if HOST_TABLE in k)
    return sum(files.get(s, 0) for s in shards) - host + fp8_growth_of(sizes)


GGUF_BASE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                   "encoding_qwen4.py", "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
                   "tokenizer-compat/chat_template.jinja")
"""The files of the Hugging Face base model that a GGUF folder takes (configuration and tokenizer; Qwen4 models
keep the Hugging Face tokenizer in tokenizer-compat, and encoding_qwen4.py marks their chat encoding)."""


def gguf_variants(files) -> dict[str, list[str]]:
    """The model files of a GGUF repository by variant (the quantization: a folder of the repository, or the file
    name without its shard suffix), without the MTP, DFlash, vision projector and importance matrix files."""
    import re

    out: dict[str, list[str]] = {}
    for name in sorted(files):
        p = Path(name)
        if p.suffix != ".gguf" or p.name.startswith(("mtp-", "dflash-", "mmproj", "imatrix")):
            continue
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", p.stem)
        key = p.parent.name if str(p.parent) != "." else stem.rsplit("-", 1)[-1]
        out.setdefault(key, []).append(name)
    return out


def _remote_header(fs, path: str) -> tuple[dict, list]:
    """The header of a GGUF file on the Hub, from its first bytes (16 MiB, more if the header is longer)."""
    from ..gguf import TruncatedHeader, read_header

    size = 16 << 20
    while True:
        with fs.open(path, "rb", block_size=0) as f:
            head = f.read(size)
        try:
            return read_header(head)
        except TruncatedHeader:
            if len(head) < size or size >= 256 << 20:
                raise
            size *= 4


def _gguf_gpu_bytes(tensors: list) -> tuple[int, int, list[str]]:
    """(bytes on the GPUs, bytes in host memory, block formats seventy does not read) of GGUF tensors, as
    memory.gguf_gpu_bytes counts them."""
    from ..memory import gguf_gpu_bytes

    unknown = sorted(name for name, _, kind in tensors if kind is None)
    gpu, host = gguf_gpu_bytes([t for t in tensors if t[2] is not None])
    return gpu, host, unknown


def check_gguf_remote(repo: str, info, files: dict, revision, endpoint, token, gpu_bytes: int = 0,
                      gpu_count: int = 0) -> ModelInfo:
    """A GGUF repository (llama.cpp files, no config.json) before its download: its variants, each read from the
    headers of its files (architecture, block formats, MTP layer), the Hugging Face base model of its model card
    for the configuration and the tokenizer, and for Flash-Next a separate MTP file (in the repository, or
    ggml-org's of the base model). seventy reads the GGUF architectures of gguf.ARCHITECTURES."""
    from ..gguf import ARCHITECTURES

    from huggingface_hub import HfApi, HfFileSystem

    fs = HfFileSystem(endpoint=endpoint or None, token=token or None)
    at = f"@{revision}" if revision else ""
    card = getattr(info, "card_data", None)
    bases = getattr(card, "base_model", None) if card is not None else None
    bases = [bases] if isinstance(bases, str) else list(bases or [])
    if "config.json" in files:
        bases.append(repo)
    base, raw = None, None
    for b in bases:
        try:
            raw = json.loads(fs.read_text(f"{b}/config.json"))
            base = b
            break
        except Exception:
            continue
    variants = []
    for name, shards in gguf_variants(files).items():
        v = {"name": name, "files": shards, "size": sum(files[f] for f in shards), "reasons": []}
        try:
            tensors, meta = [], {}
            for f in shards:
                m, t = _remote_header(fs, f"{repo}{at}/{f}")
                meta = meta or m
                tensors += t
            arch = meta.get("general.architecture")
            if arch not in ARCHITECTURES:
                v["reasons"].append(f"GGUF architecture {arch!r}: seventy reads {', '.join(ARCHITECTURES)}")
            v["arch"] = arch
            v["gpu_bytes"], v["host_bytes"], unknown = _gguf_gpu_bytes(tensors)
            if unknown:
                v["reasons"].append(f"{len(unknown)} tensors in block formats that seventy does not read yet")
            v["mtp"] = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0) > 0
        except Exception as e:
            v["reasons"].append(f"the header cannot be read: {type(e).__name__}")
        variants.append(v)
    mtp = None
    own = sorted(f for f in files if Path(f).name.startswith("mtp-") and f.endswith(".gguf"))
    if own:
        mtp = {"repo": repo, "file": next((f for f in own if "Q8_0" in f), own[0])}
    elif base and any(v.get("arch") == "qwen4exp" for v in variants):
        guess = "ggml-org/" + base.split("/")[-1] + "-GGUF"
        try:
            api = HfApi(endpoint=endpoint or None, token=token or None)
            names = [x.rfilename for x in api.model_info(guess).siblings]
            found = sorted(n for n in names if n.startswith("mtp-") and n.endswith(".gguf"))
            if found:
                mtp = {"repo": guess, "file": next((n for n in found if "Q8_0" in n), found[0])}
        except Exception:
            pass
    reasons = [] if base else ["the model card names no base model with a config.json (for the configuration and "
                               "the tokenizer)"]
    projectors = sorted(f for f in files if Path(f).name.startswith("mmproj") and f.endswith(".gguf"))
    projector = next((f for end in ("-F16.gguf", "-BF16.gguf", "-F32.gguf") for f in projectors if f.endswith(end)),
                     projectors[0] if projectors else None)
    details = {"format": "gguf", "base_model": base, "variants": variants, "mtp_file": mtp,
               "mmproj_file": {"repo": repo, "file": projector} if projector else None,
               "vision": bool(projector and raw and raw.get("vision_config"))}
    if raw is not None:
        raw = {k: v for k, v in raw.items() if k != "quantization_config"}
        base_info = classify(raw, repo, repo, max((v["size"] for v in variants), default=1) or 1, True, None)
        reasons += base_info.reasons if not base_info.ok else []
        details.update({k: base_info.details.get(k) for k in ("architecture", "layers", "hidden", "max_context",
                                                              "kv_heads", "gpu_counts", "experts")})
        try:
            cfg = parse_config(raw)
            for v in variants:
                if not v["reasons"] and gpu_bytes and gpu_count:
                    v["fits"] = fits(cfg, v["gpu_bytes"], gpu_bytes, gpu_count)
        except UnsupportedModel:
            pass
    ok = not reasons and any(not v["reasons"] for v in variants)
    if not any(not v["reasons"] for v in variants) and variants:
        reasons.append("no variant of this repository can be read")
    return ModelInfo(repo, repo, "gguf", ok, sum(v["size"] for v in variants), reasons, details)


RECOMMENDED = (
    {"key": "27b", "flavor": "Qwen3.8-27B", "kind": "dense model", "repo": "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4",
     "variant": None, "size": 20.6e9, "needs": "1 GPU of 32 GB, or 2 or more",
     "about": "NVFP4 weights trained for 4-bit (quantization-aware), images and video, with the DFlash2 drafter"},
    {"key": "35b-a3b", "flavor": "Qwen3.6-35B-A3B", "kind": "mixture of experts, 3B active",
     "repo": "nvidia/Qwen3.6-35B-A3B-NVFP4", "variant": None, "size": 23.5e9,
     "needs": "1 GPU of 32 GB, or 2 or more (two 16 GB GPUs: without the vision tower, or 2 streams)",
     "about": "nvidia's NVFP4 of Qwen3.6-35B-A3B (experts and output head NVFP4, attention FP8), images and video, "
              "MTP layer"},
    {"key": "qwen4-35b-a3b", "flavor": "Qwen4-35B-A3B", "kind": "mixture of experts, 3B active",
     "repo": "unsloth/Qwen4-35B-A3B-GGUF", "variant": "UD-Q4_K_XL", "size": 39.2e9,
     "needs": "1 GPU of 32 GB and 12 GB of free host memory, or 2 or more GPUs",
     "about": "GGUF UD-Q4_K_XL of the Qwen4 architecture (its n-gram tables in host memory), images and video, "
              "MTP layer"},
    {"key": "flash-next", "flavor": "Qwen3.8 Flash-Next", "kind": "mixture of experts, 512 experts",
     "repo": "nvidia/Qwen3.8-Flash-Next-FP4-Local", "variant": None, "size": 102.3e9,
     "needs": "4 GPUs of 32 GB, or 3 or 16 GB GPUs with experts in host memory",
     "about": "NVFP4 experts trained for 4-bit (quantization-aware distillation), images and video, MTP layer"},
    {"key": "flash-next-coder", "flavor": "Qwen3.8 Flash-Next Coder", "kind": "mixture of experts, half the experts",
     "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "variant": "IQ1_M", "size": 63.4e9,
     "needs": "1 GPU of 32 GB and 32 GB of free host memory, or 2 or more GPUs",
     "about": "GGUF IQ1_M for code and agent work (ISTA-DASLab removed half of the experts), images and video, "
              "with ggml-org's MTP layer: Flash-Next on one GPU"},
)
"""The recommended models of the Models page (a GGUF repository with the variant to get)."""

RECOMMENDED_DRAFTERS = (
    {"key": "dflash2-27b", "flavor": "DFlash2 drafter", "kind": "for Qwen3.8-27B", "repo": "incoai/Qwen3.8-27B-DFlash2",
     "variant": None, "size": 3.8e9, "needs": "its 3.8 GB of weights are split over the GPUs",
     "about": "drafts a block of tokens at a time; on 4 GPUs about as fast as the MTP layer of the model"},
    {"key": "dflash2-35b-a3b", "flavor": "DFlash2 drafter", "kind": "for Qwen3.6-35B-A3B",
     "repo": "incoai/Qwen3.6-35B-A3B-DFlash2", "variant": None, "size": 1.1e9,
     "needs": "its 1.1 GB of weights are split over the GPUs",
     "about": "drafts a block of tokens at a time; on 4 GPUs about as fast as the MTP layer of the model"},
    {"key": "dflash2-qwen4-35b-a3b", "flavor": "DFlash2 drafter", "kind": "for Qwen4-35B-A3B",
     "repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "variant": None, "size": 0.79e9,
     "needs": "its 0.8 GB of weights are split over the GPUs",
     "about": "drafts a block of 8 tokens at a time for RadixArk/Qwen4-35B-A3B-NVFP4 (the target its card names): "
              "faster than the MTP layer for code and math, slower for chat, tool calls and other languages",
     "default_with": ("RadixArk/Qwen4-35B-A3B-NVFP4",),
     "note": "This drafter is faster than the MTP layer for code and math, and slower for chat, tool calls and other "
             "languages."},
)
"""DFlash2 drafters of the Models page. default_with: the models with which the Settings page picks the drafter
by default (the MTP layer of other models comes first); without it, the drafter comes first for every model it fits.
note: a line that Settings shows when the drafter is chosen."""


RECOMMENDED_ADAPTERS = (
    {"key": "loop-27b", "flavor": "Loop adapter", "kind": "for Qwen3.8-27B",
     "repo": "sliderforthewin/Looped-Qwen3.8-27B", "variant": None, "size": 0.25e9,
     "needs": "about 0.2 GB on each GPU; each extra pass adds KV cache and state",
     "about": "recurrent depth: the core layers 24 to 39 run 2 to 4 times for each token (Looped-Qwen3.8, adapter "
              "v3.1): slower tokens, fewer of them for hard tasks",
     "fits": {"layers": 64, "hidden": 5120}, "passes": 3, "max_passes": 4, "base": "Qwen3.8-27B"},
    {"key": "loop-flash-next", "flavor": "Loop adapter", "kind": "for Qwen3.8 Flash-Next",
     "repo": "sliderforthewin/Looped-Qwen3.8-Flash-Next", "variant": None, "size": 0.27e9,
     "needs": "about 0.2 GB on each GPU; each extra pass adds KV cache and state",
     "about": "recurrent depth: the core layers 16 to 31 run 2 to 4 times for each token (Looped-Qwen3.8-Flash-Next, "
              "the merged adapter): slower tokens, fewer of them for hard tasks",
     "fits": {"layers": 48, "hidden": 2560, "experts": 512, "streams": 4}, "passes": 2, "max_passes": 9,
     "base": "Flash-Next"},
    {"key": "loop-35b-a3b", "flavor": "Loop adapter", "kind": "for Qwen3.6-35B-A3B",
     "repo": "SV212/Qwen3.6-35B-A3B-Looped", "variant": None, "size": 0.76e9,
     "needs": "about 0.3 GB on each GPU; each extra pass adds KV cache and state",
     "about": "recurrent depth: the layers 12 to 27 run 3 times for each token (Loop-V3: low-rank terms on every "
              "layer and trained routers): slower tokens, fewer of them for hard tasks",
     "fits": {"layers": 40, "hidden": 2048, "experts": 256}, "passes": 3, "max_passes": 3,
     "base": "Qwen3.6-35B-A3B"},
    {"key": "loop-qwen4-35b-a3b-v1", "flavor": "Loop adapter", "kind": "for Qwen4-35B-A3B",
     "repo": "sliderforthewin/Looped-Qwen4-35B-A3B", "variant": None, "size": 0.105e9,
     "needs": "about 0.2 GB on each GPU; each extra pass adds KV cache and state",
     "about": "recurrent depth: the layers 12 to 27 run 2 or 3 times for each token (Looped-Qwen4-35B-A3B v1.0: an "
              "entry gate and four mixers between the passes): slower tokens, fewer of them for hard tasks",
     "fits": {"layers": 40, "hidden": 2048, "experts": 256, "streams": 4}, "passes": 3, "max_passes": 3,
     "base": "Qwen4-35B-A3B"},
    {"key": "loop-qwen4-35b-a3b", "flavor": "Loop adapter", "kind": "for Qwen4-35B-A3B",
     "repo": "yhfgyyf/loop-Qwen4-35B-A3B-FP8", "variant": None, "size": 0.13e9,
     "needs": "about 0.2 GB on each GPU; each extra pass adds KV cache and state",
     "about": "recurrent depth: the layers 12 to 27 run up to 4 times for each token (LoopUS: gates between the "
              "passes and low-rank terms in every pass, the first too): slower tokens",
     "fits": {"layers": 40, "hidden": 2048, "experts": 256, "streams": 4}, "passes": 3, "max_passes": 4,
     "base": "Qwen4-35B-A3B"},
)
"""Loop adapters (seventy/model/loop.py) of the Models page, and the models they fit (details of check: their
shapes); base: the model the adapter was trained for, as the names of its checkpoints say (the panel notes other
models of the same shapes)."""



def installed_adapter(repo: str) -> str | None:
    """The loop adapter file of repo in the Hugging Face cache (config.loop_adapter_file of a snapshot, with its
    companion files), or None."""
    from ..config import loop_adapter_companions, loop_adapter_file

    snaps = hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots"
    for snap in sorted(snaps.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if snaps.is_dir() else ():
        try:
            f = loop_adapter_file(snap)
        except FileNotFoundError:
            continue
        if all((snap / c).is_file() for c in loop_adapter_companions(str(f.relative_to(snap)))):
            return str(f)
    return None


def recommended(found: list["ModelInfo"], gguf_dir: Path | None) -> list[dict]:
    """RECOMMENDED, RECOMMENDED_DRAFTERS and RECOMMENDED_ADAPTERS with what this machine has: installed (a folder of
    the scan, found by its Hugging Face cache folder or, for a GGUF variant, the folder that Downloads makes in
    gguf_dir; for an adapter, its file in the cache), its path and whether seventy can serve it."""
    out = []
    for r in RECOMMENDED_ADAPTERS:
        path = installed_adapter(r["repo"])
        out.append({**r, "drafter": False, "adapter": True, "installed": path is not None, "path": path,
                    "ok": path is not None})
    for r in RECOMMENDED + RECOMMENDED_DRAFTERS:
        org, name = r["repo"].split("/")
        if r["variant"]:
            want = str((gguf_dir / f"{name}-{r['variant']}").resolve()) if gguf_dir else None
            hit = next((m for m in found if want and str(Path(m.path).resolve()) == want), None)
        else:
            hit = next((m for m in found if f"models--{org}--{name}" in m.path), None)
        out.append({**r, "drafter": r in RECOMMENDED_DRAFTERS, "adapter": False, "installed": hit is not None,
                    "path": hit.path if hit else None, "ok": bool(hit and hit.ok)})
    return out


def _name(p: Path) -> str:
    parts = p.parts
    for i, part in enumerate(parts):
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/")
    return p.name


def scan(extra_dirs: list[str] = ()) -> list[ModelInfo]:
    """Every checkpoint folder in the Hugging Face cache and in extra_dirs (and their subfolders, one level)."""
    folders: list[Path] = []
    cache = hub_cache()
    if cache.is_dir():
        for repo in sorted(cache.glob("models--*")):
            snaps = sorted((repo / "snapshots").glob("*"), key=lambda s: s.stat().st_mtime, reverse=True)
            folders += [s for s in snaps[:1] if (s / "config.json").is_file()]
    for d in extra_dirs:
        base = Path(d).expanduser()
        if (base / "config.json").is_file():
            folders.append(base)
        elif base.is_dir():
            folders += [c for c in sorted(base.iterdir()) if (c / "config.json").is_file()]
    seen, out = set(), []
    for f in folders:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            out.append(check(f))
    return out


@dataclass
class Download:
    id: str
    repo: str
    revision: str | None
    endpoint: str | None
    state: str = "queued"
    total: int = 0
    done: int = 0
    path: str | None = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    gguf: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Downloads:
    """Hub downloads in background threads, one at a time per repository. A GGUF variant becomes a folder of links
    in gguf_dir: its files, the base model's configuration and tokenizer files, and an MTP file."""

    def __init__(self, gguf_dir: Path | None = None):
        self.items: dict[str, Download] = {}
        self.lock = threading.Lock()
        self.gguf_dir = gguf_dir

    def start(self, repo: str, revision: str | None = None, endpoint: str | None = None,
              token: str | None = None, gguf: dict | None = None, adapter: bool = False) -> Download:
        """adapter: a loop adapter repository; only its adapter file and the JSON file beside it
        (config.loop_adapter_choice)."""
        repo = repo.strip()
        if repo.count("/") != 1 or any(c.isspace() for c in repo):
            raise ValueError("a repository id looks like owner/name")
        with self.lock:
            for d in self.items.values():
                if d.repo == repo and d.state in ("queued", "running"):
                    return d
            d = Download(uuid.uuid4().hex[:10], repo, revision, endpoint, gguf=gguf)
            self.items[d.id] = d
        target = self._run_gguf if gguf else self._run
        threading.Thread(target=target, args=(d, token, adapter) if not gguf else (d, token), daemon=True,
                         name=f"download-{repo}").start()
        return d

    def _run_gguf(self, d: Download, token: str | None) -> None:
        """gguf: {"variant": name, "files": [repo paths], "base": base model repo, "mtp" and "mmproj": {"repo", "file"}
        or None (an MTP file, a vision projector file)}."""
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download

        d.state = "running"
        g = d.gguf
        try:
            api = HfApi(endpoint=d.endpoint or None, token=token or None)
            sizes = {s.rfilename: s.size or 0 for s in api.model_info(d.repo, revision=d.revision,
                                                                      files_metadata=True).siblings}
            base_files = [s.rfilename for s in api.model_info(g["base"]).siblings if s.rfilename in GGUF_BASE_FILES]
            d.total = sum(sizes.get(f, 0) for f in g["files"])
            extra = [x for x in (g.get("mtp"), g.get("mmproj")) if x]
            for x in extra:
                d.total += next((s.size or 0 for s in api.model_info(x["repo"], files_metadata=True).siblings
                                 if s.rfilename == x["file"]), 0)
            repos = [d.repo, g["base"]] + [x["repo"] for x in extra]
            stop = threading.Event()
            watcher = threading.Thread(target=self._watch, args=(d, stop, repos), daemon=True)
            watcher.start()
            try:
                snap = Path(snapshot_download(d.repo, revision=d.revision, endpoint=d.endpoint or None,
                                              token=token or None, allow_patterns=list(g["files"])))
                links = {Path(f).name: snap / f for f in g["files"]}
                for f in base_files:
                    links[f] = Path(hf_hub_download(g["base"], f, endpoint=d.endpoint or None, token=token or None))
                for x in extra:
                    links[Path(x["file"]).name] = Path(hf_hub_download(x["repo"], x["file"],
                                                                       endpoint=d.endpoint or None,
                                                                       token=token or None))
            finally:
                stop.set()
            folder = self.gguf_dir / f"{d.repo.split('/')[-1]}-{g['variant']}"
            folder.mkdir(parents=True, exist_ok=True)
            for name, target in links.items():
                link = folder / name
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(target.resolve())
            d.path = str(folder)
            d.done = d.total
            d.state = "done"
        except Exception as e:
            d.state, d.error = "failed", f"{type(e).__name__}: {e}"

    def _run(self, d: Download, token: str | None, adapter: bool = False) -> None:
        from huggingface_hub import HfApi, snapshot_download

        from ..config import loop_adapter_choice

        d.state = "running"
        try:
            api = HfApi(endpoint=d.endpoint or None, token=token or None)
            info = api.model_info(d.repo, revision=d.revision, files_metadata=True)
            files = None
            if adapter:
                files = loop_adapter_choice(s.rfilename for s in info.siblings or [])
                if files is None:
                    raise ValueError(f"{d.repo} has no loop adapter file with its JSON file")
                files = list(files)
            d.total = sum(s.size or 0 for s in info.siblings or [] if files is None or s.rfilename in files)
            stop = threading.Event()
            watcher = threading.Thread(target=self._watch, args=(d, stop), daemon=True)
            watcher.start()
            try:
                d.path = snapshot_download(d.repo, revision=d.revision, endpoint=d.endpoint or None,
                                           token=token or None, allow_patterns=files)
            finally:
                stop.set()
            d.done = d.total
            d.state = "done"
        except Exception as e:
            d.state, d.error = "failed", f"{type(e).__name__}: {e}"

    @staticmethod
    def _watch(d: Download, stop: threading.Event, repos: list[str] | None = None) -> None:
        dirs = [hub_cache() / ("models--" + r.replace("/", "--")) / "blobs" for r in (repos or [d.repo])]
        start = None
        while not stop.wait(1.0):
            total = 0
            for blobs in dirs:
                for f in blobs.glob("*") if blobs.is_dir() else ():
                    try:
                        total += f.stat().st_size
                    except OSError:
                        pass
            if repos:
                start = total if start is None else start
                total -= start
            d.done = min(total, d.total) if d.total else total

    def list(self) -> list[dict]:
        with self.lock:
            return [d.to_dict() for d in sorted(self.items.values(), key=lambda x: -x.started)]

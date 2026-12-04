"""Looped models on the GPU (the first layers of a real checkpoint with the first core steps and coda layers of its real
loop adapter; the core is layers 4 .. 7, whose kinds match the adapter's first four core steps): the 27B (model_path,
loop_adapter_path, 12 layers, 3 passes), Flash-Next (flash_next_path, flash_next_loop_path, 10 layers, 2 passes,
a prompt longer than the indexer budget) and the PEFT adapter of the 35B-A3B on a checkpoint of its architecture
(moe_model_path, moe_loop_path, 5 layers, core 1 .. 3, 3 passes). The caches and states of the extra passes stay
right: a prompt read in two chunks gives the logits of the prompt read at once; decoding six tokens one at a time
gives the logits of a speculative verify of [t1, t2, x, x, x] with three wrong drafts, its commit of 2 rows, then
t3 .. t6 one at a time."""

import json
from dataclasses import replace

import pytest
import torch

from seventy.checkpoint import Checkpoint
from seventy.config import LoopSpec, load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput
from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model]
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [*pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

CORE = (4, 8)


def small_adapter(src, folder):
    """The adapter's entry, its first four core steps and first two coda layers, for the core layers CORE (its JSON
    with that core and coda)."""
    from safetensors.torch import load_file, save_file

    t = load_file(str(src))
    keep = {k: v for k, v in t.items() if k.startswith("workspace_entry.")
            or (k.startswith("core_steps.") and int(k.split(".")[1]) < CORE[1] - CORE[0])
            or (k.startswith("coda.") and int(k.split(".")[1]) < 2)}
    f = folder / "small.safetensors"
    save_file(keep, str(f))
    meta = json.loads(src.with_suffix(".json").read_text())
    meta.setdefault("loop_config", {}).update(core_start=CORE[0], core_end=CORE[1], coda_lora_layers=2)
    f.with_suffix(".json").write_text(json.dumps(meta))
    return f


def check_looped(model_cls, path, adapter_src, tmp_path, layers, passes, prompt_len, blocks, peft=False, tol=0.05,
                 core=CORE):
    adapter = adapter_src if peft else small_adapter(adapter_src, tmp_path)
    cfg = load_config(path)
    text = replace(cfg.text, num_layers=layers, layer_types=cfg.text.layer_types[:layers],
                   loop=LoopSpec(core[0], core[1], passes, str(adapter)))
    cfg = replace(cfg, text=text)
    dev = torch.device("cuda", 0)
    with Checkpoint(path) as ckpt:
        model = model_cls(cfg, ckpt, dev, torch.float16)
    if peft:
        assert len(model.loop.terms) == passes * (core[1] - core[0]) + layers - (core[1] - core[0])
    else:
        assert len(model.loop.terms) == (passes - 1) * (core[1] - core[0]) + 2
    cache = ModelCache(cfg.text, 3 * blocks, 16, 3, torch.float16, dev)
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(1000, 60000, (prompt_len,), generator=g).tolist()
    cont = torch.randint(1000, 60000, (6,), generator=g).tolist()
    tables = [list(range(blocks * s, blocks * s + blocks)) for s in range(3)]

    def run(slot, tokens, start, logits="last", stash=None):
        step = StepInput.build([SequenceChunk(tokens, start, tables[slot], slot, logits=logits)], 16, dev)
        out, _ = model.forward(step, cache, stash=stash)
        return out.float(), step

    whole = [run(slot, prompt, 0)[0][-1] for slot in (0, 1)]
    cut = prompt_len * 4 // 7
    run(2, prompt[:cut], 0)
    chunked = run(2, prompt[cut:], cut)[0][-1]
    assert int(whole[0].argmax()) == int(chunked.argmax())
    assert (whole[0] - chunked).abs().max().item() < tol
    n = len(prompt)
    a = [run(0, [cont[i]], n + i)[0][-1] for i in range(6)]
    stash = {}
    verified, step = run(1, [cont[0], cont[1], 7, 8, 9], n, logits="all", stash=stash)
    model.commit(step, cache, stash, torch.tensor([2], dtype=torch.int32, device=dev))
    b = [verified[0], verified[1]] + [run(1, [cont[i]], n + i)[0][-1] for i in range(2, 6)]
    for i in range(6):
        assert int(a[i].argmax()) == int(b[i].argmax()), i
        assert (a[i] - b[i]).abs().max().item() < tol, i


def test_looped_27b_caches_and_verify_match_step_by_step(model_path, loop_adapter_path, tmp_path):
    from seventy.model.qwen3_5 import Qwen35TextModel

    check_looped(Qwen35TextModel, model_path, loop_adapter_path, tmp_path, 12, 3, 300, 40)


def test_looped_flash_next_caches_and_verify_match_step_by_step(flash_next_path, flash_next_loop_path, tmp_path):
    from seventy.model.qwen4_exp import Qwen4ExpTextModel

    check_looped(Qwen4ExpTextModel, flash_next_path, flash_next_loop_path, tmp_path, 10, 2, 2200, 150)


def small_peft_adapter(src, folder, layers=5, band=(1, 4), passes=3, interval=4):
    """The PEFT adapter of src (SV212/Qwen3.6-35B-A3B-Looped) for a model of layers layers whose band is band: its
    first prelude layers, the band layers from the first one of the same kind as band[0] (the layer kinds repeat
    every interval layers) and its first coda layers (and their routers), renumbered in the looped model of that
    size."""
    from safetensors.torch import load_file, save_file

    meta = json.loads((src.parent / "train_meta.json").read_text())
    cfg = json.loads((src.parent / "adapter_config.json").read_text())
    s0, e0, n0 = meta["band_start"], meta["band_end"] + 1, meta["passes"]
    s1, e1 = band
    skip = (s1 - s0) % interval
    index = {k: k for k in range(s1)}
    for j in range(e1 - s1):
        index[s0 + skip + j] = s1 + j
    for j in range(layers - e1):
        index[e0 + (n0 - 1) * (e0 - s0) + j] = e1 + (passes - 1) * (e1 - s1) + j
    out = {}
    for key, v in load_file(str(src)).items():
        head, _, rest = key.partition("layers.")
        k, _, tail = rest.partition(".")
        if int(k) in index:
            out[f"{head}layers.{index[int(k)]}.{tail}"] = v
    alphas = {f"layers.{index[int(pat.split('.')[1])]}.{pat.split('.', 2)[2]}": a
              for pat, a in (cfg.get("alpha_pattern") or {}).items() if int(pat.split(".")[1]) in index}
    folder.mkdir(parents=True, exist_ok=True)
    save_file(out, str(folder / "adapter_model.safetensors"))
    routers = load_file(str(src.parent / "router_weights.safetensors"))
    save_file({f"blk.{index[k]}.ffn_gate_inp.weight": routers[f"blk.{k}.ffn_gate_inp.weight"] for k in index},
              str(folder / "router_weights.safetensors"))
    (folder / "adapter_config.json").write_text(json.dumps({**cfg, "alpha_pattern": alphas}))
    (folder / "train_meta.json").write_text(json.dumps({**meta, "band_start": s1, "band_end": e1 - 1,
                                                       "passes": passes}))
    return folder / "adapter_model.safetensors"


def test_looped_35b_a3b_peft_caches_and_verify_match_step_by_step(moe_model_path, moe_loop_path, tmp_path):
    """The PEFT adapter of the 35B-A3B on the first 5 layers of a checkpoint of its architecture (band 1 .. 3, 3
    passes): LoRA terms in the prelude, the band (all passes, linear and full attention) and the coda, gated entries,
    the adapter's routers. The logits may differ by up to 0.15: without a loop a prompt in two chunks already differs
    by 0.06 from the prompt at once (other expert kernels for other numbers of tokens)."""
    from seventy.model.qwen3_5 import Qwen35TextModel

    adapter = small_peft_adapter(moe_loop_path, tmp_path / "peft")
    check_looped(Qwen35TextModel, moe_model_path, adapter, tmp_path, 5, 3, 300, 40, peft=True, tol=0.15,
                 core=(1, 4))

"""A looped model on the GPU (the first 12 layers of the real 27B checkpoint, model_path, with the first core steps and
coda layers of the real loop adapter, loop_adapter_path, at 3 passes; the core is layers 4 .. 7, whose kinds match the
adapter's first four core steps): the caches and states of the extra passes stay right. A prompt read in two chunks
gives the logits of the prompt read at once; decoding six tokens one at a time gives the logits of a speculative
verify of [t1, t2, x, x, x] with three wrong drafts, its commit of 2 rows, then t3 .. t6 one at a time."""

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

LAYERS, CORE = 12, (4, 8)


def small_adapter(src, folder):
    """The adapter's entry, its first four core steps and first two coda layers, for the core layers CORE."""
    from safetensors.torch import load_file, save_file

    t = load_file(str(src))
    keep = {k: v for k, v in t.items() if k.startswith("workspace_entry.")
            or (k.startswith("core_steps.") and int(k.split(".")[1]) < CORE[1] - CORE[0])
            or (k.startswith("coda.") and int(k.split(".")[1]) < 2)}
    f = folder / "small.safetensors"
    save_file(keep, str(f))
    f.with_suffix(".json").write_text(json.dumps({"T_max": 4, "loop_config": {
        "core_start": CORE[0], "core_end": CORE[1], "coda_lora_layers": 2, "lora_alpha": 32.0,
        "per_pass_conditioning": True}}))
    return f


def test_looped_caches_and_verify_match_step_by_step(model_path, loop_adapter_path, tmp_path):
    from seventy.model.qwen3_5 import Qwen35TextModel

    adapter = small_adapter(loop_adapter_path, tmp_path)
    cfg = load_config(model_path)
    text = replace(cfg.text, num_layers=LAYERS, layer_types=cfg.text.layer_types[:LAYERS],
                   loop=LoopSpec(CORE[0], CORE[1], 3, str(adapter)))
    cfg = replace(cfg, text=text)
    dev = torch.device("cuda", 0)
    with Checkpoint(model_path) as ckpt:
        model = Qwen35TextModel(cfg, ckpt, dev, torch.float16)
    assert len(model.loop.terms) == 2 * (CORE[1] - CORE[0]) + 2
    cache = ModelCache(cfg.text, 120, 16, 3, torch.float16, dev)
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(1000, 60000, (300,), generator=g).tolist()
    cont = torch.randint(1000, 60000, (6,), generator=g).tolist()
    tables = [list(range(40 * s, 40 * s + 40)) for s in range(3)]

    def run(slot, tokens, start, logits="last", stash=None):
        step = StepInput.build([SequenceChunk(tokens, start, tables[slot], slot, logits=logits)], 16, dev)
        out, _ = model.forward(step, cache, stash=stash)
        return out.float(), step

    whole = [run(slot, prompt, 0)[0][-1] for slot in (0, 1)]
    run(2, prompt[:170], 0)
    chunked = run(2, prompt[170:], 170)[0][-1]
    assert int(whole[0].argmax()) == int(chunked.argmax())
    assert (whole[0] - chunked).abs().max().item() < 0.05
    n = len(prompt)
    a = [run(0, [cont[i]], n + i)[0][-1] for i in range(6)]
    stash = {}
    verified, step = run(1, [cont[0], cont[1], 7, 8, 9], n, logits="all", stash=stash)
    model.commit(step, cache, stash, torch.tensor([2], dtype=torch.int32, device=dev))
    b = [verified[0], verified[1]] + [run(1, [cont[i]], n + i)[0][-1] for i in range(2, 6)]
    for i in range(6):
        assert int(a[i].argmax()) == int(b[i].argmax()), i
        assert (a[i] - b[i]).abs().max().item() < 0.05, i

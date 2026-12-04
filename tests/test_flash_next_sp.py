"""The sequence-parallel prefill of Qwen4-Exp on 4 GPUs (Qwen4ExpTextModel._forward_sp: the streams split by rows
over the ranks) against the replicated path, on the first 4 layers of a real checkpoint (flash_next_path: Gated
DeltaNet layers, the PLE layer, a QSA attention layer, the experts; with the KV split of 4 GPUs). Sequence A
prefills 1500 tokens with the split, sequence B the same tokens without it. Each layer's streams must agree in every
row to 0.05; the last row's logits, and those of four decode steps after it (the caches, the Gated DeltaNet and PLE
states of both prefills), must pick the same token and agree to 0.5: the head and the QSA layer's choice of key
blocks (a discrete top-k) make small stream differences larger in the logits. With the taps of a DFlash2 drafter
(Qwen4ExpTextModel.tap), both paths give each layer's hidden_size values per row, the same to 3 % (the norm of
the difference over the norm of the values)."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model,
              pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 4
                                      and kernels_available()),
                                 reason="needs 4 CUDA GPUs and the kernel library")]


def run_rank(rank, port, path, queue):
    from seventy import memory
    from seventy.engine import distributed
    from seventy.engine.cache import ModelCache
    from seventy.engine.step import SequenceChunk, StepInput
    from seventy.engine.worker import load_shard
    from seventy.model import qwen4_exp
    from seventy.parallel import Parallel

    distributed.share_cpus(4)
    torch.cuda.set_device(rank)
    distributed.init(rank, 4, port, "nccl")
    dev = torch.device("cuda", rank)
    cfg, model = load_shard(str(path), rank, 4, dev, torch.float16, layers=4)
    cache = ModelCache(cfg.text, 260, 16, 3, torch.float16, dev, par=Parallel(rank, 4),
                       kv_split=memory.kv_split(cfg, 4, 16))
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(1000, 60000, (1500,), generator=g).tolist()
    cont = torch.randint(1000, 60000, (4,), generator=g).tolist()
    tables = [list(range(0, 120)), list(range(120, 240))]

    def run(slot, tokens, start, capture=()):
        step = StepInput.build([SequenceChunk(tokens, start, tables[slot], slot, logits="last")], 16, dev)
        logits, captured = model.forward(step, cache, capture=capture)
        return logits.float()[-1], captured

    layers = (0, 1, 2, 3)
    qwen4_exp.SP_ROWS = 256
    first_a, streams_a = run(0, prompt, 0, layers)
    qwen4_exp.SP_ROWS = 0
    first_b, streams_b = run(1, prompt, 0, layers)
    streams = max((streams_a[i].float() - streams_b[i].float()).abs().max().item() for i in layers)
    a, b = [first_a], [first_b]
    for i in range(4):
        a.append(run(0, [cont[i]], len(prompt) + i)[0])
        b.append(run(1, [cont[i]], len(prompt) + i)[0])
    model.tap = True
    qwen4_exp.SP_ROWS = 256
    taps_a = run(0, prompt, 0, layers)[1]
    qwen4_exp.SP_ROWS = 0
    taps_b = run(1, prompt, 0, layers)[1]
    widths = sorted({t[i].shape[-1] for t in (taps_a, taps_b) for i in layers} | {cfg.text.hidden_size})
    taps = [round(((taps_a[i].float() - taps_b[i].float()).norm() / taps_b[i].float().norm()).item(), 5)
            for i in layers]
    torch.cuda.synchronize()
    queue.put((rank, (streams, [((x - y).abs().max().item(), int(x.argmax()), int(y.argmax())) for x, y in zip(a, b)],
                      widths, taps)))
    distributed.shutdown()


def test_sequence_parallel_prefill_matches_the_replicated_path(flash_next_path):
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, port, flash_next_path, queue)) for r in range(4)]
    for p in procs:
        p.start()
    results = dict(from_ranks(queue, procs, 900) for _ in range(4))
    for p in procs:
        p.join(timeout=60)
    streams, logits, widths, taps = results[0]
    assert streams < 0.05, results[0]
    assert len(widths) == 1 and max(taps) < 0.03, results[0]
    for diff, top_a, top_b in logits:
        assert top_a == top_b and diff < 0.5, results[0]

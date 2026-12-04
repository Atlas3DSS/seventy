"""The sampler: rows without penalties and with a top_k of 1 .. KMAX take sample_top on the device, all at once,
with the distribution of the host path (_filter); greedy rows take the argmax; the other rows keep the host path,
each in its own place of the batch; a seed gives the same tokens again."""

import torch

from seventy.engine.sampling import KMAX, RowState, SamplingParams, _filter, on_device, sample


def test_device_sampler_keeps_the_host_distribution():
    torch.manual_seed(3)
    v, trials = 300, 40000
    logits = torch.randn(v) * 3
    params = SamplingParams(temperature=0.7, top_k=20, top_p=0.9, min_p=0.05)
    gen = torch.Generator().manual_seed(9)
    rows = [RowState(params, [1], [], gen) for _ in range(trials)]
    assert on_device(rows[0])
    tokens, _ = sample(logits.expand(trials, v).contiguous(), rows)
    counts = torch.bincount(torch.tensor(tokens), minlength=v).float() / trials
    want = torch.softmax(_filter(logits / params.temperature, params), dim=-1)
    assert (counts - want).abs().max() < 0.01, (counts.topk(8), want.topk(8))


def test_rows_of_both_paths_keep_their_places_and_seeds_repeat():
    torch.manual_seed(4)
    v = 200
    logits = torch.randn(4, v) * 2
    plain = SamplingParams(temperature=0)
    sampled = SamplingParams(temperature=1.0, top_k=5, seed=7)
    penalised = SamplingParams(temperature=0, repetition_penalty=1.5)
    wide = SamplingParams(temperature=1.0, top_k=0, seed=8)
    assert on_device(RowState(sampled, [1], [], None)) and not on_device(RowState(penalised, [1], [], None))
    assert not on_device(RowState(wide, [1], [], None)) and KMAX == 64

    def run():
        rows = [RowState(plain, [1], [], None),
                RowState(sampled, [1], [], torch.Generator().manual_seed(sampled.seed)),
                RowState(penalised, [int(logits[2].argmax())], [], None),
                RowState(wide, [1], [], torch.Generator().manual_seed(wide.seed))]
        return sample(logits.clone(), rows)[0]

    first = run()
    assert first[0] == int(logits[0].argmax())
    assert first[1] in torch.topk(logits[1], 5).indices.tolist()
    penalised_logits = logits[2].clone()
    top = int(penalised_logits.argmax())
    penalised_logits[top] = penalised_logits[top] / 1.5 if penalised_logits[top] > 0 else penalised_logits[top] * 1.5
    assert first[2] == int(penalised_logits.argmax())
    assert run() == first

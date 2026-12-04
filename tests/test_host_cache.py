"""The host tier of the prefix cache: the scheduler's spills and fetches move the right data (checked on a model of
the cache that records which tokens each block row and state slot holds), and ModelCache copies blocks and slots to
the host and back."""

import pytest
import torch

from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Scheduler, Status

BS = 16


class TokenCache:
    """KV blocks as lists of the tokens their rows hold, state slots as the tokens they have seen (a step from
    token 0 starts from an empty state, as the model's does)."""

    def __init__(self):
        self.blocks, self.slots, self.host_blocks, self.host_slots = {}, {}, {}, {}

    def apply(self, copies):
        for kind, src, dst in copies:
            if kind == "block":
                self.blocks[dst] = list(self.blocks[src])
            elif kind == "slot":
                self.slots[dst] = self.slots[src]
            elif kind == "spill":
                for g, h in zip(src, dst):
                    self.host_blocks[h] = list(self.blocks[g])
            elif kind == "fetch":
                for h, g in zip(src, dst):
                    self.blocks[g] = list(self.host_blocks[h])
            elif kind == "spill_slot":
                self.host_slots[dst] = self.slots[src]
            elif kind == "fetch_slot":
                self.slots[dst] = self.host_slots[src]

    def check_and_compute(self, r: Request, start: int, count: int):
        tokens = r.key_tokens
        assert start == 0 or self.slots.get(r.slot) == tuple(tokens[:start]), r.id
        for i in range(start):
            assert self.blocks[r.blocks[i // BS]][i % BS] == tokens[i], (r.id, i)
        for i in range(start, start + count):
            self.blocks.setdefault(r.blocks[i // BS], [None] * BS)[i % BS] = tokens[i]
        self.slots[r.slot] = tuple(tokens[: start + count])


def step(s: Scheduler, cache: TokenCache, next_token=7):
    plan = s.schedule()
    cache.apply(plan.copies)
    for w in plan.decode + plan.prefill:
        r = w.request
        cache.check_and_compute(r, w.start, w.count)
        r.computed = w.start + w.count
        if r.computed == r.length:
            r.output.append(next_token)
            if len(r.output) >= r.params.max_tokens:
                s.finish(r, "length")
    return plan


def run(s, cache, requests, steps=400):
    computed = 0
    for r in requests:
        s.add(r)
    for _ in range(steps):
        if not s.has_work():
            break
        plan = step(s, cache)
        computed += sum(w.count for w in plan.prefill)
    assert all(r.status is Status.FINISHED for r in requests)
    return computed


def conversations(n, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    first = [torch.randint(10, 5000, (length,), generator=g).tolist() for _ in range(n)]
    return first


def test_conversations_beyond_the_gpu_cache_come_back_from_the_host():
    """Six conversations of 600 tokens on a GPU cache that holds about two: with a host tier the second turns fetch
    their first turns from the host, compute only their new tokens, and every row they read holds its token."""
    def play(host_blocks, host_slots):
        s = Scheduler(num_blocks=100, block_size=BS, num_slots=6, max_model_len=4096, prefill_budget=4096,
                      max_running=2, cache_entries=4, host_blocks=host_blocks, host_slots=host_slots)
        cache = TokenCache()
        firsts = conversations(6, 600)
        reqs = [Request(f"a{i}", p, SamplingParams(max_tokens=3)) for i, p in enumerate(firsts)]
        total = run(s, cache, reqs)
        seconds = [Request(f"b{i}", r.tokens + [11, 12, 13, 14], SamplingParams(max_tokens=2))
                   for i, r in enumerate(reqs)]
        total += run(s, cache, seconds)
        return s, total

    plain, plain_total = play(0, 0)
    tiered, tiered_total = play(500, 16)
    assert plain.cache.host is None and tiered.cache.host is not None
    assert tiered.cache.host.stored >= 6 and tiered.cache.host.hits == 6
    assert tiered_total < plain_total - 6 * 590


def test_a_preempted_sequence_goes_on_from_the_host():
    s = Scheduler(num_blocks=80, block_size=BS, num_slots=4, max_model_len=4096, prefill_budget=4096,
                  max_running=2, cache_entries=2, host_blocks=200, host_slots=4)
    cache = TokenCache()
    g = torch.Generator().manual_seed(1)
    a = Request("a", torch.randint(10, 5000, (600,), generator=g).tolist(), SamplingParams(max_tokens=400))
    b = Request("b", torch.randint(10, 5000, (600,), generator=g).tolist(), SamplingParams(max_tokens=400))
    run(s, cache, [a, b], steps=2000)
    assert b.preemptions >= 1 and s.cache.host.hits >= 1


def test_a_full_host_tier_drops_its_oldest_entries():
    s = Scheduler(num_blocks=60, block_size=BS, num_slots=4, max_model_len=4096, prefill_budget=4096,
                  max_running=1, cache_entries=1, host_blocks=90, host_slots=2)
    cache = TokenCache()
    firsts = conversations(5, 500, seed=2)
    reqs = [Request(f"a{i}", p, SamplingParams(max_tokens=2)) for i, p in enumerate(firsts)]
    run(s, cache, reqs)
    host = s.cache.host
    assert len(host.entries) <= 2 and len(host.blocks.free) + sum(len(e.host_blocks) for e in host.entries) == 90
    again = Request("c", reqs[-1].tokens + [5], SamplingParams(max_tokens=1))
    run(s, cache, [again])
    assert again.status is Status.FINISHED


def test_host_tier_size_splits_the_memory_over_ranks_slots_and_blocks(monkeypatch):
    from seventy import memory

    gib = 2**30
    assert memory.host_tier(0, True, 1, 1 << 20, 64 << 20, 10**6) == (0, 0)
    assert memory.host_tier(8, False, 1, 1 << 20, 64 << 20, 10**6) == (0, 0)
    blocks, slots = memory.host_tier(8, True, 2, 1 << 20, 64 << 20, 10**6)
    assert slots == int(4 * gib * memory.HOST_SLOT_SHARE) // (64 << 20)
    assert blocks == (4 * gib - slots * (64 << 20)) // (1 << 20)
    assert memory.host_tier(8, True, 2, 1 << 20, 64 << 20, 100) == (100, slots)
    monkeypatch.setattr(memory, "available_host_bytes", lambda: 40 * gib)
    assert memory.host_tier(None, True, 1, 1 << 20, 64 << 20, 10**6) == memory.host_tier(10, True, 1, 1 << 20,
                                                                                         64 << 20, 10**6)
    assert memory.host_tier(0.1, True, 1, 1 << 20, 64 << 20, 10**6) == (0, 0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_model_cache_moves_blocks_and_slots_to_the_host_and_back(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    from seventy.config import parse_config
    from seventy.engine.cache import ModelCache

    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 256, "intermediate_size": 512, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_num_key_heads": 2,
         "linear_num_value_heads": 4, "linear_value_head_dim": 32, "max_position_embeddings": 4096,
         "num_attention_heads": 4, "num_hidden_layers": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": 1000, "dtype": "bfloat16", "tie_word_embeddings": False}
    cfg = parse_config({"architectures": ["Qwen3_5ForCausalLM"], "text_config": t}).text
    cache = ModelCache(cfg, num_blocks=12, block_size=BS, num_slots=3, dtype=torch.float16, device=device,
                       kv_dtype=torch.int8 if device == "cuda" else torch.float16)
    g = torch.Generator(device="cpu").manual_seed(3)
    for t, _ in cache.block_tensors() + cache.slot_tensors():
        t.copy_((torch.randn(t.shape, generator=g) * 50).to(t.dtype))
    before = [t.clone() for t, _ in cache.block_tensors() + cache.slot_tensors()]
    cache.allocate_host(6, 2)
    cache.apply([("spill", [3, 7, 1], [4, 5, 0]), ("spill_slot", 2, 1)])
    for t, _ in cache.block_tensors() + cache.slot_tensors():
        t.zero_()
    cache.apply([("fetch", [4, 5, 0], [3, 7, 1]), ("fetch_slot", 1, 2)])
    if device == "cuda":
        torch.cuda.synchronize()
    for (t, d), b in zip(cache.block_tensors(), before):
        for i in (3, 7, 1):
            assert torch.equal(t.select(d, i), b.select(d, i))
        assert not t.select(d, 0).any()
    for (t, d), b in zip(cache.slot_tensors(), before[len(cache.block_tensors()):]):
        assert torch.equal(t.select(d, 2), b.select(d, 2)) and not t.select(d, 0).any()


def test_engine_second_turn_from_the_host_matches_the_gpu_hit(model_path):
    """A conversation's second turn gives the same tokens and log-probabilities when its first turn comes back from
    the host tier as when it is still on the GPU (the same data, the same steps)."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from seventy.engine.engine import Engine, EngineConfig

    eng = Engine(EngineConfig(model=str(model_path), max_num_seqs=2, max_model_len=8192, cache_entries=2,
                              host_cache_gib=2.0))
    try:
        g = torch.Generator().manual_seed(5)
        first = torch.randint(1000, 60000, (1500,), generator=g).tolist()
        params = SamplingParams(max_tokens=12, temperature=0.0, logprobs=1)

        def turn(prompt, rid):
            eng.add_request(prompt, params, request_id=rid)
            tokens, logprobs = [], []
            while eng.has_work():
                for out in eng.step():
                    if out.id == rid:
                        tokens += out.new_tokens
                        logprobs += [lp.logprob for lp in out.new_logprobs]
            return tokens, logprobs

        def second(rid):
            reply, _ = turn(first, rid + "-1")
            return turn(first + reply + [198, 151644, 872, 198], rid + "-2")

        on_gpu = second("gpu")
        host = eng.scheduler.cache.host
        assert host is not None and host.hits == 0
        eng.scheduler.cache.clear()
        host.clear()
        reply, _ = turn(first, "host-1")
        while eng.scheduler.cache.entries:
            eng.scheduler.cache.evict()
        from_host = turn(first + reply + [198, 151644, 872, 198], "host-2")
        assert host.hits == 1 and host.hit_tokens >= len(first)
        assert from_host[0] == on_gpu[0] and from_host[1] == on_gpu[1]
    finally:
        eng.close()

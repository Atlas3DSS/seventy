import gc

import pytest
import torch

from seventy import memory, probe

FLASH_NEXT_TP4 = {"tp": 4, "vision": 237581656, "base": 658495984, "mtp": 570987520, "layer": {"linear_attention":
                 405586696, "linear_attention+ple": 471377363, "full_attention": 418518741}, "experts":
                 {"linear_attention": 355860480, "linear_attention+ple": 355860480, "full_attention": 355860480},
                 "alpha": {"linear_attention": 1966080, "linear_attention+ple": 1966080, "full_attention": 1966080},
                 "experts_per_rank": 128, "count": {"linear_attention": 35, "linear_attention+ple": 1,
                 "full_attention": 12}}


def test_probe_weights_match_what_the_engine_measured_for_flash_next():
    """The probe of Flash-Next on 4 GPUs (seventy.probe, rank 0) scaled to the model: the engine measured 19.19 GiB of
    weights without offload and 10.06 GiB with 60 % of the experts in host memory, and the MTP layer 0.53 GiB."""
    gib = 2**30
    full, host0 = memory.probe_weights(FLASH_NEXT_TP4)
    off, host = memory.probe_weights(FLASH_NEXT_TP4, 0.6)
    assert abs(full / gib - 19.19) < 0.03 and host0 == 0
    assert abs(off / gib - 10.06) < 0.05 and 40 * gib < host < 44 * gib
    assert memory.probe_weights(FLASH_NEXT_TP4, mtp=True)[0] - full == FLASH_NEXT_TP4["mtp"]
    small = {**FLASH_NEXT_TP4, "mtp_q2_0": FLASH_NEXT_TP4["mtp"] // 4}
    kinds = [k for k, c in FLASH_NEXT_TP4["count"].items() for _ in range(c)]
    ones = {**FLASH_NEXT_TP4, "kinds": kinds, "other_scale": [1.0] * len(kinds), "expert_scale": [1.0] * len(kinds)}
    assert memory.probe_weights(ones, 0.6) == (off, host)
    half = {**ones, "expert_scale": [0.5] * len(kinds)}
    stacks = sum(c * FLASH_NEXT_TP4["experts"][k] for k, c in FLASH_NEXT_TP4["count"].items())
    assert abs(full - memory.probe_weights(half)[0] - stacks // 2) <= len(kinds)
    assert memory.probe_weights(small, mtp=True, mtp_experts="q2_0")[0] - full == FLASH_NEXT_TP4["mtp"] // 4
    assert memory.probe_weights(FLASH_NEXT_TP4, mtp=True, mtp_experts="q2_0")[0] - full == FLASH_NEXT_TP4["mtp"]
    assert full - memory.probe_weights(FLASH_NEXT_TP4, vision=False)[0] == FLASH_NEXT_TP4["vision"]


@pytest.mark.model
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_probe_scales_to_the_whole_shard(flash_next_path):
    """The probe (the first layers up to one of each kind) scaled by memory.probe_weights gives what the whole shard
    of rank 0 of 4 takes on the GPU to 1%, without experts in host memory and with half of them there (slots and
    banks). The bound is the allocator's: how it packs the tensors of 1 to 10 MiB into its 20 MiB segments moves the
    whole shard by up to about 0.6% between builds with and without experts in host memory, which a probe without
    them cannot see (the engine sizes its KV cache from the memory it measures, so the plan is a prediction)."""
    moe_model_path = flash_next_path
    measured = probe.probe(str(moe_model_path), 4)
    gc.collect()
    torch.cuda.empty_cache()
    for offload in (0.0, 0.5):
        model, used = probe.build_rank0(str(moe_model_path), 4, None, True, offload)
        est, _ = memory.probe_weights(measured, offload)
        assert abs(est - used) < 0.01 * used, (offload, est, used)
        del model
        gc.collect()
        torch.cuda.empty_cache()

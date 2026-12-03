"""Recurrent depth (seventy/model/loop.py): the loop spec of an adapter file, the cache indices of the extra passes,
the low-rank terms on the rows and input columns of seventy's fused projections, and the entry, mixer and LoopCD
math against their formulas."""

import json

import pytest
import torch

from seventy.config import LOOP_INDEX, LoopSpec, loop_adapter_file, loop_spec
from seventy.model import loop
from seventy.model.layers import ACTIVE_LORA, Linear

TYPES = tuple("full_attention" if i % 4 == 3 else "linear_attention" for i in range(8))


def adapter(tmp_path, core=(2, 6), t_max=4, sub="v3.1/ckpt_200"):
    f = tmp_path / f"{sub}.safetensors"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"")
    f.with_suffix(".json").write_text(json.dumps({"loop_config": {"core_start": core[0], "core_end": core[1]},
                                                  "T_max": t_max}))
    return f


def test_loop_spec_reads_the_adapter_and_numbers_the_visits(tmp_path):
    f = adapter(tmp_path)
    assert loop_adapter_file(tmp_path) == f and loop_adapter_file(f) == f
    assert loop_spec(tmp_path, 1, TYPES) is None
    spec = loop_spec(tmp_path, 3, TYPES)
    assert spec == LoopSpec(core_start=2, core_end=6, passes=3, adapter=str(f))
    with pytest.raises(ValueError):
        loop_spec(tmp_path, 5, TYPES)
    with pytest.raises(ValueError):
        loop_spec(adapter(tmp_path / "big", core=(2, 9)), 2, TYPES)
    assert spec.visit_index(0, 4) == 4 and spec.visit_index(2, 4) == 2 * LOOP_INDEX + 4
    from dataclasses import replace

    from seventy.config import TextConfig

    fields = {k: 1 for k in TextConfig.__dataclass_fields__ if k not in ("layer_types", "loop", "exp")}
    fields.update(mrope_section=(1, 1, 1), eos_token_ids=(1,), tie_word_embeddings=False)
    text = replace(TextConfig(**{**fields, "layer_types": TYPES}), loop=spec)
    assert text.loop_attention_visits == (LOOP_INDEX + 3, 2 * LOOP_INDEX + 3)
    assert text.loop_linear_visits == tuple(p * LOOP_INDEX + i for p in (1, 2) for i in (2, 4, 5))


def fake_linear(rows, cols=None):
    """A Linear whose output stacks rows [(module, r0, r1)] of modules of 12 input columns (cols: a shard of them)."""
    lin = Linear.__new__(Linear)
    lin.cols, lin.row_map, off = cols, [], 0
    for module, r0, r1 in rows:
        lin.row_map.append((module, r0, r1, off))
        off += r1 - r0
    lin.out_features = off
    return lin


def test_low_rank_terms_land_on_their_rows_and_input_columns():
    """A term on the up rows of a fused gate/up projection (a shard of the rows) and one on a row-parallel projection
    (a shard of the input columns), as LoopAdapter._terms builds them, against the full products."""
    torch.manual_seed(0)
    a, b = torch.randn(4, 12), torch.randn(10, 4)
    gate = torch.ones(4) + 0.1 * torch.randn(4)
    layer = type("L", (), {})()
    layer.mlp = type("M", (), {})()
    layer.mlp.gate_up = fake_linear([("p.mlp.gate_proj", 2, 6), ("p.mlp.up_proj", 2, 6)])
    layer.mlp.down = fake_linear([("p.mlp.down_proj", 0, 10)], cols=(3, 9))
    t = {"x.mlp.up_proj.lora_a": a, "x.mlp.up_proj.lora_b": b, "x.mlp.up_proj.pass_delta": (gate - 1)[None],
         "x.mlp.up_proj.rem_delta": torch.zeros(1, 4),
         "x.mlp.down_proj.lora_a": a, "x.mlp.down_proj.lora_b": b}
    terms = loop.LoopAdapter._terms(t, "x", layer, 8.0, (0, 0), "cpu", torch.float32)
    x = torch.randn(3, 12)
    y = torch.zeros(3, 8)
    terms[id(layer.mlp.gate_up)].apply(x, y)
    full = (x @ a.T) @ (b * gate * 2.0).T
    assert torch.allclose(y[:, :4], torch.zeros(3, 4)) and torch.allclose(y[:, 4:], full[:, 2:6], atol=1e-5)
    y = torch.zeros(3, 10)
    terms[id(layer.mlp.down)].apply(x[:, 3:9], y)
    torch.testing.assert_close(y, (x[:, 3:9] @ a[:, 3:9].T) @ (b * 2.0).T)


def test_linear_adds_the_active_terms_only():
    lin = fake_linear([("p.q", 0, 3)])
    lin._product = lambda x, out=None: torch.zeros(x.shape[0], 3)
    group = loop.LoraGroup([loop.LoraTerm(torch.ones(2, 1), [(0, torch.ones(1, 3))])])
    x = torch.ones(1, 2)
    assert lin(x).sum() == 0
    ACTIVE_LORA[id(lin)] = group
    try:
        assert lin(x).tolist() == [[2.0, 2.0, 2.0]]
    finally:
        ACTIVE_LORA.clear()


def test_entry_mixer_and_loop_cd_follow_their_formulas():
    torch.manual_seed(1)
    h, r = 16, 4
    rnd = lambda *s: torch.randn(*s) * 0.3
    t = {"workspace_entry.g_state_base": rnd(h), "workspace_entry.g_mix_base": rnd(h),
         "workspace_entry.g_state_pass": rnd(3, h), "workspace_entry.g_state_rem": rnd(3, h),
         "workspace_entry.g_mix_pass": rnd(3, h), "workspace_entry.g_mix_rem": rnd(3, h),
         "workspace_entry.norm_s.weight": rnd(h) + 1, "workspace_entry.norm_a.weight": rnd(h) + 1,
         "workspace_entry.entry_a": rnd(r, 2 * h), "workspace_entry.entry_b": rnd(h, r),
         "core_steps.0.mixer.gamma": rnd(h), "core_steps.0.mixer.delta_kappa": rnd(h),
         "core_steps.0.mixer.gamma_pass": rnd(3, h), "core_steps.0.mixer.gamma_rem": rnd(3, h),
         "core_steps.0.mixer.dkappa_pass": rnd(3, h), "core_steps.0.mixer.dkappa_rem": rnd(3, h),
         "core_steps.0.mixer.norm.weight": rnd(h) + 1, "core_steps.0.mixer.mix_a": rnd(r, h),
         "core_steps.0.mixer.mix_b": rnd(h, r)}
    a, s, x = rnd(2, h) * 3, rnd(2, h) * 3, rnd(2, h) * 3
    norm = lambda v, w: v / torch.sqrt((v * v).mean(-1, keepdim=True) + 1e-5) * w
    rms = lambda v: torch.sqrt((v * v).mean(-1, keepdim=True) + 1e-6)
    e = "workspace_entry."
    gs = torch.tanh(t[e + "g_state_base"] + t[e + "g_state_pass"][1] + t[e + "g_state_rem"][0])
    gm = t[e + "g_mix_base"] + t[e + "g_mix_pass"][1] + t[e + "g_mix_rem"][0]
    ns, na = norm(s, t[e + "norm_s.weight"]), norm(a, t[e + "norm_a.weight"])
    delta = torch.cat((ns, na), -1) @ t[e + "entry_a"].T @ t[e + "entry_b"].T
    want = a + gs * (ns * rms(a) / rms(ns) - a) + gm * delta
    torch.testing.assert_close(loop.Entry(t, 1, 0, "cpu", {})(a, s), want, rtol=1e-5, atol=1e-5)
    m = "core_steps.0.mixer."
    g = t[m + "gamma"] + t[m + "gamma_pass"][2] + t[m + "gamma_rem"][1]
    k = t[m + "delta_kappa"] + t[m + "dkappa_pass"][2] + t[m + "dkappa_rem"][1]
    want = x + k * x + g * (norm(s, t[m + "norm.weight"]) @ t[m + "mix_a"].T @ t[m + "mix_b"].T)
    torch.testing.assert_close(loop.Mixer(t, 0, 2, 1, "cpu", {})(x, s), want, rtol=1e-5, atol=1e-5)
    hcd = x + 0.15 * (x - s)
    torch.testing.assert_close(loop.loop_cd(x, s, 0.15), hcd * rms(x) / rms(hcd))


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 5, 40])
def test_lora_group_on_the_gpu_matches_the_products(rows):
    """LoraGroup on the GPU (k-split product for u, lora_add for each term's columns) against FP32 products: two
    terms of one projection, one of them on two row ranges."""
    from seventy.ops import kernels_available

    if not (torch.cuda.is_available() and kernels_available()):
        pytest.skip("needs a CUDA GPU and the kernel library")
    torch.manual_seed(rows)
    k = 512
    a1, a2 = (torch.randn(k, 16) * 0.05).half().cuda(), (torch.randn(k, 16) * 0.05).half().cuda()
    b1, b2, b3 = ((torch.randn(16, n) * 0.05).half().cuda() for n in (96, 40, 64))
    group = loop.LoraGroup([loop.LoraTerm(a1, [(0, b1), (200, b2)]), loop.LoraTerm(a2, [(100, b3)])])
    assert group.dense is not None
    x = torch.randn(rows, k).half().cuda()
    y = torch.randn(rows, 300).half().cuda()
    want = y.float().clone()
    u1, u2 = x.float() @ a1.float(), x.float() @ a2.float()
    want[:, :96] += u1 @ b1.float()
    want[:, 200:240] += u1 @ b2.float()
    want[:, 100:164] += u2 @ b3.float()
    group.apply(x, y)
    torch.testing.assert_close(y.float(), want, rtol=2e-3, atol=2e-3)

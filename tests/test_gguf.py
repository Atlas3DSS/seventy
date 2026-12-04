"""GGUF (seventy/gguf.py, csrc/gguf.cu): the file reader on a small written file (metadata, tensors, split files),
the CPU dequantization of known blocks, the GPU dequantization of every format against the CPU one, and the
grouped expert product of the decode path against dense products."""

import struct

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
KINDS = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_S", "IQ1_M",
         "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "MXFP4"]
IDS = {v: k for k, v in gguf.TYPE_NAMES.items()}


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, metadata: dict, tensors: list[tuple[str, tuple[int, ...], str, bytes]]):
    """A GGUF v3 file: string and uint32 metadata, tensors (name, dims fastest first, type, raw bytes)."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        head += _string(k) + (struct.pack("<I", 8) + _string(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    offset = 0
    for name, dims, kind, raw in tensors:
        head += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", IDS[kind], offset)
        offset += -(-len(raw) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    body = b"".join(raw + b"\0" * (-len(raw) % 32) for _, _, _, raw in tensors)
    path.write_bytes(head + body)


def random_blocks(kind: str, count: int, seed: int) -> np.ndarray:
    """count random blocks of kind, with small finite FP16 scales."""
    rng = np.random.default_rng(seed)
    values, size = gguf.BLOCKS[kind]
    b = rng.integers(0, 256, (count, size), dtype=np.uint8)
    two = [(0, 2), (2, 4)]
    halves = {"Q6_K": [(208, 210)], "Q4_K": two, "Q5_K": two, "Q4_1": two, "Q5_1": two, "Q2_K": [(80, 82), (82, 84)],
              "Q3_K": [(108, 110)], "IQ1_M": []}.get(kind, [(0, 2)])
    for a, z in halves:
        b[:, a:z] = (rng.standard_normal(count).astype(np.float16) * 0.01).view(np.uint8).reshape(count, 2)
    if kind == "MXFP4":
        b[:, 0] = rng.integers(118, 128, count, dtype=np.uint8)
    if kind == "IQ1_M":
        h = (rng.standard_normal(count).astype(np.float16) * 0.01).view(np.uint16)
        sc = b[:, 48:56].copy().view("<u2")
        for k in range(4):
            sc[:, k] = (sc[:, k] & 0x0FFF) | (((h >> (4 * k)) & 15) << 12)
        b[:, 48:56] = sc.view(np.uint8)
    return b


def test_reader_and_split_files(tmp_path):
    w = np.arange(64, dtype=np.float32).reshape(2, 32)
    q = np.zeros((2, 18), np.uint8)
    q[:, :2] = np.array([0.5], np.float16).view(np.uint8)
    q[:, 2:] = 0xE4
    write_gguf(tmp_path / "m-00001-of-00002.gguf", {"general.architecture": "qwen4exp", "split.count": 2},
               [("a.weight", (32, 2), "F32", w.tobytes())])
    write_gguf(tmp_path / "m-00002-of-00002.gguf", {"split.count": 2}, [("b.weight", (64, 2), "Q2_0", q.tobytes())])
    meta, tensors = gguf.open_model(tmp_path / "m-00001-of-00002.gguf")
    assert meta["general.architecture"] == "qwen4exp"
    assert tensors["a.weight"].shape == (2, 32) and np.array_equal(tensors["a.weight"].dequantize(), w)
    b = tensors["b.weight"].dequantize()
    assert b.shape == (2, 64) and np.array_equal(b[0], np.tile([-0.5, 0.0, 0.5, 1.0], 16))


def test_known_blocks():
    d = np.array([0.25], np.float16).view(np.uint8)
    nl = np.concatenate((d, np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8)[::-1] << 4)))[None]
    kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
    assert np.array_equal(gguf.dequantize(nl, "IQ4_NL")[0], 0.25 * np.concatenate((kv, kv[::-1])))
    q8 = np.concatenate((d, np.arange(-16, 16, dtype=np.int8).view(np.uint8)))[None]
    assert np.array_equal(gguf.dequantize(q8, "Q8_0")[0], 0.25 * np.arange(-16, 16, dtype=np.float32))
    fp4 = np.concatenate(([126], np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8)[::-1] << 4)))
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    assert np.array_equal(gguf.dequantize(fp4.astype(np.uint8)[None], "MXFP4")[0],
                          0.5 * np.concatenate((e2m1, e2m1[::-1])))


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_gpu_dequantization_matches_the_cpu():
    from seventy.ops import kernels

    for kind in KINDS:
        values, size = gguf.BLOCKS[kind]
        k = values * 4 if values < 256 else 512
        rows = random_blocks(kind, 37 * (k // values), hash(kind) % 1000).reshape(37, -1)
        want = gguf.dequantize(rows, kind)
        got = kernels.gguf_dequant(torch.from_numpy(rows).cuda(), kind, k).float().cpu().numpy()
        np.testing.assert_allclose(got, want.astype(np.float16).astype(np.float32), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("tokens", [1, 40])
def test_grouped_expert_product_matches_dense(tokens):
    from seventy.ops import kernels

    for kind in ("IQ3_XXS", "Q4_K", "Q2_0"):
        values, size = gguf.BLOCKS[kind]
        experts, n, k, top = 6, 96, 512, 2
        blocks = random_blocks(kind, experts * n * (k // values), tokens + len(kind)).reshape(experts, n, -1)
        w = torch.from_numpy(blocks).cuda()
        dense = torch.from_numpy(gguf.dequantize(blocks.reshape(experts * n, -1), kind).reshape(experts, n, k)).cuda()
        g = torch.Generator().manual_seed(tokens)
        x = torch.randn(tokens, k, generator=g).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().cuda()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan = kernels.moe_plan(ids.reshape(-1), 0, experts, 8)
        out = torch.zeros(tokens * top, n + 8, dtype=torch.float16, device="cuda")
        kernels.gguf_moe(x, top, w, kind, k, plan, out)
        y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_moe(x, top, w, kind, k, plan, y, pair_weight=pw)
        want = torch.stack([dense[int(ids.reshape(-1)[p])].float() @ x[p // top].float() for p in range(tokens * top)])
        torch.testing.assert_close(out[:, :n].float(), want, rtol=2e-2, atol=2e-2 * float(want.abs().max()))
        torch.testing.assert_close(y, want * pw[:, None], rtol=2e-2, atol=2e-2 * float(want.abs().max()))


@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("cols", [1, 8])
def test_int8_product_matches_the_dequantized_weight(cols):
    from seventy.ops import kernels

    for kind in [k for k in KINDS if k not in ("F32", "F16", "BF16")]:
        values, size = gguf.BLOCKS[kind]
        n, k = 70, 1024
        rows = random_blocks(kind, n * (k // values), cols + len(kind)).reshape(n, -1)
        dense = torch.from_numpy(gguf.dequantize(rows, kind)).cuda()
        g = torch.Generator().manual_seed(cols)
        x = torch.randn(cols, k, generator=g).half().cuda()
        out = torch.zeros(cols, n + 5, dtype=torch.float16, device="cuda")
        kernels.gguf_mmvq(kernels.gguf_q8_1(x), torch.from_numpy(rows).cuda(), kind, k, out)
        want = x.float() @ dense.float().T
        torch.testing.assert_close(out[:, :n].float(), want, rtol=3e-2, atol=3e-2 * float(want.abs().max()))


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("tokens", [1, 5])
def test_int8_expert_product_matches_dense(tokens):
    from seventy.ops import kernels

    for kind in ("IQ3_XXS", "Q4_K", "Q2_0"):
        values, size = gguf.BLOCKS[kind]
        experts, n, k, top = 6, 96, 512, 2
        blocks = random_blocks(kind, experts * n * (k // values), tokens + len(kind)).reshape(experts, n, -1)
        w = torch.from_numpy(blocks).cuda()
        dense = torch.from_numpy(gguf.dequantize(blocks.reshape(experts * n, -1), kind).reshape(experts, n, k)).cuda()
        g = torch.Generator().manual_seed(tokens)
        x = torch.randn(tokens, k, generator=g).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().cuda()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan = kernels.moe_plan(ids.reshape(-1), 0, experts, 8)
        xq = kernels.gguf_q8_1(x)
        out = torch.zeros(tokens * top, n + 8, dtype=torch.float16, device="cuda")
        kernels.gguf_mmvq(xq, w, kind, k, out, plan, row_div=top)
        y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_mmvq(xq, w, kind, k, y, plan, row_div=top, pair_weight=pw)
        want = torch.stack([dense[int(ids.reshape(-1)[p])].float() @ x[p // top].float() for p in range(tokens * top)])
        torch.testing.assert_close(out[:, :n].float(), want, rtol=3e-2, atol=3e-2 * float(want.abs().max()))
        torch.testing.assert_close(y, want * pw[:, None], rtol=3e-2, atol=3e-2 * float(want.abs().max()))


def _write_meta(path, metadata: dict, tensors):
    """write_gguf with int arrays and uint32 values in the metadata."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        head += _string(k)
        if isinstance(v, str):
            head += struct.pack("<I", 8) + _string(v)
        elif isinstance(v, list):
            head += struct.pack("<IIQ", 9, 11, len(v)) + b"".join(struct.pack("<q", x) for x in v)
        else:
            head += struct.pack("<II", 4, v)
    offset = 0
    for name, dims, kind, raw in tensors:
        head += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", IDS[kind], offset)
        offset += -(-len(raw) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + b"".join(raw + b"\0" * (-len(raw) % 32) for _, _, _, raw in tensors))


def test_checkpoint_undoes_the_converter(tmp_path):
    """Tensors in the Hugging Face layout, put through llama.cpp's qwen4exp converter changes (value heads
    tile-major, norms as 1 + w, -exp(A_log), the indexer projection in two parts, the shared gate as a vector, the
    convolution without its middle dimension), come back from GGUFCheckpoint as they were."""
    rng = np.random.default_rng(1)
    G, R, kd, vd, h = 2, 3, 4, 4, 8
    hf = {
        "linear_attn.A_log": rng.standard_normal(G * R).astype(np.float32),
        "linear_attn.dt_bias": rng.standard_normal(G * R).astype(np.float32),
        "linear_attn.in_proj_a.weight": rng.standard_normal((G * R, h)).astype(np.float32),
        "linear_attn.in_proj_z.weight": rng.standard_normal((G * R * vd, h)).astype(np.float32),
        "linear_attn.in_proj_qkv.weight": rng.standard_normal((2 * G * kd + G * R * vd, h)).astype(np.float32),
        "linear_attn.conv1d.weight": rng.standard_normal((2 * G * kd + G * R * vd, 1, 4)).astype(np.float32),
        "linear_attn.out_proj.weight": rng.standard_normal((h, G * R * vd)).astype(np.float32),
        "linear_attn.norm.weight": rng.standard_normal(vd).astype(np.float32),
        "attn_hyper_connection.hc_norm.weight": rng.standard_normal(h).astype(np.float32),
        "mlp.shared_expert_gate.weight": rng.standard_normal((1, h)).astype(np.float32),
        "self_attn.indexer.index_qk_proj.weight": rng.standard_normal((3 * 4, h)).astype(np.float32),
        "ple.norm_key.weight": rng.standard_normal(h).astype(np.float32),
    }

    def tile(x, axis, head):
        shape = list(x.shape)
        grouped = x.reshape(shape[:axis] + [G, R, head] + shape[axis + 1 :])
        return np.ascontiguousarray(np.swapaxes(grouped, axis, axis + 1)).reshape(shape)

    qk = 2 * G * kd
    raw = {
        "ssm_a": tile(-np.exp(hf["linear_attn.A_log"]), 0, 1),
        "ssm_dt.bias": tile(hf["linear_attn.dt_bias"], 0, 1),
        "ssm_alpha.weight": tile(hf["linear_attn.in_proj_a.weight"], 0, 1),
        "attn_gate.weight": tile(hf["linear_attn.in_proj_z.weight"], 0, vd),
        "attn_qkv.weight": np.concatenate((hf["linear_attn.in_proj_qkv.weight"][:qk],
                                           tile(hf["linear_attn.in_proj_qkv.weight"][qk:], 0, vd))),
        "ssm_conv1d.weight": np.concatenate((hf["linear_attn.conv1d.weight"][:qk, 0],
                                             tile(hf["linear_attn.conv1d.weight"][qk:, 0], 0, vd))),
        "ssm_out.weight": tile(hf["linear_attn.out_proj.weight"], 1, vd),
        "ssm_norm.weight": hf["linear_attn.norm.weight"],
        "hc_attn_norm.weight": hf["attn_hyper_connection.hc_norm.weight"] + 1,
        "ffn_gate_inp_shexp.weight": hf["mlp.shared_expert_gate.weight"][0],
        "indexer.q_proj.weight": hf["self_attn.indexer.index_qk_proj.weight"][:8],
        "indexer.k_proj.weight": hf["self_attn.indexer.index_qk_proj.weight"][8:],
        "ple_norm_key.weight": hf["ple.norm_key.weight"] + 1,
    }
    tensors = [(f"blk.0.{k}", tuple(reversed(v.shape)), "F32", v.astype(np.float32).tobytes()) for k, v in raw.items()]
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": G, "qwen4exp.ssm.time_step_rank": G * R,
            "qwen4exp.ssm.state_size": kd, "qwen4exp.ssm.inner_size": G * R * vd, "qwen4exp.block_count": 1,
            "qwen4exp.ple.layers": [0], "qwen4exp.ple.layer_multipliers": [3, 5, 7],
            "qwen4exp.ple.head_vocab_sizes": [11, 13], "qwen4exp.ple.head_offsets": [0, 11]}
    _write_meta(tmp_path / "m.gguf", meta, tensors)
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    p = "model.language_model.layers.0."
    for name, want in hf.items():
        np.testing.assert_allclose(ckpt.tensor(p + name).numpy(), want, rtol=1e-6, atol=1e-6, err_msg=name)
    assert ckpt.tensor(p + "ple.ple_embedding.ngram_heads_offsets").tolist() == [0, 11]
    np.testing.assert_allclose(ckpt.linear_part(p + "linear_attn.in_proj_qkv", rows=(2, 5)).numpy(),
                               hf["linear_attn.in_proj_qkv.weight"][2:5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ckpt.linear_part(p + "linear_attn.out_proj", rows=(0, h), cols=(4, 20)).numpy(),
                               hf["linear_attn.out_proj.weight"][:, 4:20], rtol=1e-6, atol=1e-6)


def _q8_0(x: np.ndarray) -> np.ndarray:
    """Q8_0 blocks (uint8 [rows, k / 32 * 34]) of FP32 x [rows, k]."""
    rows, k = x.shape
    v = x.reshape(rows, k // 32, 32)
    d = np.abs(v).max(axis=2, keepdims=True) / 127.0
    q = np.round(v / np.where(d == 0, 1, d)).astype(np.int8)
    out = np.empty((rows, k // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.astype(np.float16).view(np.uint8).reshape(rows, k // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(rows, -1)


@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_dense_weights_stay_in_blocks(tmp_path):
    """A qwen35 (dense) GGUF model: its Q8_0 projections stay in their blocks on the GPU (gguf_part), with the value
    heads of the Gated DeltaNet input projection back in the checkpoint's order and tensor-parallel row and column
    ranges on block boundaries, and give the product of the dequantized weight."""
    from seventy.model.layers import Linear, Source

    rng = np.random.default_rng(3)
    G, R, kd, vd, h, inter = 2, 3, 32, 32, 64, 96
    qk = 2 * G * kd
    qkv = rng.standard_normal((qk + G * R * vd, h)).astype(np.float32)
    down = rng.standard_normal((h, inter)).astype(np.float32)

    def tile(x, head):
        grouped = x.reshape([G, R, head] + list(x.shape[1:]))
        return np.ascontiguousarray(np.swapaxes(grouped, 0, 1)).reshape(x.shape)

    raw = {"attn_qkv.weight": np.concatenate((qkv[:qk], tile(qkv[qk:], vd))), "ffn_down.weight": down}
    tensors = [(f"blk.0.{k}", tuple(reversed(v.shape)), "Q8_0", _q8_0(v).tobytes()) for k, v in raw.items()]
    meta = {"general.architecture": "qwen35", "qwen35.ssm.group_count": G, "qwen35.ssm.time_step_rank": G * R,
            "qwen35.ssm.state_size": kd, "qwen35.ssm.inner_size": G * R * vd, "qwen35.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, tensors)
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    p = "model.language_model.layers.0."
    x = torch.randn(3, h, dtype=torch.float16, device="cuda")
    for module, rows, cols, k in ((p + "linear_attn.in_proj_qkv", ((32, 96), (200, 260)), None, h),
                                  (p + "mlp.down_proj", None, (32, 96), 64)):
        lin = Linear(ckpt, [Source(module, rows)], torch.float16, "cuda", cols=cols)
        assert lin.gguf is not None
        want_w = torch.cat([ckpt.linear_part(module, rows=r, cols=cols) for r in rows or ((0, ckpt.out_rows(module)),)])
        xi = torch.randn(3, k, dtype=torch.float16, device="cuda")
        want = xi.float() @ want_w.cuda().float().T
        got = lin(xi)
        torch.testing.assert_close(got.float(), want, rtol=3e-2, atol=3e-2 * float(want.abs().max()))
        torch.testing.assert_close(lin.weight().float().cpu(), want_w.float(), rtol=1e-3, atol=1e-3)
    assert ckpt.gguf_part(p + "linear_attn.in_proj_qkv", cols=(0, 48)) is None


@pytest.mark.parametrize("where", ["", "MTP/"])
def test_checkpoint_reads_a_separate_mtp_file(tmp_path, where):
    """A separate MTP file (llama.cpp's nextn layer as the last block) in the folder, or in its MTP subfolder as in
    unsloth's repositories, gives the mtp.* tensors: eh_proj as fc_embedding and fc_hidden, the first hyper-connection
    products as their mix and injection rows, the norms without the + 1, the experts as GGUF blocks. has_mtp sees it;
    the main file is still the model."""
    from seventy.config import has_mtp

    rng = np.random.default_rng(2)
    h, rank, hc = 8, 4, 2
    main = [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())]
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, main)
    assert not has_mtp(tmp_path)
    eh = rng.standard_normal((h, 2 * h)).astype(np.float32)
    inject = rng.standard_normal((rank + hc, hc * h)).astype(np.float32)
    enorm = rng.standard_normal(h).astype(np.float32)
    q = rng.standard_normal((2 * h, h)).astype(np.float32)
    experts = random_blocks("Q8_0", 3 * h * 32 // 32, 3)
    raw = {"nextn.eh_proj.weight": (eh, "F32"), "hc_attn_down_inject.weight": (inject, "F32"),
           "nextn.enorm.weight": (enorm + 1, "F32"), "attn_q.weight": (q, "F32")}
    tensors = [(f"blk.1.{k}", tuple(reversed(v.shape)), t, v.tobytes()) for k, (v, t) in raw.items()]
    tensors.append(("blk.1.ffn_gate_exps.weight", (32, h, 3), "Q8_0", experts.tobytes()))
    tensors.append(("output.weight", (h, 4), "F32", np.zeros((4, h), np.float32).tobytes()))
    (tmp_path / where).mkdir(exist_ok=True)
    _write_meta(tmp_path / f"{where}mtp-m.gguf", {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2,
                                                  "qwen4exp.nextn_predict_layers": 1, "qwen4exp.embedding_length": h,
                                                  "qwen4exp.hyper_connection.low_rank": rank}, tensors)
    assert has_mtp(tmp_path)
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    assert "model.language_model.layers.0.linear_attn.norm.weight" in ckpt.names()
    got = {n: ckpt.tensor(n).numpy() for n in ckpt.names("mtp.")}
    np.testing.assert_array_equal(got["mtp.fc_embedding.weight"], eh[:, :h])
    np.testing.assert_array_equal(got["mtp.fc_hidden.weight"], eh[:, h:])
    np.testing.assert_array_equal(got["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"], inject[:rank])
    np.testing.assert_array_equal(got["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"], inject[rank:])
    np.testing.assert_allclose(got["mtp.pre_fc_norm_embedding.weight"], enorm, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(got["mtp.layers.0.self_attn.q_proj.weight"], q)
    assert ckpt.shape("mtp.fc_hidden.weight") == (h, h)
    np.testing.assert_array_equal(ckpt.rows("mtp.fc_embedding.weight", 2, 5).numpy(), eh[2:5, :h])
    assert ckpt.experts("mtp.layers.0.mlp.experts")["gate"].type == "Q8_0"
    assert not any(n.startswith("model.") and "lm_head" in n for n in ckpt.names("mtp."))


def test_checkpoint_reads_the_vision_projector_file(tmp_path):
    """A vision projector file (mmproj-*.gguf, llama.cpp's qwen3vl_merger) in the folder gives the model.visual.*
    tensors: the two frames of the patch embedding stacked on the time axis, the blocks and the merger under the
    checkpoint's names, the LayerNorm weights as stored (no + 1), and the model keeps its vision_config."""
    rng = np.random.default_rng(3)
    main = [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())]
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, main)
    t0, t1 = rng.standard_normal((8, 3, 4, 4)).astype(np.float32), rng.standard_normal((8, 3, 4, 4)).astype(np.float32)
    qkv, post = rng.standard_normal((24, 8)).astype(np.float32), rng.standard_normal(8).astype(np.float32)
    fc2 = rng.standard_normal((6, 32)).astype(np.float32)
    raw = {"v.patch_embd.weight": t0, "v.patch_embd.weight.1": t1, "v.blk.0.attn_qkv.weight": qkv,
           "v.post_ln.weight": post, "mm.2.weight": fc2}
    projector = {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger"}
    _write_meta(tmp_path / "mmproj-m-F16.gguf", projector,
                [(k, tuple(reversed(v.shape)), "F32", v.tobytes()) for k, v in raw.items()])
    assert [f.name for f in gguf.model_files(tmp_path)[0]] == ["m.gguf"]
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.patch_embed.proj.weight").numpy(), np.stack((t0, t1), 2))
    assert ckpt.shape("model.visual.patch_embed.proj.weight") == (8, 3, 2, 4, 4)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.blocks.0.attn.qkv.weight").numpy(), qkv)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.merger.norm.weight").numpy(), post)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.merger.linear_fc2.weight").numpy(), fc2)


def test_gguf_folder_in_check_model_and_the_panel(tmp_path, capsys):
    """check-model and the panel's model check name a GGUF folder's weights GGUF (by bytes) and give no vision
    tower, though the Hugging Face config.json has a vision config and an NVFP4 quantization_config."""
    import argparse
    import json

    from test_config import nvfp4_quant, small_config

    from seventy.__main__ import cmd_check_model
    from seventy.panel import models

    raw = small_config()
    raw["text_config"].update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128)
    raw["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    raw["quantization_config"] = nvfp4_quant()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    (tmp_path / "tokenizer.json").write_text("{}")
    q = random_blocks("Q8_0", 4, 1)
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen4exp"},
               [("a.weight", (32, 4), "Q8_0", q.tobytes()),
                ("b.weight", (4,), "F32", np.zeros(4, np.float32).tobytes())])
    assert cmd_check_model(argparse.Namespace(path=str(tmp_path))) == 0
    out = capsys.readouterr().out
    assert "weights GGUF (most bytes in Q8_0, F32)" in out and "vision no" in out
    info = models.check(tmp_path)
    assert info.details["weights"] == "gguf" and info.details["vision"] is False


def test_header_of_the_first_bytes_and_the_repository_accounting(tmp_path):
    """gguf.read_header reads the metadata and the tensor list from the first bytes of a file (TruncatedHeader when
    they are cut off); the panel groups a repository's files by variant and counts a variant's bytes like
    memory.gguf_gpu_bytes (experts as stored, the PLE table in host memory, F32 tensors at FP16)."""
    from seventy.panel import models

    q = random_blocks("Q8_0", 4 * 2, 1)
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen4exp"},
               [("blk.0.ffn_gate_exps.weight", (32, 4, 2), "Q8_0", q.tobytes()),
                ("per_layer_token_embd.weight", (32, 2), "Q8_0", q[:2].tobytes()),
                ("blk.0.attn_q.weight", (32, 4), "F32", np.zeros((4, 32), np.float32).tobytes())])
    raw = (tmp_path / "m.gguf").read_bytes()
    meta, tensors = gguf.read_header(raw)
    assert meta["general.architecture"] == "qwen4exp" and [t[0] for t in tensors][0] == "blk.0.ffn_gate_exps.weight"
    with pytest.raises(gguf.TruncatedHeader):
        gguf.read_header(raw[:40])
    gpu, host, unknown = models._gguf_gpu_bytes(tensors)
    assert gpu == 8 * 34 + 2 * 32 * 4 and host == 2 * 34 and unknown == []
    files = ["IQ3_XXS/M-IQ3_XXS-00001-of-00002.gguf", "IQ3_XXS/M-IQ3_XXS-00002-of-00002.gguf", "M-Q8_0.gguf",
             "mtp-M-Q8_0.gguf", "mmproj-M-BF16.gguf", "dflash-M-Q4_0.gguf", "imatrix_M.gguf", "README.md"]
    assert models.gguf_variants(files) == {"IQ3_XXS": files[:2], "Q8_0": ["M-Q8_0.gguf"]}


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["ROW_E4M3", "ROW_BF16"])
def test_gather_of_plain_rows(kind):
    """gguf_gather on rows of plain FP8 E4M3 or BF16 values (the n-gram tables of fine-grained FP8 and BF16
    checkpoints) gives the values that PyTorch's own conversion gives (FP8 NaN codes excluded)."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(4)
    rows, dim, heads = 300, 128, 3
    if kind == "ROW_E4M3":
        raw = torch.randint(0, 256, (rows, dim), generator=g, dtype=torch.uint8)
        raw[(raw & 0x7F) == 0x7F] = 0x30
        values = raw.view(torch.float8_e4m3fn).float()
    else:
        values = torch.randn(rows, dim, generator=g).bfloat16()
        raw = values.view(torch.uint8).reshape(rows, 2 * dim)
        values = values.float()
    ids = torch.randint(10, rows, (5, heads + 2), generator=g, dtype=torch.int64)
    out = kernels.gguf_gather(ids.cuda(), 1, 1 + heads, raw.cuda(), 10, dim, kind)
    want = values[ids[:, 1 : 1 + heads] - 10].reshape(5, heads * dim)
    torch.testing.assert_close(out.float().cpu(), want.half().float(), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 5, 40])
def test_dense_weights_as_q8_0_blocks(tmp_path, monkeypatch, rows):
    """With DENSE_Q8 (--dense-q8), a dense BF16 projection loads as Q8_0 blocks (d = max |w| / 127 per 32 values,
    FP16): its products equal those of the dequantized blocks (decode rows on the Q8_0 kernel, prefill rows through
    the dequantized weight), within 2 % of the original weight's."""
    from safetensors.torch import save_file

    from seventy.checkpoint import Checkpoint
    from seventy.model import layers

    g = torch.Generator().manual_seed(rows)
    w = (torch.randn(96, 256, generator=g) * 0.05).bfloat16()
    save_file({"p.weight": w}, str(tmp_path / "model.safetensors"))
    monkeypatch.setattr(layers, "DENSE_Q8", True)
    with Checkpoint(tmp_path) as ckpt:
        lin = layers.Linear(ckpt, [layers.Source("p")], torch.float16, "cuda")
    assert lin.dense is None and lin.gguf[0][1] == "Q8_0T"
    blocks = w.float().view(96, 8, 32)
    d = (blocks.abs().amax(-1, keepdim=True) / 127).half().float()
    q = (blocks / (blocks.abs().amax(-1, keepdim=True) / 127)).round().clamp(-127, 127)
    wq = (q * d).view(96, 256)
    x = torch.randn(rows, 256, generator=g).half()
    got = lin(x.cuda()).float().cpu()
    torch.testing.assert_close(got, x.float() @ wq.T, rtol=2e-3, atol=2e-3)
    want = x.float() @ w.float().T
    assert (got - want).norm() / want.norm() < 0.02

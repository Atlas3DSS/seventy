"""The n-gram table read from its files (csrc/ple_stage.cu, seventy.ops.kernels.PleStager): the gather kernels on
the staging buffers give the rows of the table, eagerly and in a CUDA graph, for GGUF-style rows and NVFP4 tables."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu


def _lib_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from seventy.ops import kernels

    try:
        kernels.lib()
    except OSError:
        pytest.skip("needs the kernel library")
    return kernels


def _table(tmp_path, name: str, rows: int, width: int, seed: int, shards: int = 2):
    """Shards of a uint8 table [rows, width] in files (np.memmap at an offset), with their first rows."""
    g = np.random.default_rng(seed)
    data = g.integers(0, 255, (rows, width), dtype=np.uint8)
    data[:, :2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    cut = np.linspace(0, rows, shards + 1).astype(int)
    parts = []
    for i in range(shards):
        f = tmp_path / f"{name}{i}.bin"
        head = 4096 + 8 * i
        with open(f, "wb") as fh:
            fh.write(bytes(head))
            fh.write(data[cut[i] : cut[i + 1]].tobytes())
        parts.append((int(cut[i]), np.memmap(f, dtype=np.uint8, mode="r", offset=head,
                                              shape=(int(cut[i + 1] - cut[i]), width))))
    return data, parts


def _stager(kernels, mode, parts):
    from seventy.model.qwen4_exp import _file_span

    spans = [(first, a.shape[0], a.ctypes.data, *_file_span(a)) for first, a in parts]
    return kernels.PleStager(mode, spans, parts[0][1].shape[1])


@pytest.mark.parametrize("mode", ["mapped", "stream"])
def test_staged_rows_match_the_table_eagerly_and_in_a_graph(tmp_path, mode):
    kernels = _lib_or_skip()
    from seventy import pinned
    from seventy.model.qwen4_exp import PLE

    rows, width, heads, h0, h1 = 5000, 34, 6, 1, 5
    data, parts = _table(tmp_path, "q8", rows, width, 1)
    stager = _stager(kernels, mode, parts)
    g = {"h0": h0, "h1": h1, "stage": [(stager, width)], "bufs": None, "old": []}
    pinned_table = pinned.empty((rows, width))
    pinned_table.copy_(torch.from_numpy(data))
    gen = torch.Generator().manual_seed(2)

    def check(ids, sids, staging):
        want = kernels.gguf_gather(ids, h0, h1, pinned_table, 0, 32, "Q8_0")
        got = kernels.gguf_gather(sids, h0, h1, staging[0], 0, 32, "Q8_0")
        torch.cuda.synchronize()
        assert torch.equal(got, want)

    ids = torch.randint(0, rows, (40, heads), generator=gen).cuda()
    sids, staging = PLE._stage(PLE.__new__(PLE), ids, g)
    check(ids, sids, staging)
    static = torch.randint(0, rows, (8, heads), generator=gen).cuda()
    PLE._stage(PLE.__new__(PLE), static, g)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sids_g, staging_g = PLE._stage(PLE.__new__(PLE), static, g)
        out = kernels.gguf_gather(sids_g, h0, h1, staging_g[0], 0, 32, "Q8_0")
    for seed in (3, 4):
        static.copy_(torch.randint(0, rows, (8, heads), generator=torch.Generator().manual_seed(seed)).cuda())
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, kernels.gguf_gather(static, h0, h1, pinned_table, 0, 32, "Q8_0"))
    assert not stager.failed()


@pytest.mark.parametrize("mode", ["mapped", "stream"])
def test_staged_nvfp4_rows_match_the_table(tmp_path, mode):
    kernels = _lib_or_skip()
    from seventy import pinned
    from seventy.model.qwen4_exp import PLE

    rows, dim, heads, h0, h1 = 3000, 64, 4, 0, 4
    packed, pparts = _table(tmp_path, "p", rows, dim // 2, 5, shards=3)
    scales = np.minimum(np.random.default_rng(6).integers(0, 255, (rows, dim // 16), dtype=np.uint8), 0x7E)
    sparts = []
    cut = np.linspace(0, rows, 4).astype(int)
    for i in range(3):
        f = tmp_path / f"sc{i}.bin"
        with open(f, "wb") as fh:
            fh.write(scales[cut[i] : cut[i + 1]].tobytes())
        shape = (int(cut[i + 1] - cut[i]), dim // 16)
        sparts.append((int(cut[i]), np.memmap(f, dtype=np.uint8, mode="r", shape=shape)))
    stage = [(_stager(kernels, mode, pparts), dim // 2), (_stager(kernels, mode, sparts), dim // 16)]
    g = {"h0": h0, "h1": h1, "stage": stage, "bufs": None, "old": []}
    tp, ts = pinned.empty((rows, dim // 2)), pinned.empty((rows, dim // 16))
    tp.copy_(torch.from_numpy(packed))
    ts.copy_(torch.from_numpy(scales))
    ids = torch.randint(0, rows, (25, heads), generator=torch.Generator().manual_seed(7)).cuda()
    sids, staging = PLE._stage(PLE.__new__(PLE), ids, g)
    got = kernels.ple_gather(sids, h0, h1, staging[0], staging[1], 0, dim, 0.5)
    want = kernels.ple_gather(ids, h0, h1, tp, ts, 0, dim, 0.5)
    torch.cuda.synchronize()
    assert torch.equal(got, want)

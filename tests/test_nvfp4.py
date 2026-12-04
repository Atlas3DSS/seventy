import torch

from seventy import nvfp4
from seventy.nvfp4 import Nvfp4Weight


def test_pack_roundtrip():
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(16, 16)
    assert torch.equal(nvfp4.pack(nvfp4.unpack(codes)), codes)


def test_dequantize_matches_definition():
    torch.manual_seed(0)
    packed = torch.randint(0, 256, (4, 16), dtype=torch.uint8)
    scales = torch.tensor([0x38, 0x40, 0x01, 0x7E] * 2, dtype=torch.uint8).reshape(4, 2)
    w = Nvfp4Weight(packed, scales, 3.0)
    dense = nvfp4.dequantize(w, torch.float32)
    values = nvfp4.unpack(packed)
    expected = torch.empty(4, 32)
    for i in range(4):
        for j in range(32):
            s = scales[i, j // 16].view(torch.float8_e4m3fn).float().item()
            expected[i, j] = values[i, j] * (torch.tensor(s) / torch.tensor(3.0))
    assert torch.equal(dense, expected)
    assert scales[0, 0].view(torch.float8_e4m3fn).float().item() == 1.0
    assert scales[1, 1].view(torch.float8_e4m3fn).float().item() == 448.0


def test_quantize_error_is_small():
    torch.manual_seed(1)
    w = torch.randn(64, 256) * 0.02
    q = nvfp4.quantize(w)
    err = (nvfp4.dequantize(q, torch.float32) - w).norm() / w.norm()
    assert err < 0.12

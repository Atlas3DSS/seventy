import gc

import pytest
import torch

from seventy import pinned

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_exact_page_locked_memory_that_copies_and_outlives_its_first_tensor():
    """pinned.empty gives page-locked memory (is_pinned) of the asked shape and dtype; a non-blocking copy to the
    GPU reads it; a view keeps the memory registered after the first tensor is gone."""
    t = pinned.empty((1000, 3), torch.float32)
    assert t.shape == (1000, 3) and t.dtype == torch.float32 and t.is_pinned()
    t.copy_(torch.arange(3000, dtype=torch.float32).view(1000, 3))
    view = t[500:]
    del t
    gc.collect()
    assert view.is_pinned()
    gpu = torch.empty(500, 3, device="cuda")
    gpu.copy_(view, non_blocking=True)
    torch.cuda.synchronize()
    assert torch.equal(gpu.cpu(), torch.arange(1500, 3000, dtype=torch.float32).view(500, 3))
    assert pinned.empty(7).shape == (7,) and pinned.empty((0, 4)).numel() == 0

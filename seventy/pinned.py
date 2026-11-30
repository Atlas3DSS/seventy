"""Page-locked host memory of the exact size asked for.

torch.empty(..., pin_memory=True) takes its memory from PyTorch's caching host allocator, which rounds each
allocation up to the next power of two: a 9 GiB tensor locks 16 GiB of RAM. The experts in host memory
(--expert-offload) and the n-gram tables of Qwen4-Exp models are several GiB per rank, so seventy allocates them with
empty() here instead: ordinary host memory registered with cudaHostRegister (on systems with unified addressing the
memory is mapped and portable: GPU kernels read it through the same pointer, and copies from it are asynchronous).
"""

from __future__ import annotations

import math
import weakref

import numpy as np
import torch


def empty(shape: tuple[int, ...] | int, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    """A CPU tensor in page-locked memory of exactly its size. The memory is unregistered (cudaHostUnregister)
    before it is freed, when the tensor and all its views are gone."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    size = math.prod(shape) * dtype.itemsize
    if size == 0:
        return torch.empty(shape, dtype=dtype)
    buf = np.empty(size, dtype=np.uint8)
    ptr = buf.ctypes.data
    rt = torch.cuda.cudart()
    err = rt.cudaHostRegister(ptr, size, 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister of {size / 2**30:.2f} GiB of host memory failed ({err}): the system "
                           "may have too little RAM, or a limit on locked memory (ulimit -l)")
    weakref.finalize(buf, rt.cudaHostUnregister, ptr)
    return torch.from_numpy(buf).view(dtype).view(shape)

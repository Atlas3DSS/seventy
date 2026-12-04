"""Linear layers, built from one or more checkpoint modules and sliced for tensor parallel at load."""

from __future__ import annotations

import os

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import nvfp4, ops
from ..checkpoint import Checkpoint
from ..nvfp4 import GemmWeight, Nvfp4Weight
from ..ops import kernels
from ..upload import to_device

SMALL_BATCH = 64
GGUF_COLS = 8
GGUF_ROWS = 32
GGUF_STEP_ROWS = 128
ACTIVE_LORA: dict = {}
"""The low-rank terms of the layer visit that runs now (a looped model, seventy/model/loop.py): id(Linear) ->
LoraGroup. Linear.__call__ adds them to its output."""
GGUF_TILE_ROWS = 4096
"""Dense Q4_K, Q5_K and Q6_K weights (kernels.GGUF_TILED) with whole 32-row tiles load as tiles for the tiled
kernel, this many rows at a time (a multiple of 32)."""
GGUF_INT8 = os.environ.get("SEVENTY_GGUF_INT8", "0") == "1"
"""GGUF weights: up to GGUF_ROWS rows of x in one launch of the exact tensor-core kernel (csrc/gguf_gemv.cu) per
part; with SEVENTY_GGUF_INT8=1 (engine option --gguf-int8, and for types that kernel does not have) llama.cpp's int8
product (csrc/gguf_mmvq.cu: the activations in Q8_1 blocks, GGUF_COLS rows per launch). Up to GGUF_STEP_ROWS rows (a
verify step of several sequences) take the same kernels GGUF_ROWS rows at a time; more rows (prefill) dequantize the
weight to FP16 for cuBLAS."""
DENSE_Q8 = os.environ.get("SEVENTY_DENSE_Q8", "0") == "1"
"""With SEVENTY_DENSE_Q8=1 (engine option --dense-q8), the dense FP16 and BF16 projections on the GPU become Q8_0
blocks when they load (one FP16 scale per 32 values, as GGUF's Q8_0), in the tiles of the Q8_0 kernel: half the
memory and half the bytes that decoding reads; lossy (about as exact as a GGUF Q8_0 checkpoint)."""
FP8_LINEAR = os.environ.get("SEVENTY_FP8_LINEAR", "1") != "0"
MXFP8_ROWS = os.environ.get("SEVENTY_MXFP8_ROWS", "1") != "0"


PARALLEL_PARTS = os.environ.get("SEVENTY_PARALLEL_PARTS", "1") == "1"
"""The parts of a GGUF Linear (as a Gated DeltaNet layer's in_proj) run side by side on side streams in decode steps
(SEVENTY_PARALLEL_PARTS)."""
PARALLEL_ROWS = 16
_SIDE: dict = {}


def side_stream(device, i: int = 0) -> "torch.cuda.Stream":
    """Side stream i of a CUDA device (made on first use)."""
    key = (torch.device(device).index, i)
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=device)
    return _SIDE[key]


@dataclass(frozen=True)
class Source:
    """Rows of one checkpoint module that go into a linear layer, in order. None means all rows."""

    module: str
    rows: tuple[tuple[int, int], ...] | None = None


class Linear:
    """y = x W^T, where W stacks the row ranges of all sources (so fused projections are one product).

    cols restricts W to an input column range (the shard of a row-parallel layer). NVFP4 weights stay packed;
    on the GPU, batches of up to SMALL_BATCH rows use the fused NVFP4 GEMM kernel, and larger batches (prefill)
    dequantize the weight to FP16 and use cuBLAS. On the CPU (reference runs) the weight is dequantized at each call.
    quantize rounds dense modules to NVFP4 on the GPU (lossy: for drafters), one global scale per source row range.
    Dense FP16 modules of checkpoints that ask for it (pack_dense: GGUF, whose dense tensors arrive dequantized) are
    kept packed for the dense GEMM kernel, which batches of up to 4 x SMALL_BATCH rows use (in parts of SMALL_BATCH)
    instead of cuBLAS; prefill unpacks them. Block-quantized GGUF weights stay in their blocks (GGUFCheckpoint.
    gguf_part) for the int8 kernel; prefill dequantizes them to FP16.
    """

    def __init__(
        self,
        ckpt: Checkpoint,
        sources: list[Source],
        dtype: torch.dtype,
        device: torch.device | str,
        cols: tuple[int, int] | None = None,
        keep_dense: bool = False,
        quantize: bool = False,
    ):
        self.dtype = dtype
        self.cols = cols
        self.row_map: list[tuple[str, int, int, int]] = []
        off = 0
        for s in sources:
            for r0, r1 in s.rows or ((0, ckpt.out_rows(s.module)),):
                self.row_map.append((s.module, r0, r1, off))
                off += r1 - r0
        self.parts: list[Nvfp4Weight] = []
        self.dense: torch.Tensor | None = None
        self.packed = None
        self.gemm: GemmWeight | None = None
        quantized = [ckpt.is_nvfp4(s.module) for s in sources]
        if any(quantized) and not all(quantized):
            raise ValueError(f"cannot fuse quantized and dense modules: {[s.module for s in sources]}")
        self.fp8 = self.fp8_tail = None
        self.gguf: list[tuple[torch.Tensor, str, int]] | None = None
        self.gguf_native = False
        on_gpu = torch.device(device).type == "cuda" and dtype == torch.float16 and not keep_dense and not quantize
        if on_gpu and hasattr(ckpt, "gguf_part") and self._gguf(ckpt, sources, device, cols):
            self.out_features = sum(w.n if isinstance(w, kernels.DenseWeight) else w.shape[0] for w, _, _ in self.gguf)
            return
        if (not quantized[0] and on_gpu and FP8_LINEAR and self._fp8(ckpt, sources, device, cols)):
            self.out_features = self.fp8.n + (self.fp8_tail.n if self.fp8_tail is not None else 0)
            return
        pieces = []
        for s in sources:
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                if quantized[0]:
                    self.parts.append(ckpt.nvfp4_part(s.module, rows=r, cols=cols).to(device))
                else:
                    pieces.append(ckpt.linear_part(s.module, rows=r, cols=cols))
        if pieces and quantize and torch.device(device).type == "cuda" and dtype == torch.float16 \
                and pieces[0].shape[1] % 64 == 0:
            self.gemm = nvfp4.pack_for_gemm([nvfp4.quantize(to_device(_to_dtype(p, dtype), device)) for p in pieces])
        elif pieces:
            self.dense = to_device(_to_dtype(torch.cat(pieces), dtype), device)
            if DENSE_Q8 and on_gpu and self._q8(self.dense):
                self.dense = None
                return
            if (getattr(ckpt, "pack_dense", False) and self.dense.is_cuda and dtype == torch.float16
                    and self.dense.shape[1] % 64 == 0):
                self.packed = kernels.DenseWeight(self.dense)
                self.dense = None
        elif keep_dense:
            self.dense = self._dequantize()
            self.parts = []
        elif self.parts[0].packed.is_cuda and dtype == torch.float16 and self.parts[0].shape[1] % 64 == 0:
            self.gemm = nvfp4.pack_for_gemm(self.parts)
            self.parts = []
        self.out_features = (self.dense.shape[0] if self.dense is not None else self.packed.n if self.packed is not None
                             else self.gemm.n if self.gemm is not None else sum(p.shape[0] for p in self.parts))

    def _q8(self, w: torch.Tensor) -> bool:
        """Keep the dense weight w (FP16 [n, k] on the GPU) as Q8_0 blocks in the tiles of the Q8_0 kernel (DENSE_Q8;
        with GGUF_INT8 untiled, for the int8 kernel): per block of 32 values d = max |w| / 127 (FP16) and the values
        round(w / d). False, and nothing kept, when the shape does not fit the kernel."""
        n, k = w.shape
        if not (w.is_cuda and n % 32 == 0 and k % 64 == 0 and (GGUF_INT8 or kernels.gguf_gemv_fits("Q8_0T", k))):
            return False
        blocks = w.float().view(n, k // 32, 32)
        d = blocks.abs().amax(-1, keepdim=True) / 127.0
        q = torch.where(d > 0, blocks / d, torch.zeros_like(blocks)).round().clamp(-127, 127).to(torch.int8)
        raw = torch.cat((d.half().view(torch.uint8), q.view(torch.uint8)), dim=-1).reshape(n, k // 32 * 34)
        self.gguf = [(raw, "Q8_0", k)] if GGUF_INT8 else [(kernels.gguf_tile(raw, k), "Q8_0T", k)]
        self.gguf_exact = [not GGUF_INT8]
        self.out_features = n
        return True

    def _gguf(self, ckpt, sources: list[Source], device, cols) -> bool:
        """Keep the weight in its GGUF blocks (GGUFCheckpoint.gguf_part): one part per run of source row ranges of the
        same type; a row range that is not block-quantized (such as the BF16 gate rows a and b of the Flash-Next Gated
        DeltaNet projection) is an FP16 part (type "F16"). False, and nothing kept, when no part is block-quantized."""
        from ..ops.kernels import GGUF_TYPE_IDS

        parts = []
        for s in sources:
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                part = ckpt.gguf_part(s.module, rows=r, cols=cols)
                if part is None or part[1] not in GGUF_TYPE_IDS or part[2] % 32:
                    part = (ckpt.linear_part(s.module, rows=r, cols=cols), "F16", None)
                parts.append(part)
        if all(kind == "F16" for _, kind, _ in parts):
            return False
        self.gguf_native = True
        merged: list[list] = []
        for data, kind, k in parts:
            if merged and merged[-1][1] == kind:
                merged[-1][0].append(data)
            else:
                merged.append([[data], kind, k])
        import numpy as np

        self.gguf = []
        for d, kind, k in merged:
            if kind == "F16":
                w = to_device(_to_dtype(torch.cat(d), torch.float16), device)
                if w.is_cuda and w.shape[1] % 64 == 0:
                    w = kernels.DenseWeight(w)
                self.gguf.append((w, kind, w.k if isinstance(w, kernels.DenseWeight) else w.shape[1]))
            else:
                w = to_device(torch.from_numpy(np.concatenate(d) if len(d) > 1 else d[0]), device)
                if (kind == "Q8_0" and w.is_cuda and not GGUF_INT8 and w.shape[0] % 32 == 0
                        and kernels.gguf_gemv_fits("Q8_0T", k)):
                    w, kind = kernels.gguf_tile(w, k), "Q8_0T"
                elif (kind in kernels.GGUF_TILED and w.is_cuda and not GGUF_INT8 and w.shape[0] % 32 == 0
                        and kernels.gguf_gemv_fits(kernels.GGUF_TILED[kind], k)):
                    for r in range(0, w.shape[0], GGUF_TILE_ROWS):
                        w[r : r + GGUF_TILE_ROWS] = kernels.gguf_tile_k(w[r : r + GGUF_TILE_ROWS], kind)
                    kind = kernels.GGUF_TILED[kind]
                elif kind in kernels.GGUF_PLANAR and w.is_cuda and not GGUF_INT8 and kernels.gguf_gemv_fits(kind, k):
                    w, kind = kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind]
                self.gguf.append((w, kind, k))
        self.gguf_exact = [kind != "F16" and not GGUF_INT8 and torch.device(device).type == "cuda"
                           and kernels.gguf_gemv_fits(kind, k) for _, kind, k in self.gguf]
        return True

    def _gguf_call(self, x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
        """x W^T for up to GGUF_ROWS rows: each part on the exact kernel (one launch), on the int8 kernel (GGUF_COLS
        rows per launch; GGUF_INT8, or a type the exact kernel does not have), or an FP16 part on cuBLAS. With
        several parts and up to PARALLEL_ROWS rows on the GPU, the parts after the first run on side streams beside it
        (they write their own columns)."""
        x = x.contiguous()
        y = out if out is not None else torch.empty(x.shape[0], self.out_features, dtype=x.dtype, device=x.device)
        fork = PARALLEL_PARTS and x.is_cuda and len(self.gguf) > 1 and x.shape[0] <= PARALLEL_ROWS
        cur = torch.cuda.current_stream(x.device) if fork else None
        col, sides = 0, []
        for i, ((w, kind, k), exact) in enumerate(zip(self.gguf, self.gguf_exact)):
            if fork and i > 0:
                side = side_stream(x.device, i - 1)
                side.wait_stream(cur)
                sides.append(side)
                with torch.cuda.stream(side):
                    col = self._gguf_part(x, y, w, kind, k, exact, col)
            else:
                col = self._gguf_part(x, y, w, kind, k, exact, col)
        for side in sides:
            cur.wait_stream(side)
        return y

    @staticmethod
    def _gguf_part(x: torch.Tensor, y: torch.Tensor, w, kind: str, k: int, exact: bool, col: int) -> int:
        """One part of _gguf_call into its columns of y from col; returns the next part's first column."""
        if kind == "F16":
            rows = w.n if isinstance(w, kernels.DenseWeight) else w.shape[0]
            if isinstance(w, kernels.DenseWeight) and x.shape[0] <= 64:
                kernels.dense_gemm(x, w, out_fp32=False, out=y[:, col : col + rows])
            else:
                y[:, col : col + rows] = (kernels.dense_gemm(x, w, out_fp32=False) if isinstance(w, kernels.DenseWeight)
                                          else x @ w.T)
            return col + rows
        if exact:
            kernels.gguf_gemv(x, w, kind, k, y[:, col : col + w.shape[0]])
        else:
            for r in range(0, x.shape[0], GGUF_COLS):
                q = kernels.gguf_q8_1(x[r : r + GGUF_COLS])
                kernels.gguf_mmvq(q, w, kind, k, y[r : r + q.shape[0], col : col + w.shape[0]])
        return col + w.shape[0]

    @classmethod
    def from_gguf(cls, w: torch.Tensor, kind: str, k: int) -> "Linear":
        """A Linear of one GGUF part w (uint8 [rows, bytes per row] on the GPU) on the exact kernel."""
        lin = cls.__new__(cls)
        lin.dtype, lin.parts, lin.dense, lin.packed, lin.gemm = torch.float16, [], None, None, None
        lin.cols, lin.row_map = None, []
        lin.fp8 = lin.fp8_tail = None
        lin.gguf, lin.gguf_native = [(w, kind, k)], True
        lin.gguf_exact = [not GGUF_INT8 and w.is_cuda and kernels.gguf_gemv_fits(kind, k)]
        lin.out_features = w.shape[0]
        return lin

    @classmethod
    def dense_q8(cls, w: torch.Tensor) -> "Linear | None":
        """A Linear of the dense weight w (FP16 [n, k] on the GPU) in Q8_0 blocks (_q8, for DENSE_Q8: the LM head of a
        checkpoint that keeps it in BF16), or None when its shape does not fit the kernel."""
        lin = cls.__new__(cls)
        lin.dtype, lin.parts, lin.dense, lin.packed, lin.gemm = torch.float16, [], None, None, None
        lin.cols, lin.row_map = None, []
        lin.fp8 = lin.fp8_tail = None
        lin.gguf, lin.gguf_native = None, False
        return lin if lin._q8(w) else None

    @property
    def n(self) -> int:
        """Output features (as DenseWeight.n and GemmWeight.n, for the LM head)."""
        return self.out_features

    def gguf_logits(self, x: torch.Tensor) -> torch.Tensor:
        """FP32 x W^T of a GGUF weight on the exact kernel, GGUF_ROWS rows per launch (the LM head: its weight is
        never dequantized)."""
        x = x.contiguous()
        y = torch.empty(x.shape[0], self.out_features, dtype=torch.float32, device=x.device)
        for r in range(0, x.shape[0], GGUF_ROWS):
            col = 0
            for w, kind, k in self.gguf:
                rows = w.n if isinstance(w, kernels.DenseWeight) else w.shape[0]
                part = y[r : r + GGUF_ROWS, col : col + rows]
                if kind == "F16":
                    dense = kernels.dense_unpack(w) if isinstance(w, kernels.DenseWeight) else w
                    part.copy_(x[r : r + GGUF_ROWS].float() @ dense.float().T)
                else:
                    kernels.gguf_gemv(x[r : r + GGUF_ROWS], w, kind, k, part)
                col += rows
        return y

    def _fp8(self, ckpt: Checkpoint, sources: list[Source], device, cols) -> bool:
        """Keep FP8 modules (one scale per tensor or per row; MXFP8 modules with one scale per row, see
        Checkpoint.mxfp8_rows) as FP8 for the FP8 GEMM: the leading sources that are FP8 form one weight, and dense
        sources after them a small FP16 tail (in the Gated DeltaNet projection, the gate rows b and a). False, and
        nothing kept, when no leading source is FP8 or k is not a multiple of 64."""
        fp8 = ("fp8", "mxfp8") if MXFP8_ROWS else ("fp8",)
        kinds = [ckpt.kind(s.module) for s in sources]
        lead = 0
        while lead < len(kinds) and kinds[lead] in fp8:
            lead += 1
        if not lead or any(k in fp8 for k in kinds[lead:]):
            return False
        values, scales = [], []
        for s, kind in zip(sources[:lead], kinds):
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                part = ckpt.fp8_part if kind == "fp8" else ckpt.mxfp8_rows
                v, sc = part(s.module, rows=r, cols=cols)
                values.append(v)
                scales.append(sc)
        if values[0].shape[1] % 64:
            return False
        self.fp8 = kernels.DenseWeightFP8.from_fp8(to_device(torch.cat(values), device), torch.cat(scales))
        tail = []
        for s in sources[lead:]:
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                tail.append(ckpt.linear_part(s.module, rows=r, cols=cols))
        if tail:
            self.fp8_tail = kernels.DenseWeight(to_device(_to_dtype(torch.cat(tail), torch.float16), device))
        return True

    def _dequantize(self) -> torch.Tensor:
        if self.parts[0].packed.is_cuda and self.dtype == torch.float16:
            return torch.cat([ops.nvfp4_dequantize(p) for p in self.parts])
        return torch.cat([nvfp4.dequantize(p, self.dtype) for p in self.parts])

    def weight(self) -> torch.Tensor:
        if self.dense is not None:
            return self.dense
        if self.gguf is not None:
            return torch.cat([(kernels.dense_unpack(w) if isinstance(w, kernels.DenseWeight) else w) if kind == "F16"
                              else kernels.gguf_dequant(w, kind, k) for w, kind, k in self.gguf])
        if self.packed is not None:
            return kernels.dense_unpack(self.packed)
        if self.fp8 is not None:
            w = self.fp8.dequantize().to(torch.float16)
            if self.fp8_tail is not None:
                w = torch.cat((w, kernels.dense_unpack(self.fp8_tail)))
            return w
        if self.gemm is not None:
            return kernels.nvfp4_gemm_dequantize(self.gemm)
        return self._dequantize()

    def __call__(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """x W^T, written to out when given (a contiguous [rows, out_features] tensor), plus the low-rank terms that
        ACTIVE_LORA holds for this layer."""
        y = self._product(x, out)
        group = ACTIVE_LORA.get(id(self)) if ACTIVE_LORA else None
        if group is not None:
            group.apply(x, y)
        return y

    def _product(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """x W^T, written to out when given."""
        if self.gguf is not None and 0 < x.shape[0] <= GGUF_ROWS:
            return self._gguf_call(x, out)
        if self.gguf is not None and x.shape[0] <= GGUF_STEP_ROWS and x.is_cuda:
            y = out if out is not None else torch.empty(x.shape[0], self.out_features, dtype=x.dtype, device=x.device)
            for r in range(0, x.shape[0], GGUF_ROWS):
                self._gguf_call(x[r : r + GGUF_ROWS], y[r : r + GGUF_ROWS])
            return y
        if self.gemm is not None and 0 < x.shape[0] <= SMALL_BATCH and x.is_contiguous():
            return kernels.nvfp4_gemm(x, self.gemm, out=out)
        if self.packed is not None and 0 < x.shape[0] <= 4 * SMALL_BATCH:
            x = x.contiguous()
            parts = [kernels.dense_gemm(x[r : r + SMALL_BATCH], self.packed, out_fp32=False)
                     for r in range(0, x.shape[0], SMALL_BATCH)]
            y = parts[0] if len(parts) == 1 else torch.cat(parts)
            return y if out is None else out.copy_(y)
        if self.fp8 is not None and 0 < x.shape[0] <= SMALL_BATCH:
            x = x.contiguous()
            y = kernels.dense_gemm(x, self.fp8, out_fp32=False)
            if self.fp8_tail is not None:
                y = torch.cat((y, kernels.dense_gemm(x, self.fp8_tail, out_fp32=False)), dim=1)
            return y if out is None else out.copy_(y)
        y = F.linear(x, self.weight())
        return y if out is None else out.copy_(y)


def _to_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.float16 and t.dtype == torch.bfloat16:
        peak = t.abs().max().item() if t.numel() else 0.0
        if peak > 65504.0:
            raise ValueError(f"a BF16 weight has values up to {peak:g}, beyond the FP16 range")
    return t.to(dtype)

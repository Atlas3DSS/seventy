"""Recurrent depth: a loop adapter runs the core layers of a Qwen3.5/3.6/3.8 model several times for each token.

The adapter format is that of sliderforthewin/Looped-Qwen3.8-27B (MIT License; its PyTorch reference is
github.com/jasontitus/loopedqwen, vllm_looped_qwen38, MIT License): a safetensors file of FP32 tensors and a JSON file
beside it (loop_config: core_start, core_end, lora_alpha, per_pass_conditioning; T_max). With T passes
(config.LoopSpec), for each token:

    a   = the residual stream after the prelude (the layers before core_start), the anchor
    m_0 = the stream after the core layers (pass 0: the model's own layers)
    pass p = 1 .. T - 1: x = entry_p(a, m_{p-1}); for each core layer i: x = mixer_{p,i}(x, m_{p-1}), then the layer
          with its own KV cache and state (LoopSpec.visit_index) and the low-rank terms of pass p; m_p = x
    LoopCD-Hidden (T >= 3, omega 0.15): h = m + omega (m - m_ref), its RMS matched to m's (m_ref = m_{T-2})
    the coda (the layers from core_end) runs on h, its first coda_lora_layers layers with their low-rank terms

with, in FP32 (RMSNorm(v; w) = v rsqrt(mean(v^2) + 1e-5) w, rms(v) = sqrt(mean(v^2) + 1e-6)):

    entry_p(a, s) = a + tanh(gs) (s_hat - a) + gm (B_e A_e [RMSNorm(s; ws); RMSNorm(a; wa)]),
                    s_hat = RMSNorm(s; ws) rms(a) / rms(RMSNorm(s; ws))
    mixer_{p,i}(x, m) = x + kappa x + gamma (B_m A_m RMSNorm(m; wm))
    low-rank term of a projection W (rank r, alpha): y = W u + (alpha / r) B diag(1 + pd[p'] + rd[r']) A u

where gs, gm, gamma and kappa add a base vector and per-pass rows [p'] and [r'] (p' = p - 1, r' = T - 1 - p, both at
most T_max - 2 and the rows there are), as do the low-rank gates pd and rd. Pass 0 and the prelude are the model's
own layers, so one pass is the model itself. All ranks of tensor parallel run the entry, the mixers and LoopCD on
the whole stream; the low-rank terms split as their projections (rows of column-parallel ones, input columns of
row-parallel ones, whose partial sums the all-reduce adds).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import LoopSpec
from .layers import Linear

LOOP_CD_OMEGA = 0.15
"""LoopCD-Hidden's omega from 3 passes (0 below)."""
LORA_TARGETS = {
    "linear_attn.in_proj_qkv": ("mixer", "in_proj"), "linear_attn.in_proj_b": ("mixer", "in_proj"),
    "linear_attn.in_proj_a": ("mixer", "in_proj"), "linear_attn.out_proj": ("mixer", "out_proj"),
    "self_attn.q_proj": ("mixer", "qkv"), "self_attn.k_proj": ("mixer", "qkv"), "self_attn.v_proj": ("mixer", "qkv"),
    "self_attn.o_proj": ("mixer", "o_proj"), "mlp.up_proj": ("mlp", "gate_up"), "mlp.down_proj": ("mlp", "down"),
}
"""The adapter's low-rank terms by module name (after the layer prefix), and the projection of seventy's layer that
holds that module (Layer attribute, then its Linear)."""


def _rms_norm(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w


def _rms(v: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


CHUNK_ROWS = 1024
"""Rows of one piece of the FP32 work of the entry, the mixers and LoopCD in a prompt step: their temporaries then take
little memory at any number of prompt tokens per step."""


def _by_rows(f, out: torch.Tensor, *rows: torch.Tensor) -> torch.Tensor:
    """out[c] = f(*(t[c] for t in rows)) for the pieces c of CHUNK_ROWS rows."""
    for c in range(0, out.shape[0], CHUNK_ROWS):
        out[c : c + CHUNK_ROWS] = f(*(t[c : c + CHUNK_ROWS] for t in rows))
    return out


@dataclass
class LoraTerm:
    """One low-rank term on a Linear: y[:, off:off + n] += (x a_t) b_t for each (off, b_t [r, n]) of parts."""

    a_t: torch.Tensor
    parts: list[tuple[int, torch.Tensor]]


class LoraGroup:
    """The low-rank terms of one Linear in one layer visit: u = x [a_t of every term] in one product (up to
    kernels.LORA_ROWS rows on the GPU: the k-split dense GEMM), then all terms add their columns of u times their b_t to
    their output columns in one kernels.lora_add launch (up to kernels.LORA_PARTS parts each); larger steps (prompts)
    use cuBLAS. a: the joined a_t and its DenseWeight when another pass of the layer made them (the passes differ in
    b_t only)."""

    def __init__(self, terms: list[LoraTerm], a: tuple | None = None):
        self.terms = terms
        self.ranks, r0 = [], 0
        for t in terms:
            self.ranks.append((r0, r0 + t.a_t.shape[1]))
            r0 += t.a_t.shape[1]
        if a is None:
            a_t = torch.cat([t.a_t for t in terms], dim=1)
            dense = None
            if a_t.is_cuda and a_t.dtype == torch.float16 and a_t.shape[0] % 64 == 0:
                from ..ops import kernels

                dense = kernels.DenseWeight(a_t.t().contiguous())
            a = (a_t, dense)
        self.a_t, self.dense = a
        for t in terms:
            t.a_t = None
        self.launches = None
        if self.dense is not None:
            from ..ops import kernels

            parts = [(off, r0, b_t) for (r0, _), term in zip(self.ranks, self.terms) for off, b_t in term.parts]
            if all((r1 - r0) % 16 == 0 and r1 - r0 <= 64 for r0, r1 in self.ranks) and all(
                    off % 2 == 0 and b_t.shape[1] % 2 == 0 for off, _, b_t in parts):
                step = kernels.LORA_PARTS
                self.launches = [kernels.LoraParts(parts[i : i + step]) for i in range(0, len(parts), step)]

    def apply(self, x: torch.Tensor, y: torch.Tensor) -> None:
        from ..ops import kernels

        if self.launches is not None and x.shape[0] <= kernels.LORA_ROWS:
            u = kernels.dense_gemm(x.contiguous(), self.dense, out_fp32=False)
            for parts in self.launches:
                kernels.lora_add(y, u, parts)
            return
        u = x @ self.a_t
        for (r0, r1), term in zip(self.ranks, self.terms):
            for off, b_t in term.parts:
                y[:, off : off + b_t.shape[1]].addmm_(u[:, r0:r1], b_t)


class Entry:
    """entry_p (module doc), with its pass's gates folded in (shared: the matrices and norm weights of all passes,
    loaded once)."""

    def __init__(self, t: dict, pi: int, ri: int, device, shared: dict):
        f = lambda name: t[f"workspace_entry.{name}"].float()
        gs, gm = f("g_state_base").clone(), f("g_mix_base").clone()
        if "workspace_entry.g_state_pass" in t:
            gs += f("g_state_pass")[pi] + f("g_state_rem")[ri]
            gm += f("g_mix_pass")[pi] + f("g_mix_rem")[ri]
        self.gs, self.gm = torch.tanh(gs).to(device), gm.to(device)
        if "entry" not in shared:
            shared["entry"] = (f("norm_s.weight").to(device), f("norm_a.weight").to(device),
                               f("entry_a").t().contiguous().to(device), f("entry_b").t().contiguous().to(device))
        self.ws, self.wa, self.a_t, self.b_t = shared["entry"]

    def __call__(self, anchor: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if anchor.shape[0] > CHUNK_ROWS:
            return _by_rows(self, torch.empty_like(anchor), anchor, s)
        a, sf = anchor.float(), s.float()
        ns, na = _rms_norm(sf, self.ws), _rms_norm(a, self.wa)
        s_hat = ns * (_rms(a) / _rms(ns))
        delta = (torch.cat((ns, na), dim=-1) @ self.a_t) @ self.b_t
        return (a + self.gs * (s_hat - a) + self.gm * delta).to(anchor.dtype)


class Mixer:
    """mixer_{p,i} (module doc), with its pass's gates folded in (shared: the matrices and norm weight of core layer i
    for all passes, loaded once)."""

    def __init__(self, t: dict, i: int, pi: int, ri: int, device, shared: dict):
        f = lambda name: t[f"core_steps.{i}.mixer.{name}"].float()
        g, k = f("gamma").clone(), f("delta_kappa").clone()
        if f"core_steps.{i}.mixer.gamma_pass" in t:
            g += f("gamma_pass")[pi] + f("gamma_rem")[ri]
            k += f("dkappa_pass")[pi] + f("dkappa_rem")[ri]
        self.g, self.k = g.to(device), k.to(device)
        if ("mixer", i) not in shared:
            shared[("mixer", i)] = (f("norm.weight").to(device), f("mix_a").t().contiguous().to(device),
                                    f("mix_b").t().contiguous().to(device))
        self.w, self.a_t, self.b_t = shared[("mixer", i)]

    def __call__(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        delta = (_rms_norm(m.float(), self.w) @ self.a_t) @ self.b_t
        return (xf + self.k * xf + self.g * delta).to(x.dtype)


MIX_ROWS = 64
"""Most rows of a step whose mixer deltas MixerPass.prepare computes all at once (larger steps: one product per
mixer)."""


class MixerPass:
    """The mixers of one pass. Their deltas depend on m_{p-1} only, so prepare(m) runs at the start of the pass:
    u = RMSNorm(m) [A of every core layer] in one product (each layer's norm weight folded into its A), and for steps of
    up to MIX_ROWS rows also every delta B_i u_i in one batched product. mix(j, x, state, weight, eps) then gives the
    stream x (1 + kappa_j) + gamma_j delta_j and its RMS norm with the layer's input norm weight (kernels.loop_mix_norm
    on the GPU). shared: the joined A and stacked B, the same in every pass."""

    def __init__(self, mixers: list[Mixer], shared: dict):
        self.scale = torch.stack([1.0 + m.k for m in mixers]).contiguous()
        self.gain = torch.stack([m.g for m in mixers]).contiguous()
        if "mix_cat" not in shared:
            shared["mix_cat"] = (torch.cat([m.w[:, None] * m.a_t for m in mixers], dim=1).contiguous(),
                                 torch.stack([m.b_t for m in mixers]).contiguous())
        self.a, self.b = shared["mix_cat"]

    def prepare(self, m: torch.Tensor) -> torch.Tensor:
        """u [rows, layers * rank] (FP32, the norm's scale applied), or for up to MIX_ROWS rows the deltas
        [layers, rows, dim]."""
        rows, (layers, rank, _) = m.shape[0], self.b.shape
        if rows > MIX_ROWS:
            u = torch.empty(rows, self.a.shape[1], dtype=torch.float32, device=m.device)
            return _by_rows(self._u, u, m)
        u = self._u(m)
        return torch.bmm(u.view(rows, layers, rank).transpose(0, 1), self.b)

    def _u(self, m: torch.Tensor) -> torch.Tensor:
        mf = m.float()
        return (mf @ self.a) * torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)

    def mix(self, j: int, x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor,
            eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """(RMSNorm(s; weight), s) for s = x (1 + kappa_j) + gamma_j delta_j, rounded to x's dtype."""
        if state.dim() == 2 and x.shape[0] > CHUNK_ROWS:
            normed, s = torch.empty_like(x), torch.empty_like(x)
            for c in range(0, x.shape[0], CHUNK_ROWS):
                normed[c : c + CHUNK_ROWS], s[c : c + CHUNK_ROWS] = self.mix(j, x[c : c + CHUNK_ROWS],
                                                                             state[c : c + CHUNK_ROWS], weight, eps)
            return normed, s
        if state.dim() == 3:
            delta = state[j]
        else:
            rank = self.b.shape[1]
            delta = state[:, j * rank : (j + 1) * rank] @ self.b[j]
        if x.is_cuda and x.dtype == torch.float16 and weight.dtype == torch.float32:
            from ..ops import kernels

            return kernels.loop_mix_norm(x.contiguous(), self.scale[j], self.gain[j], delta, weight, eps)
        s = (x.float() * self.scale[j] + self.gain[j] * delta).to(x.dtype)
        sf = s.float()
        return (sf * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype), s


def loop_cd(m: torch.Tensor, ref: torch.Tensor, omega: float) -> torch.Tensor:
    """LoopCD-Hidden: m + omega (m - ref), with the RMS of each row matched to m's (FP32)."""
    if m.shape[0] > CHUNK_ROWS:
        return _by_rows(lambda a, b: loop_cd(a, b, omega), torch.empty_like(m), m, ref)
    mf = m.float()
    h = mf + omega * (mf - ref.float())
    return (h * (_rms(mf) / _rms(h))).to(m.dtype)


class LoopAdapter:
    """A loop adapter (module doc) folded for spec.passes passes onto a model's layers (Qwen35TextModel): entries[p - 1]
    and mixers[p - 1] (MixerPass) of pass p, and terms[(p, layer)] (p None: the coda): {id(Linear): LoraGroup}."""

    def __init__(self, spec: LoopSpec, layers: list, device, dtype: torch.dtype = torch.float16):
        from safetensors.torch import load_file

        file = Path(spec.adapter)
        meta = json.loads(file.with_suffix(".json").read_text())
        lc = meta.get("loop_config", meta)
        t = load_file(str(file), device="cpu")
        T, self.spec = spec.passes, spec
        t_max = int(meta.get("T_max", lc.get("T_max", 0)))
        slots = t["workspace_entry.g_state_pass"].shape[0] if "workspace_entry.g_state_pass" in t else 1
        cap = min(slots - 1, t_max - 2) if t_max >= 2 else slots - 1
        per_pass = bool(lc.get("per_pass_conditioning", True))
        alpha = float(lc.get("lora_alpha", 32.0))
        self.omega = LOOP_CD_OMEGA if T >= 3 else 0.0
        self.entries, self.mixers, self.terms = [], [], {}
        core = range(spec.core_start, spec.core_end)
        shared: dict = {}
        for p in range(1, T):
            pi, ri = min(p - 1, cap), min(T - 1 - p, cap)
            self.entries.append(Entry(t, pi, ri, device, shared))
            self.mixers.append(MixerPass([Mixer(t, i, pi, ri, device, shared) for i in range(len(core))], shared))
            for i, layer in enumerate(core):
                gates = (pi, ri) if per_pass else None
                first = self.terms.get((1, layer))
                self.terms[(p, layer)] = self._terms(t, f"core_steps.{i}.layer", layers[layer], alpha, gates,
                                                     device, dtype, first)
        coda = int(lc.get("coda_lora_layers", 0))
        for j in range(min(coda, len(layers) - spec.core_end)):
            layer = spec.core_end + j
            self.terms[(None, layer)] = self._terms(t, f"coda.{j}", layers[layer], alpha, None, device, dtype)

    @staticmethod
    def _terms(t: dict, prefix: str, layer, alpha: float, gates, device, dtype, first: dict | None = None) -> dict:
        """The low-rank terms of one layer visit: {id(Linear): LoraGroup}, each term on the rows (or input columns) of
        its module that this rank's Linear holds. first: the groups of the layer's first pass, whose joined a_t the
        groups share."""
        out: dict = {}
        for module, (owner, attr) in LORA_TARGETS.items():
            key = f"{prefix}.{module}"
            if f"{key}.lora_a" not in t:
                continue
            lin = getattr(getattr(layer, owner, None), attr, None)
            if not isinstance(lin, Linear):
                continue
            a, b = t[f"{key}.lora_a"].float(), t[f"{key}.lora_b"].float()
            gate = torch.ones(a.shape[0])
            if gates is not None and f"{key}.pass_delta" in t:
                gate = gate + t[f"{key}.pass_delta"][gates[0]].float() + t[f"{key}.rem_delta"][gates[1]].float()
            b = b * (gate * alpha / a.shape[0])
            name = module.split(".", 1)[1]
            rows = [(off, r0, r1) for mod, r0, r1, off in lin.row_map if mod.endswith(f".{name}")]
            if not rows:
                continue
            if lin.cols is not None:
                a = a[:, lin.cols[0] : lin.cols[1]]
            parts = [(off, b[r0:r1].t().contiguous().to(device, dtype)) for off, r0, r1 in rows]
            a_t = None if first is not None else a.t().contiguous().to(device, dtype)
            if a_t is None:
                a_t = torch.empty(a.shape[1], a.shape[0], dtype=dtype, device="meta")
            out.setdefault(id(lin), []).append(LoraTerm(a_t, parts))
        return {k: LoraGroup(v, (first[k].a_t, first[k].dense) if first is not None else None)
                for k, v in out.items()}

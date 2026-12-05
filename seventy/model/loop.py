"""Recurrent depth: a loop adapter runs the core layers of a Qwen3.5/3.6/3.8 or Qwen4-Exp model several times for each
token.

The adapter format is that of sliderforthewin/Looped-Qwen3.8-27B and sliderforthewin/Looped-Qwen3.8-Flash-Next (MIT
License; their PyTorch references are github.com/jasontitus/loopedqwen, vllm_looped_qwen38, and
github.com/jasontitus/loopedqwen-next, vllm_looped_qwen4_exp, MIT License): a safetensors file of FP32 tensors and a
JSON file beside it (loop_config: core_start, core_end, lora_alpha, per_pass_conditioning, and for Qwen4-Exp models
hc_count; T_max). With T passes (config.LoopSpec), for each token:

    a   = the residual stream after the prelude (the layers before core_start), the anchor
    m_0 = the stream after the core layers (pass 0: the model's own layers)
    pass p = 1 .. T - 1: x = entry_p(a, m_{p-1}); for each core layer i: x = mixer_{p,i}(x, m_{p-1}), then the layer
          with its own KV cache and state (LoopSpec.visit_index) and the low-rank terms of pass p; m_p = x
    LoopCD-Hidden (omega: the JSON's loop_cd_omega, else 0.15 from T = 3): h = m + omega (m - m_ref), its RMS matched
          to m's (m_ref = m_{T-2})
    the coda (the layers from core_end) runs on h, its first coda_lora_layers layers with their low-rank terms

with, in FP32 (RMSNorm(v; w) = v rsqrt(mean(v^2) + 1e-5) w, rms(v) = sqrt(mean(v^2) + 1e-6)):

    entry_p(a, s) = a + tanh(gs) (s_hat - a) + gm (B_e A_e [RMSNorm(s; ws); RMSNorm(a; wa)]),
                    s_hat = RMSNorm(s; ws) rms(a) / rms(RMSNorm(s; ws))
    mixer_{p,i}(x, m) = x + kappa x + gamma (B_m A_m RMSNorm(m; wm))
    low-rank term of a projection W (rank r, alpha): y = W u + (alpha / r) B diag(1 + pd[p'] + rd[r']) A u

where gs, gm, gamma and kappa add a base vector and per-pass rows [p'] and [r'] (p' = p - 1, r' = T - 1 - p, both at
most T_max - 2 and the rows there are), as do the low-rank gates pd and rd. Pass 0 and the prelude are the model's
own layers, so one pass is the model itself. In a Qwen4-Exp model the stream is the hc_count hyper-connection
streams side by side; RMSNorm and rms then act on each stream (eps 1e-6), and a version 3 adapter's s_hat is
RMSNorm(s; ws) rms(a) (LoopMath). Its low-rank terms also act on the router logits (RouterTerm) and on the shared
expert. All ranks of tensor parallel run the entry, the mixers and LoopCD on
the whole stream; the low-rank terms split as their projections (rows of column-parallel ones, input columns of
row-parallel ones, whose partial sums the all-reduce adds).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import LoopSpec
from .layers import Linear

LOOP_CD_OMEGA = 0.15
"""LoopCD-Hidden's omega from 3 passes (0 below)."""
LORA_TARGETS = {
    "linear_attn.in_proj_qkv": ("mixer", "in_proj"), "linear_attn.in_proj_z": ("mixer", "in_proj"),
    "linear_attn.in_proj_b": ("mixer", "in_proj"), "linear_attn.in_proj_a": ("mixer", "in_proj"),
    "linear_attn.out_proj": ("mixer", "out_proj"),
    "self_attn.q_proj": ("mixer", "qkv"), "self_attn.k_proj": ("mixer", "qkv"), "self_attn.v_proj": ("mixer", "qkv"),
    "self_attn.o_proj": ("mixer", "o_proj"), "mlp.up_proj": ("mlp", "gate_up"), "mlp.down_proj": ("mlp", "down"),
    "mlp.shared_expert.gate_proj": ("mlp", "shared_gate_up"), "mlp.shared_expert.up_proj": ("mlp", "shared_gate_up"),
    "mlp.shared_expert.down_proj": ("mlp", "shared_down"),
}
"""The adapter's low-rank terms by module name (after the layer prefix), and the projection of seventy's layer that
holds that module (Layer attribute, then its Linear; a Qwen4-Exp attention layer keeps its projections in .attn). The
router (mlp.gate) has its own FP32 term (RouterTerm)."""


@dataclass(frozen=True)
class LoopMath:
    """The norms of an adapter's entry and mixers: over groups equal parts of each row (the hc_count streams of a
    Qwen4-Exp model, else 1), with eps norm_eps, RMS values with eps rms_eps, and the entry's s_hat by s_hat:
    "rms_match" (RMSNorm(s) with the RMS of the anchor) or "mul_ref_rms" (RMSNorm(s) times the RMS of the anchor). The
    adapters of Looped-Qwen3.8-27B: 1 group, 1e-5, 1e-6, rms_match; the version 3 adapters of Qwen4-Exp models: their
    hc_count groups, 1e-6, 1e-6, mul_ref_rms (loopedqwen-next), s_hat_mode of the JSON when it names one. delta_rms
    (the JSON's delta_rms_match, sliderforthewin/Looped-Qwen4-35B-A3B): the gates gm, gamma and kappa go through tanh,
    and each low-rank delta takes the RMS of the stream it adds to (of each group: the anchor for the entry, x for a
    mixer)."""

    groups: int = 1
    norm_eps: float = 1e-5
    rms_eps: float = 1e-6
    s_hat: str = "rms_match"
    delta_rms: bool = False

    @classmethod
    def of(cls, meta: dict) -> "LoopMath":
        lc = meta.get("loop_config", meta)
        groups = int(lc.get("hc_count", 1))
        if groups == 1:
            return cls()
        v3 = meta.get("version") == 3 or "lora_moe_router" in lc or "router_lora_rank" in lc
        return cls(groups, 1e-6, 1e-6, str(lc.get("s_hat_mode", "mul_ref_rms" if v3 else "rms_match")),
                   bool(lc.get("delta_rms_match", False)))

    def _split(self, v: torch.Tensor) -> torch.Tensor:
        return v.reshape(*v.shape[:-1], self.groups, v.shape[-1] // self.groups)

    def norm(self, v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """RMSNorm of each group of v (FP32), times w."""
        g = self._split(v)
        return (g * torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)).reshape(v.shape) * w

    def inv_rms(self, v: torch.Tensor) -> torch.Tensor:
        """1 / sqrt(mean(v^2) + norm_eps) of each group, repeated over the group's columns ([rows, columns])."""
        g = self._split(v)
        r = torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        return r.expand(g.shape).reshape(v.shape)

    def rms(self, v: torch.Tensor) -> torch.Tensor:
        """sqrt(mean(v^2) + rms_eps) of each group, repeated over the group's columns."""
        g = self._split(v)
        return torch.sqrt(g.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps).expand(g.shape).reshape(v.shape)

    def s_hat_of(self, ns: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if self.s_hat == "mul_ref_rms":
            return ns * self.rms(a)
        return ns * (self.rms(a) / self.rms(ns))

    def matched(self, delta: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """delta with the RMS of ref (each group) when delta_rms, else delta."""
        return delta * (self.rms(ref) / self.rms(delta)) if self.delta_rms else delta


def _rms_norm(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return LoopMath().norm(v, w)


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
            if all((r1 - r0) % 16 == 0 and r1 - r0 <= kernels.LORA_RANK for r0, r1 in self.ranks) and all(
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


def tiled_columns(per: int, groups: int, dv: int) -> torch.Tensor:
    """The checkpoint's input columns of a GGUF Gated DeltaNet output projection in its order (GGUFCheckpoint.gguf_part:
    value head r of key group g at r * groups + g, for groups key groups of per value heads of dv values)."""
    r, g, d = torch.meshgrid(torch.arange(per), torch.arange(groups), torch.arange(dv), indexing="ij")
    return ((g * per + r) * dv + d).reshape(-1)


class RouterTerm:
    """The low-rank term of a MoE router in one layer visit, in FP32: logits[:, :E] += (x a_t) b_t (moe.MoE adds it
    to its router logits)."""

    def __init__(self, a_t: torch.Tensor, b_t: torch.Tensor):
        self.a_t, self.b_t = a_t, b_t

    def apply(self, x: torch.Tensor, logits: torch.Tensor) -> None:
        n = self.b_t.shape[1]
        logits[:, :n].addmm_(x.float() @ self.a_t, self.b_t)


class GateEntry:
    """The entry of a pass of a PEFT loop adapter (SV212/Qwen3.6-35B-A3B-Looped): anchor + g (m - anchor) in FP32, the
    pass's learned gate g between the band's input in the first pass and the last pass's output."""

    def __init__(self, gate: float):
        self.gate = float(gate)

    def __call__(self, anchor: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return torch.lerp(anchor.float(), m.float(), self.gate).to(anchor.dtype)


class SelectiveGate:
    """A LoopUS selective gate g(a, b) in (0, 1) per value of the streams (FP32): the per-stream RMS norms of a and b
    (eps 1e-6, groups of hidden values) side by side, a bottleneck with SiLU, and a sigmoid."""

    def __init__(self, t: dict, prefix: str, group: int, device):
        f = lambda name: t[f"{prefix}.{name}"].float().to(device)
        self.na, self.nb, self.group = f("norm_a.weight"), f("norm_b.weight"), group
        self.w1, self.b1, self.w2, self.b2 = f("fc1.weight"), f("fc1.bias"), f("fc2.weight"), f("fc2.bias")

    def _norm(self, v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        g = v.view(v.shape[0], -1, self.group)
        return (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).view(v.shape) * w

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self._norm(a, self.na), self._norm(b, self.nb)), dim=-1)
        return torch.sigmoid(F.linear(F.silu(F.linear(x, self.w1, self.b1)), self.w2, self.b2))


class GatedEntry:
    """The entry of a LoopUS pass p >= 1: a + g_in(a, m) (m - a) + step embedding p."""

    def __init__(self, gate: SelectiveGate, step: torch.Tensor):
        self.gate, self.step = gate, step

    def __call__(self, anchor: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return anchor + self.gate(anchor, m) * (m - anchor) + self.step


class GatedExit:
    """The exit of a LoopUS pass p >= 1: the previous pass's output m moves towards the pass's u by g_out(m, u)."""

    def __init__(self, gate: SelectiveGate):
        self.gate = gate

    def __call__(self, m: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return m + self.gate(m, u) * (u - m)


class Entry:
    """entry_p (module doc), with its pass's gates folded in (shared: the matrices and norm weights of all passes,
    loaded once)."""

    def __init__(self, t: dict, pi: int, ri: int, device, shared: dict, math: LoopMath = LoopMath()):
        self.math = math
        f = lambda name: t[f"workspace_entry.{name}"].float()
        gs, gm = f("g_state_base").clone(), f("g_mix_base").clone()
        if "workspace_entry.g_state_pass" in t:
            gs += f("g_state_pass")[pi] + f("g_state_rem")[ri]
            gm += f("g_mix_pass")[pi] + f("g_mix_rem")[ri]
        self.gs, self.gm = torch.tanh(gs).to(device), (torch.tanh(gm) if math.delta_rms else gm).to(device)
        if "entry" not in shared:
            shared["entry"] = (f("norm_s.weight").to(device), f("norm_a.weight").to(device),
                               f("entry_a").t().contiguous().to(device), f("entry_b").t().contiguous().to(device))
        self.ws, self.wa, self.a_t, self.b_t = shared["entry"]

    def __call__(self, anchor: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if anchor.shape[0] > CHUNK_ROWS:
            return _by_rows(self, torch.empty_like(anchor), anchor, s)
        a, sf = anchor.float(), s.float()
        ns, na = self.math.norm(sf, self.ws), self.math.norm(a, self.wa)
        s_hat = self.math.s_hat_of(ns, a)
        delta = self.math.matched((torch.cat((ns, na), dim=-1) @ self.a_t) @ self.b_t, a)
        return (a + self.gs * (s_hat - a) + self.gm * delta).to(anchor.dtype)


class Mixer:
    """mixer_{p,i} (module doc), with its pass's gates folded in (shared: the matrices and norm weight of core layer i
    for all passes, loaded once)."""

    def __init__(self, t: dict, i: int, pi: int, ri: int, device, shared: dict, math: LoopMath = LoopMath()):
        self.math = math
        f = lambda name: t[f"core_steps.{i}.mixer.{name}"].float()
        g, k = f("gamma").clone(), f("delta_kappa").clone()
        if f"core_steps.{i}.mixer.gamma_pass" in t:
            g += f("gamma_pass")[pi] + f("gamma_rem")[ri]
            k += f("dkappa_pass")[pi] + f("dkappa_rem")[ri]
        if math.delta_rms:
            g, k = torch.tanh(g), torch.tanh(k)
        self.g, self.k = g.to(device), k.to(device)
        if ("mixer", i) not in shared:
            shared[("mixer", i)] = (f("norm.weight").to(device), f("mix_a").t().contiguous().to(device),
                                    f("mix_b").t().contiguous().to(device))
        self.w, self.a_t, self.b_t = shared[("mixer", i)]

    def __call__(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        delta = self.math.matched((self.math.norm(m.float(), self.w) @ self.a_t) @ self.b_t, xf)
        return (xf + self.k * xf + self.g * delta).to(x.dtype)


MIX_ROWS = 64
"""Most rows of a step whose mixer deltas MixerPass.prepare computes all at once (larger steps: one product per
mixer)."""


class MixerPass:
    """The mixers of one pass. Their deltas depend on m_{p-1} only, so prepare(m) runs at the start of the pass:
    u = RMSNorm(m) [A of every core layer] in one product (each layer's norm weight folded into its A), and for steps of
    up to MIX_ROWS rows also every delta B_i u_i in one batched product. mix(j, x, state, weight, eps) then gives the
    stream x (1 + kappa_j) + gamma_j delta_j and its RMS norm with the layer's input norm weight (kernels.loop_mix_norm
    on the GPU). shared: the joined A and stacked B, the same in every pass. mixers: one per core layer, None for a
    core layer without a mixer (an adapter with mixer_layers), whose x stream and mix leave as they are."""

    def __init__(self, mixers: list[Mixer | None], shared: dict):
        steps = [j for j, m in enumerate(mixers) if m is not None]
        self.slot = {j: n for n, j in enumerate(steps)}
        mixers = [mixers[j] for j in steps]
        self.math = mixers[0].math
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
        if self.math.groups > 1:
            return (mf * self.math.inv_rms(mf)) @ self.a
        return (mf @ self.a) * torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + self.math.norm_eps)

    def _delta(self, n: int, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if state.dim() == 3:
            delta = state[n]
        else:
            rank = self.b.shape[1]
            delta = state[:, n * rank : (n + 1) * rank] @ self.b[n]
        return self.math.matched(delta, x.float()) if self.math.delta_rms else delta

    def stream(self, j: int, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """x (1 + kappa_j) + gamma_j delta_j in x's dtype, without a norm (the stream of a Qwen4-Exp layer, whose
        hyper-connections norm it); x itself for a core layer without a mixer."""
        n = self.slot.get(j)
        if n is None:
            return x
        if state.dim() == 2 and x.shape[0] > CHUNK_ROWS:
            return _by_rows(lambda xc, sc: self.stream(j, xc, sc), torch.empty_like(x), x, state)
        return torch.addcmul(x.float() * self.scale[n], self.gain[n], self._delta(n, state, x)).to(x.dtype)

    def mix(self, j: int, x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor,
            eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """(RMSNorm(s; weight), s) for s = x (1 + kappa_j) + gamma_j delta_j, rounded to x's dtype (s = x for a core
        layer without a mixer)."""
        n = self.slot.get(j)
        if n is None:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype), x
        if state.dim() == 2 and x.shape[0] > CHUNK_ROWS:
            normed, s = torch.empty_like(x), torch.empty_like(x)
            for c in range(0, x.shape[0], CHUNK_ROWS):
                normed[c : c + CHUNK_ROWS], s[c : c + CHUNK_ROWS] = self.mix(j, x[c : c + CHUNK_ROWS],
                                                                             state[c : c + CHUNK_ROWS], weight, eps)
            return normed, s
        delta = self._delta(n, state, x)
        if x.is_cuda and x.dtype == torch.float16 and weight.dtype == torch.float32:
            from ..ops import kernels

            return kernels.loop_mix_norm(x.contiguous(), self.scale[n], self.gain[n], delta, weight, eps)
        s = (x.float() * self.scale[n] + self.gain[n] * delta).to(x.dtype)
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
    """A loop adapter (module doc) folded for spec.passes passes onto a model's layers (Qwen35TextModel or
    Qwen4ExpTextModel): entries[p - 1] and mixers[p - 1] (MixerPass) of pass p, and terms[(p, layer)] (p None: the
    coda): {id(Linear): LoraGroup, id(MoE): RouterTerm}. width: the model's stream width (hidden size, times hc_count
    in a Qwen4-Exp model), checked against the adapter's. omega: LoopCD's, the JSON's loop_cd_omega, else LOOP_CD_OMEGA
    from 3 passes."""

    def __init__(self, spec: LoopSpec, layers: list, device, dtype: torch.dtype = torch.float16,
                 width: int | None = None):
        from safetensors.torch import load_file

        from ..config import loop_meta

        file = Path(spec.adapter)
        meta = loop_meta(file)
        lc = meta.get("loop_config", meta)
        T, self.spec = spec.passes, spec
        self.entry0, self.exits = None, None
        if meta.get("loopus"):
            if width is not None and meta["width"] != width:
                raise ValueError(f"the loop adapter works on a stream of {meta['width']} values, this model's has "
                                 f"{width}: the adapter is for another model")
            self._loopus(file, lc, layers, device, dtype)
            return
        t = load_file(str(file), device="cpu")
        if meta.get("peft"):
            self._peft(t, lc, file, layers, device, dtype)
            return
        t_max = int(meta.get("T_max", lc.get("T_max", 0)))
        slots = t["workspace_entry.g_state_pass"].shape[0] if "workspace_entry.g_state_pass" in t else 1
        cap = min(slots - 1, t_max - 2) if t_max >= 2 else slots - 1
        per_pass = bool(lc.get("per_pass_conditioning", True))
        alpha = float(lc.get("lora_alpha", 32.0))
        self.math = math = LoopMath.of(meta)
        self.omega = float(lc["loop_cd_omega"]) if "loop_cd_omega" in lc else (LOOP_CD_OMEGA if T >= 3 else 0.0)
        have = t["workspace_entry.entry_b"].shape[0]
        if width is not None and have != width:
            raise ValueError(f"the loop adapter works on a stream of {have} values, this model's has {width}: the "
                             f"adapter is for another model")
        self.entries, self.mixers, self.terms = [], [], {}
        core = range(spec.core_start, spec.core_end)
        shared: dict = {}
        for p in range(1, T):
            pi, ri = min(p - 1, cap), min(T - 1 - p, cap)
            self.entries.append(Entry(t, pi, ri, device, shared, math))
            self.mixers.append(MixerPass([Mixer(t, i, pi, ri, device, shared, math)
                                          if f"core_steps.{i}.mixer.mix_a" in t else None for i in range(len(core))],
                                         shared))
            for i, layer in enumerate(core):
                gates = (pi, ri) if per_pass else None
                first = self.terms.get((1, layer))
                self.terms[(p, layer)] = self._terms(t, f"core_steps.{i}.layer", layers[layer], alpha, gates,
                                                     device, dtype, first)
        coda = int(lc.get("coda_lora_layers", 0))
        for j in range(min(coda, len(layers) - spec.core_end)):
            layer = spec.core_end + j
            self.terms[(None, layer)] = self._terms(t, f"coda.{j}", layers[layer], alpha, None, device, dtype)

    def _loopus(self, file: Path, lc: dict, layers: list, device, dtype) -> None:
        """A LoopUS adapter (yhfgyyf/loop-Qwen4-35B-A3B-FP8, Apache-2.0; its PyTorch reference is
        loopus_qwen4/loopus_model.py of github.com/yhfgyyf/looped-Qwen3.8-Qwen4, Apache-2.0): pass 0 runs the core on
        the anchor plus step embedding 0 (entry0), pass p >= 1 on a + g_in(a, m) (m - a) + step embedding p
        (GatedEntry) and ends with m + g_out(m, u) (u - m) (GatedExit), with no mixers and no LoopCD; one set of LoRA
        terms of the core layers (scale alpha / rank) acts in every pass (with share_lora_k1, pass 0 too), and the
        prelude and coda are the model's own layers. The weights come from a torch file read with weights_only."""
        import re

        spec, T = self.spec, self.spec.passes
        t = torch.load(file, map_location="cpu", weights_only=True)["state_dict"]
        self.math, self.omega = LoopMath(), 0.0
        steps = t["step_embed.weight"].float().to(device)
        group = int(lc["hidden"])
        g_in = SelectiveGate(t, "in_gate", group, device)
        g_out = SelectiveGate(t, "out_gate", group, device)
        shared = bool(lc.get("share_lora_k1", True))
        step0 = steps[0]
        self.entry0 = (lambda anchor: anchor + step0) if shared else None
        self.entries = [GatedEntry(g_in, steps[min(p, steps.shape[0] - 1)]) for p in range(1, T)]
        self.exits = [GatedExit(g_out) for _ in range(1, T)]
        self.mixers = [None] * (T - 1)
        self.terms = {}
        pattern = re.compile(r"(?:.*\.)?layers\.(\d+)\.(.+)\.lora_([AB])$")
        per_layer: dict = {}
        for key, v in t.items():
            m = pattern.match(key)
            if m is not None:
                per_layer.setdefault(int(m.group(1)), {})[f"x.{m.group(2)}.lora_{m.group(3).lower()}"] = v
        alpha = float(lc.get("lora_alpha", 32.0))
        for base, entry in sorted(per_layer.items()):
            if not spec.core_start <= base < spec.core_end:
                continue
            groups = self._terms(entry, "x", layers[base], alpha, None, device, dtype)
            for p in range(0 if shared else 1, T):
                self.terms[(p, base)] = groups

    def _peft(self, t: dict, lc: dict, file: Path, layers: list, device, dtype) -> None:
        """A PEFT loop adapter (config.loop_meta "peft"): the entry of each pass is its gate (GateEntry), there are no
        mixers and no LoopCD, one set of LoRA terms of each layer acts in every pass and in the prelude and coda
        (keys of the looped model's layers: the core layers once, then the coda after the extra passes; scale alpha /
        rank, with the alpha of the layer's pattern), and the adapter's routers (keyed by the looped model's layers
        too) replace the model's (MoE.set_router)."""
        import re

        from safetensors.torch import load_file

        spec, T = self.spec, self.spec.passes
        start, end = spec.core_start, spec.core_end
        band, trained = end - start, int(lc["num_passes"])
        gates = lc["gates"]
        self.math, self.omega = LoopMath(), 0.0
        self.entries = [GateEntry(gates[min(p - 1, len(gates) - 1)]) for p in range(1, T)]
        self.mixers = [None] * (T - 1)
        self.terms = {}
        pattern = re.compile(r"(?:.*\.)?layers\.(\d+)\.(?:layer\.)?(.+)\.lora_([AB])\.weight$")

        def layer_of(k: int) -> int:
            if k < end:
                return k
            return start + (k - end) % band if k < end + (trained - 1) * band else k - (trained - 1) * band

        per_layer: dict = {}
        for key, v in t.items():
            m = pattern.match(key)
            if m is None:
                continue
            k, module, ab = int(m.group(1)), m.group(2), m.group(3)
            base = layer_of(k)
            alpha = float(lc["alpha_pattern"].get(f"layers.{k}.{module}", lc["lora_alpha"]))
            entry = per_layer.setdefault(base, {})
            entry[f"x.{module}.lora_{ab.lower()}"] = v
            entry[f"x.{module}.alpha"] = alpha
        for base, entry in sorted(per_layer.items()):
            if base >= len(layers):
                continue
            alphas = {v for k, v in entry.items() if k.endswith(".alpha")}
            if len(alphas) != 1:
                raise ValueError(f"the loop adapter's layer {base} has several LoRA alphas")
            groups = self._terms(entry, "x", layers[base], alphas.pop(), None, device, dtype)
            if start <= base < end:
                for p in range(T):
                    self.terms[(p, base)] = groups
            else:
                self.terms[(None, base)] = groups
        routers = load_file(str(file.parent / "router_weights.safetensors"), device="cpu")
        for key, w in routers.items():
            i = layer_of(int(key.split(".")[1]))
            if i < len(layers) and hasattr(getattr(layers[i], "mlp", None), "set_router"):
                layers[i].mlp.set_router(w.float().to(device))

    @staticmethod
    def _terms(t: dict, prefix: str, layer, alpha: float, gates, device, dtype, first: dict | None = None) -> dict:
        """The low-rank terms of one layer visit: {id(Linear): LoraGroup}, each term on the rows (or input columns) of
        its module that this rank's Linear holds; none for a term whose B is all zeros (it adds nothing). first: the
        groups of the layer's first pass, whose joined a_t the groups share."""
        out: dict = {}
        router = f"{prefix}.mlp.gate"
        if (f"{router}.lora_a" in t and hasattr(getattr(layer, "mlp", None), "router")
                and bool(t[f"{router}.lora_b"].any())):
            a, b = t[f"{router}.lora_a"].float(), t[f"{router}.lora_b"].float()
            gate = torch.ones(a.shape[0])
            if gates is not None and f"{router}.pass_delta" in t:
                gate = gate + t[f"{router}.pass_delta"][gates[0]].float() + t[f"{router}.rem_delta"][gates[1]].float()
            b = b * (gate * alpha / a.shape[0])
            if b.shape[0] != layer.mlp.router.shape[0]:
                raise ValueError(f"the loop adapter's routers have {b.shape[0]} experts, this model's "
                                 f"{layer.mlp.router.shape[0]}: the adapter is for another model")
            out[id(layer.mlp)] = RouterTerm(a.t().contiguous().to(device), b.t().contiguous().to(device))
        for module, (owner, attr) in LORA_TARGETS.items():
            key = f"{prefix}.{module}"
            if f"{key}.lora_a" not in t or not bool(t[f"{key}.lora_b"].any()):
                continue
            holder = getattr(layer, owner, None)
            lin = getattr(holder, attr, None)
            if not isinstance(lin, Linear):
                lin = getattr(getattr(holder, "attn", None), attr, None)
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
            if getattr(lin, "tiled", None):
                a = a[:, tiled_columns(*lin.tiled)]
            parts = [(off, b[r0:r1].t().contiguous().to(device, dtype)) for off, r0, r1 in rows]
            a_t = None if first is not None else a.t().contiguous().to(device, dtype)
            if a_t is None:
                a_t = torch.empty(a.shape[1], a.shape[0], dtype=dtype, device="meta")
            out.setdefault(id(lin), []).append(LoraTerm(a_t, parts))
        return {k: v if isinstance(v, RouterTerm) else
                LoraGroup(v, (first[k].a_t, first[k].dense) if first is not None else None) for k, v in out.items()}

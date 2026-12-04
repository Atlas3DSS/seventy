"""Sampling parameters and the sampler: from FP32 logits to the next token of each sequence."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

KMAX = 64
"""Most top_k for which a sampled row takes the sampler on the device (sample_top) and the device acceptance of
speculative steps: the filters then act on the top KMAX logits only, which is exact."""


@dataclass
class SamplingParams:
    """How one request generates tokens. temperature 0 means greedy. top_k 0 and top_p 1 turn those filters off."""

    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_tokens: int = 0

    def check(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must not be negative")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        for n in (self.logprobs, self.prompt_logprobs):
            if n is not None and not 0 <= n <= 20:
                raise ValueError("logprobs and prompt_logprobs must be between 0 and 20")


@dataclass
class TokenLogprobs:
    """Log probability of the chosen token and the top-n alternatives (raw model distribution)."""

    token: int
    logprob: float
    rank: int
    top: list[tuple[int, float]] = field(default_factory=list)


@dataclass
class RowState:
    """What the sampler needs to know about one row: its parameters, earlier tokens, and its random generator."""

    params: SamplingParams
    prompt: list[int]
    output: list[int]
    generator: torch.Generator | None


def _apply_penalties(logits: torch.Tensor, row: RowState) -> torch.Tensor:
    p = row.params
    if p.repetition_penalty != 1.0:
        seen = torch.tensor(sorted(set(row.prompt) | set(row.output)), dtype=torch.long, device=logits.device)
        if seen.numel():
            vals = logits[seen]
            logits[seen] = torch.where(vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty)
    if (p.presence_penalty or p.frequency_penalty) and row.output:
        ids, counts = torch.tensor(row.output, device=logits.device).unique(return_counts=True)
        logits[ids] -= p.presence_penalty + p.frequency_penalty * counts.to(logits.dtype)
    return logits


def _filter(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    if p.top_k and p.top_k < logits.numel():
        kth = torch.topk(logits, p.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if p.top_p < 1.0 or p.min_p > 0.0:
        probs = torch.softmax(logits, dim=-1)
        if p.min_p > 0.0:
            logits = logits.masked_fill(probs < p.min_p * probs.max(), float("-inf"))
        if p.top_p < 1.0:
            sorted_probs, order = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            drop = (cum - sorted_probs) > p.top_p
            logits = logits.masked_fill(torch.zeros_like(drop).scatter(0, order, drop), float("-inf"))
    return logits


def logprobs_of(logits: torch.Tensor, tokens: torch.Tensor, n: int, rows: int = 64) -> list[TokenLogprobs]:
    """Raw log probabilities of `tokens` (one per row) and the top-n of each row, `rows` rows at a time (the
    temporaries are rows x vocabulary), on the device of tokens (logits may be in host memory)."""
    out = []
    for r0 in range(0, logits.shape[0], rows):
        lp = torch.log_softmax(logits[r0 : r0 + rows].to(tokens.device, non_blocking=True).float(), dim=-1)
        tok = tokens[r0 : r0 + rows]
        chosen = lp.gather(1, tok[:, None])[:, 0]
        rank = (lp > chosen[:, None]).sum(-1) + 1
        top_v, top_i = torch.topk(lp, max(n, 1), dim=-1)
        chosen_l, rank_l, tok_l = chosen.tolist(), rank.tolist(), tok.tolist()
        top_i_l, top_v_l = top_i[:, :n].tolist(), top_v[:, :n].tolist()
        for r in range(lp.shape[0]):
            top = list(zip(top_i_l[r], top_v_l[r])) if n else []
            out.append(TokenLogprobs(tok_l[r], chosen_l[r], rank_l[r], top))
    return out


def on_device(row: RowState) -> bool:
    """Whether sample_top can give a row's next token: no penalties, at least min_tokens out, and greedy or a top_k
    of 1 .. KMAX."""
    p = row.params
    if p.repetition_penalty != 1.0 or p.presence_penalty or p.frequency_penalty or len(row.output) < p.min_tokens:
        return False
    return p.temperature == 0 or 1 <= p.top_k <= KMAX


def sample_top(logits: torch.Tensor, settings: torch.Tensor) -> torch.Tensor:
    """The next token of each row of FP32 logits [B, V], on their device, for all rows at once. settings: FP32
    [5, B] of temperature, top_k, top_p, min_p and a uniform random number u per row. A greedy row (temperature 0)
    takes the argmax. A sampled row takes the top KMAX logits divided by the temperature, keeps the top_k of them,
    then the smallest set whose probability reaches top_p and the tokens of at least min_p times the top
    probability (as _filter), and returns the token where the cumulative probability passes u."""
    temp, top_k, top_p, min_p, u = settings
    k = min(KMAX, logits.shape[-1])
    vals, idx = torch.topk(logits, k, dim=-1)
    ranks = torch.arange(k, device=logits.device)
    safe = torch.where(temp > 0, temp, torch.ones_like(temp))
    vals = (vals / safe[:, None]).masked_fill(ranks >= top_k[:, None], float("-inf"))
    probs = torch.softmax(vals, dim=-1)
    keep = (torch.cumsum(probs, -1) - probs) <= top_p[:, None]
    keep &= probs >= min_p[:, None] * probs[:, :1]
    keep[:, 0] = True
    probs = probs * keep
    cdf = torch.cumsum(probs / probs.sum(-1, keepdim=True), -1)
    pick = (cdf < u[:, None]).sum(-1).clamp(max=k - 1)
    return torch.where(temp > 0, idx.gather(1, pick[:, None])[:, 0], logits.argmax(-1))


def sample(logits: torch.Tensor, rows: list[RowState], eos_ids: tuple[int, ...] = ()) -> tuple[list[int], list]:
    """The next token of each row, and its logprobs (None for rows that did not ask for them). The rows that
    on_device accepts take sample_top together (greedy ones only: the argmax), with one random number each from their
    generator; the others take the host path (penalties, min_tokens, any top_k) one at a time."""
    tokens = [0] * len(rows)
    fast = [i for i, r in enumerate(rows) if on_device(r)]
    if fast:
        sel = logits if len(fast) == len(rows) else logits[torch.tensor(fast, device=logits.device)]
        params = [rows[i].params for i in fast]
        if all(p.temperature == 0 for p in params):
            got = sel.argmax(-1).tolist()
        else:
            settings = torch.tensor([[p.temperature for p in params], [p.top_k for p in params],
                                     [p.top_p for p in params], [p.min_p for p in params],
                                     [float(torch.rand((), generator=rows[i].generator)) if p.temperature > 0
                                      else 0.0 for i, p in zip(fast, params)]], dtype=torch.float32)
            got = sample_top(sel, settings.to(logits.device, non_blocking=True)).tolist()
        for i, t in zip(fast, got):
            tokens[i] = t
    done = set(fast)
    for i, row in enumerate(rows):
        if i in done:
            continue
        p = row.params
        x = logits[i].clone()
        x = _apply_penalties(x, row)
        if len(row.output) < p.min_tokens:
            for t in (*eos_ids, *p.stop_token_ids):
                x[t] = float("-inf")
        if p.temperature == 0:
            tokens[i] = int(x.argmax())
            continue
        x = _filter(x / p.temperature, p)
        probs = torch.softmax(x, dim=-1).cpu()
        tokens[i] = int(torch.multinomial(probs, 1, generator=row.generator))
    lps = [None] * len(rows)
    want = [i for i, r in enumerate(rows) if r.params.logprobs is not None]
    if want:
        n = max(rows[i].params.logprobs for i in want)
        got = logprobs_of(logits[want], torch.tensor([tokens[i] for i in want], device=logits.device), n)
        for i, lp in zip(want, got):
            lp.top = lp.top[: rows[i].params.logprobs]
            lps[i] = lp
    return tokens, lps

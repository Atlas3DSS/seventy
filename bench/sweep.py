"""Measure the decode and prefill speed of a running seventy server and write a results file for bench/report.py.

For each context length, the sweep makes one prompt per stream of the largest cell from Python source code (the
standard library of the Python that runs this script). It sends each prompt once with max_tokens 1: this is the
cold prefill, and the prompt is then in the prefix cache. Then, for each number of streams N and each run, it
sends the first N prompts again with max_tokens 1 (so that all N are in the prefix cache), then all N at the same
time, and times the output tokens of each request (ignore_eos, thinking on, and the model's own sampling settings: the
request sets none, so the server takes those of the model's generation_config.json, which /info reports). Run r of
each cell asks for the task TASKS[r] on the same code and samples with the fixed seed SAMPLE_SEEDS[r] (plus the
stream's number): with sampling, the text of a run
sets how many drafts the drafter gets accepted, so runs of different text differ by several percent, and the fixed
seeds make a sweep run again (and the sweep of the next release, where the code did not change) sample the same text.
Per stream is the output rate of one request from its first to its last token; total is the output rate of all
requests together while all of them run. A run whose streams do not all run at the same time has no total; the sweep
says so.

    python bench/sweep.py --url http://127.0.0.1:8000 --release 1.1.0 --out bench/results/1.1.0.json

A cell needs room in the KV cache for all of its streams: streams x (context + output tokens). The sweep does not
measure a cell that needs more than the server's KV cache (kv_tokens of /info) and lists it under "omitted".
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import statistics
import subprocess
import sysconfig
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(url: str, path: str, body: dict, key: str | None, timeout: float = 600):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def get(url: str, path: str, key: str | None) -> dict:
    req = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


class Prompts:
    """Prompt bodies of a given token count, cut from the Python standard library sources in a seeded order."""

    def __init__(self, url: str, key: str | None):
        self.url, self.key = url, key
        root = Path(sysconfig.get_paths()["stdlib"])
        self.files = sorted(p for p in root.rglob("*.py") if 8_000 < p.stat().st_size < 300_000)
        if len(self.files) < 100:
            raise SystemExit(f"too few source files in {root}")

    def body(self, tokens: int, seed: int) -> str:
        r = random.Random(seed)
        text, need = [], tokens * 6
        while sum(len(t) for t in text) < need:
            src = r.choice(self.files).read_text(errors="replace")
            start = r.randrange(0, max(1, len(src) - 4000))
            text.append(src[start:])
        with post(self.url, "/tokenize", {"prompt": "".join(text)}, self.key) as resp:
            ids = json.load(resp)["tokens"][:tokens]
        with post(self.url, "/detokenize", {"tokens": ids}, self.key) as resp:
            return json.load(resp)["prompt"]


SAMPLE_SEEDS = (1009, 2027, 3049, 4073)
"""The sampling seed of each run of a cell (method 3: four runs of 1,024 tokens, four tasks, the model's own sampling
settings)."""


def request(url: str, key: str | None, model: str, messages: list, max_tokens: int, think: bool,
            seed: int | None = None) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": max_tokens > 1,
            "chat_template_kwargs": {"enable_thinking": think}}
    if seed is not None:
        body["seed"] = seed
    t0 = time.time()
    first = last = None
    usage = {}
    pieces = []
    with post(url, "/v1/chat/completions", body, key, timeout=7200) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if chunk.get("choices"):
                delta = chunk["choices"][0].get("delta", {})
                text = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if text:
                    last = time.time()
                    first = first or last
                    pieces.append((last, len(text)))
    n = usage.get("completion_tokens", 0)
    return {"t0": t0, "first": first, "last": last, "out": n, "prompt": usage.get("prompt_tokens", 0),
            "ttft": first - t0 if first else None, "pieces": pieces,
            "rate": (n - 1) / (last - first) if first and last and last > first and n > 1 else None}


def total_rate(res: list[dict]) -> float | None:
    """Output tokens per second of all streams together while every stream runs (from the first token of the last
    stream to start to the last token of the first stream to end). A stream's tokens in that window are estimated
    from its share of the output text, because a streamed chunk can hold several tokens."""
    win0, win1 = max(r["first"] for r in res), min(r["last"] for r in res)
    if win1 <= win0:
        return None
    tokens = 0.0
    for r in res:
        chars = sum(c for _, c in r["pieces"])
        inside = sum(c for t, c in r["pieces"] if win0 < t <= win1)
        tokens += r["out"] * inside / chars if chars else 0.0
    return tokens / (win1 - win0)


TASKS = (
    "Explain in detail what this code does, section by section, and suggest concrete improvements.",
    "Write a design note in plain prose for a new member of the team: what this code is for, how its parts work "
    "together, and the risks to watch. Do not quote or write any code.",
    "Choose the most complex function in this code and write it again in full, with a clearer structure, type hints "
    "and complete docstrings. Give the whole function as code.",
    "Choose the most expensive operation in this code and work out its time and memory cost step by step, with the "
    "numbers for an input of one million items.",
)
"""The task of run r of a cell (TASKS[r % 4]), on the same code: explanation (prose and code), prose only, code
only, and step-by-step arithmetic. A drafter accepts more drafts on some kinds of text than on others; the four runs
average them, as the sets of several domains that measure speculative decoding do."""


def messages(body: str, stream: int, seed: int, task: int = 0) -> list:
    return [{"role": "user", "content": f"[stream {stream}, run {seed}] Here is part of a code base:\n\n{body}\n\n"
             + TASKS[task % len(TASKS)]}]


def gpus() -> str:
    try:
        names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                               text=True, check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError):
        return ""
    names = [n.strip() for n in names if n.strip()]
    return f"{len(names)} x {names[0]}" if names else ""


def power_limit() -> str:
    """The power limit of the GPUs from nvidia-smi, for example "300 W", or "250 to 300 W" when they differ."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return ""
    watts = sorted({round(float(w)) for w in out if w.replace(".", "", 1).isdigit()})
    if not watts:
        return ""
    return f"{watts[0]} W" if len(watts) == 1 else f"{watts[0]} to {watts[-1]} W"


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def write(results: dict, out: Path) -> None:
    """The results file with one decode or prefill cell per line."""
    cells = {k: results.pop(k) for k in ("decode", "prefill")}
    text = json.dumps(results, indent=2)[:-2]
    for k, v in cells.items():
        text += f',\n  "{k}": [\n' + ",\n".join("    " + json.dumps(c) for c in v) + "\n  ]"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--contexts", default="2000,32000,100000", help="prompt tokens, comma-separated")
    ap.add_argument("--streams", default="1,4,8", help="requests at the same time, comma-separated")
    ap.add_argument("--repeats", type=int, default=len(SAMPLE_SEEDS), help="runs of each cell (each with its seed)")
    ap.add_argument("--output-tokens", type=int, default=1024)
    ap.add_argument("--think", choices=["on", "off"], default="on")
    ap.add_argument("--seed", type=int, default=0, help="change it for prompts that are not in the cache yet")
    ap.add_argument("--release", required=True)
    ap.add_argument("--key", default="27b", help="the model's short name in the chart files, for example 27b, "
                    "35b-a3b or flash-next")
    ap.add_argument("--name", help="name in the charts (default: the release)")
    ap.add_argument("--note", default="")
    ap.add_argument("--commit", default=None, help="default: the git commit of this folder")
    ap.add_argument("--gpus", default=None, help='for example "4 x Tesla V100-SXM2-32GB, NVLink"')
    ap.add_argument("--power-limit", default=None, help='for example "300 W" (default: from nvidia-smi)')
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    key = os.environ.get("SEVENTY_API_KEY")
    url = args.url.rstrip("/")
    think = args.think == "on"

    model = get(url, "/v1/models", key)["data"][0]["id"]
    try:
        info = get(url, "/info", key)
    except urllib.error.HTTPError:
        info = {}
    prompts = Prompts(url, key)
    decode, prefill, omitted = {}, {}, []
    started = None
    counts = [int(x) for x in args.streams.split(",")]
    kv = info.get("kv_tokens")
    for ctx in (int(x) for x in args.contexts.split(",")):
        need = {n: n * (ctx + args.output_tokens + 64) for n in counts}
        cells = [n for n in counts if not kv or need[n] <= kv]
        for n in counts:
            if n not in cells:
                omitted.append(f"{n} streams at {ctx:,} tokens of context need more KV cache than the server has "
                               f"({need[n] / 1e6:.2f}M against {kv / 1e6:.2f}M tokens), so that cell is not "
                               "measured.")
                print(omitted[-1], flush=True)
        if not cells:
            continue
        bodies = [prompts.body(ctx, 100_000 * args.seed + 7919 * i + ctx) for i in range(max(cells))]
        msgs = [messages(b, i, args.seed) for i, b in enumerate(bodies)]
        started = started or time.time()
        for m in msgs:
            warm = request(url, key, model, m, 1, think)
            if warm["ttft"]:
                prefill.setdefault(ctx, []).append(round(warm["prompt"] / warm["ttft"]))
        print(f"context {ctx:>7,}: cold prefill {statistics.mean(prefill.get(ctx, [0])):,.0f} tok/s", flush=True)
        for streams in cells:
            for rep in range(args.repeats):
                run_msgs = [messages(bodies[j], j, args.seed, rep) for j in range(streams)]
                for m in run_msgs:
                    request(url, key, model, m, 1, think)
                res: list = [None] * streams
                base = SAMPLE_SEEDS[rep % len(SAMPLE_SEEDS)] + 100_000 * (rep // len(SAMPLE_SEEDS))
                seeds = [base + j for j in range(streams)]
                threads = [threading.Thread(target=lambda j=j: res.__setitem__(
                    j, request(url, key, model, run_msgs[j], args.output_tokens, think, seeds[j])))
                    for j in range(streams)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                rates = [r["rate"] for r in res if r["rate"]]
                total = total_rate(res)
                cell = decode.setdefault((ctx, streams), {"per_stream": [], "total": [], "ttft_cached": []})
                if rates:
                    cell["per_stream"].append(round(statistics.mean(rates), 1))
                if total:
                    cell["total"].append(round(total, 1))
                cell["ttft_cached"].append(round(statistics.mean(r["ttft"] for r in res if r["ttft"]), 3))
                total_text = f"{total:6.1f} in total" if total else "no total (the streams did not all run together)"
                print(f"context {ctx:>7,} streams {streams} run {rep + 1}: "
                      f"{cell['per_stream'][-1] if rates else 0:6.1f} tok/s per stream, {total_text}, "
                      f"first token {cell['ttft_cached'][-1]:.2f} s", flush=True)

    draft = info.get("draft_name") or ("yes" if info.get("draft") else "none")
    results = {
        "format": 1,
        "method": 3,
        "release": args.release,
        "key": args.key,
        "name": args.name or args.release,
        "note": args.note,
        "commit": commit() if args.commit is None else args.commit,
        "date": datetime.datetime.fromtimestamp(started or time.time(), datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%MZ"),
        "setup": {
            "gpus": args.gpus or gpus(),
            "power_limit": args.power_limit or power_limit(),
            "tensor_parallel": info.get("tensor_parallel"),
            "model": info.get("model_name") or Path(info.get("model", model)).name,
            "drafter": draft,
            "kv_cache": info.get("kv_dtype", ""),
            "thinking": think,
            "output_tokens": args.output_tokens,
            "sampling": info.get("sampling") or "the model's own (generation_config.json)",
            "prompt": "Python standard library source code",
        },
        "decode": [dict(context=c, streams=s, **v) for (c, s), v in sorted(decode.items())],
        "prefill": [{"context": c, "tokens_per_s": v} for c, v in sorted(prefill.items())],
    }
    if omitted:
        results["omitted"] = omitted
    write(results, args.out)
    print(args.out)


if __name__ == "__main__":
    main()

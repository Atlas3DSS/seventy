"""The engine process and the API process's client for it.

The engine process (rank 0 of tensor parallel, which starts the other ranks) runs the step loop. It takes
requests and aborts over one ZeroMQ socket and sends every step's outputs, with a snapshot of its counters, over
another. The API process tokenizes, renders templates, detokenizes and parses, so none of that delays a step.
"""

from __future__ import annotations

import asyncio
import os
import pickle
import tempfile
import time
import traceback
import uuid
from dataclasses import asdict

import zmq
import zmq.asyncio

from ..engine.engine import EngineConfig
from ..engine.sampling import SamplingParams


def engine_process_main(config: dict, req_addr: str, out_addr: str, ready) -> None:
    """The engine process. It ignores SIGINT: the API process stops it with a "shutdown" message, so the
    tensor-parallel ranks tear down together. It also stops when the API process is gone."""
    import signal

    from ..engine.engine import Engine, display_name

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = os.getppid()

    try:
        engine = Engine(EngineConfig(**config))
    except Exception:
        ready.send(("error", traceback.format_exc()))
        raise
    c = engine.config
    ready.send(("ready", {"kv_tokens": engine.kv_capacity_tokens, "pid": os.getpid(), "vision": engine.vision,
                          "vision_off": not c.vision,
                          "draft": engine.drafter is not None, "model_name": display_name(c.model),
                          "draft_name": display_name(c.draft_model) if engine.drafter is not None else None,
                          "tensor_parallel": c.tensor_parallel,
                          "max_model_len": c.max_model_len, "max_num_seqs": c.max_num_seqs,
                          "kv_dtype": c.kv_dtype, "memory": engine.memory}))
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.connect(req_addr)
    push = ctx.socket(zmq.PUSH)
    push.connect(out_addr)
    started = time.time()
    counters = {"requests": 0, "finished": 0, "aborted": 0, "errors": 0}
    step_ms = 0.0

    def handle(msg) -> bool:
        kind = msg[0]
        if kind == "add":
            _, rid, prompt, params, images = msg
            try:
                engine.add_request(prompt, SamplingParams(**params), request_id=rid, images=images)
                counters["requests"] += 1
            except ValueError as e:
                counters["errors"] += 1
                push.send(pickle.dumps(("error", rid, str(e))))
        elif kind == "abort":
            engine.abort(msg[1])
            counters["aborted"] += 1
        elif kind == "shutdown":
            return False
        return True

    def snapshot() -> dict:
        s = engine.scheduler
        return {
            **counters, **engine.stats,
            "running": len(s.running), "waiting": len(s.waiting),
            "kv_blocks_total": s.blocks.total, "kv_blocks_free": len(s.blocks.free),
            "block_size": engine.cache.block_size, "step_ms": step_ms, "uptime_s": time.time() - started,
        }

    alive = True
    failed = False
    try:
        while alive:
            if not engine.has_work():
                if pull.poll(1000) == 0:
                    if os.getppid() != parent:
                        print("seventy: the API process is gone; stopping the engine", flush=True)
                        break
                    push.send(pickle.dumps(("stats", snapshot())))
                    continue
            while alive and pull.poll(0):
                alive = handle(pickle.loads(pull.recv()))
            if not alive or not engine.has_work():
                continue
            t0 = time.perf_counter()
            outputs = engine.step()
            took = (time.perf_counter() - t0) * 1000
            step_ms = 0.9 * step_ms + 0.1 * took if step_ms else took
            counters["finished"] += sum(1 for o in outputs if o.finished)
            push.send(pickle.dumps(("out", outputs, snapshot())))
    except BaseException:
        failed = True
        traceback.print_exc()
        raise
    finally:
        print("seventy: stopping the engine", flush=True)
        _exit_after(60 if failed else 300, 70)
        engine.close()
        print("seventy: engine stopped", flush=True)


def _exit_after(seconds: float, code: int) -> None:
    """End this process if it still runs after `seconds`: after a failed step the workers may wait in a collective
    that never completes, and the shutdown would wait for them. The workers and the API process end when this
    process is gone."""
    import threading

    timer = threading.Timer(seconds, lambda: (print("seventy: the engine did not stop; exiting", flush=True),
                                              os._exit(code)))
    timer.daemon = True
    timer.start()


class Histogram:
    """A Prometheus histogram: cumulative bucket counts, sum and count."""

    def __init__(self, buckets: tuple[float, ...]):
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.sum += value
        self.count += 1
        for i, b in enumerate(self.buckets):
            if value <= b:
                self.counts[i] += 1

    def lines(self, name: str, help_text: str) -> list[str]:
        out = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        out += [f'{name}_bucket{{le="{b}"}} {c}' for b, c in zip(self.buckets, self.counts)]
        out += [f'{name}_bucket{{le="+Inf"}} {self.count}', f"{name}_sum {self.sum}", f"{name}_count {self.count}"]
        return out


IPC_PATH_LIMIT = 104
"""Maximum byte length of a Unix domain socket path we bind (below Linux's 108-byte sun_path including NUL)."""


def _ipc_endpoints(token: str) -> tuple[str, str, str | None]:
    """Return (req_addr, out_addr, owned_dir) for ZeroMQ IPC sockets.

    When SEVENTY_IPC_DIR is set explicitly, its permissions and location are respected: if the resulting socket path
    would exceed IPC_PATH_LIMIT, raise ValueError rather than moving sockets to a shared directory. Otherwise use a
    private per-client 0700 directory under tempfile.gettempdir(), falling back to a private 0700 directory under /tmp
    when TMPDIR would exceed IPC_PATH_LIMIT.
    """
    explicit = os.environ.get("SEVENTY_IPC_DIR")
    if explicit:
        base = explicit.rstrip("/") or "/"
        req_path = f"{base}/seventy-{token}-req"
        out_path = f"{base}/seventy-{token}-out"
        if max(len(req_path.encode("utf-8")), len(out_path.encode("utf-8"))) > IPC_PATH_LIMIT:
            raise ValueError(f"SEVENTY_IPC_DIR {explicit!r} makes the ZeroMQ IPC socket path exceed "
                             f"{IPC_PATH_LIMIT} bytes; set SEVENTY_IPC_DIR to a shorter directory")
        return f"ipc://{req_path}", f"ipc://{out_path}", None

    parent = tempfile.gettempdir()
    # Reserve space for "s70-" + 8 mkdtemp chars + "/out" (17 bytes).
    if len(f"{parent.rstrip('/')}/s70-01234567/out".encode("utf-8")) > IPC_PATH_LIMIT:
        if os.path.isdir("/tmp") and len("/tmp/s70-01234567/out".encode("utf-8")) <= IPC_PATH_LIMIT:
            parent = "/tmp"
        else:
            raise ValueError(f"temporary directory {parent!r} makes the ZeroMQ IPC socket path exceed "
                             f"{IPC_PATH_LIMIT} bytes; set SEVENTY_IPC_DIR to a shorter directory")
    owned = tempfile.mkdtemp(prefix="s70-", dir=parent)
    os.chmod(owned, 0o700)
    return f"ipc://{owned}/req", f"ipc://{owned}/out", owned


class EngineClient:
    """Starts the engine process and streams outputs of requests to the API process's coroutines."""

    def __init__(self, config: EngineConfig):
        self.config = config
        self.queues: dict[str, asyncio.Queue] = {}
        self.stats: dict = {}
        self.info: dict = {}
        self.process = None
        self.dead: str | None = None
        self.req_addr: str | None = None
        self.out_addr: str | None = None
        self._bound_ipc_paths: list[str] = []
        self._owned_ipc_dir: str | None = None
        self.ctx = None
        self.push = None
        self.pull = None
        self.reader: asyncio.Task | None = None
        self.watch: asyncio.Task | None = None
        self.ttft = Histogram((0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0))
        self.latency = Histogram((1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0))

    async def start(self) -> None:
        import torch.multiprocessing as mp

        token = uuid.uuid4().hex[:12]
        req_addr, out_addr, self._owned_ipc_dir = _ipc_endpoints(token)
        parent = child = None
        try:
            self.ctx = zmq.asyncio.Context()
            self.push = self.ctx.socket(zmq.PUSH)
            self.push.bind(req_addr)
            self.req_addr = req_addr
            if req_addr.startswith("ipc://"):
                self._bound_ipc_paths.append(req_addr[len("ipc://"):])
            self.pull = self.ctx.socket(zmq.PULL)
            self.pull.bind(out_addr)
            self.out_addr = out_addr
            if out_addr.startswith("ipc://"):
                self._bound_ipc_paths.append(out_addr[len("ipc://"):])
            mpctx = mp.get_context("spawn")
            parent, child = mpctx.Pipe()
            proc = mpctx.Process(target=engine_process_main, name="seventy-engine",
                                 args=(asdict(self.config), self.req_addr, self.out_addr, child))
            proc.start()
            self.process = proc
            child.close()
            child = None
            loop = asyncio.get_running_loop()
            kind, payload = await loop.run_in_executor(None, parent.recv)
            if kind != "ready":
                raise RuntimeError(f"the engine failed to start:\n{payload}")
            self.info = payload
            self.reader = asyncio.create_task(self._read())
            self.watch = asyncio.create_task(self._watch())
        except BaseException:
            if child is not None:
                child.close()
            await self._cleanup(send_shutdown=False)
            raise
        finally:
            if parent is not None:
                parent.close()

    async def _read(self) -> None:
        while True:
            msg = pickle.loads(await self.pull.recv())
            if msg[0] == "out":
                self.stats = msg[2]
                for out in msg[1]:
                    q = self.queues.get(out.id)
                    if q is not None:
                        q.put_nowait(out)
            elif msg[0] == "stats":
                self.stats = msg[1]
            elif msg[0] == "error":
                q = self.queues.get(msg[1])
                if q is not None:
                    q.put_nowait(ValueError(msg[2]))

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            if self.process is not None and not self.process.is_alive():
                self.dead = f"the engine process exited with code {self.process.exitcode}"
                for q in self.queues.values():
                    q.put_nowait(RuntimeError(self.dead))
                os._exit(1)

    async def generate(self, prompt: list[int], params: SamplingParams, request_id: str | None = None, images=None,
                       arrival: float | None = None):
        """Yields RequestOutput objects (new tokens per step) until the request finishes. images: the
        seventy.multimodal.PromptImages of an expanded prompt; arrival: when the HTTP request came in (time.time),
        for the time-to-first-token and latency histograms."""
        if self.dead:
            raise RuntimeError(self.dead)
        arrival = arrival or time.time()
        first = True
        rid = request_id or uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.queues[rid] = q
        await self.push.send(pickle.dumps(("add", rid, list(prompt), asdict(params), images)))
        try:
            while True:
                item = await q.get()
                if isinstance(item, Exception):
                    raise item
                if first and item.new_tokens:
                    first = False
                    self.ttft.observe(time.time() - arrival)
                if item.finished:
                    self.latency.observe(time.time() - arrival)
                yield item
                if item.finished:
                    return
        finally:
            self.queues.pop(rid, None)

    async def abort(self, request_id: str) -> None:
        await self.push.send(pickle.dumps(("abort", request_id)))

    async def _cleanup(self, send_shutdown: bool) -> None:
        tasks = [t for t in (self.watch, self.reader) if t is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.watch = self.reader = None
        proc = self.process
        try:
            if proc is not None and proc.pid is not None:
                loop = asyncio.get_running_loop()
                if send_shutdown and self.push is not None and proc.is_alive():
                    try:
                        await asyncio.wait_for(self.push.send(pickle.dumps(("shutdown",))), timeout=5.0)
                    except (asyncio.TimeoutError, zmq.ZMQError):
                        pass
                await loop.run_in_executor(None, proc.join, 120 if send_shutdown else 10)
                if proc.is_alive():
                    proc.terminate()
                    await loop.run_in_executor(None, proc.join, 10)
                if proc.is_alive():
                    proc.kill()
                    await loop.run_in_executor(None, proc.join, 5)
                if not proc.is_alive():
                    self.process = None
            elif proc is not None:
                self.process = None
        finally:
            for sock in (self.push, self.pull):
                if sock is not None:
                    sock.close(linger=0)
            self.push = self.pull = None
            if self.ctx is not None:
                self.ctx.term()
                self.ctx = None
            bound = list(self._bound_ipc_paths)
            self._bound_ipc_paths.clear()
            for path in bound:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            self.req_addr = self.out_addr = None
            if self._owned_ipc_dir is not None:
                try:
                    os.rmdir(self._owned_ipc_dir)
                except OSError:
                    pass
                self._owned_ipc_dir = None

    async def shutdown(self) -> None:
        await self._cleanup(send_shutdown=True)

"""ZeroMQ IPC socket path isolation/limits, startup-failure cleanup, and clean shutdown of EngineClient."""

import asyncio
import errno
import multiprocessing as mp
import os
import pickle
import shutil
import stat
import tempfile
from pathlib import Path

import pytest
import zmq
import zmq.asyncio

from seventy.api import core
from seventy.engine.engine import EngineConfig


def _dummy_engine(req_addr: str) -> None:
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.connect(req_addr)
    try:
        msg = pickle.loads(pull.recv())
        assert msg == ("shutdown",)
    finally:
        pull.close(linger=0)
        ctx.term()


def _short_ipc_dir(tmp_path_factory, prefix: str, sample_suffix: str) -> Path:
    """Create a private 0700 temporary directory short enough for Unix domain socket paths."""
    path = tmp_path_factory.mktemp(prefix)
    os.chmod(path, 0o700)
    if len(f"{path}/{sample_suffix}".encode("utf-8")) > core.IPC_PATH_LIMIT:
        pytest.skip(f"pytest tmp_path {str(path)!r} exceeds Unix IPC socket path limit")
    return path


def test_ipc_endpoints_respect_explicit_dir_and_isolate_fallback(monkeypatch, tmp_path_factory):
    """Explicit SEVENTY_IPC_DIR must fail rather than downgrading to /tmp; overly long TMPDIR isolates to /tmp."""
    short_dir = _short_ipc_dir(tmp_path_factory, "s70t", "seventy-0123456789ab-out")
    long_tmp = short_dir / ("b" * 95)
    long_tmp.mkdir()
    monkeypatch.setenv("SEVENTY_IPC_DIR", str(short_dir))
    req, out, owned = core._ipc_endpoints("0123456789ab")
    assert owned is None
    assert req == f"ipc://{short_dir}/seventy-0123456789ab-req"
    assert out == f"ipc://{short_dir}/seventy-0123456789ab-out"

    monkeypatch.setenv("SEVENTY_IPC_DIR", str(long_tmp))
    with pytest.raises(ValueError, match="SEVENTY_IPC_DIR"):
        core._ipc_endpoints("0123456789ab")

    monkeypatch.delenv("SEVENTY_IPC_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(long_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert tempfile.gettempdir() == str(long_tmp)
    req2, out2, owned2 = core._ipc_endpoints("0123456789ab")
    assert owned2 is not None
    try:
        assert owned2.startswith("/tmp/s70-")
        assert stat.S_IMODE(os.stat(owned2).st_mode) == 0o700
        assert len(req2[len("ipc://"):].encode("utf-8")) <= core.IPC_PATH_LIMIT
        assert len(out2[len("ipc://"):].encode("utf-8")) <= core.IPC_PATH_LIMIT
    finally:
        shutil.rmtree(owned2, ignore_errors=True)


def test_engine_client_shutdown_cleans_up_sockets_dir_and_tasks(tmp_path_factory):
    """Verify shutdown removes bound socket files, owned 0700 directory, and background tasks cleanly."""
    owned = _short_ipc_dir(tmp_path_factory, "s70s", "out")

    async def run():
        client = core.EngineClient(EngineConfig(model="unused"))
        req_file = owned / "req"
        out_file = owned / "out"
        client.req_addr = f"ipc://{req_file}"
        client.out_addr = f"ipc://{out_file}"
        client._owned_ipc_dir = str(owned)
        client.ctx = zmq.asyncio.Context()
        client.push = client.ctx.socket(zmq.PUSH)
        client.push.bind(client.req_addr)
        client._bound_ipc_paths.append(str(req_file))
        client.pull = client.ctx.socket(zmq.PULL)
        client.pull.bind(client.out_addr)
        client._bound_ipc_paths.append(str(out_file))
        assert req_file.exists() and out_file.exists()

        proc = mp.get_context("spawn").Process(target=_dummy_engine, args=(client.req_addr,))
        proc.start()
        client.process = proc
        client.reader = asyncio.create_task(asyncio.sleep(60))
        client.watch = asyncio.create_task(asyncio.sleep(60))

        await client.shutdown()
        assert proc.exitcode == 0
        assert client.process is None and client.ctx is None
        assert client.push is None and client.pull is None
        assert client.watch is None and client.reader is None
        assert not req_file.exists() and not out_file.exists()
        assert not owned.exists()

    asyncio.run(run())


def test_engine_client_start_failure_cleans_up_sockets(monkeypatch, tmp_path_factory):
    """Startup failure after bind must unlink bound sockets without leaving stale files behind."""
    short_dir = _short_ipc_dir(tmp_path_factory, "s70f", "seventy-0123456789ab-out")
    monkeypatch.setenv("SEVENTY_IPC_DIR", str(short_dir))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    async def run():
        client = core.EngineClient(EngineConfig(model=str(short_dir / "nonexistent_model"), device="cpu"))
        with pytest.raises(RuntimeError, match="the engine failed to start"):
            await client.start()
        assert client.process is None and client.ctx is None
        assert client.push is None and client.pull is None
        assert list(short_dir.iterdir()) == []

    asyncio.run(run())


def test_engine_client_spawn_failure_preserves_error_and_allows_repeat_shutdown(monkeypatch, tmp_path_factory):
    """Spawn failure must preserve original OSError, clean bound sockets, and leave repeat shutdown idempotent."""
    import torch.multiprocessing as tmp

    short_dir = _short_ipc_dir(tmp_path_factory, "s70e", "seventy-0123456789ab-out")
    monkeypatch.setenv("SEVENTY_IPC_DIR", str(short_dir))

    orig_get_context = tmp.get_context

    def failing_get_context(method):
        ctx = orig_get_context(method)

        class FailingCtx:
            Pipe = staticmethod(ctx.Pipe)

            @staticmethod
            def Process(*args, **kwargs):
                p = ctx.Process(*args, **kwargs)

                def fail_start():
                    raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

                p.start = fail_start
                return p

        return FailingCtx()

    monkeypatch.setattr(tmp, "get_context", failing_get_context)

    async def run():
        client = core.EngineClient(EngineConfig(model="unused", device="cpu"))
        with pytest.raises(OSError) as exc:
            await client.start()
        assert exc.value.errno == errno.EAGAIN
        assert client.process is None and client.ctx is None
        assert list(short_dir.iterdir()) == []
        await client.shutdown()

    asyncio.run(run())


def test_engine_client_partial_bind_only_unlinks_owned_bound_socket(monkeypatch, tmp_path_factory):
    """When the second socket bind fails against an existing directory, cleanup unlinks only the socket we bound."""
    short_dir = _short_ipc_dir(tmp_path_factory, "s70p", "preexisting-out")
    req_path = short_dir / "owned-req"
    out_dir = short_dir / "preexisting-out"
    out_dir.mkdir()
    sentinel = out_dir / "keep"
    sentinel.write_text("keep")

    unlink_calls: list[str] = []
    orig_unlink = os.unlink

    def track_unlink(path, *args, **kwargs):
        if not kwargs.get("dir_fd"):
            unlink_calls.append(str(path))
        return orig_unlink(path, *args, **kwargs)

    monkeypatch.setattr(core, "_ipc_endpoints", lambda token: (f"ipc://{req_path}", f"ipc://{out_dir}", None))
    monkeypatch.setattr(core.os, "unlink", track_unlink)

    async def run():
        client = core.EngineClient(EngineConfig(model="unused", device="cpu"))
        with pytest.raises(zmq.ZMQError):
            await client.start()
        assert unlink_calls == [str(req_path)]
        assert not req_path.exists()
        assert sentinel.is_file() and sentinel.read_text() == "keep"

    asyncio.run(run())

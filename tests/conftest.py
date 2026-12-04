import os
from pathlib import Path

import pytest
import torch

from seventy.ops import kernels_available

MODEL_REPO = "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4"


def pytest_collection_modifyitems(config, items):
    gpu_ok = torch.cuda.is_available() and kernels_available()
    for item in items:
        if "gpu" in item.keywords and not gpu_ok:
            item.add_marker(pytest.mark.skip(reason="needs a CUDA GPU and the kernel library"))


def from_ranks(queue, procs, timeout: float):
    """The next result that a rank process puts on queue. Fails at once when every process has exited without one
    (an exception in a rank shows in the captured stderr), else after timeout seconds."""
    import queue as q
    import time

    end = time.monotonic() + timeout
    while True:
        try:
            return queue.get(timeout=2)
        except q.Empty:
            if all(not p.is_alive() for p in procs):
                codes = [p.exitcode for p in procs]
                raise RuntimeError(f"the rank processes exited (codes {codes}) without a result") from None
            if time.monotonic() > end:
                raise


def available_memory() -> int:
    """Bytes of host memory that the tests can still use: MemAvailable, or less under a cgroup memory limit (as in a
    container)."""
    fields = dict(row.split(":", 1) for row in Path("/proc/meminfo").read_text().splitlines() if ":" in row)
    avail = int(fields.get("MemAvailable", "0 kB").split()[0]) * 1024
    for limit_file, usage_file in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                                   ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                                    "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            limit = Path(limit_file).read_text().strip()
            usage = int(Path(usage_file).read_text())
        except (OSError, ValueError):
            continue
        if limit != "max" and int(limit) < 1 << 60:
            avail = min(avail, int(limit) - usage)
        break
    return avail


def _find_model() -> Path | None:
    override = os.environ.get("SEVENTY_TEST_MODEL")
    if override:
        return Path(override)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(MODEL_REPO, local_files_only=True))
    except Exception:
        return None


MOE_REPO = "empero-ai/Qwen3.8-35B-A3B-Distill"


@pytest.fixture(scope="session")
def moe_model_path() -> Path:
    """A checkpoint of the qwen3_5_moe architecture: SEVENTY_TEST_MOE_MODEL, else MOE_REPO in the Hugging Face cache."""
    override = os.environ.get("SEVENTY_TEST_MOE_MODEL")
    path = None
    if override:
        path = Path(override)
    else:
        try:
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(MOE_REPO, local_files_only=True))
        except Exception:
            path = None
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"MoE checkpoint not found (set SEVENTY_TEST_MOE_MODEL or download {MOE_REPO})")
    return path


FLASH_NEXT_REPO = "nvidia/Qwen3.8-Flash-Next-FP4-Local"


@pytest.fixture(scope="session")
def flash_next_path() -> Path:
    """A Qwen4-Exp checkpoint: SEVENTY_TEST_FLASH_NEXT, else FLASH_NEXT_REPO in the Hugging Face cache."""
    override = os.environ.get("SEVENTY_TEST_FLASH_NEXT")
    path = None
    if override:
        path = Path(override)
    else:
        try:
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(FLASH_NEXT_REPO, local_files_only=True))
        except Exception:
            path = None
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"Flash-Next checkpoint not found (set SEVENTY_TEST_FLASH_NEXT or download {FLASH_NEXT_REPO})")
    return path


@pytest.fixture(scope="session")
def model_path() -> Path:
    path = _find_model()
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"model checkpoint not found (set SEVENTY_TEST_MODEL or download {MODEL_REPO})")
    return path


LOOP_ADAPTER_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
FLASH_NEXT_LOOP_REPO = "sliderforthewin/Looped-Qwen3.8-Flash-Next"


def _cached_loop_adapter(env: str, repo: str) -> Path:
    """A loop adapter file: the environment variable env, else the first of config.LOOP_ADAPTER_FILES of repo in the
    Hugging Face cache (with its JSON file)."""
    from seventy.config import LOOP_ADAPTER_FILES, loop_adapter_companions, loop_adapter_file

    path = os.environ.get(env)
    if path:
        return loop_adapter_file(path)
    from huggingface_hub import try_to_load_from_cache

    for f in LOOP_ADAPTER_FILES:
        found = [try_to_load_from_cache(repo, x) for x in (f, *loop_adapter_companions(f))]
        if all(isinstance(x, str) for x in found):
            return Path(found[0])
    pytest.skip(f"loop adapter not found (set {env} or download {repo})")


@pytest.fixture(scope="session")
def loop_adapter_path() -> Path:
    """The 27B's loop adapter file (SEVENTY_TEST_LOOP_ADAPTER or LOOP_ADAPTER_REPO)."""
    return _cached_loop_adapter("SEVENTY_TEST_LOOP_ADAPTER", LOOP_ADAPTER_REPO)


MOE_LOOP_REPO = "SV212/Qwen3.6-35B-A3B-Looped"
MOE_LOOP_MODEL_REPO = "nvidia/Qwen3.6-35B-A3B-NVFP4"


@pytest.fixture(scope="session")
def moe_loop_model_path() -> Path:
    """The model of the 35B-A3B's loop adapter (Qwen3.6-35B-A3B): SEVENTY_TEST_MOE_LOOP_MODEL, else
    MOE_LOOP_MODEL_REPO in the Hugging Face cache (complete)."""
    path = os.environ.get("SEVENTY_TEST_MOE_LOOP_MODEL")
    if path:
        return Path(path)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(MOE_LOOP_MODEL_REPO, local_files_only=True))
    except Exception:
        pytest.skip(f"Qwen3.6-35B-A3B not found (set SEVENTY_TEST_MOE_LOOP_MODEL or download {MOE_LOOP_MODEL_REPO})")


QWEN4_REPOS = ("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B")


@pytest.fixture(scope="session")
def qwen4_path() -> Path:
    """A Qwen4 checkpoint folder (its tokenizer and chat encoding): SEVENTY_TEST_QWEN4_MODEL, else one of
    QWEN4_REPOS in the Hugging Face cache."""
    path = os.environ.get("SEVENTY_TEST_QWEN4_MODEL")
    if path:
        return Path(path)
    from huggingface_hub import try_to_load_from_cache

    for repo in QWEN4_REPOS:
        found = try_to_load_from_cache(repo, "tokenizer-compat/tokenizer.json")
        if isinstance(found, str):
            return Path(found).parent.parent
    pytest.skip(f"no Qwen4 checkpoint (set SEVENTY_TEST_QWEN4_MODEL or download {QWEN4_REPOS[0]})")


@pytest.fixture(scope="session")
def moe_loop_path() -> Path:
    """The 35B-A3B's PEFT loop adapter file (SEVENTY_TEST_MOE_LOOP or MOE_LOOP_REPO)."""
    return _cached_loop_adapter("SEVENTY_TEST_MOE_LOOP", MOE_LOOP_REPO)


@pytest.fixture(scope="session")
def flash_next_loop_path() -> Path:
    """Flash-Next's loop adapter file (SEVENTY_TEST_FLASH_NEXT_LOOP or FLASH_NEXT_LOOP_REPO)."""
    return _cached_loop_adapter("SEVENTY_TEST_FLASH_NEXT_LOOP", FLASH_NEXT_LOOP_REPO)


DRAFTER_REPO = "incoai/Qwen3.8-27B-DFlash2"


@pytest.fixture(scope="session")
def drafter_path() -> Path:
    """The 27B's DFlash2 drafter: SEVENTY_TEST_DRAFTER, else DRAFTER_REPO in the Hugging Face cache."""
    path = os.environ.get("SEVENTY_TEST_DRAFTER")
    if path:
        return Path(path)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(DRAFTER_REPO, local_files_only=True))
    except Exception:
        pytest.skip(f"drafter checkpoint not found (set SEVENTY_TEST_DRAFTER or download {DRAFTER_REPO})")

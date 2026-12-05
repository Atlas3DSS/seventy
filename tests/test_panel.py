"""The control panel: metrics parsing, the planner, the supervisor (with a stand-in engine) and the HTTP API.

The stand-in engines set Python's SIGINT handler themselves. A process that starts with SIGINT ignored (for
example under a background job of a non-interactive shell) would otherwise not stop on the supervisor's SIGINT."""

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

from seventy import memory
from seventy.config import load_config
from seventy.panel import hardware, planner, telemetry
from seventy.panel.supervisor import Settings, Supervisor

METRICS = """# HELP seventy:generation_tokens_total x
seventy:generation_tokens_total 1200
seventy:uptime_seconds 50
seventy:time_to_first_token_seconds_bucket{le="0.5"} 2
seventy:time_to_first_token_seconds_bucket{le="1.0"} 6
seventy:time_to_first_token_seconds_bucket{le="+Inf"} 10
seventy:time_to_first_token_seconds_count 10
"""


def test_parse_metrics_and_quantile():
    values, buckets = telemetry.parse_metrics(METRICS)
    assert values["seventy:generation_tokens_total"] == 1200
    b = buckets["seventy:time_to_first_token_seconds"]
    assert b[0] == (0.5, 2) and b[-1][0] == float("inf")
    assert telemetry.quantile(None, b, 0.5) == pytest.approx(0.5 + 0.5 * (3 / 4))
    prev = [(0.5, 2), (1.0, 6), (float("inf"), 10)]
    assert telemetry.quantile(prev, b, 0.5) is None


def test_settings_command_keeps_the_key_off_the_command_line(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/somewhere")
    s = Settings(model="/m", gpus=[2, 3], api_key="sk-secret", thinking=False, draft_model="/d")
    cmd = s.command()
    assert "sk-secret" not in " ".join(cmd)
    assert cmd[cmd.index("--gpus") + 1] == "2,3" and "--draft-model" in cmd
    assert json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1]) == {"preserve_thinking": True,
                                                                               "enable_thinking": False}
    env = s.environment()
    assert env["SEVENTY_API_KEY"] == "sk-secret" and env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and "LD_LIBRARY_PATH" not in env
    assert s.public()["api_key"] == "set"


def test_settings_command_passes_the_mtp_tokens_only_to_the_mtp_drafter():
    cmd = Settings(model="/m", gpus=[0], draft_model="mtp", mtp_tokens=3).command()
    assert cmd[cmd.index("--draft-model") + 1] == "mtp" and cmd[cmd.index("--mtp-tokens") + 1] == "3"
    assert "--mtp-tokens" not in Settings(model="/m", gpus=[0], draft_model="/d").command()
    assert "--draft-model" not in Settings(model="/m", gpus=[0]).command()


def test_settings_command_passes_the_host_cache_only_when_set():
    assert "--host-cache-gib" not in Settings(model="/m", gpus=[0]).command()
    cmd = Settings(model="/m", gpus=[0], host_cache_gib=12.5).command()
    assert cmd[cmd.index("--host-cache-gib") + 1] == "12.5"
    cmd = Settings(model="/m", gpus=[0], host_cache_gib=0).command()
    assert cmd[cmd.index("--host-cache-gib") + 1] == "0"
    assert "--host-cache-gib" not in Settings(model="/m", gpus=[0], host_cache_gib=8, prefix_cache=False).command()


def test_settings_command_leaves_the_mtp_tokens_to_the_model_and_passes_the_gguf_options():
    """Without mtp_tokens the engine takes the model's own count; mtp_experts goes only with the MTP drafter."""
    cmd = Settings(model="/m", gpus=[0], draft_model="mtp", mtp_experts="q2_0", gguf_int8=True).command()
    assert "--mtp-tokens" not in cmd and cmd[cmd.index("--mtp-experts") + 1] == "q2_0" and "--gguf-int8" in cmd
    plain = Settings(model="/m", gpus=[0], draft_model="/d", mtp_experts="q2_0").command()
    assert "--mtp-experts" not in plain and "--gguf-int8" not in plain and "--dense-q8" not in plain
    assert "--dense-q8" in Settings(model="/m", gpus=[0], dense_q8=True).command()
    assert "--ngram-table" not in plain
    cmd = Settings(model="/m", gpus=[0], ngram_table="stream").command()
    assert cmd[cmd.index("--ngram-table") + 1] == "stream"


def test_ngram_table_mode_preloads_only_a_table_that_fits():
    """auto preloads a table of at most half of the free host memory and maps a larger one; a set mode stays."""
    gib = 2**30
    assert memory.ngram_mode("auto", 11 * gib, 100 * gib) == "preload"
    assert memory.ngram_mode(None, 21 * gib, 32 * gib) == "mapped"
    assert memory.ngram_mode("stream", 1 * gib, 100 * gib) == "stream"
    assert memory.ngram_mode("preload", 21 * gib, 8 * gib) == "preload"
    with pytest.raises(ValueError):
        memory.ngram_mode("ssd", gib, gib)


def fake_inventory(n=4, mem=32 << 30, cc=(7, 0)):
    gpus = [hardware.Gpu(i, "Tesla V100-SXM2-32GB", f"u{i}", f"00000000:{i:02x}:00.0", mem, cc,
                         {j: 2 for j in range(n) if j != i}) for i in range(n)]
    return hardware.Inventory("580", gpus, "cpu", 32, 128 << 30, 100 << 30, 1 << 40, "/")


@pytest.mark.model
def test_plan_for_the_real_checkpoint(model_path, tmp_path):
    inv = fake_inventory()
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_model_len=262144)
    p = planner.plan(s, inv, planner.Profiles(tmp_path))
    assert p["errors"] == [] and p["ok"] and not p["measured"]
    assert 1_500_000 < p["kv_tokens"] < 3_000_000
    planner.Profiles(tmp_path).put(s, 32 << 30, {"gpu_total": 31 << 30, "weights": 5 << 30, "drafter": 0,
                                                 "graphs": 1 << 28, "overhead": 1 << 30})
    q = planner.plan(s, inv, planner.Profiles(tmp_path))
    assert q["measured"] and q["kv_tokens"] < p["kv_tokens"]
    three = planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2], max_model_len=262144), inv)
    assert three["errors"] == [] and p["kv_tokens"] > three["kv_tokens"] > 600_000
    bad = planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2, 3, 4, 5]), fake_inventory(8))
    assert any("1, 2, 3, 4 or 8" in e for e in bad["errors"])
    old = planner.plan(Settings(model=str(model_path), gpus=[0]), fake_inventory(cc=(8, 0)))
    assert any("not a V100" in e for e in old["errors"])


@pytest.mark.model
def test_plan_for_the_mtp_drafter(model_path, tmp_path):
    """MTP: no drafter checkpoint, one more attention layer in the KV cache, a profile of its own; a model without
    an MTP layer, or a draft count out of range, cannot start."""
    from seventy.panel import models

    inv = fake_inventory()
    plain = planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2, 3]), inv)
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], draft_model="mtp")
    p = planner.plan(s, inv)
    assert p["errors"] == [] and p["ok"] and p["weights"] == plain["weights"]
    t = load_config(model_path).text
    layers = len(t.attention_layers)
    assert p["kv_tokens"] == pytest.approx(plain["kv_tokens"] * layers / (layers + 1), rel=0.01)
    assert planner.profile_key(s, 1) != planner.profile_key(Settings(model=str(model_path), gpus=[0, 1, 2, 3]), 1)
    assert '"mtp"' in planner.profile_key(s, 1)
    assert any("1 to 7" in e for e in planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2, 3],
                                                             draft_model="mtp", mtp_tokens=0), inv)["errors"])
    assert models.check(model_path).details["mtp"] is True
    assert models.check(model_path).details["mtp_tokens"] == 4
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "config.json").write_text((Path(model_path) / "config.json").read_text())
    (bare / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.x": "a.safetensors"}}))
    no = planner.plan(Settings(model=str(bare), gpus=[0, 1, 2, 3], draft_model="mtp"), inv)
    assert any("no MTP layer" in e for e in no["errors"])


def mixed_inventory(sizes):
    inv = fake_inventory(len(sizes))
    for g, size in zip(inv.gpus, sizes):
        g.memory_total = size
    return inv


@pytest.mark.model
def test_plan_for_gpus_of_different_sizes_uses_the_smallest(model_path):
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_model_len=262144)
    mixed = planner.plan(s, mixed_inventory([32 << 30, 32 << 30, 16 << 30, 16 << 30]))
    small = planner.plan(s, fake_inventory(mem=16 << 30))
    assert mixed["errors"] == [] and mixed["ok"]
    assert mixed["gpu_bytes"] == small["gpu_bytes"] and mixed["kv_tokens"] == small["kv_tokens"]
    assert any("different memory sizes (16 GiB and 32 GiB)" in w for w in mixed["warnings"])
    assert not any("different memory sizes" in w for w in small["warnings"])


@pytest.mark.model
def test_a_profile_is_kept_per_gpu_memory_size(model_path, tmp_path):
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_model_len=262144)
    profiles = planner.Profiles(tmp_path)
    profiles.put(s, 32 << 30, {"gpu_total": 31 << 30, "weights": 5 << 30, "drafter": 0, "graphs": 1 << 28,
                               "overhead": 1 << 30})
    assert planner.plan(s, fake_inventory(), profiles)["measured"]
    small = planner.plan(s, fake_inventory(mem=16 << 30), profiles)
    assert not small["measured"] and small["gpu_bytes"] < 16 << 30
    profiles.put(s, 16 << 30, {"gpu_total": 15 << 30, "weights": 5 << 30, "drafter": 0, "graphs": 1 << 28,
                               "overhead": 1 << 30})
    mixed = planner.plan(s, mixed_inventory([32 << 30, 16 << 30, 32 << 30, 16 << 30]), profiles)
    assert mixed["measured"] and mixed["gpu_bytes"] == 15 << 30


def test_prefix_cache_entries_are_counted_as_in_the_engine():
    assert memory.prefix_entries(8, True) == 24
    assert memory.prefix_entries(8, True, 5) == 5
    assert memory.prefix_entries(8, False, 5) == 0


def test_default_cache_entries_shrink_when_memory_is_tight():
    """With the host tier, the default entries take at most a tenth of the room for the KV cache and the states, and
    never fewer than one per stream; a number set by hand and a setup without the host tier keep theirs."""
    gib, slot = 2**30, 72 << 20
    assert memory.prefix_entries(8, True, 0, 5 * gib, slot, True) == 8
    assert memory.prefix_entries(8, True, 0, 12 * gib, slot, True) == 17
    assert memory.prefix_entries(8, True, 0, 40 * gib, slot, True) == 24
    assert memory.prefix_entries(8, True, 0, 5 * gib, slot, False) == 24
    assert memory.prefix_entries(8, True, 12, 5 * gib, slot, True) == 12
    assert memory.prefix_entries(8, False, 0, 5 * gib, slot, True) == 0


@pytest.mark.model
def test_plan_counts_the_state_slots_the_engine_allocates(model_path):
    cfg = load_config(model_path)
    per_slot = memory.state_bytes_per_slot(cfg, 4)
    for prefix_cache, slots in ((True, 8 + 24), (False, 8)):
        s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_num_seqs=8, prefix_cache=prefix_cache)
        assert planner.plan(s, fake_inventory())["state"] == (slots + 1) * per_slot


@pytest.mark.model
def test_flash_next_splits_its_kv_heads_on_4_gpus(flash_next_path, monkeypatch):
    """On 4 GPUs the two ranks of each Flash-Next KV head keep half of its tokens each: the K and V part of a block
    halves; the positions and pooled indexer keys stay whole. SEVENTY_KV_SPLIT=0 turns it off."""
    cfg = load_config(flash_next_path)
    assert memory.kv_split(cfg, 4, 16) == 2
    assert memory.kv_split(cfg, 3, 16) == 1 and memory.kv_split(cfg, 2, 16) == 1
    whole = memory.kv_bytes_per_block(cfg, 16, "int8", 4, 1)
    half = memory.kv_bytes_per_block(cfg, 16, "int8", 4, 1, split=2)
    t = cfg.text
    assert whole - half == (len(t.attention_layers) + 1) * 2 * 8 * (t.head_dim + 4)
    monkeypatch.setenv("SEVENTY_KV_SPLIT", "0")
    assert memory.kv_split(cfg, 4, 16) == 1


STUB = r'''
import http.server, signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
port = int(sys.argv[sys.argv.index("--port") + 1])
mode = open(sys.argv[-1]).read().strip() if len(sys.argv) > 1 else "serve"
print("seventy-stage: weights loading stub", flush=True)
time.sleep(0.3)
print("seventy-stage: graphs capturing", flush=True)
if mode == "die":
    time.sleep(1.0)
    sys.exit(3)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stub_engine(tmp_path, monkeypatch):
    script = tmp_path / "stub.py"
    script.write_text(STUB)
    mode = tmp_path / "mode"
    mode.write_text("serve")
    monkeypatch.setattr(Settings, "command",
                        lambda self: [sys.executable, str(script), "--port", str(self.port), str(mode)])
    return mode


def wait_for(sup, states, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if sup.status.state in states:
            return sup.status.state
        time.sleep(0.2)
    raise AssertionError(f"state {sup.status.state}, wanted {states}")


def test_supervisor_start_stop_crash_restart(tmp_path, stub_engine):
    sup = Supervisor(tmp_path / "home")
    s = Settings(model="/m", gpus=[0], port=free_port())
    sup.start(s)
    assert wait_for(sup, ("ready",)) == "ready"
    assert (tmp_path / "home" / "last_good.json").is_file()
    run_dir = tmp_path / "home" / "runs" / sup.status.run
    assert "seventy-stage: graphs" in (run_dir / "engine.log").read_text()
    with pytest.raises(RuntimeError):
        sup.start(s)
    sup.stop(timeout=10)
    assert sup.status.state == "cold" and sup.proc is None

    stub_engine.write_text("die")
    sup.auto_restart = True
    sup.start(s)
    wait_for(sup, ("crashed",))
    reports = sup.reports()
    assert reports and "exited with code 3" in reports[0]["reason"]
    assert "seventy-stage: weights" in sup.report(reports[0]["name"])["log_tail"]
    stub_engine.write_text("serve")
    assert wait_for(sup, ("ready",), timeout=40) == "ready"
    assert len(sup.status.restarts) == 1
    sup.stop(timeout=10)


def hub_config(**text) -> dict:
    """A config.json of a qwen3_5 checkpoint as the Hub serves it, with the dtype in text_config only."""
    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 1024, "intermediate_size": 4096, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 4,
         "linear_num_value_heads": 8, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
         "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": 4096, "dtype": "bfloat16"}
    t.update(text)
    return {"architectures": ["Qwen3_5ForCausalLM"], "text_config": t}


def test_classify_targets_and_drafters():
    from seventy.panel import models

    ok = models.classify(hub_config(), "r", "r", 10 << 30, True, True)
    assert ok.ok and ok.kind == "target" and ok.details["mtp"] is True and ok.details["gpu_counts"] == [1, 2, 3, 4]
    rope = {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [6, 5, 5],
            "mrope_interleaved": True}
    small_heads = models.classify(hub_config(head_dim=128, rope_parameters=rope), "r", "r", 1, True)
    assert not small_heads.ok and any("attention head size 128" in r for r in small_heads.reasons)
    moe = hub_config()
    moe["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    assert not models.classify(moe, "r", "r", 1, True).ok
    assert models.classify(hub_config(), "r", "r", 0, False).reasons == ["no safetensors files", "no tokenizer.json"]
    assert ok.details["fits"] is None
    small = models.classify(hub_config(), "r", "r", 10 << 30, True, gpu_bytes=32 << 30, gpu_count=4)
    big = models.classify(hub_config(), "r", "r", 52 << 30, True, gpu_bytes=32 << 30, gpu_count=4)
    two = models.classify(hub_config(), "r", "r", 52 << 30, True, gpu_bytes=32 << 30, gpu_count=2)
    assert (small.details["fits"], big.details["fits"], two.details["fits"]) == ([1, 2, 3, 4], [2, 3, 4], [2])
    huge = models.classify(hub_config(), "r", "r", 66 << 30, True, gpu_bytes=32 << 30, gpu_count=2)
    assert huge.details["fits"] == []
    untied = models.classify(hub_config(vocab_size=1 << 20), "r", "r", 29 << 30, True, gpu_bytes=32 << 30, gpu_count=4)
    tied = models.classify(hub_config(vocab_size=1 << 20, tie_word_embeddings=True), "r", "r", 29 << 30, True,
                           gpu_bytes=32 << 30, gpu_count=4)
    assert (untied.details["fits"], tied.details["fits"]) == ([1, 2, 3, 4], [2, 3, 4])
    drafter = models.classify({"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}, "d", "d", 5,
                              False)
    assert drafter.ok and drafter.kind == "drafter"
    assert drafter.details["default_with"] is None and drafter.details["note"] is None


def test_a_drafter_named_in_the_recommended_list_carries_its_default_models_and_note():
    """The RadixArk DFlash2 drafter is the default only with RadixArk/Qwen4-35B-A3B-NVFP4, in the Hugging Face cache
    (org/name) and in a folder of its own name; the incoai drafters fit every model of their kind."""
    from seventy.panel import models

    raw = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
    for name in ("RadixArk/Qwen4-35B-A3B-Dflash2", "Qwen4-35B-A3B-Dflash2"):
        d = models.classify(raw, "d", name, 5, False).details
        assert d["default_with"] == ("RadixArk/Qwen4-35B-A3B-NVFP4",) and "code and math" in d["note"]
    assert models.classify(raw, "d", "incoai/Qwen3.8-27B-DFlash2", 5, False).details["default_with"] is None


class FakeHub:
    """HfApi and HfFileSystem for check_remote: a repository's files (name -> bytes) and nothing written anywhere."""

    def __init__(self, files: dict):
        self.files = files

    def api(self, **kw):
        files = self.files

        class Api:
            def model_info(self, repo, revision=None, files_metadata=False):
                sib = [type("S", (), {"rfilename": k, "size": len(v)})() for k, v in files.items()]
                return type("I", (), {"siblings": sib})()
        return Api()

    def fs(self, **kw):
        import io

        files = self.files

        class Fs:
            def read_text(self, path):
                return files[path.split("/", 2)[2]].decode()

            def open(self, path, mode="rb", block_size=0):
                return io.BytesIO(files[path.split("/", 2)[2]])
        return Fs()


def test_check_remote_reads_only_the_config_and_index(monkeypatch, tmp_path):
    import huggingface_hub

    from seventy.panel import models

    index = {"weight_map": {"mtp.fc.weight": "a", "mtp.layers.0.mlp.down_proj.weight": "a"}}
    hub = FakeHub({"config.json": json.dumps(hub_config()).encode(), "tokenizer.json": b"{}",
                   "model.safetensors.index.json": json.dumps(index).encode(), "model-00001.safetensors": b"x" * 100})
    monkeypatch.setattr(huggingface_hub, "HfApi", hub.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", hub.fs)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    info = models.check_remote("owner/model")
    assert info.ok and info.size == 100 and info.details["mtp"] is True
    assert not (tmp_path / "cache").exists()
    gguf = FakeHub({"model-Q4_K_M.gguf": b"x"})
    monkeypatch.setattr(huggingface_hub, "HfApi", gguf.api)
    only = models.check_remote("owner/gguf")
    assert not only.ok and only.kind == "gguf" and "base model" in only.reasons[0]
    assert only.details["variants"][0]["reasons"]
    with pytest.raises(ValueError):
        models.check_remote("not a repo")


def test_downloads_check_the_repository_first(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import models

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    bad = models.ModelInfo("o/m", "o/m", "target", False, 1, ["architecture X is not supported"])
    monkeypatch.setattr(models, "check_remote", lambda *a, **k: bad)
    started = []
    monkeypatch.setattr(models.Downloads, "start",
                        lambda self, *a, **k: started.append(a) or models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home")) as c:
        r = c.post("/api/downloads", json={"repo": "o/m"})
        assert r.status_code == 422 and "architecture X" in r.json()["detail"] and not started
        assert c.post("/api/downloads", json={"repo": "o/m", "force": True}).status_code == 200 and started
        assert c.post("/api/models/check-remote", json={"repo": "o/m"}).json()["reasons"] == bad.reasons


def test_panel_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("0.0.0.0", tmp_path / "lan")) as c:
        assert c.get("/api/state").json()["token_required"] is False
    open_app = panel.create_app("0.0.0.0", tmp_path / "net", require_token=True)
    with TestClient(open_app) as c:
        assert c.get("/api/state").status_code == 401
        token = (tmp_path / "net" / "ui_token").read_text().strip()
        r = c.get("/api/state", headers={"X-Seventy-Token": token})
        assert r.status_code == 200 and r.json()["token_required"] is True
        assert c.get("/").status_code == 200
    assert oct((tmp_path / "net").stat().st_mode & 0o777) == "0o700"
    local = panel.create_app("127.0.0.1", tmp_path / "local")
    with TestClient(local) as c:
        st = c.get("/api/state").json()
        assert st["status"]["state"] == "cold" and st["token_required"] is False
        assert "app.js" in c.get("/").text
        assert c.get("/static/app.css").status_code == 200
        assert c.get("/static/../app.py").status_code == 404
        r = c.post("/api/plan", json={"model": str(tmp_path / "nothing"), "gpus": [0]})
        assert r.status_code == 200 and r.json()["errors"]
        assert c.post("/api/start", json={"model": str(tmp_path / "nothing"), "gpus": [0]}).status_code == 400
        prefs = c.post("/api/prefs", json={"instance_name": "lab", "hf_endpoint": "https://example.invalid"}).json()
        assert prefs["instance_name"] == "lab"
        assert c.get("/api/state").json()["instance_name"] == "lab"
        assert c.post("/api/downloads", json={"repo": "not a repo"}).status_code == 400
        assert c.post("/api/api_key").json()["api_key"].startswith("sk-")
        assert isinstance(c.get("/api/history?seconds=300").json(), list)


TREE_STUB = r'''
import http.server, signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
port = int(sys.argv[sys.argv.index("--port") + 1])
worker = subprocess.Popen([sys.executable, "-c",
                           "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(600)"])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
try:
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
except KeyboardInterrupt:
    time.sleep(1.0)
    worker.terminate()
    worker.wait()
    print(f"stub: stopped cleanly, worker {worker.pid}", flush=True)
'''


def test_panel_shutdown_stops_the_engine_and_waits_for_its_processes(tmp_path, monkeypatch):
    """The panel's shutdown (Ctrl+C, systemctl stop) stops the engine and its workers before the panel exits."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    script = tmp_path / "tree.py"
    script.write_text(TREE_STUB)
    monkeypatch.setattr(Settings, "command", lambda self: [sys.executable, str(script), "--port", str(self.port)])
    monkeypatch.setattr(hardware, "sample", lambda: [])
    app = panel.create_app("127.0.0.1", tmp_path / "home")
    with TestClient(app):
        sup = app.state.supervisor
        sup.start(Settings(model="/m", gpus=[0], port=free_port()))
        assert wait_for(sup, ("ready",)) == "ready"
        pid, run = sup.status.pid, sup.status.run
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    log = (tmp_path / "home" / "runs" / run / "engine.log").read_text()
    assert "stub: stopped cleanly" in log
    assert sup.status.state == "cold" and sup.status.exit_code == 0


def test_vision_off_in_the_command_the_profile_and_the_plan(model_path, tmp_path):
    """The Vision tower option: off adds --no-vision to the engine command and gives a memory profile of its own
    (on keeps the profile key of earlier versions); the plan's weights shrink by the vision tower's share of each
    GPU, so the KV cache grows."""
    assert "--no-vision" not in Settings(model="/m", gpus=[0]).command()
    assert "--no-vision" in Settings(model="/m", gpus=[0], vision=False).command()
    on = Settings(model=str(model_path), gpus=[0])
    off = Settings(model=str(model_path), gpus=[0], vision=False)
    key = [str(Path(model_path).resolve()), None, 1, "int8", 1]
    assert planner.profile_key(on, 1) == json.dumps(key)
    assert planner.profile_key(off, 1) != planner.profile_key(on, 1)
    inv = fake_inventory()
    for gpus in ([0], [0, 1, 2, 3]):
        a = planner.plan(Settings(model=str(model_path), gpus=gpus), inv)
        b = planner.plan(Settings(model=str(model_path), gpus=gpus, vision=False), inv)
        assert a["ok"] and b["ok"]
        assert a["weights"] - b["weights"] == memory.vision_bytes(model_path) // len(gpus) > 0
        assert b["kv_tokens"] > a["kv_tokens"]


def test_vision_bytes_counts_only_the_vision_tower(tmp_path):
    """memory.vision_bytes: the model.visual.* tensors of the checkpoint files."""
    import torch
    from safetensors.torch import save_file

    save_file({"model.visual.blocks.0.w": torch.zeros(10, 4, dtype=torch.float16),
               "model.language_model.layers.0.w": torch.zeros(100, 4, dtype=torch.float16)},
              str(tmp_path / "model.safetensors"))
    assert memory.vision_bytes(tmp_path) == 10 * 4 * 2


def test_expert_offload_in_the_command_the_profile_and_the_plan(tmp_path):
    """Experts in host memory: the engine option, a memory profile of its own, an error for models whose experts
    cannot leave the GPU, and for a MoE checkpoint less GPU memory and the experts' bytes in host memory."""
    assert "--expert-offload" not in Settings(model="/m", gpus=[0]).command()
    cmd = Settings(model="/m", gpus=[0], expert_offload=0.25).command()
    assert cmd[cmd.index("--expert-offload") + 1] == "0.25"
    key = planner.profile_key(Settings(model="/m", gpus=[0], expert_offload=0.25), 1)
    assert "expert offload" in key and key != planner.profile_key(Settings(model="/m", gpus=[0]), 1)


def test_expert_offload_plan_for_the_real_moe_checkpoint(flash_next_path):
    from seventy.config import load_config

    inv = fake_inventory()
    base = planner.plan(Settings(model=str(flash_next_path), gpus=[0, 1, 2, 3]), inv)
    off = planner.plan(Settings(model=str(flash_next_path), gpus=[0, 1, 2, 3], expert_offload=0.25), inv)
    assert base["ok"] and off["ok"] and off["errors"] == []
    cfg = load_config(flash_next_path)
    gpu, host = memory.offload_split(flash_next_path, cfg, 4, 0.25)
    assert off["weights"] < base["weights"] and off["host_experts"] == host > 0
    assert off["kv_tokens"] > base["kv_tokens"]
    assert base["host_table"] == memory.host_table_bytes(flash_next_path) > 0


def test_expert_offload_is_refused_for_a_dense_model(model_path):
    p = planner.plan(Settings(model=str(model_path), gpus=[0], expert_offload=0.25), fake_inventory())
    assert any("host memory" in e for e in p["errors"])


def test_a_drafter_for_another_model_is_refused(model_path, flash_next_path, drafter_path, tmp_path):
    """The 27B's DFlash2 drafter fits the 27B; a drafter of another hidden size that reads a layer past the 27B's
    64 does not; nor does the 27B's drafter fit Flash-Next (a Qwen4-Exp model: its card names a model of the other
    architecture, and its hidden size differs): the plan refuses it."""
    from seventy.config import load_config

    assert memory.drafter_problems(load_config(model_path), drafter_path) == []
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 2560,
                                                      "dflash_config": {"target_layer_ids": [1, 70]}}))
    bad = memory.drafter_problems(load_config(model_path), tmp_path)
    assert any("hidden size 2560" in b for b in bad) and any("reads layer 70" in b for b in bad)
    bad = memory.drafter_problems(load_config(flash_next_path), drafter_path)
    assert any("another architecture" in b for b in bad) and any("hidden size 5120" in b for b in bad)
    p = planner.plan(Settings(model=str(flash_next_path), gpus=[0, 1, 2, 3], draft_model=str(drafter_path)),
                     fake_inventory())
    assert any("another architecture" in e for e in p["errors"])


def test_probes_run_in_the_background_and_feed_the_plan(model_path, tmp_path, monkeypatch):
    """Probes.run measures in a process of its own (here a fake that prints the JSON) and keeps the result per model
    and GPU count; the plan then takes its weights from the probe; a failed probe is reported and not run again."""
    import subprocess

    calls = []
    from seventy import memory

    result = {"version": memory.PROBE_VERSION, "tp": 4, "vision": 0, "base": 1 << 30, "mtp": 0, "layer": {"x": 1 << 28},
              "experts": {"x": 0}, "experts_per_rank": 0, "count": {"x": 64}}

    def fake_run(cmd, env, **kw):
        calls.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
        return subprocess.CompletedProcess(cmd, 0, "noise\n" + json.dumps(result) + "\n", "")

    monkeypatch.setattr(planner.subprocess, "run", fake_run)
    probes = planner.Probes(tmp_path)
    s = Settings(model=str(model_path), gpus=[2, 3, 0, 1])
    assert probes.status(s.model, 4) == "none"
    probes.run(s.model, 4, 2)
    for _ in range(100):
        if not probes.running:
            break
        time.sleep(0.05)
    assert probes.status(s.model, 4) == "measured" and calls[0][1] == "2" and "seventy.probe" in calls[0][0]
    p = planner.plan(s, fake_inventory(), None, probes)
    assert p["weights_source"] == "probe" and p["weights"] == (1 << 30) + 64 * (1 << 28)
    stored = json.loads((tmp_path / "probes.json").read_text())
    (tmp_path / "probes.json").write_text(json.dumps({k: {**v, "version": 1} for k, v in stored.items()}))
    assert probes.get(s.model, 4) is None and probes.status(s.model, 4) == "none"
    monkeypatch.setattr(planner.subprocess, "run",
                        lambda cmd, env, **kw: subprocess.CompletedProcess(cmd, 1, "", "CUDA out of memory\n"))
    probes.run(s.model, 2, 0)
    for _ in range(100):
        if not probes.running:
            break
        time.sleep(0.05)
    assert probes.status(s.model, 2) == "failed: CUDA out of memory"
    probes.run(s.model, 2, 0)
    assert not probes.running


def test_settings_command_has_every_engine_option():
    """The options of the Start page reach the engine command: YaRN, the activation reserve, the prefix cache
    entries, the reply limit, the expert profile and the chat template options (with thinking off and the toggle of
    earlier thinking merged in: the toggle wins over the same key in the options)."""
    s = Settings(model="/m", gpus=[0], yarn_factor=2.0, activation_reserve=1.5, cache_entries=12,
                 max_tokens_default=4096, expert_offload=0.25, expert_profile="/p.json", thinking=False,
                 preserve_thinking=False,
                 chat_template_kwargs={"reasoning_effort": "medium", "preserve_thinking": True})
    cmd = s.command()
    pairs = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
    assert pairs["--yarn-factor"] == "2" and pairs["--activation-reserve"] == "1.5"
    assert pairs["--cache-entries"] == "12" and pairs["--max-tokens-default"] == "4096"
    assert pairs["--expert-profile"] == "/p.json"
    assert json.loads(pairs["--default-chat-template-kwargs"]) == {"reasoning_effort": "medium",
                                                                   "preserve_thinking": False, "enable_thinking": False}
    plain = Settings(model="/m", gpus=[0], yarn_factor=1.0).command()
    for option in ("--yarn-factor", "--activation-reserve", "--cache-entries", "--max-tokens-default",
                   "--expert-profile"):
        assert option not in plain
    assert json.loads(plain[plain.index("--default-chat-template-kwargs") + 1]) == {"preserve_thinking": True}


@pytest.mark.model
def test_plan_follows_yarn_the_reserve_and_the_cache_entries(model_path):
    """YaRN raises the context limit, a reserve set by hand replaces the estimate (with a warning when it is below
    it), and more prefix cache entries take KV cache memory."""
    inv = fake_inventory()
    base = planner.plan(Settings(model=str(model_path), gpus=[0, 1]), inv)
    yarn = planner.plan(Settings(model=str(model_path), gpus=[0, 1], yarn_factor=2.0, max_model_len=524288), inv)
    assert base["max_model_len"] == 262144 and yarn["errors"] == [] and yarn["max_model_len"] == 524288
    assert planner.plan(Settings(model=str(model_path), gpus=[0, 1], max_model_len=524288), inv)["errors"]
    assert planner.plan(Settings(model=str(model_path), gpus=[0, 1], yarn_factor=9.0), inv)["errors"]
    low = planner.plan(Settings(model=str(model_path), gpus=[0, 1], activation_reserve=0.25), inv)
    assert low["reserve"] == 1 << 28 and low["kv_tokens"] > base["kv_tokens"]
    assert any("set by hand" in w for w in low["warnings"])
    more = planner.plan(Settings(model=str(model_path), gpus=[0, 1], cache_entries=64), inv)
    assert more["state"] > base["state"] and more["kv_tokens"] < base["kv_tokens"]


def test_recommended_models_are_found_installed(tmp_path):
    """The recommended list marks a model installed when the scan has its Hugging Face cache folder, and a GGUF
    variant when the scan has the folder that the panel's download makes for it."""
    from seventy.panel import models

    org, name = models.RECOMMENDED[0]["repo"].split("/")
    gguf = next(r for r in models.RECOMMENDED if r["variant"])
    folder = tmp_path / f"{gguf['repo'].split('/')[-1]}-{gguf['variant']}"
    folder.mkdir()
    found = [models.ModelInfo(f"/cache/models--{org}--{name}/snapshots/abc", name, "target", True, 1),
             models.ModelInfo(str(folder), folder.name, "target", False, 1, ["no"])]
    rec = {r["key"]: r for r in models.recommended(found, tmp_path)}
    assert rec[models.RECOMMENDED[0]["key"]]["installed"] and rec[models.RECOMMENDED[0]["key"]]["ok"]
    assert rec[gguf["key"]]["installed"] and not rec[gguf["key"]]["ok"]
    assert not any(r["installed"] for r in rec.values() if r["drafter"])
    assert {r["key"] for r in models.RECOMMENDED} == {"27b", "35b-a3b", "qwen4-35b-a3b", "flash-next",
                                                      "flash-next-coder"}


def test_a_folder_with_missing_weight_files_is_not_ready(tmp_path):
    from seventy.panel import models

    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert models.missing_files(tmp_path) == ["model-00002-of-00002.safetensors"]


def test_gguf_gpu_bytes_counts_the_blocks_that_stay_on_the_gpu():
    """Experts, projections (the Gated DeltaNet output projection too) and the output head as stored; norms at FP16;
    the PLE table and a block-quantized embedding table in host memory; a tied head as a GPU copy of the embedding
    table."""
    q = memory.gguf_gpu_bytes
    gpu, host = q([("blk.0.ffn_up_exps.weight", (256, 8, 4), "Q4_K"), ("blk.0.attn_qkv.weight", (256, 64), "Q8_0"),
                   ("blk.0.ssm_out.weight", (256, 64), "Q8_0"), ("blk.0.attn_norm.weight", (256,), "F32"),
                   ("token_embd.weight", (256, 100), "Q8_0"), ("output.weight", (256, 100), "Q6_K"),
                   ("per_layer_token_embd.weight", (256, 10), "Q8_0")])
    assert host == 10 * 8 * 34 + 100 * 8 * 34
    assert gpu == 32 * 144 + 64 * 8 * 34 + 64 * 8 * 34 + 2 * 256 + 100 * 210
    tied, tied_host = q([("token_embd.weight", (256, 100), "Q8_0")])
    assert (tied, tied_host) == (100 * 8 * 34, 100 * 8 * 34)


def test_expert_profile_check_takes_only_a_profile_of_the_model_or_a_new_file(moe_model_path, model_path, tmp_path):
    """The panel uses an expert profile file only after this check: a profile of the selected model, or a new file in
    a folder that can be written; not a folder, a file that is not a profile (it would stop the engine at start), a
    profile of another model (it would be replaced), or a path in a missing folder."""
    from seventy.config import load_config
    from seventy.model.moe import PROFILE_VERSION, profile_key
    from seventy.panel import models

    cfg = load_config(moe_model_path).text
    key = profile_key(cfg)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"version": PROFILE_VERSION, "key": key,
                                "counts": {"model.layers.0.mlp": [1] * cfg.num_experts}}))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"version": PROFILE_VERSION, "key": {**key, "experts": key["experts"] + 1},
                                 "counts": {}}))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    check = lambda p, m=moe_model_path: models.check_expert_profile(str(p), str(m))
    assert check(good)["ok"] and check(good)["path"] == str(good)
    assert check(tmp_path / "new.json")["ok"]
    assert not check(other)["ok"] and "another model" in check(other)["message"]
    assert not check(broken)["ok"] and not check(tmp_path)["ok"] and not check(tmp_path / "no" / "x.json")["ok"]
    assert not check("")["ok"] and not check(good, model_path)["ok"]


def test_drafter_base_from_its_card(tmp_path):
    """memory.drafter_base reads base_model from a model card's front matter (a value or the first list item);
    drafter_for_exp tells the Qwen4-Exp bases (Qwen4, Flash-Next) from the others."""
    (tmp_path / "README.md").write_text("---\nlibrary_name: sglang\nbase_model: Qwen/Qwen4-35B-A3B\n---\n# x\n")
    assert memory.drafter_base(tmp_path) == "Qwen/Qwen4-35B-A3B" and memory.drafter_for_exp("Qwen/Qwen4-35B-A3B")
    (tmp_path / "README.md").write_text("---\nbase_model:\n  - Qwen/Qwen3.6-35B-A3B\ninference: false\n---\n")
    assert memory.drafter_base(tmp_path) == "Qwen/Qwen3.6-35B-A3B"
    assert memory.drafter_for_exp("Qwen/Qwen3.6-35B-A3B") is False and memory.drafter_for_exp(None) is None
    (tmp_path / "README.md").write_text("# no front matter\n")
    assert memory.drafter_base(tmp_path) is None

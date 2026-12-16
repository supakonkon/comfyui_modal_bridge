"""Offline regression for the opt-in NAS transport."""
import base64
import hashlib
import importlib
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = types.ModuleType("_nas_transport_test_pkg")
PKG.__path__ = [str(ROOT)]
sys.modules[PKG.__name__] = PKG
nt = importlib.import_module(f"{PKG.__name__}.nas_transport")


def test_stage_hash_and_same_content_dedup(monkeypatch):
    writes = {}

    class Batch:
        def put_file(self, stream, path):
            writes[path] = stream.read()

    class Volume:
        @contextmanager
        def batch_upload(self, force=False):
            assert force is True
            yield Batch()

    monkeypatch.setattr(nt.modal_volume, "get_volume", lambda cfg: Volume())
    raw = b"identical content"
    encoded = base64.b64encode(raw).decode("ascii")
    refs = nt.stage_inputs({}, "job1", [
        {"name": "refs/a.png", "image": "data:image/png;base64," + encoded},
        {"name": "refs/b.png", "image": encoded},
    ])
    digest = hashlib.sha256(raw).hexdigest()
    path = f"_outputs/job1/_inputs/{digest}"
    assert writes == {path: raw}
    assert [x["name"] for x in refs] == ["refs/a.png", "refs/b.png"]
    assert all(x["volume_path"] == path and x["sha256"] == digest for x in refs)


def test_stage_rejects_invalid_job():
    with pytest.raises(ValueError):
        nt.stage_inputs({}, "../other", [])


class State(dict):
    def put(self, k, v, skip_if_exists=False):
        if skip_if_exists and k in self:
            return False
        self[k] = v
        return True


def setup_sdk(monkeypatch, fail=False):
    state = State()
    spawns = []

    def spawn(*args):
        spawns.append(args)
        if fail:
            raise TimeoutError("lost response")
        return types.SimpleNamespace(object_id="fc-1")

    fake = types.SimpleNamespace(
        Cls=types.SimpleNamespace(from_name=lambda *_: lambda: types.SimpleNamespace(
            run=types.SimpleNamespace(spawn=spawn))),
        Dict=types.SimpleNamespace(from_name=lambda *_: state),
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(nt, "sdk_identity", lambda cfg: None)
    return state, spawns


def test_direct_sdk_same_id_only_spawns_once(monkeypatch):
    state, spawns = setup_sdk(monkeypatch)
    args = ({"modal_app_name": "app", "cheap_gpu": "L4"}, {"1": {}},
            "job1", [], True, "cheap", {})
    assert nt.submit_sdk(*args)["gpu"] == "L4"
    assert nt.submit_sdk(*args)["duplicate"] is True
    assert len(spawns) == 1
    assert state["job1:call"] == "fc-1"
    assert state["job1"]["submit_transport"] == "sdk"


def test_direct_sdk_unknown_never_spawns_again(monkeypatch):
    state, spawns = setup_sdk(monkeypatch, fail=True)
    args = ({"modal_app_name": "app"}, {"1": {}}, "job2", [], True, "primary", {})
    for _ in range(2):
        with pytest.raises(nt.modal_client.SubmitUnknown) as exc:
            nt.submit_sdk(*args)
        assert exc.value.job_id == "job2"
    assert len(spawns) == 1
    assert state["job2:call"] == "pending"
    assert state["job2:sdk_unknown"] is True


def test_route_selection_preserves_gpu_tiers():
    cfg = {"default_gpu": "A10", "cheap_gpu": "L4", "top_gpu": "B200"}
    assert nt.select_worker(cfg, False, "cheap") == ("ComfyWorkerCPU", "CPU", "cpu")
    assert nt.select_worker(cfg, True, "cheap") == ("ComfyWorkerCheap", "L4", "cheap")
    assert nt.select_worker(cfg, True, "primary") == ("ComfyWorker", "A10", "40g")
    assert nt.select_worker(cfg, True, "top") == ("ComfyWorkerTop", "B200", "top")

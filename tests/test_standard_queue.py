"""Modal Generate in the standard ComfyUI Queue: the NAS client together with the real cloud coordinator
(INTEGRATED_RUNTIME.md; communication modes: issue #8).

Specification → behaviour
  Results            the image is returned and kept; an acknowledged result is read without contacting Modal
  Ambiguous submit   is observed, never submitted again
  Recovery           receives an existing job; never reserves, uploads or submits
  Late result        a result committed after a cancellation is still received
  Damaged result     is neither accepted nor acknowledged, so it can be received later
  Deployment         a different deployment is refused before upload and GPU start
  Coordinator locks  only a clean lock of a finished owner is reclaimed; anything uncertain stays closed
  Issue #8           a job keeps its communication mode; changing it needs no deployment and reuses uploaded assets
"""
import importlib
import json
import sys
import time
import types

import numpy as np
import pytest

from fake_modal import Account, Died, install_generation, write_models
from comfyui_modal_bridge import config, integrated_client, modal_comm
from comfyui_modal_bridge.modal_app import tensor_codec

IMAGE = np.linspace(0, 1, 8 * 8 * 3, dtype=np.float32).reshape(1, 8, 8, 3)
JOB, NEXT_JOB = "a" * 64, "b" * 64
VPNS = [types.SimpleNamespace(name=n, endpoint=f"127.0.0.1:{i}") for i, n in enumerate(("vpn-a", "vpn-b"), 1)]


def _generate(job_id=JOB):
    """What the Modal Generate node does with its resolved inputs. Always reads the current settings."""
    asset, raw = tensor_codec.identify(IMAGE, "BHWC")
    request = {
        "version": 1, "job_id": job_id, "runtime_version": "0" * 64, "gpu_tier": "cheap", "loras": [],
        "models": {"unet": "u.safetensors", "weight_dtype": "default", "clip": "c.safetensors",
                   "clip_type": "stable_diffusion", "clip_device": "default", "vae": "v.safetensors"},
        "positive": "a cat", "negative": "", "init": {"enabled": True}, "assets": {"init_image": asset},
        "snapref": {"enabled": False, "adapter": "none", "character_mode": "Character", "character_strength": 1.0,
                    "style_strength": 1.0, "fidelity": 1.0, "two_characters": False, "source_hashes": {}},
        "sampling": {"seed": 42, "steps": 8, "cfg": 4.0, "sampler": "euler", "scheduler": "simple", "denoise": 1.0,
                     "width": 512, "height": 512, "batch_size": 1}}
    return integrated_client.Client().generate(request, {asset["id"]: tensor_codec.encode_raw(asset, raw)})


@pytest.fixture
def cloud(tmp_path, monkeypatch, plugin):
    account = Account(tmp_path / "cloud", monkeypatch)
    service = account.deploy("integrated_service")
    service.ROOT, service.MODELS = service.transfer.root, service.models.root
    write_models(service.models, [("diffusion_models", "u.safetensors"), ("text_encoders", "c.safetensors"),
                                  ("vae", "v.safetensors")])
    account.while_generating = lambda request: None

    def generate(request):
        account.while_generating(request)
        return 1 - IMAGE
    install_generation(monkeypatch, generate)
    account.worker = True
    comfy = types.ModuleType("comfy")
    comfy.model_management = types.ModuleType("comfy.model_management")
    comfy.model_management.throw_exception_if_processing_interrupted = lambda: None
    comfy.model_management.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy.model_management)
    monkeypatch.setattr(modal_comm, "sdk", account.sdk)
    plugin.configure(*VPNS, gpu_tier="cheap", comfyui_tag=service.TAG)
    return account


def _names(cloud):
    return [action for action, _ in cloud.actions]


def _nas_stops_after(cloud, action):
    """The NAS loses power as soon as this request was answered."""
    def stop(name, phase):
        if (name, phase) == (action, "after"):
            cloud.on_action = lambda *a: None
            raise Died()
    cloud.on_action = stop


def test_a_result_is_returned_and_kept_and_the_job_never_runs_again(cloud):
    np.testing.assert_array_equal(_generate(), 1 - IMAGE)
    np.testing.assert_array_equal(_generate(), 1 - IMAGE)
    cloud.actions.clear()
    np.testing.assert_array_equal(integrated_client.Client.recover(JOB), 1 - IMAGE)
    assert cloud.actions == [], "an acknowledged result is read from the NAS"
    assert len(cloud.spawned) == 1


def test_a_lost_submit_answer_does_not_start_a_second_job(cloud):
    def lose_answer(action, phase):
        if (action, phase) == ("submit", "after"):
            raise modal_comm.CommError("connection", "connection reset", sent=True)
    cloud.on_action = lose_answer
    np.testing.assert_array_equal(_generate(), 1 - IMAGE)
    assert len(cloud.spawned) == 1 and _names(cloud).count("submit") == 1


def test_recovery_receives_the_existing_job_and_submits_nothing(cloud):
    cloud.worker = None                                         # the GPU job is still waiting
    _nas_stops_after(cloud, "submit")
    with pytest.raises(Died):
        _generate()
    cloud.actions.clear()
    with pytest.raises(RuntimeError, match="recovery never submits"):
        integrated_client.Client.recover(JOB)
    cloud.run_worker("fc-gpu-1")
    np.testing.assert_array_equal(integrated_client.Client.recover(JOB), 1 - IMAGE)
    assert set(_names(cloud)) == {"health", "status", "ack"} and len(cloud.spawned) == 1


def test_a_result_that_arrives_after_a_cancellation_is_still_received(cloud):
    seen = []

    def cancel_now(request):
        answer = integrated_client.Client.cancel(JOB, config.load_config())
        identity = {"job_id": JOB, "digest": cloud.services["integrated_service"].request_digest(request)}
        seen.append((answer["status"], cloud.invoke("integrated_control", "status", identity)["status"]))
    cloud.while_generating = cancel_now
    np.testing.assert_array_equal(_generate(), 1 - IMAGE)
    assert seen == [("running", "cancelled")] and cloud.cancelled == ["fc-gpu-1"]
    assert len(cloud.spawned) == 1


def test_a_damaged_result_is_not_acknowledged_and_can_be_received_later(cloud):
    transfer = cloud.services["integrated_service"].transfer
    transfer.damage = lambda data: data[:-1]
    with pytest.raises(ValueError):
        _generate()
    assert "ack" not in _names(cloud)
    transfer.damage = lambda data: data
    np.testing.assert_array_equal(integrated_client.Client.recover(JOB), 1 - IMAGE)
    assert "ack" in _names(cloud) and len(cloud.spawned) == 1


def test_a_different_deployment_is_refused_before_upload_and_gpu_start(cloud, plugin):
    plugin.configure(*VPNS, gpu_tier="cheap", comfyui_tag="v0.0.1")
    with pytest.raises(ValueError, match="redeploy"):
        _generate()
    assert cloud.services["integrated_service"].transfer.uploaded == [] and cloud.spawned == []


@pytest.mark.parametrize("left_behind, usable", [
    ("clean lock, owner finished", True), ("clean lock, owner unknown", False), ("uncertain commit", False)])
def test_only_a_clean_lock_of_a_finished_owner_is_reclaimed(cloud, monkeypatch, left_behind, usable):
    service = cloud.services["integrated_service"]
    if left_behind == "uncertain commit":
        service.transfer.fail = OSError("commit outcome unknown")
    else:
        service.locks.fail = Died()                             # the container stops before releasing the lock
    with pytest.raises((OSError, Died)):
        _generate()
    owner = next(reversed(cloud.calls))
    if left_behind == "clean lock, owner unknown":
        cloud.calls[owner] = "pending"
    clock = iter(range(0, 10_000, 10))
    monkeypatch.setattr(service, "time", types.SimpleNamespace(
        time=time.time, monotonic=lambda: next(clock), sleep=lambda s: None))
    if usable:
        np.testing.assert_array_equal(_generate(), 1 - IMAGE)
    else:
        with pytest.raises(RuntimeError, match="busy"):
            _generate()
        assert cloud.spawned == []


def test_a_queue_job_keeps_its_communication_mode_and_the_next_one_uses_the_new_mode(cloud, plugin):
    cloud.worker = None
    _nas_stops_after(cloud, "submit")
    with pytest.raises(Died):
        _generate()

    async def cancel(http):
        assert (await http.post("config", communication_profile="vpn-b")).status == 200
        importlib.reload(modal_comm.jobs)                       # the restarted ComfyUI has only the files
        assert (await http.post("cancel", job_id=JOB)).status == 200
    plugin.run(cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        _generate()
    assert {vpn for _, vpn in cloud.actions} == {"vpn-a"}
    cloud.actions.clear()
    cloud.worker = True
    _generate(NEXT_JOB)
    assert {vpn for _, vpn in cloud.actions} == {"vpn-b"}


def test_changing_the_mode_needs_no_deployment_and_reuses_uploaded_assets(cloud, plugin):
    _generate()
    saved = json.loads(plugin.config_file.read_text(encoding="utf-8"))
    config.save_config({**saved, "communication_profile": "vpn-b"})
    np.testing.assert_array_equal(_generate(NEXT_JOB), 1 - IMAGE)
    assert cloud.actions[-1][1] == "vpn-b"
    assert len(cloud.services["integrated_service"].transfer.uploaded) == 1

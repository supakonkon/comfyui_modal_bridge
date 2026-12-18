"""CPU-only integration checks, no Modal calls or real model execution."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
import importlib
import types
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modal_app"))
from generation_contract import request_digest, validate, runtime_identity  # noqa: E402
from tensor_codec import encode, decode  # noqa: E402
from integrated_control import Coordinator, Busy, LOCK  # noqa: E402


class Volume:
    def commit(self):
        pass

    def reload(self):
        pass


class Dict(dict):
    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


def request(asset=None):
    return dict(version=1, job_id="a"*64, runtime_version="b"*64, gpu_tier="cheap",
                models=dict(unet="test.safetensors", weight_dtype="default",
                            clip="test.safetensors", clip_type="stable_diffusion",
                            clip_device="default", vae="test.safetensors"),
                loras=[], positive="test", negative="",
                snapref=dict(enabled=False, adapter="none", character_mode="Character",
                             character_strength=1.0, style_strength=1.0,
                             fidelity=1.0, two_characters=False, source_hashes={}),
                init={"enabled": asset is not None},
                sampling=dict(seed=42, steps=8, cfg=4.0, sampler="euler",
                              scheduler="simple", denoise=1.0, width=512,
                              height=512, batch_size=1),
                assets={} if asset is None else {"init_image": asset})


class IntegratedTest(unittest.TestCase):
    def test_codec(self):
        x = np.random.default_rng(1).random((1, 32, 32, 3), dtype=np.float32)
        a, raw = encode(x, "BHWC", "raw")
        b, packed = encode(x, "BHWC", "deflate")
        self.assertEqual(a["asset"], b["asset"])
        self.assertEqual(decode(a, raw).tobytes(), x.tobytes())
        self.assertEqual(decode(b, packed).tobytes(), x.tobytes())
        with self.assertRaises(ValueError):
            decode(b, packed + b"bad")

    def test_contract(self):
        r = request()
        validate(r)
        different = copy.deepcopy(r)
        different["sampling"]["seed"] += 1
        self.assertNotEqual(request_digest(r), request_digest(different))
        different["models"]["unet"] = "../test.safetensors"
        with self.assertRaises(ValueError):
            validate(different)

    def test_init_repeat_is_independent_of_empty_latent_batch(self):
        manifest, _ = encode(np.zeros((1, 16, 16, 3), dtype=np.float32), "BHWC")
        r = request(manifest["asset"])
        r["sampling"]["batch_size"] = 2
        old_digest = request_digest(r)
        r["init"]["repeat"] = 4
        self.assertNotEqual(request_digest(r), old_digest)
        self.assertEqual(r["sampling"]["batch_size"], 2)
        r["init"]["repeat"] = 0
        with self.assertRaises(ValueError):
            validate(r)
        disabled = request()
        disabled["init"]["repeat"] = 4
        with self.assertRaises(ValueError):
            validate(disabled)

    def test_job_and_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock = Dict()
            a = Coordinator(root, Volume(), lock, owner="a")
            b = Coordinator(root, Volume(), lock, owner="b")
            manifest, blob = encode(np.zeros((1,16,16,3), dtype=np.float32), "BHWC")
            r = request(manifest["asset"])
            jid, dg, aid = r["job_id"], request_digest(r), manifest["asset"]["id"]
            self.assertTrue(a.reserve(r)["new"])
            self.assertFalse(b.reserve(r)["new"])
            self.assertEqual(b.missing(jid, dg)["missing"], [aid])
            with a.transaction():
                with self.assertRaises(Busy):
                    b.status(jid, dg)
            stage = root / "_staging" / ("c"*64)
            stage.mkdir(parents=True)
            (stage / "data").write_bytes(blob)
            self.assertTrue(a.publish(jid, dg, "c"*64, manifest)["published"])
            self.assertEqual(a.gc(max_entries=0), [])
            self.assertEqual(a.prepare(jid, dg)["status"], "prepared")
            self.assertTrue(a.begin_spawn(jid, dg))
            self.assertFalse(b.begin_spawn(jid, dg))
            self.assertEqual(b.observe_spawn(jid, dg)["status"], "unknown")
            self.assertTrue(b.begin_compute(jid, dg, "fc-test"))
            self.assertFalse(a.begin_compute(jid, dg, "fc-test"))
            self.assertEqual(a.gc(max_entries=0), [])
            self.assertTrue(b.finish(jid, dg, "fc-test", "completed", {"mock": True}))
            self.assertEqual(a.gc(max_entries=0), [aid])
            self.assertTrue(a.acknowledge(jid, dg))
            self.assertFalse(b.reserve(r)["new"])
            self.assertFalse(b.begin_spawn(jid, dg))
            conflict = copy.deepcopy(r)
            conflict["sampling"]["seed"] = 43
            self.assertIn("error", b.reserve(conflict))
            self.assertNotIn(LOCK, lock)

    def test_clean_lock_recovery_requires_terminal_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = Dict()
            c = Coordinator(temp, Volume(), lock, owner="recovery")
            old = dict(nonce="1"*32, owner="previous", at=1, phase="clean")
            lock[LOCK] = old
            self.assertFalse(c.recover_clean_lock(lambda owner: False))
            self.assertEqual(lock[LOCK], old)
            self.assertTrue(c.recover_clean_lock(lambda owner: owner == "previous"))
            self.assertNotIn(LOCK, lock)
            self.assertTrue(c.reserve(request())["new"])

    def test_dirty_lock_survives_even_terminal_owner(self):
        class FailedCommit(Volume):
            def commit(self):
                raise OSError("commit outcome unknown")
        with tempfile.TemporaryDirectory() as temp:
            lock = Dict()
            c = Coordinator(temp, FailedCommit(), lock, owner="writer")
            with self.assertRaises(OSError):
                c.reserve(request())
            self.assertEqual(lock[LOCK]["phase"], "dirty")
            recovery = Coordinator(temp, Volume(), lock, owner="recovery")
            self.assertFalse(recovery.recover_clean_lock(lambda owner: True))
            with self.assertRaises(Busy):
                recovery.reserve(request())

    def test_recovery_claim_prevents_delete_of_new_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = Dict()
            old = dict(nonce="1"*32, owner="previous", at=1, phase="clean")
            lock[LOCK] = old
            first = Coordinator(temp, Volume(), lock, owner="one")
            second = Coordinator(temp, Volume(), lock, owner="two")
            def delayed_evidence(owner):
                self.assertTrue(first.recover_clean_lock(lambda who: True))
                # The other caller started a new transaction after recovery.
                lock[LOCK] = dict(nonce="2"*32, owner="new", at=2, phase="clean")
                return True
            self.assertFalse(second.recover_clean_lock(delayed_evidence))
            self.assertEqual(lock[LOCK]["owner"], "new")

    def test_invalid_journal_refuses_clean_lock_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = Dict()
            c = Coordinator(temp, Volume(), lock, owner="recovery")
            c.journal.parent.mkdir()
            c.journal.write_text('{"version":1,"jobs":[],"assets":{}}')
            lock[LOCK] = dict(nonce="1"*32, owner="previous", at=1, phase="clean")
            with self.assertRaises(RuntimeError):
                c.recover_clean_lock(lambda owner: True)
            self.assertIn(LOCK, lock)

    def test_result_gc_keeps_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = Coordinator(root, Volume(), Dict())
            r = request()
            jid, dg = r["job_id"], request_digest(r)
            c.reserve(r)
            c.prepare(jid, dg)
            c.begin_spawn(jid, dg)
            c.begin_compute(jid, dg, "fc-test")
            c.finish(jid, dg, "fc-test", "completed", {"mock": True})
            folder = root / "_integrated_outputs" / jid
            folder.mkdir(parents=True)
            (folder / "data").write_bytes(b"image")
            with patch("integrated_control.time.time", return_value=10**10):
                c.gc(max_entries=0)
                self.assertTrue(folder.is_dir())
            c.acknowledge(jid, dg)
            with patch("integrated_control.time.time", return_value=10**10):
                c.gc(max_entries=0)
            self.assertFalse(folder.exists())
            self.assertEqual(c.status(jid, dg)["status"], "received")
            self.assertFalse(c.reserve(r)["new"])
            self.assertFalse(c.begin_spawn(jid, dg))

    def test_cancel_before_spawn(self):
        with tempfile.TemporaryDirectory() as temp:
            c = Coordinator(Path(temp), Volume(), Dict())
            r = request()
            jid, dg = r["job_id"], request_digest(r)
            c.reserve(r)
            c.prepare(jid, dg)
            self.assertEqual(c.request_cancel(jid, dg)["status"], "cancelled")
            self.assertFalse(c.begin_spawn(jid, dg))


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Load the NAS modules as a package without importing ComfyUI or its
        # global routes/config initialization.
        pkg_name = "_integrated_nas_test"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
        sys.modules[pkg_name] = pkg
        self.addCleanup(self._cleanup_modules, pkg_name)
        self.client = importlib.import_module(pkg_name + ".integrated_client")
        self.cache = self.client.LocalCache(self.root / "integrated")
        self.cfg = patch.object(self.client.config, "_config_path", return_value=self.root / "config.json")
        self.cfg.start()
        self.addCleanup(self.cfg.stop)
        self.r = request()
        self.jid = self.r["job_id"]
        self.dg = request_digest(self.r)
        self.remote = {"app": "mock", "workspace": "mock", "volume": "mock"}
        self.cache.reserve(self.r, {}, remote=self.remote)
        self.arr = np.zeros((1, 8, 8, 3), dtype=np.float32)
        self.manifest, self.blob = encode(self.arr, "BHWC")

    def _cleanup_modules(self, name):
        for k in list(sys.modules):
            if k == name or k.startswith(name + "."):
                del sys.modules[k]

    def test_setup_health_checks_deployed_code_and_tiers_without_spawn(self):
        cfg = dict(modal_app_name="mock", modal_volume_name="models",
                   cheap_gpu="L4", default_gpu="A100", top_gpu="H100",
                   gpu_tier="cheap", disable_dynamic_vram=False,
                   scaledown_window=12, worker_timeout_sec=1200, comfyui_tag="v0.48.2")
        health = dict(app_name="mock", code_id=self.client._code_id(), tag=cfg["comfyui_tag"],
                      tiers={"cheap": "L4", "primary": "A100", "top": "H100"},
                      model_volume="models", transfer_volume="models-transfer",
                      disable_dynamic_vram=False, scaledown_window=12, worker_timeout_sec=1200)
        health["runtime_id"] = runtime_identity(health)
        self.assertEqual(self.client.expected_runtime(cfg), health)
        self.assertEqual(self.client.expected_runtime(dict(cfg, gpu_tier="top")), health)
        self.assertNotEqual(self.client.expected_runtime(dict(cfg, modal_volume_name="other"))["runtime_id"],
                            health["runtime_id"])
        calls = []
        def remote(action, payload):
            calls.append((action, payload))
            return health
        def from_name(app, name):
            self.assertEqual((app, name), ("mock", "integrated_control"))
            return types.SimpleNamespace(remote=remote)
        sdk = types.SimpleNamespace(Function=types.SimpleNamespace(from_name=from_name))
        self.assertEqual(self.client.check_integrated_runtime(cfg, sdk), health)
        self.assertEqual(calls, [("health", {})])
        self.client.verify_runtime_health(dict(cfg, gpu_tier="top"), health)
        with self.assertRaisesRegex(RuntimeError, "GPU setting changed"):
            self.client.verify_runtime_health(dict(cfg, top_gpu="B200"), health)
        with self.assertRaisesRegex(RuntimeError, "runtime differs"):
            self.client.verify_runtime_health(cfg, dict(health, code_id="0"*64))
        with self.assertRaisesRegex(RuntimeError, "Volume mismatch"):
            self.client.verify_runtime_health(cfg, dict(health, transfer_volume="unrelated"))
        with self.assertRaisesRegex(RuntimeError, "identity inconsistent"):
            self.client.verify_runtime_health(cfg, dict(health, runtime_id="0"*64))

    def test_normal_client_defers_runtime_check_to_reserve(self):
        cfg = dict(modal_app_name="mock", modal_volume_name="models",
                   cheap_gpu="L4", default_gpu="A100", top_gpu="H100",
                   gpu_tier="cheap", comfyui_tag="v0.48.2")
        calls = []
        def remote(action, payload):
            calls.append((action, payload))
            return {"status": "preparing"}
        def from_name(app, name):
            self.assertEqual((app, name), ("mock", "integrated_control"))
            return types.SimpleNamespace(remote=remote)
        def volume(name, create_if_missing):
            self.assertEqual(name, "models-transfer")
            self.assertFalse(create_if_missing)
            return object()
        sdk = types.SimpleNamespace(Function=types.SimpleNamespace(from_name=from_name),
                                    Volume=types.SimpleNamespace(from_name=volume))
        with patch.dict(sys.modules, {"modal": sdk}):
            client = self.client.Client(cfg)
            self.assertEqual(calls, [])
            r = request()
            r["runtime_version"] = client.health["runtime_id"]
            client.call("reserve", request=r)
            self.assertEqual(calls, [("reserve", {"request": r})])

    def test_local_receipt_does_not_construct_modal_client(self):
        self.cache.save_result(self.jid, self.dg, self.manifest, self.blob)
        self.cache.status(self.jid, self.dg, "received")
        with patch.object(self.client.Client, "__init__", side_effect=AssertionError("cloud call")):
            got = self.client.Client.recover(self.jid)
        self.assertEqual(got.tobytes(), self.arr.tobytes())

    def test_remote_recovery_never_submits(self):
        test = self
        calls = []
        class FakeClient(self.client.Client):
            def __init__(self, recovery=False):
                test.assertTrue(recovery)
                self.cache = test.cache
                self.remote_identity = test.remote
                self.volume = types.SimpleNamespace(read_file=lambda path: iter([test.blob]))
            def call(self, action, identity=None, **kwargs):
                calls.append(action)
                test.assertEqual(identity, {"job_id": test.jid, "digest": test.dg})
                if action == "status":
                    return {"status": "completed", "result": {
                        "job_id": test.jid, "request_digest": test.dg,
                        "manifest": test.manifest}}
                if action == "ack":
                    return True
                raise AssertionError("Unexpected cloud action: " + action)
        got = FakeClient.recover(self.jid)
        self.assertEqual(calls, ["status", "ack"])
        self.assertEqual(got.tobytes(), self.arr.tobytes())
        self.assertEqual(self.cache.lookup(self.jid)["status"], "received")

    def test_unknown_recovery_is_observation_only(self):
        test = self
        calls = []
        class FakeClient(self.client.Client):
            def __init__(self, recovery=False):
                self.cache = test.cache
                self.remote_identity = test.remote
            def call(self, action, identity=None, **kwargs):
                calls.append(action)
                if action != "status":
                    raise AssertionError("Unexpected cloud action: " + action)
                return {"status": "unknown"}
        with self.assertRaisesRegex(RuntimeError, "recovery never submits GPU work"):
            FakeClient.recover(self.jid)
        self.assertEqual(calls, ["status"])


if __name__ == "__main__":
    unittest.main()

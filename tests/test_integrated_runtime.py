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
from generation_contract import request_digest, validate  # noqa: E402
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

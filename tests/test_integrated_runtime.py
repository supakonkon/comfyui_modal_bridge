"""CPU-only integration checks, no Modal calls or real model execution."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modal_app"))
from generation_contract import request_digest, validate
from tensor_codec import encode, decode
from integrated_control import Coordinator, Busy, LOCK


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

    def test_cancel_before_spawn(self):
        with tempfile.TemporaryDirectory() as temp:
            c = Coordinator(Path(temp), Volume(), Dict())
            r = request()
            jid, dg = r["job_id"], request_digest(r)
            c.reserve(r)
            c.prepare(jid, dg)
            self.assertEqual(c.request_cancel(jid, dg)["status"], "cancelled")
            self.assertFalse(c.begin_spawn(jid, dg))


if __name__ == "__main__":
    unittest.main()

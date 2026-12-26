"""CPU-only integration checks, no Modal calls or real model execution."""
import ast
import base64
import contextlib
import copy
from dataclasses import dataclass
import hashlib
import json
import asyncio
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import importlib
import types
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modal_app"))
from generation_contract import request_digest, validate, runtime_identity, cycle_seeds, style_rows, required_models  # noqa: E402
from tensor_codec import encode, decode  # noqa: E402
from integrated_control import Coordinator, Busy, LOCK  # noqa: E402
from gpu_runtime import ProgressPublisher, sample_latent, StyleBatchRules, apply_style_batch  # noqa: E402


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
    def test_native_sampling_calls_actual_callback_and_preserves_latent_contract(self):
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        utils = comfy.utils = types.ModuleType("comfy.utils")
        sample = comfy.sample = types.ModuleType("comfy.sample")
        utils.PROGRESS_BAR_ENABLED = True
        observed, noise_args, sample_args = [], [], []
        sample.fix_empty_latent_channels = lambda m, x, spatial, temporal: x
        def noise(image, seed, batch):
            noise_args.append((image, seed, batch))
            return "noise"
        sample.prepare_noise = noise
        def sampling(*args, **kwargs):
            sample_args.append((args, kwargs))
            kwargs["callback"](0, None, None, 7)
            kwargs["callback"](6, None, None, 7)
            return "result"
        sample.sample = sampling
        latent = {"samples": "input", "batch_index": [0], "noise_mask": "mask",
                  "downscale_ratio_spacial": 8, "other": 42}
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.utils": utils,
                                      "comfy.sample": sample}):
            result = sample_latent("model", request()["sampling"], "positive", "negative",
                                   latent, lambda step, total: observed.append((step, total)))
        self.assertEqual(observed, [(1, 7), (7, 7)])
        self.assertEqual(noise_args, [("input", 42, [0])])
        self.assertEqual(sample_args[0][1]["noise_mask"], "mask")
        self.assertEqual(sample_args[0][1]["seed"], 42)
        self.assertEqual(result, {"samples": "result", "batch_index": [0],
                                  "noise_mask": "mask", "other": 42})
        self.assertEqual(latent["samples"], "input")

    def test_style_batch_wire_contract_preserves_order_and_seed_cycles(self):
        r = request()
        r["sampling"]["batch_size"] = 4
        r["snapref"].update(enabled=True, adapter="SnapRef.safetensors",
                            source_hashes={k: "c"*64 for k in (
                                "__init__.py", "adapter_info.py", "mix.py", "mix_attention.py",
                                "mix_rules.py", "simple.py")})
        slots = ["style_preset_3", "style_preset_1", "style_preset_2"]
        for i in range(1, 4):
            r["assets"][f"style_batch_{i}"] = dict(id=str(i)*64, dtype="float32", shape=[1,8,8,3], layout="BHWC")
        styles = [dict(slot=slot, refs=[f"style_batch_{i}"]) for i, slot in enumerate(slots, 1)]
        r["style_batch"] = dict(styles=styles, cycle_seeds=cycle_seeds(42, 4, 3), warning="")
        self.assertEqual(validate(r), r)
        self.assertEqual(style_rows(r["style_batch"], 4), [*slots, slots[0]])
        self.assertEqual(r["style_batch"]["cycle_seeds"][0], 42)
        self.assertNotEqual(r["style_batch"]["cycle_seeds"][1], 42)
        self.assertIn(("loras", "SnapRef.safetensors"), required_models(r))
        different = copy.deepcopy(r)
        different["style_batch"]["styles"].reverse()
        self.assertNotEqual(request_digest(r), request_digest(different))
        bad = copy.deepcopy(r)
        bad["style_batch"]["cycle_seeds"] = [42, 42]
        with self.assertRaises(ValueError):
            validate(bad)
        bad = copy.deepcopy(r)
        bad["assets"]["style_batch_4"] = bad["assets"]["style_batch_1"]
        with self.assertRaises(ValueError):
            validate(bad)

    def test_style_mix_routes_exact_rows_in_each_cfg_chunk(self):
        rules = StyleBatchRules(types.SimpleNamespace(), [0, 1], [[2], [3, 4], [5]], 4)
        weights = [1.0]*6
        def read_map(flags, negative=0.0, off=False):
            return {row: [i for i, _ in groups] for rows, groups in
                    rules.row_classes(weights, flags, 4, negative, off) for row in rows}
        expected = {0:[0,1,2], 1:[0,1,3,4], 2:[0,1,5], 3:[0,1,2]}
        self.assertEqual(read_map([0]), expected)
        self.assertEqual(read_map([1,0]), {**{i:[] for i in range(4)}, **{i+4:v for i,v in expected.items()}})
        self.assertEqual(read_map([0,1], negative=.5), {**expected, **{i+4:v for i,v in expected.items()}})
        self.assertEqual(read_map([0,1], off=True), {i:[] for i in range(8)})
        with self.assertRaises(RuntimeError):
            rules.row_classes(weights, [0], 2)

    def test_style_engine_is_created_with_private_rules_and_unmodified_upstream(self):
        core = types.ModuleType("_style_test_snapref")
        mix = types.ModuleType("_style_test_snapref.mix")
        refs = {k:np.zeros((1,8,8,3),dtype=np.float32) for k in ("character","style_batch_1","style_batch_2")}
        original_rules = types.SimpleNamespace(row_classes=lambda *args: None)
        attention = object()
        calls = []
        def factory(c, rules, attn):
            calls.append((c, rules, attn))
            def engine(model, clip, vae, adapter, pictures, fidelity, two_characters=False):
                self.assertEqual(len(pictures), 3)
                self.assertEqual([mode for _,mode,_ in pictures], ["char","style","style"])
                self.assertTrue(two_characters)
                return "patched-model"
            return engine
        mix.make_engine = factory
        mix.CHARACTER_MODES = {"Character": "char"}
        core._mix, core._mix_rules, core._mix_attention = mix, original_rules, attention
        cls = type("SnapRefMixSockets", (), {"__module__": mix.__name__})
        snap = request()["snapref"]
        snap.update(adapter="test", two_characters=True)
        style_batch = {"styles":[{"slot":"style_preset_1","refs":["style_batch_1"]},
                                 {"slot":"style_preset_2","refs":["style_batch_2"]}]}
        with patch.dict(sys.modules, {core.__name__:core, mix.__name__:mix}):
            result = apply_style_batch("model","clip","vae",cls,snap,{"batch_size":4},style_batch,refs.get)
        self.assertEqual(result, "patched-model")
        self.assertIs(calls[0][0], core)
        self.assertIs(calls[0][2], attention)
        self.assertIs(core._mix_rules, original_rules)
        self.assertIsNot(calls[0][1], original_rules)

    def test_one_sampler_call_with_new_noise_only_after_style_wrap(self):
        class Tensor:
            def __init__(self, a):
                self.a = np.array(a)
                self.shape, self.ndim = self.a.shape, self.a.ndim
            def __getitem__(self, key):
                return Tensor(self.a[key])
            def repeat(self, reps):
                return Tensor(np.tile(self.a, reps))
        calls, noises = [], []
        torch = types.ModuleType("torch")
        torch.cat = lambda xs, dim=0: Tensor(np.concatenate([x.a for x in xs], axis=dim))
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy.sample = types.ModuleType("comfy.sample")
        comfy.utils = types.ModuleType("comfy.utils")
        comfy.utils.PROGRESS_BAR_ENABLED = True
        comfy.sample.fix_empty_latent_channels = lambda m, x, spatial, temporal: x
        def noise(x, seed, indices):
            noises.append(seed)
            return Tensor(np.full(x.shape, len(noises)))
        comfy.sample.prepare_noise = noise
        def sampling(*args, **kwargs):
            calls.append(args)
            return args[1]
        comfy.sample.sample = sampling
        s = request()["sampling"]
        s["batch_size"] = 4
        plan = dict(styles=[{}, {}, {}], cycle_seeds=cycle_seeds(42,4,3))
        with patch.dict(sys.modules, {"comfy":comfy,"comfy.sample":comfy.sample,"comfy.utils":comfy.utils,"torch":torch}):
            result = sample_latent("model",s,"pos","neg",{"samples":Tensor(np.zeros((4,2)))},style_batch=plan)
        self.assertEqual(len(calls),1)
        self.assertEqual(noises,plan["cycle_seeds"])
        np.testing.assert_array_equal(result["samples"].a, [[1,1],[1,1],[1,1],[2,2]])

    def test_telemetry_deadline_failure_and_backoff_keep_generation_independent(self):
        writes = []
        async def write(update):
            writes.append(update)
            if update["step"] == 2:
                await asyncio.sleep(60)
        publisher = ProgressPublisher(write, timeout=0.01)
        publisher.publish({"step": 1})
        publisher.publish({"step": 2})
        publisher.publish({"step": 3})
        self.assertEqual(writes, [{"step": 1}, {"step": 2}])
        self.assertEqual(publisher.stats()["writes_ok"], 1)
        self.assertEqual(publisher.stats()["writes_failed"], 1)
        self.assertEqual(publisher.stats()["writes_skipped"], 1)

    def test_snapref_worker_publishes_observed_steps_to_same_job_key_read_by_status(self):
        # Exercise the real service functions (without importing Modal, starting
        # containers or loading models). A fake Dict retains the actual keys.
        # With the old late-bound 'key', SnapRef loading redirects every write
        # from the worker's job key to the shared SnapRef digest.
        import re
        import time
        source = Path(__file__).resolve().parents[1] / "modal_app" / "integrated_service.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        wanted = {"_progress_key", "_run", "integrated_control"}
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        self.assertEqual({n.name for n in functions}, wanted)
        for fn in functions:
            fn.decorator_list = []
        r = request()
        hashes = {name: "c" * 64 for name in
                  ("__init__.py", "adapter_info.py", "mix.py", "mix_attention.py", "mix_rules.py", "simple.py")}
        r["assets"]["character"] = {"id": "d" * 64, "dtype": "float32", "shape": [1, 64, 64, 3],
                                    "layout": "BHWC"}
        r["snapref"]["source_hashes"] = hashes
        r["snapref"]["enabled"] = True
        r["snapref"]["adapter"] = "SnapRef.safetensors"
        jid, dg, cid = r["job_id"], request_digest(r), "fc-test"
        store = {}
        writes = []

        async def put(key, update):
            writes.append(key)
            store[key] = update
            return True

        class Pending:
            def get(self, timeout=0):
                raise TimeoutError()

        fake_modal = types.SimpleNamespace(
            current_function_call_id=lambda: cid,
            FunctionCall=types.SimpleNamespace(from_id=lambda _: Pending()),
            exception=types.SimpleNamespace(
                FunctionTimeoutError=type("FunctionTimeoutError", (Exception,), {}),
                TimeoutError=TimeoutError, InputCancellation=type("InputCancellation", (Exception,), {})))
        fake_gpu = types.ModuleType("gpu_runtime")
        fake_gpu.ProgressPublisher = ProgressPublisher
        fake_gpu.bootstrap = lambda *a: "nodes"
        fake_gpu.load_snapref = lambda *a: "snapref class"
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(get_device_name=lambda: "NVIDIA L4")
        fake_paths = types.ModuleType("folder_paths")
        fake_paths.add_model_folder_path = lambda *a, **kw: None
        def status(job, digest):
            self.assertEqual((job, digest), (jid, dg))
            return dict(status="running", call_id=cid)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def make_source_dir(**kwargs):
                path = root / "snapref"
                path.mkdir(exist_ok=True)
                return str(path)
            env = dict(time=time, json=json, re=re, Path=Path, modal=fake_modal, request_digest=request_digest,
                       digest=lambda _: "snapref-source-digest", RUNTIME_ID=r["runtime_version"], TAG="test",
                       _NODES=None, _SNAPREF={}, DISABLE_DYNAMIC=False, MODELS=root, ROOT=root, transfer=Volume(),
                       models=Volume(), _control=lambda *a: True, _coord=lambda: types.SimpleNamespace(status=status),
                       _locked=lambda fn, *a: fn(*a), _recover_result=lambda c, jid, dg, job: job,
                       _snapref_source=lambda _: {"mix.py": b"source"}, _result_path=lambda _: root / "result",
                       tempfile=types.SimpleNamespace(mkdtemp=make_source_dir),
                       progress_store=types.SimpleNamespace(put=types.SimpleNamespace(aio=put), get=store.get))
            # 执行的是本仓库 integrated_service.py 里挑出来的函数(import 它需要真的 modal),没有外部输入
            exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), env)  # noqa: S102
            job_key = env["_progress_key"](jid, dg, cid)
            identity = dict(job_id=jid, digest=dg)
            observed = []
            def generate(nodes, req, read_asset, snap_class, progress, sampling_progress):
                self.assertEqual(snap_class, "snapref class")
                self.assertEqual(nodes, "nodes")
                progress("unet")
                self.assertNotIn("step", env["integrated_control"]("status", identity).get("progress", {}))
                progress("sampling")
                sampling_progress(1, 8)
                observed.append(env["integrated_control"]("status", identity)["progress"]["step"])
                sampling_progress(8, 8)
                observed.append(env["integrated_control"]("status", identity)["progress"]["step"])
                progress("decode")
                return {"asset": {"shape": [1, 64, 64, 3]}}, b"data", {}
            fake_gpu.generate = generate
            with patch.dict(sys.modules, {"gpu_runtime": fake_gpu, "torch": fake_torch, "folder_paths": fake_paths}):
                result = env["_run"](r)
            self.assertTrue(result["completed"])
            self.assertEqual(observed, [1, 8])
            self.assertEqual(writes, [job_key, job_key])
            self.assertEqual(set(store), {job_key})
            self.assertEqual(store[job_key]["total"], 8)
            self.assertEqual(store[job_key]["step"], 8)
            self.assertEqual(set(env["_SNAPREF"]), {"snapref-source-digest"})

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
            self.assertEqual(a.reserve(r)["missing"], [aid])
            self.assertFalse(b.reserve(r)["new"])
            self.assertEqual(b.reserve(r)["missing"], [aid])
            with a.transaction():
                with self.assertRaises(Busy):
                    b.status(jid, dg)
            stage = root / "_staging" / ("c"*64)
            stage.mkdir(parents=True)
            (stage / "data").write_bytes(blob)
            self.assertEqual(a.gc(max_entries=0), [])
            self.assertEqual(a.prepare(jid, dg, staged=[{"upload_id": "c"*64, "manifest": manifest}])["status"], "prepared")
            self.assertFalse(stage.exists())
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

    def test_cache_reuse_and_corruption_repair_before_gpu_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = Coordinator(root, Volume(), Dict())
            manifest, blob = encode(np.zeros((1, 16, 16, 3), dtype=np.float32), "BHWC")
            aid = manifest["asset"]["id"]
            r = request(manifest["asset"])
            def stage(upload):
                path = root / "_staging" / upload
                path.mkdir(parents=True)
                (path / "data").write_bytes(blob)
                return {"upload_id": upload, "manifest": manifest}
            dg = request_digest(r)
            self.assertEqual(c.reserve(r)["missing"], [aid])
            self.assertEqual(c.prepare(r["job_id"], dg, staged=[stage("c"*64)])["status"], "prepared")
            r["job_id"] = "d"*64
            dg = request_digest(r)
            self.assertEqual(c.reserve(r)["missing"], [])
            self.assertEqual(c.prepare(r["job_id"], dg, staged=[])["status"], "prepared")
            path = c.asset_path(aid) / "data"
            path.write_bytes(bytes([blob[0] ^ 1]) + blob[1:])
            r["job_id"] = "e"*64
            dg = request_digest(r)
            self.assertEqual(c.reserve(r)["missing"], [aid])
            self.assertFalse(c.begin_spawn(r["job_id"], dg))
            self.assertEqual(c.prepare(r["job_id"], dg, staged=[stage("f"*64)])["status"], "prepared")
            self.assertEqual(path.read_bytes(), blob)
            self.assertTrue(c.begin_spawn(r["job_id"], dg))

    def test_full_batch_is_validated_before_publishing_any_asset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = Coordinator(root, Volume(), Dict())
            image, image_blob = encode(np.zeros((1, 16, 16, 3), dtype=np.float32), "BHWC")
            mask, mask_blob = encode(np.zeros((1, 16, 16), dtype=np.float32), "BHW")
            r = request(image["asset"])
            r["assets"]["init_mask"] = mask["asset"]
            jid, dg = r["job_id"], request_digest(r)
            c.reserve(r)
            staged = []
            for upload, manifest, blob in (("c"*64, image, image_blob), ("d"*64, mask, mask_blob + b"bad")):
                path = root / "_staging" / upload
                path.mkdir(parents=True)
                (path / "data").write_bytes(blob)
                staged.append({"upload_id": upload, "manifest": manifest})
            self.assertIn("error", c.prepare(jid, dg, staged=staged))
            self.assertFalse(c.asset_path(image["asset"]["id"]).exists())
            self.assertEqual(c.status(jid, dg)["status"], "preparing")
            self.assertFalse(c.begin_spawn(jid, dg))
            (root / "_staging" / ("d"*64) / "data").write_bytes(mask_blob)
            self.assertEqual(c.prepare(jid, dg, staged=staged)["status"], "prepared")
            self.assertTrue(c.begin_spawn(jid, dg))

    def test_terminal_status_does_not_discard_late_committed_result(self):
        with tempfile.TemporaryDirectory() as temp:
            c = Coordinator(temp, Volume(), Dict())
            r = request()
            jid, dg = r["job_id"], request_digest(r)
            c.reserve(r)
            c.prepare(jid, dg)
            c.begin_spawn(jid, dg)
            c.begin_compute(jid, dg, "fc-original")
            self.assertTrue(c.reconcile_terminal(jid, dg, "fc-original", "cancelled"))
            self.assertFalse(c.finish(jid, dg, "fc-other", "completed", {"mock": True}))
            self.assertTrue(c.finish(jid, dg, "fc-original", "completed", {"mock": True}))
            self.assertEqual(c.status(jid, dg)["status"], "completed")
            self.assertFalse(c.begin_spawn(jid, dg))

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

    def test_nas_reuses_encoded_tensor_and_repairs_corrupt_cache_without_recounting_job(self):
        class Tensor:
            def detach(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return np.zeros((1, 16, 16, 3), dtype=np.float32)
        values = {"init_image": Tensor(), "character": Tensor()}
        assets, encoded, refresh = self.client.encode_inputs(values, self.cache)
        aid = assets["init_image"]["id"]
        self.assertEqual(assets["character"], assets["init_image"])
        self.assertEqual(refresh, {aid})
        r = request(assets["init_image"])
        r["job_id"] = "e"*64
        self.cache.reserve(r, encoded, remote=self.remote, refresh_ids=refresh)
        with patch.object(self.client, "encode_raw", side_effect=AssertionError("recompression on hit")):
            _, reused, refresh = self.client.encode_inputs(values, self.cache)
        self.assertEqual(reused, encoded)
        self.assertEqual(refresh, set())
        with self.cache.transaction() as db:
            db.execute("UPDATE assets SET data=? WHERE id=?", (b"corrupt", aid))
        _, repaired, refresh = self.client.encode_inputs(values, self.cache)
        self.assertEqual(refresh, {aid})
        self.cache.reserve(r, repaired, remote=self.remote, refresh_ids=refresh)
        self.assertEqual(self.cache.cached_asset(assets["init_image"]), encoded[aid])
        with self.cache.transaction() as db:
            self.assertEqual(db.execute("SELECT frequency FROM assets WHERE id=?", (aid,)).fetchone()[0], 1.0)

    def test_fixed_style_switch_queue_lowering_preserves_canvas_and_lazy_edges(self):
        lower = importlib.import_module("_integrated_nas_test.style_prompt").lower_style_switches
        graph = {
            "a": {"class_type": "AnimaStylePreset", "inputs": {"reference1": ["x",0], "reference2": ["y",0]}},
            "b": {"class_type": "AnimaStylePreset", "inputs": {"reference1": ["y",0]}},
            "x": {"class_type": "LoadImage", "inputs": {}},
            "y": {"class_type": "LoadImage", "inputs": {}},
            "switch": {"class_type": "AnimaStylePresetSwitch", "inputs": {
                "choice": '["絵師3","Danbooru Direct","絵師1"]', "style_strength": .8,
                "use_style2": False, "Artist3": ["a",0], "Artist1": ["b",0], "Danbooru": ["x",0]}},
            "m": {"class_type": "ModalGenerate", "inputs": {"style_plan": ["switch",3],
                "style": ["switch",0], "style_2": ["switch",1], "style_strength": ["switch",2],
                "batch_size": 4, "character": ["y",0]}},
            "other": {"class_type": "PreviewImage", "inputs": {"images": ["switch",0]}},
        }
        body = {"prompt": graph, "extra_data": {"extra_pnginfo": {"workflow": "original"}}}
        before = copy.deepcopy(body)
        out = lower(body)
        self.assertEqual(body, before)
        self.assertEqual(out["extra_data"], body["extra_data"])
        inputs = out["prompt"]["m"]["inputs"]
        self.assertEqual(json.loads(inputs["style_selection"]), ["style_preset_4","style_preset_1","style_preset_2"])
        self.assertEqual(inputs["style_strength"], .8)
        self.assertFalse(inputs["style_use_second"])
        self.assertEqual(inputs["character"], ["y",0])
        self.assertNotIn("style_plan", inputs)
        self.assertNotIn("style", inputs)
        clone = out["prompt"][inputs["style_preset_4"][0]]
        self.assertEqual(clone["inputs"], {"reference1":["x",0]})
        self.assertEqual(out["prompt"][inputs["style_preset_1"][0]]["inputs"], {"reference1":["x",0]})
        self.assertEqual(inputs["style_preset_2"], ["b",0])
        self.assertEqual(out["prompt"]["other"], graph["other"])
        self.assertEqual(out["prompt"]["a"], graph["a"])
        # Scalar choice keeps fixed typed plan and legacy initial noise.
        graph["switch"]["inputs"]["choice"] = "絵師3"
        self.assertEqual(lower(body), body)
        # A linked choice is handled by the typed runtime fallback.
        graph["switch"]["inputs"]["choice"] = ["x",0]
        self.assertEqual(lower(body), body)

    def test_fixed_style_plan_and_lowered_lazy_budget(self):
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy.samplers = types.ModuleType("comfy.samplers")
        comfy.utils = types.ModuleType("comfy.utils")
        execution = types.ModuleType("comfy_execution")
        execution.__path__ = []
        execution.utils = types.ModuleType("comfy_execution.utils")
        execution.utils.get_executing_context = lambda: None
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.samplers": comfy.samplers,
                                      "comfy.utils": comfy.utils, "comfy_execution": execution,
                                      "comfy_execution.utils": execution.utils,
                                      "torch": types.ModuleType("torch"),
                                      "folder_paths": types.ModuleType("folder_paths")}):
            module = importlib.import_module("_integrated_nas_test.integrated_node")
            n = module.ModalGenerate()
            img = np.zeros((1,8,8,3),dtype=np.float32)
            plan = {"cycle":False,"strength":.8,"groups":[("Artist1",(img,None))]}
            connected = {"style_plan":["switch",3], "style":["switch",0],
                         "style_2":["switch",1], "style_strength":["switch",2]}
            prompt = [types.SimpleNamespace(get_node=lambda _: {"inputs": connected})]
            base = dict(snapref_enabled=[True],init_enabled=[False],unique_id=["m"],dynprompt=prompt)
            self.assertEqual(n.check_lazy_status(**base), ["style_plan"])
            self.assertEqual(n.check_lazy_status(**base,style_plan=[plan]), [])
            self.assertEqual(module.unpack_style_plan([plan])[:3], (False,.8,["style_preset_2"]))
            # Four two-picture styles plus 2 Chara refs: evaluate all four
            # primaries; second images must not exhaust the lazy budget.
            keys = ["style_preset_2","style_preset_3","style_preset_4","style_preset_5"]
            connected = {k:["source",0] for k in keys}
            args = dict(batch_size=[4],style_selection=[json.dumps(keys)],style_strength=[1.0],
                        character_strength=[1.0],character=[img],character_2=[img],style_use_second=[True])
            self.assertEqual(n.check_lazy_status(**base,**args), [keys[0]])
            for i, key in enumerate(keys):
                self.assertEqual(n.check_lazy_status(**base,**args), [keys[i]])
                args[key] = [(img,img)]
            self.assertEqual(n.check_lazy_status(**base,**args), [])
            # With seven shared Chara pictures, only one style can fit.
            args["character"] = [np.zeros((6,8,8,3),dtype=np.float32)]
            del args[keys[-1]]
            self.assertEqual(n.check_lazy_status(**base,**args), [])
            args["character"] = [img]
            # A larger selection than batch size only evaluates the first row.
            args["batch_size"] = [1]
            for key in keys[:3]:
                del args[key]
            self.assertEqual(n.check_lazy_status(**base,**args), [keys[0]])
            args[keys[0]] = [(img,img)]
            self.assertEqual(n.check_lazy_status(**base,**args), [])

    def test_style_factory_preflight_rejects_incompatible_upstream(self):
        (self.root / "mix.py").write_text("def make_engine(core, rules, attention): pass\n")
        rules = self.root / "mix_rules.py"
        rules.write_text("def row_classes(weights, flags, rows_per_flag, negative=0.0, off=False): pass\n")
        self.client.check_style_batch_snapref(self.root)
        rules.write_text("def row_classes(weights, flags): pass\n")
        with self.assertRaisesRegex(RuntimeError, "no Modal job submitted"):
            self.client.check_style_batch_snapref(self.root)

    def test_style_reference_limit_preserves_primaries_before_optional_secondaries(self):
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy.samplers = types.ModuleType("comfy.samplers")
        comfy.utils = types.ModuleType("comfy.utils")
        execution = types.ModuleType("comfy_execution")
        execution.__path__ = []
        execution.utils = types.ModuleType("comfy_execution.utils")
        execution.utils.get_executing_context = lambda: None
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.samplers": comfy.samplers,
                                      "comfy.utils": comfy.utils, "comfy_execution": execution,
                                      "comfy_execution.utils": execution.utils,
                                      "torch": types.ModuleType("torch"),
                                      "folder_paths": types.ModuleType("folder_paths")}):
            node = importlib.import_module("_integrated_nas_test.integrated_node")
            names = [f"style_preset_{i}" for i in range(1,5)]
            img = np.zeros((1,8,8,3),dtype=np.float32)
            values = dict(character=img,character_2=img)
            presets = {k:[(img,img)] for k in names}
            plan = node.build_style_batch(values,names,presets,4,42,1.0)
            self.assertEqual(len(values),8)
            self.assertEqual(style_rows(plan,4),names)
            self.assertEqual([len(row["refs"]) for row in plan["styles"]], [2,2,1,1])
            self.assertIn("Style2 pictures=2", plan["warning"])
            self.assertIn("whole styles=0", plan["warning"])
            self.assertEqual(plan["cycle_seeds"], [42])
            # A reduced capacity still keeps every primary that fits.
            values = {"character": np.zeros((3,8,8,3),dtype=np.float32)}
            plan = node.build_style_batch(values,names,presets,4,42,1.0)
            self.assertEqual(style_rows(plan,4),names)
            self.assertEqual([len(row["refs"]) for row in plan["styles"]], [2,1,1,1])
            self.assertIn("Style2 pictures=3", plan["warning"])
            # Style2 OFF does not spend optional slots or warn about them.
            values = dict(character=img,character_2=img)
            plan = node.build_style_batch(values,names,presets,4,42,1.0,use_second=False)
            self.assertEqual(len(values),6)
            self.assertEqual(style_rows(plan,4),names)
            self.assertEqual(plan["warning"], "")
            # A whole style can be dropped only when even primary images do not fit.
            names = [f"style_preset_{i}" for i in range(1,8)]
            presets = {k:[(img,img)] for k in names[:6]}
            values = dict(character=img,character_2=img)
            plan = node.build_style_batch(values,names,presets,7,42,1.0)
            self.assertEqual(len(values),8)
            self.assertEqual(style_rows(plan,7),[*names[:6],names[0]])
            self.assertEqual([len(row["refs"]) for row in plan["styles"]], [1]*6)
            self.assertIn("whole styles=1", plan["warning"])
            self.assertEqual(plan["cycle_seeds"],cycle_seeds(42,7,6))
            # Batch 4 / Style 3 wraps and reseeds, as intended.
            values = dict(character=img,character_2=img)
            plan = node.build_style_batch(values,names[:3],presets,4,42,1.0)
            self.assertEqual(style_rows(plan,4),[*names[:3],names[0]])
            self.assertEqual(plan["cycle_seeds"],cycle_seeds(42,4,3))

    def test_model_selection_never_combines_exclusive_lora_and_snapref(self):
        # Import the actual node without CUDA/ComfyUI; only the pure selection
        # and its lazy dependency contract are under test here.
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy.samplers = types.ModuleType("comfy.samplers")
        comfy.utils = types.ModuleType("comfy.utils")
        execution = types.ModuleType("comfy_execution")
        execution.__path__ = []
        execution.utils = types.ModuleType("comfy_execution.utils")
        execution.utils.get_executing_context = lambda: None
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.samplers": comfy.samplers,
                                      "comfy.utils": comfy.utils, "comfy_execution": execution,
                                      "comfy_execution.utils": execution.utils,
                                      "torch": types.ModuleType("torch"),
                                      "folder_paths": types.ModuleType("folder_paths")}):
            module = importlib.import_module("_integrated_nas_test.integrated_node")
            node = module.ModalModelChoice()
            prompt = types.SimpleNamespace(get_node=lambda _: {"inputs": {"loras_1": [1, 0], "loras_2": [2, 0]}})
            labels = dict(snapref_choice="ref", choice_1="one", choice_2="two", choice_3="")
            self.assertEqual(node.check_lazy_status("two", **labels, unique_id="3", dynprompt=prompt), ["loras_2"])
            self.assertEqual(node.check_lazy_status("ref", **labels, unique_id="3", dynprompt=prompt), [])
            self.assertEqual(node.select("ref", **labels, loras_1=[{"name": "a"}]), ([], True))
            self.assertEqual(node.select("two", **labels, loras_1=[{"name": "a"}], loras_2=[{"name": "b"}]), ([{"name": "b"}], False))
            with self.assertRaises(ValueError):
                node.select("unknown", **labels)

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
        # The VPN selection never requires a redeploy.
        self.assertEqual(self.client.expected_runtime(dict(
            cfg, communication_profile="vpn-b", communication_profiles={"vpn-b": "proxy.example:8888"})), health)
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

    def test_integrated_auto_gpu_policy_and_fixed_override(self):
        select = self.client.select_gpu_tier
        tiers = {"cheap": "L4", "primary": "A10G", "top": "L4"}
        self.assertEqual(select("auto", tiers, 1), "cheap")
        for n in (2, 3, 4, 8):
            self.assertEqual(select("auto", tiers, n), "primary")
        self.assertEqual(select("cheap", tiers, 4), "cheap")
        self.assertEqual(select("primary", tiers, 1), "primary")
        self.assertEqual(select("top", tiers, 4), "top")
        self.assertEqual(select("auto", {"top": "L4", "cheap": "A10"}, 1), "top")
        self.assertEqual(select("auto", {"top": "L4", "cheap": "A10"}, 4), "cheap")
        with self.assertRaisesRegex(RuntimeError, "deployed A10"):
            select("auto", {"cheap": "L4", "primary": "H100"}, 4)
        with self.assertRaises(ValueError):
            select("auto", tiers, 0)

    def test_integrated_auto_applied_to_request_before_local_reserve(self):
        test = self
        seen = []
        class FakeClient(self.client.Client):
            def __init__(self):
                self.cfg = {}
                self.tier = "auto"
                self.health = {"runtime_id": test.r["runtime_version"],
                               "tiers": {"cheap": "L4", "primary": "A10G", "top": "L4"}}
                self.remote_identity = test.remote
                self.cache = types.SimpleNamespace(reserve=self.reserve)
            def reserve(self, req, *args, **kwargs):
                seen.append(dict(req))
                raise RuntimeError("stop before remote")
        mm = types.ModuleType("comfy.model_management")
        mm.throw_exception_if_processing_interrupted = lambda: None
        mm.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
        with patch.dict(sys.modules, {"comfy.model_management": mm}):
            for batch, expected in ((1, "cheap"), (4, "primary")):
                r = request()
                r["sampling"]["batch_size"] = batch
                with self.assertRaisesRegex(RuntimeError, "stop before remote"):
                    FakeClient().generate(r, {})
                self.assertEqual(seen[-1]["gpu_tier"], expected)
                self.assertEqual(seen[-1]["sampling"]["batch_size"], batch)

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
        with patch.object(self.client.modal_comm, "sdk", return_value=sdk) as opened:
            client = self.client.Client(cfg)
            opened.assert_called_once_with(cfg)       # one route for the whole job
            self.assertEqual(calls, [])
            r = request()
            r["runtime_version"] = client.health["runtime_id"]
            client.call("reserve", request=r)
            self.assertEqual(calls, [("reserve", {"request": r})])

    def test_settings_remain_available_without_image_or_modal(self):
        # Existing receipts (before execution metadata was introduced) still
        # expose the exact resolved request, and new receipts retain metadata
        # even after the image retention window ends.
        self.cache.save_result(self.jid, self.dg, self.manifest, self.blob)
        old = json.loads(self.cache.settings(self.jid))
        self.assertEqual(old["request"], self.r)
        self.assertIsNone(old["execution"])
        execution = {"gpu": "NVIDIA L4", "comfyui_tag": "v0.49.0",
                     "result_shape": [1, 8, 8, 3], "timings_s": {"sampling": 12.0}}
        self.cache.save_result(self.jid, self.dg, self.manifest, self.blob, metadata=execution)
        self.cache.status(self.jid, self.dg, "received")
        self.cache.mark_history_done(self.jid, self.dg)
        with self.cache.transaction() as db:
            db.execute("UPDATE jobs SET updated=0 WHERE id=?", (self.jid,))
        self.cache.gc()
        self.assertIsNone(self.cache.result(self.jid, self.dg))
        with patch.object(self.client.Client, "__init__", side_effect=AssertionError("cloud call")):
            settings = json.loads(self.client.Client.result_settings(self.jid))
        self.assertEqual(settings["request"], self.r)
        self.assertEqual(settings["result_shape"], [1, 8, 8, 3])
        self.assertEqual(settings["execution"], execution)

    def test_native_queue_progress_uses_only_observed_sampler_counts(self):
        progress = self.client.queue_progress
        value = None
        for stage in ("preparing", "submitting", "queued", "running", "fetching", "received"):
            self.assertIsNone(progress(value, stage))
        first = progress(value, "running", {"stage": "sampling", "step": 1, "total": 30})
        self.assertEqual(first, (1, 30))
        middle = progress(first, "running", {"stage": "sampling", "step": 15, "total": 30})
        self.assertEqual(middle, (15, 30))
        for step, total in ((2, 30), (-1, 30), (12, 20), (31, 30), (True, 30)):
            self.assertEqual(progress(middle, "running", {"stage": "sampling", "step": step, "total": total}), middle)
        self.assertEqual(progress(middle, "failed"), middle)
        sampled = progress(middle, "running", {"stage": "sampling", "step": 30, "total": 30})
        self.assertEqual(sampled, (30, 30))
        self.assertEqual(progress(sampled, "fetching"), sampled)

    def test_same_running_state_forwards_actual_steps_without_extra_status_calls(self):
        test = self
        snapshots = iter([
            {"status": "running", "progress": {"stage": "sampling", "step": 1, "total": 8}},
            {"status": "running", "progress": {"stage": "sampling", "step": 1, "total": 8}},
            {"status": "running", "progress": {"stage": "sampling", "step": 5, "total": 8}},
            {"status": "completed", "result": {"job_id": self.jid, "request_digest": self.dg,
                                               "manifest": self.manifest,
                                               "setup_timings_s": {"begin_compute": 1.0, "bootstrap": 9.0},
                                               "cold_runtime": True, "snapref_cache_hit": False}},
        ])
        actions, reports = [], []
        class FakeClient(self.client.Client):
            def __init__(self):
                self.cache = test.cache
                self.cfg = {}
                self.health = {"runtime_id": test.r["runtime_version"]}
                self.tier = test.r["gpu_tier"]
                self.remote_identity = test.remote
                self.volume = types.SimpleNamespace(read_file=lambda path: iter([test.blob]))
            def call(self, action, identity=None, **kwargs):
                actions.append(action)
                if action == "reserve":
                    return {"status": "prepared"}
                if action == "status":
                    return next(snapshots)
                if action in ("submit", "ack"):
                    return True
                raise AssertionError("Unexpected action: " + action)
            def _gc(self):
                pass
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        mm = comfy.model_management = types.ModuleType("comfy.model_management")
        mm.throw_exception_if_processing_interrupted = lambda: None
        mm.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}):
            with patch.object(self.client.time, "sleep"):
                result = FakeClient().generate(self.r, {}, progress=lambda stage, detail: reports.append((stage, detail)))
        self.assertEqual(result.tobytes(), self.arr.tobytes())
        self.assertEqual([d["step"] for _, d in reports if d], [1, 5])
        self.assertEqual(actions, ["reserve", "submit", "status", "status", "status", "status", "ack"])
        execution = json.loads(self.cache.settings(self.jid))["execution"]
        self.assertEqual(execution["setup_timings_s"], {"begin_compute": 1.0, "bootstrap": 9.0})
        self.assertIs(execution["cold_runtime"], True)
        self.assertIs(execution["snapref_cache_hit"], False)

    def test_submit_refused_before_sending_fails_at_once_and_stays_resubmittable(self):
        test = self
        actions = []
        error = self.client.modal_comm.CommError
        class FakeClient(self.client.Client):
            def __init__(self):
                self.cache = test.cache
                self.cfg = {}
                self.health = {"runtime_id": test.r["runtime_version"]}
                self.tier = test.r["gpu_tier"]
                self.remote_identity = test.remote
            def call(self, action, identity=None, **kwargs):
                actions.append(action)
                if action == "reserve":
                    return {"status": "prepared"}
                raise error("proxy", "proxy is unreachable", sent=False)
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        mm = comfy.model_management = types.ModuleType("comfy.model_management")
        mm.throw_exception_if_processing_interrupted = lambda: None
        mm.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}):
            for _ in range(2):          # the same job ID may be submitted again: nothing ran
                with self.assertRaisesRegex(error, "proxy is unreachable"):
                    FakeClient().generate(self.r, {})
        self.assertEqual(actions, ["reserve", "submit"] * 2)
        self.assertEqual(self.cache.lookup(self.jid)["status"], "prepared")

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

    def test_explicit_cancel_uses_the_existing_job_and_never_submits(self):
        test = self
        calls = []
        class FakeClient(self.client.Client):
            def __init__(self, cfg=None, recovery=False):
                test.assertTrue(recovery)
                self.remote_identity = test.remote
            def call(self, action, identity=None, **kwargs):
                calls.append((action, identity))
                return {"status": "cancelled"}
        self.assertEqual(FakeClient.cancel(self.jid, {}), {"status": "cancelled"})
        self.assertEqual(calls, [("cancel", {"job_id": self.jid, "digest": self.dg})])
        self.assertEqual(self.cache.lookup(self.jid)["status"], "cancelled")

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


CLIP = bytes(range(256)) * 16      # stands for the generated file; not a playable video


@dataclass(frozen=True)
class LightSettings:
    """Shaped like the planned models: two checkpoints, a 17k+5 frame grid."""
    prompt: str = ""
    seed: int = 0
    frames: int = 5
    high_noise: str = "high.safetensors"
    low_noise: str = "low.safetensors"

    def __post_init__(self):
        if type(self.frames) is not int or self.frames % 17 != 5:
            raise ValueError("frames must be 17k+5")


class LightAdapter:
    name, schema, tasks, settings = "light", 1, ("i2v",), LightSettings

    def __init__(self):
        self.jobs = []

    def check(self, job):
        pass

    def models(self, job):
        return [("diffusion_models", job.settings.high_noise), ("diffusion_models", job.settings.low_noise)]

    def gpus(self, job):
        return job.profile.gpus

    def load(self):
        return self

    def generate(self, job, context):
        self.jobs.append((job, context.picture("start_image")))
        path = context.workdir / "clip.mp4"
        path.write_bytes(CLIP)
        return path


class UnselectedAdapter(LightAdapter):
    name = "unselected"

    def load(self):
        raise AssertionError("an Adapter that was not selected was initialized")


class WorkerCrash(BaseException):
    """Not an Exception: the coordinator treats those as inconclusive and would keep polling."""


class VideoJobTest(unittest.TestCase):
    """The real NAS client against the real integrated_service, joined by JSON.

    Substituted: the Modal SDK and its Volume/Dict, ComfyUI/torch, the generated file
    (arbitrary bytes) and its measurement (video_runtime.describe). Measuring and playing a real video
    are checked on the real runtime."""
    def setUp(self):
        import zstandard  # noqa: F401 — C extensions must stay loaded when sys.modules is restored
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.actions, self.spawned, self.outputs = [], [], {}
        self.lost, self.before, self.damage = set(), {}, False
        self.current_call = None

        modules = {name: types.ModuleType(name) for name in (
            "comfy", "comfy.model_management", "torch", "folder_paths")}
        modules["comfy"].__path__ = []
        mm = modules["comfy.model_management"]
        mm.throw_exception_if_processing_interrupted = lambda: None
        mm.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
        torch = modules["torch"]
        torch.inference_mode = contextlib.nullcontext
        torch.from_numpy = lambda array: array
        torch.cuda = types.SimpleNamespace(get_device_name=lambda: "NVIDIA H200")
        modules["folder_paths"].add_model_folder_path = lambda *args, **kwargs: None
        modules["modal"] = self._modal()
        self._start(patch.dict(sys.modules, modules))
        self._start(patch.dict(os.environ, {
            "MODAL_BRIDGE_APP_NAME": "comfyui-bridge", "MODAL_BRIDGE_VOLUME": "models",
            "MODAL_BRIDGE_COMFYUI_TAG": "v0.48.2", "MODAL_BRIDGE_CHEAP_GPU": "L4",
            "MODAL_BRIDGE_DEFAULT_GPU": "A10G", "MODAL_BRIDGE_TOP_GPU": "H200",
            "MODAL_BRIDGE_SCALEDOWN": "12", "MODAL_BRIDGE_TIMEOUT": "1200",
            "MODAL_BRIDGE_DISABLE_DYNAMIC_VRAM": "0"}))
        for name in ("integrated_service", "video_adapters", "video_registry", "video_runtime"):
            sys.modules.pop(name, None)

        self.service = importlib.import_module("integrated_service")
        self.service.ROOT, self.service.MODELS = self.root / "transfer", self.root / "cloud"
        self.service.transfer = self.service.models = Volume()
        self.service.locks, self.service.progress_store = Dict(), Dict()
        self.service._NODES = "nodes"
        self._start(patch.object(importlib.import_module("video_runtime"), "describe", return_value={
            "kind": "video", "container": "mp4", "byte_length": len(CLIP),
            "sha256": hashlib.sha256(CLIP).hexdigest(), "width": 64, "height": 48, "fps": [24, 1],
            "frame_count": 5, "audio": None}))
        folder = self.root / "cloud/models/diffusion_models"
        folder.mkdir(parents=True)
        for name in ("high.safetensors", "low.safetensors"):
            (folder / name).write_bytes(b"weights")

        package = types.ModuleType("_video_nas_test")
        package.__path__ = [str(Path(__file__).resolve().parents[1])]
        sys.modules[package.__name__] = package
        self.nas = importlib.import_module("_video_nas_test.integrated_client")
        self.cfg = dict(modal_app_name="comfyui-bridge", modal_volume_name="models", comfyui_tag="v0.48.2",
                        cheap_gpu="L4", default_gpu="A10G", top_gpu="H200", gpu_tier="top")
        self._start(patch.object(self.nas.config, "_config_path", return_value=self.root / "nas/config.json"))
        self._start(patch.object(self.nas.config, "load_config", side_effect=lambda: dict(self.cfg)))
        self._start(patch.object(self.nas.modal_comm, "sdk", side_effect=self._sdk))
        self._start(patch.object(self.nas.Client, "prepare_models"))     # uploads from ComfyUI's folders
        self._start(patch.object(self.nas.time, "sleep", side_effect=[None] * 20))    # a stuck poll fails

        self.adapter = LightAdapter()
        profile = importlib.import_module("video_registry").Profile
        for registry in (self.nas.REGISTRY, self.service.REGISTRY):
            for adapter in (self.adapter, UnselectedAdapter()):
                registry.register(adapter, [profile("tiny", "Tiny", {"prompt": "default"}, ("H200",))])

    def _start(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def _modal(self):
        modal = MagicMock()
        modal.App.return_value.function.side_effect = lambda **options: lambda function: function
        modal.current_function_call_id.side_effect = lambda: self.current_call
        for name in ("FunctionTimeoutError", "TimeoutError", "InputCancellation"):
            setattr(modal.exception, name, type(name, (Exception,), {}))

        def spawn(name, request):
            self.spawned.append((name, json.loads(json.dumps(request))))
            return types.SimpleNamespace(object_id=f"fc-{len(self.spawned)}")

        def worker(call_id):
            if call_id not in self.outputs:
                name, request = self.spawned[int(call_id[3:]) - 1]
                self.current_call = call_id
                try:
                    self.outputs[call_id] = getattr(self.service, name)(request)
                except Exception as exc:
                    raise WorkerCrash(repr(exc)) from exc
                finally:
                    self.current_call = None
            return self.outputs[call_id]
        modal.Function.from_name.side_effect = lambda app, name: types.SimpleNamespace(
            remote=lambda *args: getattr(self.service, name)(*args), spawn=lambda request: spawn(name, request))
        modal.FunctionCall.from_id.side_effect = lambda call_id: types.SimpleNamespace(
            get=lambda timeout: worker(call_id))
        return modal

    def _sdk(self, cfg):
        def remote(action, payload):
            self.actions.append((action, payload.get("job_id"), payload.get("digest")))
            if action in self.before:
                self.before[action]()
            answer = json.dumps(self.service.integrated_control(action, json.loads(json.dumps(payload))))
            if action in self.lost:
                raise self.nas.modal_comm.CommError("lost", "response lost", sent=True)
            return json.loads(answer)

        def local(path):
            return self.root / "transfer" / path.lstrip("/")

        def read_into(path, target):
            data = local(path).read_bytes()
            target.write(data[:-1] + bytes([data[-1] ^ 1]) if self.damage else data)

        @contextlib.contextmanager
        def batch_upload():
            def put_file(source, path):
                local(path).parent.mkdir(parents=True, exist_ok=True)
                local(path).write_bytes(source.read())
            yield types.SimpleNamespace(put_file=put_file)
        volume = types.SimpleNamespace(
            batch_upload=batch_upload, read_file_into_fileobj=read_into,
            read_file=lambda path: iter([local(path).read_bytes()]))
        return types.SimpleNamespace(
            Function=types.SimpleNamespace(from_name=lambda app, name: types.SimpleNamespace(remote=remote)),
            Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing: volume))

    def names(self):
        return [action for action, _, _ in self.actions]

    def generate(self, jid="c"*64):
        """What a Node does: pictures, request from the registry, Client.generate."""
        class Tensor:
            def detach(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return np.full((1, 16, 16, 3), 0.5, dtype=np.float32)
        client = self.nas.Client()
        assets, encoded, refresh = self.nas.encode_pictures({"start_image": Tensor()}, client.cache)
        request = self.nas.REGISTRY.new_request(jid, "i2v", "light", "tiny", {"seed": 7}, assets)
        return client.generate(request, encoded, refresh_ids=refresh)

    def cloud_status(self, jid="c"*64):
        state = json.loads((self.root / "transfer/_control/v1.json").read_bytes())
        return state["jobs"][jid]["status"]

    def test_registered_adapter_is_offered_and_receives_typed_settings(self):
        offered = {c["adapter"]: c for c in self.nas.REGISTRY.candidates("i2v")}
        self.assertLessEqual({"light", "unselected"}, set(offered))
        self.assertEqual(offered["light"]["defaults"]["prompt"], "default")
        self.generate()
        [(job, picture)] = self.adapter.jobs
        self.assertEqual(job.settings, LightSettings(prompt="default", seed=7))
        self.assertEqual((job.task.name, job.profile.name), ("i2v", "tiny"))
        self.assertEqual(picture.shape, (1, 16, 16, 3))
        self.assertEqual([name for name, _ in self.spawned], ["integrated_gpu_top"])

    def test_cloud_refuses_unsupported_requests_before_spawning(self):
        valid = self.service.REGISTRY.new_request("c"*64, "i2v", "light", "tiny", {}, {"start_image": dict(
            id="d"*64, dtype="float32", shape=[1, 16, 16, 3], layout="BHWC")})
        valid["runtime_version"] = self.service.RUNTIME_ID
        self.service.REGISTRY.admit(valid, self.service.RUNTIME_ID, self.service.TIERS)
        cases = (("unregistered", {"profile": "other"}), ("schema", {"schema": 2}),
                 ("runtime", {"runtime_version": "0"*64}),
                 ("settings", {"settings": {**valid["settings"], "frames": 6}}),
                 ("gpu", {"gpu_tier": "cheap"}))
        for number, (code, change) in enumerate(cases):
            with self.subTest(code):
                bad = {**valid, **change, "job_id": f"{number:064x}"}
                control = self.service.integrated_control
                self.assertEqual(control("reserve", {"request": bad})["refused"], code)
                # Even a job that is already prepared does not reach begin_spawn.
                jid, dg = bad["job_id"], self.service.request_digest(bad)
                coordinator = self.service._coord()
                coordinator.reserve(bad)
                with coordinator.transaction() as state:
                    state["jobs"][jid]["status"] = "prepared"
                    coordinator.save(state)
                answer = control("submit", {"job_id": jid, "digest": dg, "request": bad})
                self.assertEqual(answer["refused"], code)
                self.assertEqual(self.cloud_status(jid), "prepared")
        self.assertEqual(self.spawned, [])

    def test_video_file_and_receipt_are_durable_before_ack(self):
        jid, seen = "c"*64, []

        def before_ack():
            cache = self.nas.LocalCache(self.root / "nas/integrated")
            seen.append((cache.lookup(jid)["status"], cache.result(jid, self.actions[-1][2])))
        self.before["ack"] = before_ack
        result = self.generate(jid)
        [(status, saved)] = seen
        self.assertEqual(status, "result_saved")
        self.assertEqual(saved.path, result.path)
        self.assertEqual(self.cloud_status(), "received")
        self.assertEqual(result.path.read_bytes(),
                         (self.root / "transfer/_integrated_outputs" / jid / "data").read_bytes())
        receipt = saved.receipt
        self.assertEqual([receipt["request"][k] for k in ("task", "adapter", "profile", "schema")],
                         ["i2v", "light", "tiny", 1])
        self.assertEqual(receipt["request"]["settings"]["seed"], 7)
        self.assertEqual(receipt["execution"]["gpu"], "NVIDIA H200")
        self.actions.clear()
        self.nas.Client.recover(jid, output="VIDEO")
        self.assertEqual(self.actions, [])

    def test_damaged_video_is_neither_published_nor_acknowledged(self):
        jid, self.damage = "c"*64, True
        with self.assertRaisesRegex(ValueError, "Video checksum mismatch"):
            self.generate(jid)
        self.assertEqual(list((self.root / "nas/integrated/videos").iterdir()), [])
        self.assertNotIn("ack", self.names())
        self.assertEqual(self.cloud_status(), "completed")
        self.actions.clear()
        self.damage = False
        self.assertTrue(self.nas.Client.recover(jid).path.is_file())
        self.assertEqual(self.names(), ["health", "status", "ack"])
        self.assertEqual(len(self.spawned), 1)

    def test_lost_submit_response_never_starts_a_second_gpu_run(self):
        class ProcessKilled(BaseException):
            pass

        def kill():
            raise ProcessKilled()
        self.lost, self.before["status"] = {"submit"}, kill
        with self.assertRaises(ProcessKilled):
            self.generate()
        self.assertEqual(len(self.spawned), 1)
        self.before.clear()
        result = self.generate()                # the same Queue item processed again
        self.assertTrue(result.path.is_file())
        self.assertEqual(self.names().count("submit"), 1)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(len(self.adapter.jobs), 1)
        identities = {(jid, dg) for action, jid, dg in self.actions if action not in ("reserve", "gc")}
        self.assertEqual(identities, {("c"*64, result.receipt["request_digest"])})

    def test_image_jobs_stored_by_09ea092_are_recovered_byte_for_byte(self):
        # Written by the code of 09ea092. Never regenerate these values with the current code.
        jid = "a1"*32
        stored = (
            '{"assets":{},"gpu_tier":"cheap","init":{"enabled":false},"job_id":"' + jid + '",'
            '"loras":[{"name":"detail.safetensors","strength_clip":0.0,"strength_model":0.8}],'
            '"models":{"clip":"clip.safetensors","clip_device":"default","clip_type":"stable_diffusion",'
            '"unet":"anime/base.safetensors","vae":"vae.safetensors","weight_dtype":"default"},'
            '"negative":"","positive":"1girl, 桜","runtime_version":"' + "b2"*32 + '",'
            '"sampling":{"batch_size":1,"cfg":4.0,"denoise":1.0,"height":512,"sampler":"euler",'
            '"scheduler":"simple","seed":42,"steps":8,"width":512},'
            '"snapref":{"adapter":"none","character_mode":"Character","character_strength":1.0,'
            '"enabled":false,"fidelity":1.0,"source_hashes":{},"style_strength":1.0,"two_characters":false},'
            '"version":1}').encode()
        dg = "b8006241f9a400c80aad75474f4351696f977df4c7ae2dee646a224ee22c3574"
        manifest = (
            b'{"asset":{"dtype":"float32","id":"4efff253ec9e6760938d82ef51db5771844be6ffeb5dc1f4a93c39334fc60681",'
            b'"layout":"BHWC","shape":[1,4,4,3]},"byte_length":188,"codec":"deflate",'
            b'"sha256":"a17f40aa1951c1842fbb0f533a1ad7f7ce803959a397f931ecd20472cd7153f4"}')
        blob = base64.b64decode(
            "eF5jYGBgcPRZZ+Poo2druLPJFsi2Dbp/E8hmstvZJGEHFLc7JepiF3Q/0u7Winw7oBq7r3N7gXIz7GrTFwPl19mxGu4Eqjli"
            "1/frHFDdTTuxI0+Aat/bzev9BVTPZD9Zm8P+61xe+3ABYXugmfbSX2Xta9OV7e/f1LAHmm+/eJ+xPauhpT3QOHugXfY6HZ72"
            "fb/87D/khNgD7bXfEhhvL3Ykxb7CLMse6AZ7G+lS+3m9VfYMDA32ALelTB4=")
        pixels = (np.arange(48, dtype=np.float32) / np.float32(47)).tobytes()
        remote = b'{"app":"comfyui-bridge","volume":"models-transfer","workspace":""}'
        result = {"job_id": jid, "request_digest": dg, "manifest": json.loads(manifest), "gpu": "NVIDIA L4"}
        output = self.root / "transfer/_integrated_outputs" / jid
        output.mkdir(parents=True)
        (output / "data").write_bytes(blob)
        (output / "result.json").write_text(json.dumps(result))
        journal = self.root / "transfer/_control/v1.json"
        journal.parent.mkdir(parents=True)
        journal.write_text(json.dumps({"version": 1, "assets": {}, "jobs": {jid: {
            "digest": dg, "status": "completed", "assets": [], "created_at": 1.0, "call_id": "fc-old",
            "cancel_requested": False, "started_at": 2.0, "completed_at": 3.0, "result": result}}}))
        database = self.root / "nas/integrated/cache.sqlite3"
        database.parent.mkdir(parents=True)
        for status, receipt, expected in (("received", (manifest, blob), []),
                                          ("running", (None, None), ["health", "status", "ack"])):
            with self.subTest(status):
                database.unlink(missing_ok=True)
                db = sqlite3.connect(database)
                db.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, digest TEXT NOT NULL, status TEXT NOT NULL, "
                           "created REAL NOT NULL, updated REAL NOT NULL, request BLOB NOT NULL, history BLOB, "
                           "result_manifest BLOB, result_data BLOB, history_done INTEGER NOT NULL DEFAULT 0, "
                           "remote BLOB, result_meta BLOB)")
                db.execute("INSERT INTO jobs VALUES (?,?,?,1,1,?,'[]',?,?,0,?,NULL)",
                           (jid, dg, status, stored, *receipt, remote))
                db.commit()
                db.close()
                self.actions.clear()
                image = self.nas.Client.recover(jid, output="IMAGE")
                self.assertEqual((image.shape, image.dtype), ((1, 4, 4, 3), np.float32))
                self.assertEqual(image.tobytes(), pixels)
                self.assertEqual(self.names(), expected)
                settings = json.loads(self.nas.Client.result_settings(jid))
                self.assertEqual((settings["request_digest"], settings["job_status"]), (dg, "received"))
                self.assertEqual(settings["request"], json.loads(stored))
        self.assertEqual(self.cloud_status(jid), "received")
        self.assertEqual(self.spawned, [])


class WanAdapterTest(unittest.TestCase):
    def test_low_continues_from_high_without_new_noise_and_its_result_is_decoded(self):
        """The real Adapter, Registry and Context. Substituted: torch and ComfyUI's own functions."""
        from video_adapters import REGISTRY
        from video_runtime import Context
        passes, seeds, decoded = [], [], []

        def module(name, **content):
            result = types.ModuleType(name)
            result.__dict__.update(content)
            return result

        def prepare_noise(latent, seed):
            seeds.append(seed)
            return np.full_like(latent, 5)

        def sample(model, noise, steps, cfg, sampler, scheduler, positive, negative, latent, **options):
            output = latent + noise + 1         # differs from every other latent of the job
            passes.append(types.SimpleNamespace(model=model, noise=noise, latent=latent, output=output, **options))
            return output

        def decode_latent(vae, latent):
            decoded.append(latent["samples"])
            return ("images",)

        def node(**methods):
            return lambda: types.SimpleNamespace(**methods)
        nodes = types.SimpleNamespace(
            UNETLoader=node(load_unet=lambda name, dtype: (name,)),
            CLIPLoader=node(load_clip=lambda name, kind: ("clip",)),
            VAELoader=node(load_vae=lambda name: ("vae",)),
            CLIPTextEncode=node(encode=lambda clip, text: (text,)),
            VAEDecode=node(decode=decode_latent))
        comfy = module(
            "comfy",
            sample=module("comfy.sample", fix_empty_latent_channels=lambda model, latent: latent,
                          prepare_noise=prepare_noise, prepare_empty_noise=np.zeros_like, sample=sample),
            samplers=module("comfy.samplers", KSampler=types.SimpleNamespace(
                SAMPLERS=["euler"], SCHEDULERS=["simple"])),
            utils=module("comfy.utils", PROGRESS_BAR_ENABLED=False))
        start = {"samples": np.zeros((1, 16, 2, 2, 2), dtype=np.float32)}
        modules = [
            comfy, comfy.sample, comfy.samplers, comfy.utils,
            module("torch", from_numpy=lambda array: array,
                   cuda=types.SimpleNamespace(synchronize=lambda: None)),
            module("comfy_extras"),
            module("comfy_extras.nodes_model_advanced", ModelSamplingSD3=node(patch=lambda model, shift: (model,))),
            module("comfy_extras.nodes_wan", WanImageToVideo=types.SimpleNamespace(
                execute=lambda positive, negative, *args, **kwargs: types.SimpleNamespace(
                    result=(positive, negative, start)))),
            module("comfy_api"), module("comfy_api.latest", InputImpl=MagicMock(), Types=MagicMock())]
        picture = encode(np.zeros((1, 16, 16, 3), dtype=np.float32), "BHWC", "raw")
        job = REGISTRY.resolve(REGISTRY.new_request(
            "c"*64, "i2v", "wan2.2-i2v-a14b", "standard",
            {"seed": 7, "steps": 5, "boundary_step": 2, "high_model": "high", "low_model": "low"},
            {"start_image": picture[0]["asset"]}))
        with patch.dict(sys.modules, {m.__name__: m for m in modules}), tempfile.TemporaryDirectory() as workdir:
            job.adapter.load().generate(job, Context(job, nodes, workdir, lambda asset_id: picture))

        high, low = passes
        self.assertEqual([(p.model, p.start_step, p.last_step) for p in passes], [("high", 0, 2), ("low", 2, 5)])
        self.assertEqual((high.disable_noise, high.force_full_denoise), (False, False))
        self.assertEqual((low.disable_noise, low.force_full_denoise), (True, True))
        self.assertEqual(seeds, [7])
        self.assertFalse(low.noise.any())
        np.testing.assert_array_equal(low.latent, high.output)
        [final] = decoded
        np.testing.assert_array_equal(final, low.output)


class MiniMaxH3AdapterTest(unittest.TestCase):
    def test_first_frame_is_sampled_once_and_decoded_to_24fps_video_with_sound(self):
        """The real Adapter, Registry and Context. Substituted: torch and ComfyUI's own functions."""
        from video_adapters import REGISTRY
        from video_contract import Refused
        from video_runtime import Context
        calls, conditioned, sampled, saved = [], [], [], []

        def module(name, **content):
            result = types.ModuleType(name)
            result.__dict__.update(content)
            return result

        def node(**methods):
            return lambda: types.SimpleNamespace(**methods)

        def static(execute):
            return types.SimpleNamespace(execute=lambda *args, **kwargs: types.SimpleNamespace(
                result=execute(*args, **kwargs)))

        class Latent:
            """Stands for the NestedTensor of the video and the sound latent."""
            def __init__(self, video, audio):
                self.parts = [video, audio]

            def unbind(self):
                return self.parts

            def to(self, device):
                return self

        start = Latent(np.zeros((1, 24, 7, 2, 4)), np.zeros((1, 32, 2, 37)))
        final = Latent(np.full((1, 24, 7, 2, 4), 3.0), np.full((1, 32, 2, 37), 4.0))

        def condition(clip, vae, prompt, width, height, frames, first_frame=None):
            calls.append("conditioning")
            conditioned.append((clip, vae, prompt, width, height, frames, first_frame))
            return "conditioning", {"samples": start}

        class Guider:
            def __init__(self, model, conditioning):
                self.inputs = model, conditioning

            def sample(self, noise, latent, sampler, sigmas, callback, disable_pbar, seed):
                calls.append("sampling")
                sampled.append((*self.inputs, noise, latent, sampler, sigmas, seed))
                for step in range(3):
                    callback(step, None, None, 3)
                return final

        def decode_video(vae, latent):
            calls.append("decode_video")
            self.assertEqual(vae, "video_vae")
            self.assertIs(latent["samples"], final)
            return ("images",)

        def decode_audio(latent):
            calls.append("decode_audio")
            self.assertIs(latent, final.parts[1])
            return np.zeros((1, 8, 2))          # samples before channels, like ComfyUI's VAE

        def save_to(components, path):
            calls.append("video_file")
            saved.append(components)
            Path(path).write_bytes(b"video")

        vaes = {"video_vae": "video_vae",
                "audio_vae": types.SimpleNamespace(decode=decode_audio, audio_sample_rate=32000)}
        nodes = types.SimpleNamespace(
            UNETLoader=node(load_unet=lambda name, dtype: (name,)),
            CLIPLoader=node(load_clip=lambda name, kind: (kind,)),
            VAELoader=node(load_vae=lambda name: (vaes[name],)),
            VAEDecode=node(decode=decode_video))
        comfy = module(
            "comfy",
            model_management=module("comfy.model_management", intermediate_device=lambda: "cpu"),
            sample=module("comfy.sample", prepare_noise=lambda latent, seed: ("noise", latent, seed)),
            samplers=module("comfy.samplers", KSampler=types.SimpleNamespace(
                SAMPLERS=["res_multistep"], SCHEDULERS=["simple"])),
            utils=module("comfy.utils", PROGRESS_BAR_ENABLED=False))
        modules = [
            comfy, comfy.model_management, comfy.sample, comfy.samplers, comfy.utils,
            module("torch", from_numpy=lambda array: array, movedim=np.moveaxis,
                   std=lambda array, dim, keepdim: np.std(array, axis=tuple(dim), keepdims=keepdim),
                   cuda=types.SimpleNamespace(synchronize=lambda: None)),
            module("comfy_extras"),
            module("comfy_extras.nodes_custom_sampler",
                   BasicGuider=static(lambda model, conditioning: (Guider(model, conditioning),)),
                   KSamplerSelect=static(lambda name: (name,)),
                   BasicScheduler=static(lambda model, scheduler, steps, denoise: ((scheduler, steps, denoise),))),
            module("comfy_extras.nodes_minimax_h3", MiniMaxH3ImageToVideo=static(condition)),
            module("comfy_api"),
            module("comfy_api.latest",
                   InputImpl=types.SimpleNamespace(VideoFromComponents=lambda components: types.SimpleNamespace(
                       save_to=lambda path, **options: save_to(components, path))),
                   Types=types.SimpleNamespace(VideoComponents=types.SimpleNamespace,
                                               VideoContainer=types.SimpleNamespace(MP4="mp4"),
                                               VideoCodec=types.SimpleNamespace(H264="h264")))]
        # None: importing one of the modules of Wan's nodes fails.
        replaced = {**{m.__name__: m for m in modules},
                    "comfy_extras.nodes_wan": None, "comfy_extras.nodes_model_advanced": None}

        pixels = np.full((1, 16, 16, 3), 0.5, dtype=np.float32)
        picture = encode(pixels, "BHWC", "raw")

        def new_request(**settings):
            return REGISTRY.new_request("c"*64, "i2v", "minimax-h3", "standard", settings,
                                        {"start_image": picture[0]["asset"]})
        self.assertEqual(new_request()["settings"]["frames"], 124)
        for frames in (120, 125, 81):           # 81 is on Wan's grid
            with self.subTest(frames=frames), self.assertRaises(Refused):
                new_request(frames=frames)
        job = REGISTRY.resolve(new_request(
            prompt="text", seed=7, steps=3, width=64, height=32, frames=22, model="model",
            video_vae="video_vae", audio_vae="audio_vae"))
        with patch.dict(sys.modules, replaced), tempfile.TemporaryDirectory() as workdir:
            context = Context(job, nodes, workdir, lambda asset_id: picture)
            path = job.adapter.load().generate(job, context)
            self.assertEqual(path.read_bytes(), b"video")

        self.assertEqual(calls, ["conditioning", "sampling", "decode_video", "decode_audio", "video_file"])
        [(*inputs, first_frame)] = conditioned
        self.assertEqual(inputs, ["minimax", "video_vae", "text", 64, 32, 22])
        np.testing.assert_array_equal(first_frame, pixels)
        self.assertEqual(sampled, [("model", "conditioning", ("noise", start, 7), start,
                                    "res_multistep", ("simple", 3, 1.0), 7)])
        self.assertEqual(context.steps["callbacks"], 3)
        [components] = saved
        self.assertEqual((components.images, components.frame_rate), ("images", 24))
        self.assertEqual((components.audio["waveform"].shape, components.audio["sample_rate"]), ((1, 2, 8), 32000))


if __name__ == "__main__":
    unittest.main()


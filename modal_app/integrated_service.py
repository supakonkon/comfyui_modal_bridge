"""Integrated functions included in the existing Modal deployment.

The NAS calls the CPU coordinator through authenticated Modal SDK calls.
Only submit may spawn a GPU worker. No public web endpoint is added.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import modal
import re

from generation_contract import SNAPREF_FILES, required_models, digest, runtime_identity
from integrated_control import Coordinator, Busy
from video_adapters import REGISTRY, SOURCES
from video_contract import Refused, file_sha256, is_video, request_digest

APP_NAME = os.environ.get("MODAL_BRIDGE_APP_NAME", "comfyui-bridge")
MODEL_VOLUME = os.environ.get("MODAL_BRIDGE_VOLUME", "comfyui-bridge-models")
TRANSFER_VOLUME = MODEL_VOLUME + "-transfer"
TAG = os.environ.get("MODAL_BRIDGE_COMFYUI_TAG", "v0.48.2")
SCALEDOWN = int(os.environ.get("MODAL_BRIDGE_SCALEDOWN", "12"))
TIMEOUT = int(os.environ.get("MODAL_BRIDGE_TIMEOUT", "1200"))
DISABLE_DYNAMIC = os.environ.get("MODAL_BRIDGE_DISABLE_DYNAMIC_VRAM", "0") == "1"
TIERS = {tier: os.environ.get("MODAL_BRIDGE_" + key, fallback)
         for tier, key, fallback in (("cheap", "CHEAP_GPU", "L40S"),
                                     ("primary", "DEFAULT_GPU", "H100"),
                                     ("top", "TOP_GPU", "B200"))}
ROOT = Path("/transfer")
MODELS = Path("/comfy-volume")
HERE = Path(__file__).resolve().parent
CODE_ID = digest({name: hashlib.sha256((HERE / (name + ".py")).read_bytes()).hexdigest()
                  for name in SOURCES})
RUNTIME_METADATA = {"app_name": APP_NAME, "code_id": CODE_ID, "tag": TAG,
                    "tiers": TIERS, "model_volume": MODEL_VOLUME, "transfer_volume": TRANSFER_VOLUME,
                    "disable_dynamic_vram": DISABLE_DYNAMIC, "scaledown_window": SCALEDOWN,
                    "worker_timeout_sec": TIMEOUT}
RUNTIME_ID = runtime_identity(RUNTIME_METADATA)
ENV = {k: v for k, v in os.environ.items() if k in (
    "MODAL_BRIDGE_APP_NAME", "MODAL_BRIDGE_VOLUME", "MODAL_BRIDGE_COMFYUI_TAG",
    "MODAL_BRIDGE_DEFAULT_GPU", "MODAL_BRIDGE_CHEAP_GPU", "MODAL_BRIDGE_TOP_GPU",
    "MODAL_BRIDGE_SCALEDOWN", "MODAL_BRIDGE_TIMEOUT", "MODAL_BRIDGE_DISABLE_DYNAMIC_VRAM")}

app = modal.App()
models = modal.Volume.from_name(MODEL_VOLUME, create_if_missing=False)
transfer = modal.Volume.from_name(TRANSFER_VOLUME, create_if_missing=True)
locks = modal.Dict.from_name(TRANSFER_VOLUME + "-locks", create_if_missing=True)
progress_store = modal.Dict.from_name(TRANSFER_VOLUME + "-progress", create_if_missing=True)

cpu_image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("numpy", "zstandard", "lz4")
             .env(ENV).add_local_python_source(*SOURCES))
gpu_image = (modal.Image.from_registry("nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04",
                                      add_python="3.12")
             .apt_install("git", "libgl1", "libglib2.0-0", "build-essential")
             .run_commands("git clone --depth=1 --branch " + __import__("shlex").quote(TAG)
                           + " https://github.com/Comfy-Org/ComfyUI /comfyui")
             .pip_install("torch==2.13.*", "torchvision", "torchaudio",
                          extra_index_url="https://download.pytorch.org/whl/cu130")
             .run_commands("python -m pip install -r /comfyui/requirements.txt")
             .pip_install("zstandard", "lz4").env(ENV)
             .add_local_python_source(*SOURCES))

CPU_KW = dict(image=cpu_image, timeout=120, min_containers=0,
              max_containers=4, scaledown_window=12, retries=0,
              volumes={str(ROOT): transfer, str(MODELS): models.with_mount_options(read_only=True)})
GPU_KW = dict(image=gpu_image, timeout=TIMEOUT, min_containers=0, max_containers=10,
              scaledown_window=SCALEDOWN, retries=0,
              volumes={str(ROOT): transfer, str(MODELS): models.with_mount_options(read_only=True)})


def _progress_key(jid, dg, cid):
    return f"{jid}:{dg}:{cid}"


def _coord():
    return Coordinator(ROOT, transfer, locks, owner=modal.current_function_call_id())


def _owner_finished(call_id):
    # A returned output or explicit terminal timeout/cancellation is evidence.
    # Poll timeout, missing/expired output, transport and permission errors
    # are NOT evidence that an owner has stopped writing.
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
    except (modal.exception.FunctionTimeoutError, modal.exception.InputCancellation):
        return True
    except Exception:
        return False
    return True


def _locked(fn, *args):
    until = time.monotonic() + 35
    checked = False
    while True:
        try:
            return fn(*args)
        except Busy:
            if not checked:
                checked = True
                if fn.__self__.recover_clean_lock(_owner_finished):
                    continue
            if time.monotonic() >= until:
                raise
            time.sleep(0.15)


def _snapref_source(expected):
    if not expected:
        return {}
    with zipfile.ZipFile(MODELS / "_local_nodes/snapref.zip") as z:
        result = {}
        for name in SNAPREF_FILES:
            if z.getinfo(name).file_size > 4*1024*1024:
                raise ValueError("SnapRef file too large")
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError("SnapRef source changed; sync before submitting")
            result[name] = data
    return result


def _require_models(required):
    models.reload()
    aliases = {"diffusion_models": ("diffusion_models", "unet"),
               "text_encoders": ("text_encoders", "clip")}
    for kind, name in required:
        paths = [MODELS / "models" / k / name for k in aliases.get(kind, (kind,))]
        if not any(p.is_file() for p in paths):
            raise FileNotFoundError("Missing model on Modal: " + kind + "/" + name)


def _preflight(request):
    dg = request_digest(request)
    if is_video(request):
        job = REGISTRY.admit(request, RUNTIME_ID, TIERS)
        try:
            _require_models(REGISTRY.required_models(job))
        except FileNotFoundError as exc:
            raise Refused("models", str(exc)) from None
        return dg
    if request["runtime_version"] != RUNTIME_ID:
        raise ValueError("Integrated runtime changed; redeploy or refresh configuration")
    _require_models(required_models(request))
    _snapref_source(request["snapref"]["source_hashes"])
    return dg


def _result_path(jid):
    if not isinstance(jid, str) or not re.fullmatch(r'[0-9a-f]{64}', jid):
        raise ValueError('Invalid integrated job ID')
    return ROOT / "_integrated_outputs" / jid


def _check_result(jid, dg, result):
    folder = _result_path(jid)
    meta = json.loads((folder / "result.json").read_bytes())
    if meta != result or meta["job_id"] != jid or meta["request_digest"] != dg:
        raise ValueError("Result identity mismatch")
    # Verify persisted bytes, without re-decoding the full tensor in a CPU container.
    payload = folder / "data"
    if payload.stat().st_size != meta["manifest"]["byte_length"]:
        raise ValueError("Result size mismatch")
    if file_sha256(payload) != meta["manifest"]["sha256"]:
        raise ValueError("Result checksum mismatch")
    return meta


def _recover_result(c, jid, dg, job):
    """A worker commits its immutable artifact then returns, without waiting on CPU."""
    if not job or not job.get("started_at") or job["status"] not in ("running", "failed", "cancelled"):
        return job
    transfer.reload()
    path = _result_path(jid) / "result.json"
    if path.is_file():
        result = json.loads(path.read_bytes())
        _check_result(jid, dg, result)
        _locked(c.finish, jid, dg, job["call_id"], "completed", result)
        return _locked(c.status, jid, dg)
    return job


@app.function(**CPU_KW)
def integrated_control(action, payload=None):
    payload = payload or {}
    if action == "health":
        return dict(RUNTIME_METADATA, runtime_id=RUNTIME_ID)
    c = _coord()
    if action == "reserve":
        request = payload["request"]
        if is_video(request):
            # Before the NAS uploads anything. Checked again at submit, right before the spawn.
            try:
                REGISTRY.admit(request, RUNTIME_ID, TIERS)
            except Refused as exc:
                return exc.wire()
        if request["runtime_version"] != RUNTIME_ID:
            raise ValueError("Integrated runtime or setup settings changed; redeploy from Modal Setup")
        return _locked(c.reserve, request)
    if action == "gc":
        return _locked(c.gc, payload.get("max_entries", 1000),
                       payload.get("half_life_days", 14), payload.get("recency_days", 2),
                       payload.get("recency_weight", 2))
    jid, dg = payload["job_id"], payload["digest"]
    if not isinstance(jid, str) or not re.fullmatch(r"[0-9a-f]{64}", jid):
        raise ValueError("Invalid integrated job ID")
    if not isinstance(dg, str) or not re.fullmatch(r"[0-9a-f]{64}", dg):
        raise ValueError("Invalid request digest")
    if action == "prepare":
        return _locked(c.prepare, jid, dg, payload.get("half_life_days", 14), payload.get("staged"))
    if action == "abort_preparation":
        return _locked(c.abort_preparation, jid, dg)
    if action == "begin_compute":
        return _locked(c.begin_compute, jid, dg, payload["call_id"])
    if action == "finish":
        status = payload["status"]
        result = payload.get("result")
        if status == "completed":
            transfer.reload()
            _check_result(jid, dg, result)
        return _locked(c.finish, jid, dg, payload["call_id"], status, result)
    if action == "ack":
        return _locked(c.acknowledge, jid, dg)
    if action == "cancel":
        job = _locked(c.request_cancel, jid, dg)
        if job.get("cancel_requested") and job.get("call_id") and job.get("status") not in ("completed", "received", "failed", "cancelled"):
            try:
                modal.FunctionCall.from_id(job["call_id"]).cancel()
            except Exception:
                pass
        return job
    if action == "status":
        job = _recover_result(c, jid, dg, _locked(c.status, jid, dg))
        if job and job["status"] in ("submitting", "queued", "running", "unknown") and job.get("call_id"):
            try:
                output = modal.FunctionCall.from_id(job["call_id"]).get(timeout=0)
            except modal.exception.FunctionTimeoutError:
                job = _recover_result(c, jid, dg, _locked(c.status, jid, dg))
                if job["status"] in ("submitting", "queued", "running", "unknown"):
                    _locked(c.reconcile_terminal, jid, dg, job["call_id"], "failed")
            except (TimeoutError, modal.exception.TimeoutError):
                pass
            except modal.exception.InputCancellation:
                job = _recover_result(c, jid, dg, _locked(c.status, jid, dg))
                if job["status"] in ("submitting", "queued", "running", "unknown"):
                    _locked(c.reconcile_terminal, jid, dg, job["call_id"], "cancelled")
            except Exception:
                # An SDK/transport error is not terminal evidence.
                pass
            else:
                # The output may have committed AFTER the first reload above.
                job = _recover_result(c, jid, dg, _locked(c.status, jid, dg))
                if (job["status"] in ("submitting", "queued", "running", "unknown")
                        and not (isinstance(output, dict) and output.get("completed") is True)):
                    _locked(c.reconcile_terminal, jid, dg, job["call_id"],
                            "cancelled" if job["cancel_requested"] else "failed")
                # Success without visible artifact stays unresolved, never a
                # false failure or a reason to submit a second GPU job.
            job = _locked(c.status, jid, dg)
        if job and job["status"] == "running" and job.get("call_id"):
            try:
                detail = progress_store.get(_progress_key(jid, dg, job["call_id"]))
                if detail is not None:
                    job = dict(job, progress=detail)
            except Exception:
                pass
        return job
    if action == "submit":
        request = payload["request"]
        try:
            if request["job_id"] != jid or request_digest(request) != dg:
                raise ValueError("Request identity mismatch")
            job = _locked(c.status, jid, dg)
            if not job or job["status"] != "prepared":
                return job
            _preflight(request)
        except Refused as exc:
            return exc.wire()
        if not _locked(c.begin_spawn, jid, dg):
            return _locked(c.status, jid, dg)
        try:
            fn = modal.Function.from_name(APP_NAME, "integrated_gpu_" + request["gpu_tier"])
            call = fn.spawn(request)
        except Exception:
            return _locked(c.observe_spawn, jid, dg, None)
        return _locked(c.observe_spawn, jid, dg, call.object_id)
    raise ValueError("Unknown integrated control action")


_NODES = None
_SNAPREF = {}


def _control(action, payload):
    result = modal.Function.from_name(APP_NAME, "integrated_control").remote(action, payload)
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(result["error"])
    return result


def _run(request):
    global _NODES
    entry_mono, entry_epoch = time.monotonic(), time.time()
    setup_timings = {}
    setup_checkpoint = entry_mono

    def mark_setup(stage):
        nonlocal setup_checkpoint
        now = time.monotonic()
        setup_timings[stage] = now - setup_checkpoint
        setup_checkpoint = now

    jid, dg = request["job_id"], request_digest(request)
    cid = modal.current_function_call_id()
    identity = {"job_id": jid, "digest": dg, "call_id": cid}
    mark_setup("identity")
    if not _control("begin_compute", identity):
        return {"duplicate_or_cancelled": True}
    mark_setup("begin_compute")
    persistence_started = False
    publisher = None
    try:
        from gpu_runtime import ProgressPublisher
        try:
            # Keep the job/call progress identity independent of the SnapRef
            # cache digest. Bind it once; callbacks run after SnapRef loading.
            progress_key = _progress_key(jid, dg, cid)
            publisher = ProgressPublisher(
                lambda update, progress_key=progress_key: progress_store.put.aio(progress_key, update))
        except Exception as exc:
            print("[modal_bridge] progress initialization failed:", type(exc).__name__, flush=True)
        if request["runtime_version"] != RUNTIME_ID:
            raise RuntimeError("Runtime changed")
        mark_setup("progress_init")
        transfer.reload()
        mark_setup("transfer_reload")
        models.reload()
        mark_setup("models_reload")
        # Only the six reviewed SnapRef modules are imported, not all custom nodes.
        hashes = request["snapref"]["source_hashes"]
        snap_class = None
        cold_runtime = _NODES is None
        if cold_runtime:
            from gpu_runtime import bootstrap
            _NODES = bootstrap(DISABLE_DYNAMIC, MODELS / "models")
        mark_setup("bootstrap")
        import folder_paths
        for kind, aliases in (("diffusion_models", ("unet",)), ("text_encoders", ("clip",))):
            for alias in aliases:
                folder_paths.add_model_folder_path(kind, str(MODELS / "models" / alias))
        mark_setup("model_paths")
        snapref_cache_hit = None
        if hashes:
            from gpu_runtime import load_snapref
            snapref_key = digest(hashes)
            snapref_cache_hit = snapref_key in _SNAPREF
            if not snapref_cache_hit:
                source = _snapref_source(hashes)
                target = Path(tempfile.mkdtemp(prefix="mb-snapref-"))
                for name, data in source.items():
                    (target / name).write_bytes(data)
                mark_setup("snapref_source")
                _SNAPREF[snapref_key] = load_snapref(target, hashes)
                mark_setup("snapref_import")
            snap_class = _SNAPREF[snapref_key]
        mark_setup("snapref_lookup")
        def read_asset(aid):
            folder = ROOT / "_assets/v1" / aid[:2] / aid
            return json.loads((folder / "manifest.json").read_bytes()), (folder / "data").read_bytes()
        from gpu_runtime import generate
        sampling_elapsed = None
        last_step_report = None
        last_sample = {}
        sample_callbacks = 0
        first_sample = None
        first_operator = True

        def progress(stage):
            nonlocal sampling_elapsed, first_operator
            if first_operator:
                mark_setup("generate_preflight")
                first_operator = False
            if stage == "sampling":
                sampling_elapsed = time.monotonic() - entry_mono
            # Operator phases are timing diagnostics, not sampler progress.

        def sampling_progress(step, total):
            nonlocal last_step_report, last_sample, first_sample, sample_callbacks
            sample_callbacks += 1
            now = time.monotonic()
            if first_sample is None:
                first_sample = (step, now)
            last_sample = {"step": step, "total": total}
            if step > first_sample[0]:
                per_step = (now - first_sample[1]) / (step - first_sample[0])
                last_sample.update(seconds_per_step=per_step, eta_s=per_step * (total - step))
            if publisher and (last_step_report is None or step >= total or now - last_step_report >= 2.0):
                publisher.publish(dict(last_sample, stage="sampling"))
                last_step_report = now

        manifest, blob, timings = generate(_NODES, request, read_asset, snap_class,
                                           progress=progress, sampling_progress=sampling_progress)
        import torch
        result = dict(job_id=jid, request_digest=dg, manifest=manifest,
                      timings_s=timings, setup_timings_s=setup_timings,
                      cold_runtime=cold_runtime, snapref_cache_hit=snapref_cache_hit,
                      gpu=torch.cuda.get_device_name(), comfyui_tag=TAG,
                      worker_entered_at=entry_epoch, sampling_start_s=sampling_elapsed,
                      worker_s=time.monotonic() - entry_mono)
        persistence_started = True
        persist_started_at = time.monotonic()
        progress("persisting")
        result["worker_progress"] = dict(callbacks=sample_callbacks, last_sample=last_sample,
                                         **(publisher.stats() if publisher else {}))
        folder = _result_path(jid)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "data").open("xb") as f:
            f.write(blob)
        with (folder / "result.json").open("x") as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)
        commit_started_at = time.monotonic()
        transfer.commit()
        commit_elapsed = time.monotonic() - commit_started_at
    except BaseException:
        # The commit result can be ambiguous. A durable result is recovered by status;
        # do not publish a false failure after starting persistence.
        try:
            if not persistence_started:
                _control("finish", dict(identity, status="failed"))
        except Exception:
            pass
        raise
    # No blocking CPU verification/receipt RPC while holding a GPU.
    # NAS status recovers the committed artifact and advances the journal.
    print("[modal_bridge] integrated worker trace:", json.dumps({
        "job_id": jid, "gpu": result["gpu"], "elapsed_s": time.monotonic() - entry_mono,
        "sampling_start_s": sampling_elapsed, "output_payload_bytes": len(blob),
        "setup_timings_s": setup_timings, "cold_runtime": cold_runtime,
        "snapref_cache_hit": snapref_cache_hit,
        "progress": result["worker_progress"],
        "persist_write_s": commit_started_at - persist_started_at,
        "commit_s": commit_elapsed,
        "images": manifest["asset"]["shape"][0]}, separators=(",", ":")), flush=True)
    return {"completed": True, "job_id": jid}


def _run_video(request):
    """Same journal, cancellation and recovery as an image job; the artifact is a video file."""
    global _NODES
    entry_mono, entry_epoch = time.monotonic(), time.time()
    jid, dg = request["job_id"], request_digest(request)
    cid = modal.current_function_call_id()
    identity = {"job_id": jid, "digest": dg, "call_id": cid}
    if not _control("begin_compute", identity):
        return {"duplicate_or_cancelled": True}
    persistence_started = False
    try:
        from gpu_runtime import ProgressPublisher
        from video_runtime import Context, describe
        job = REGISTRY.admit(request, RUNTIME_ID, TIERS)
        progress_key = _progress_key(jid, dg, cid)
        publisher = ProgressPublisher(lambda update: progress_store.put.aio(progress_key, update))
        transfer.reload()
        models.reload()
        cold_runtime = _NODES is None
        if cold_runtime:
            from gpu_runtime import bootstrap
            _NODES = bootstrap(DISABLE_DYNAMIC, MODELS / "models")
        import folder_paths
        import torch
        aliases = {"diffusion_models": ("diffusion_models", "unet"), "text_encoders": ("text_encoders", "clip")}
        for kind, _ in REGISTRY.required_models(job):
            for alias in aliases.get(kind, (kind,)):
                folder_paths.add_model_folder_path(kind, str(MODELS / "models" / alias))

        def read_asset(aid):
            folder = ROOT / "_assets/v1" / aid[:2] / aid
            return json.loads((folder / "manifest.json").read_bytes()), (folder / "data").read_bytes()

        with tempfile.TemporaryDirectory(prefix="mb-video-") as workdir:
            context = Context(job, _NODES, workdir, read_asset, publisher.publish)
            setup_s = time.monotonic() - entry_mono
            with torch.inference_mode():
                output = job.adapter.load().generate(job, context)
            manifest = describe(output)
            result = dict(job_id=jid, request_digest=dg, manifest=manifest, timings_s=context.timings,
                          setup_timings_s={"setup": setup_s}, cold_runtime=cold_runtime,
                          gpu=torch.cuda.get_device_name(), comfyui_tag=TAG, worker_entered_at=entry_epoch,
                          sampling_start_s=(None if context.sampling_started is None
                                            else context.sampling_started - entry_mono),
                          worker_progress=dict(context.steps, **publisher.stats()),
                          worker_s=time.monotonic() - entry_mono)
            encoded = json.dumps(result, separators=(",", ":"), allow_nan=False)
            persistence_started = True
            folder = _result_path(jid)
            folder.mkdir(parents=True, exist_ok=True)
            with open(output, "rb") as source, (folder / "data").open("xb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
        with (folder / "result.json").open("x") as f:
            f.write(encoded)
        transfer.commit()
    except BaseException:
        # As in _run: a started persistence may still have been committed; status decides.
        try:
            if not persistence_started:
                _control("finish", dict(identity, status="failed"))
        except Exception:
            pass
        raise
    print("[modal_bridge] integrated worker trace:", json.dumps(
        {**result, "elapsed_s": time.monotonic() - entry_mono}, separators=(",", ":")), flush=True)
    return {"completed": True, "job_id": jid}


def _execute(request):
    return _run_video(request) if is_video(request) else _run(request)


@app.function(gpu=TIERS["cheap"], **GPU_KW)
def integrated_gpu_cheap(request):
    return _execute(request)


@app.function(gpu=TIERS["primary"], **GPU_KW)
def integrated_gpu_primary(request):
    return _execute(request)


@app.function(gpu=TIERS["top"], **GPU_KW)
def integrated_gpu_top(request):
    return _execute(request)

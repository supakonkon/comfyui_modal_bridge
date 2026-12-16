"""NAS transport. The cloud Dict remains authoritative for cancellation/recovery."""
import base64
import hashlib
import io
import time

from . import contract, modal_client, modal_volume


def stage_inputs(cfg, job_id, images):
    """Immutable per-job assets; existing _outputs/<job> GC owns their lifetime."""
    if not contract.is_safe_job_id(job_id):
        raise ValueError("Invalid staging job ID")
    if not images:
        return []
    blobs = {}
    refs = []
    for item in images:
        raw = base64.b64decode(item["image"].split(",", 1)[-1], validate=True)
        digest = hashlib.sha256(raw).hexdigest()
        path = f"_outputs/{job_id}/_inputs/{digest}"
        blobs[path] = raw
        refs.append({"name": item["name"], "volume_path": path, "sha256": digest})
    vol = modal_volume.get_volume(cfg)
    # Repeated IDs overwrite only identical hash-addressed content.
    with vol.batch_upload(force=True) as batch:
        for path, raw in blobs.items():
            batch.put_file(io.BytesIO(raw), path)
    return refs


def sdk_identity(cfg):
    """Verify the SDK account/app matches the configured HTTP endpoint."""
    import modal
    modal_volume.apply_token(cfg)
    expected = modal_client._endpoint(cfg["modal_endpoint_base"], "health")
    actual = modal.Function.from_name(cfg["modal_app_name"], "health_endpoint").get_web_url()
    if not isinstance(actual, str) or actual.rstrip("/") != expected:
        raise RuntimeError("Modal SDK app identity does not match configured endpoint")


def select_worker(cfg, needs_gpu, gpu_class):
    primary = cfg.get("default_gpu") or "H100"
    cheap = cfg.get("cheap_gpu") or "L40S"
    top = cfg.get("top_gpu") or "B200"
    if not needs_gpu:
        return "ComfyWorkerCPU", "CPU", "cpu"
    if gpu_class == "cheap" and cheap != primary:
        return "ComfyWorkerCheap", cheap, "cheap"
    if gpu_class == "top" and top != primary:
        return "ComfyWorkerTop", top, "top"
    return "ComfyWorker", primary, "40g"


def submit_sdk(cfg, workflow, job_id, input_images, needs_gpu, gpu_class, local_nodes,
               *, identity_verified=False):
    """Use the same atomic reservation as /run. No retry/fallback after reservation."""
    import modal
    if not contract.is_safe_job_id(job_id):
        raise ValueError("Invalid SDK job ID")
    if not identity_verified:
        sdk_identity(cfg)
    app = cfg["modal_app_name"]
    worker_name, gpu, tier = select_worker(cfg, needs_gpu, gpu_class)
    worker = modal.Cls.from_name(app, worker_name)()
    state = modal.Dict.from_name(f"{app}-jobs")
    key = f"{job_id}:call"
    unknown_key = f"{job_id}:sdk_unknown"

    def unknown(exc):
        return modal_client.SubmitUnknown(
            f"SDK submission unconfirmed ({type(exc).__name__}); "
            f"check status/cancel for {job_id}; never resubmit with a new ID", job_id)

    try:
        prior = state.get(job_id)
        if isinstance(prior, dict) and prior.get("status"):
            if state.get(unknown_key) and state.get(key) == "pending":
                raise unknown(RuntimeError("pending SDK reservation"))
            return {"id": job_id, "status": prior["status"], "gpu": prior.get("gpu") or gpu,
                    "duplicate": True}
        if not state.put(key, "pending", skip_if_exists=True):
            raise unknown(RuntimeError("existing submission reservation"))
        state[job_id] = {"status": "queued", "queued_at": time.time(), "gpu": gpu,
                         "tier": tier, "delivery": {"mode": "desktop"},
                         "submit_transport": "sdk"}
    except modal_client.SubmitUnknown:
        raise
    except Exception as exc:
        raise unknown(exc) from exc
    try:
        call = worker.run.spawn(workflow, job_id, input_images,
                                {"mode": "desktop"}, local_nodes)
        state[key] = call.object_id
    except Exception as exc:
        try:
            state[unknown_key] = True
        except Exception:
            pass
        raise unknown(exc) from exc
    return {"id": job_id, "status": "queued", "gpu": gpu}

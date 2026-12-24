"""NAS integrated client: authenticated SDK, durable receipts, no new job on ambiguity."""
from __future__ import annotations
import ast
import hashlib
import io
import json
from pathlib import Path
import threading
import time
import uuid

from . import config, local_nodes, modal_comm, modal_volume
from .integrated_cache import LocalCache, TERMINAL
from .modal_comm import jobs as job_routes
from .modal_app.generation_contract import digest, request_digest, required_models, SNAPREF_FILES, SOCKETS, STYLE_ASSET, runtime_identity
from .modal_app.tensor_codec import identify, encode_raw
from .private_json import atomic_write_json

HERE = Path(__file__).resolve().parent
SOURCES = ("generation_contract", "tensor_codec", "integrated_control", "gpu_runtime", "integrated_service")
_PREP_LOCK = threading.Lock()
_TERMINAL = {"failed", "cancelled"}


# The native node progress is a sampler count, never a phase estimate.
def queue_progress(previous, stage, detail=None):
    if stage != "running" or not isinstance(detail, dict) or detail.get("stage") != "sampling":
        return previous
    step, total = detail.get("step"), detail.get("total")
    if type(step) is not int or type(total) is not int or not 0 <= step <= total or total <= 0:
        return previous
    if previous is not None and (total != previous[1] or step < previous[0]):
        return previous
    return step, total


def _code_id():
    return digest({name: hashlib.sha256((HERE / "modal_app" / (name + ".py")).read_bytes()).hexdigest()
                   for name in SOURCES})


def snapref_hashes():
    path = HERE.parent / "snapref"
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in SNAPREF_FILES}


def check_style_batch_snapref(path=None):
    """Fail on the NAS before staging a paid job if the required factory is absent."""
    path = Path(path) if path is not None else HERE.parent / "snapref"
    try:
        for filename, name, args in (
                ("mix.py", "make_engine", ["core", "rules", "attention"]),
                ("mix_rules.py", "row_classes", ["weights", "flags", "rows_per_flag", "negative", "off"])):
            source = ast.parse((path / filename).read_text(encoding="utf-8"))
            if not any(isinstance(node, ast.FunctionDef) and node.name == name and
                       [a.arg for a in node.args.args] == args for node in source.body):
                raise ValueError(name)
    except (OSError, SyntaxError, ValueError) as exc:
        raise RuntimeError("Installed SnapRef lacks the compatible Style batch factory/rules; "
                           "no Modal job submitted. Update to a compatible SnapRef version.") from exc


def read_runtime_health(cfg, modal_sdk=None):
    """Authenticated CPU-only runtime check; never spawn or deploy a worker."""
    if modal_sdk is None:
        modal_sdk = modal_comm.sdk(cfg)
    control = modal_sdk.Function.from_name(cfg["modal_app_name"], "integrated_control")
    health = control.remote("health", {})
    if not isinstance(health, dict):
        raise RuntimeError("Invalid integrated runtime health response")
    return control, health


def expected_runtime(cfg):
    """Calculate the deployment identity without a cloud round trip."""
    tag = cfg.get("comfyui_tag_pin") or cfg.get("comfyui_tag")
    if not tag:
        raise RuntimeError("Deploy from Modal Setup to select the ComfyUI tag")
    volume = cfg["modal_volume_name"]
    metadata = {"app_name": cfg["modal_app_name"], "code_id": _code_id(), "tag": tag,
                "tiers": {t: cfg[field] for t, field in
                          (("cheap", "cheap_gpu"), ("primary", "default_gpu"), ("top", "top_gpu"))},
                "model_volume": volume, "transfer_volume": volume + "-transfer",
                "disable_dynamic_vram": bool(cfg.get("disable_dynamic_vram", False)),
                "scaledown_window": int(cfg.get("scaledown_window", 12)),
                "worker_timeout_sec": int(cfg.get("worker_timeout_sec", 1200))}
    return dict(metadata, runtime_id=runtime_identity(metadata))


def verify_runtime_health(cfg, health, recovery=False):
    """Compare actual deployment to the current local code and setup settings."""
    if health.get("app_name") != cfg["modal_app_name"]:
        raise RuntimeError("Integrated app mismatch")
    expected_volume = cfg["modal_volume_name"]
    if (health.get("model_volume") != expected_volume
            or health.get("transfer_volume") != expected_volume + "-transfer"):
        raise RuntimeError("Integrated Volume mismatch")
    if recovery:
        return
    if health.get("code_id") != _code_id():
        raise RuntimeError("Integrated runtime differs from NAS; redeploy from Modal Setup")
    for t, field in (("cheap", "cheap_gpu"), ("primary", "default_gpu"), ("top", "top_gpu")):
        if health.get("tiers", {}).get(t) != cfg[field]:
            raise RuntimeError("GPU setting changed; redeploy from Modal Setup")
    if (bool(cfg.get("disable_dynamic_vram", False)) != health.get("disable_dynamic_vram")
            or int(cfg.get("scaledown_window", 12)) != health.get("scaledown_window")
            or int(cfg.get("worker_timeout_sec", 1200)) != health.get("worker_timeout_sec")):
        raise RuntimeError("Runtime setting changed; redeploy from Modal Setup")
    tag = cfg.get("comfyui_tag_pin") or cfg.get("comfyui_tag")
    if tag and health.get("tag") != tag:
        raise RuntimeError("ComfyUI tag mismatch; redeploy from Modal Setup")
    if health.get("runtime_id") != runtime_identity(health):
        raise RuntimeError("Integrated runtime identity inconsistent")


def check_integrated_runtime(cfg, modal_sdk=None):
    _, health = read_runtime_health(cfg, modal_sdk)
    verify_runtime_health(cfg, health)
    # Whitelist only public operational metadata; never log credentials.
    return {k: health[k] for k in ("app_name", "code_id", "runtime_id", "tag", "tiers",
                                    "model_volume", "transfer_volume",
                                    "disable_dynamic_vram", "scaledown_window",
                                    "worker_timeout_sec")}


def select_gpu_tier(tier, deployed_tiers, batch_size):
    """Integrated image generation Auto: select an already-deployed worker.

    Fixed tiers are authoritative. Do not invent a new GPU or submit a
    second job if the requested GPU is unavailable.
    """
    if tier in ("cheap", "primary", "top"):
        return tier
    if tier != "auto":
        raise RuntimeError("Select Auto, Cheap, Primary or Top in Modal Setup")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Invalid integrated batch size")
    wanted = {"L4"} if batch_size == 1 else {"A10", "A10G"}
    for candidate in ("cheap", "primary", "top"):
        name = str(deployed_tiers.get(candidate, "")).strip().upper()
        if name in wanted:
            return candidate
    label = "L4" if batch_size == 1 else "A10/A10G"
    raise RuntimeError(f"Auto requires a deployed {label} tier; choose a fixed GPU "
                       "or configure that tier in Modal Setup and deploy")


class Client:
    def __init__(self, cfg=None, recovery=False):
        # This config snapshot fixes the VPN profile for the whole job.
        self.cfg = cfg if cfg is not None else config.load_config()
        modal = modal_comm.sdk(self.cfg)
        app = self.cfg["modal_app_name"]
        if recovery:
            self.control, self.health = read_runtime_health(self.cfg, modal)
            verify_runtime_health(self.cfg, self.health, recovery=True)
        else:
            # Reserve validates this exact fingerprint against the deployed
            # runtime BEFORE staging or spawning. No separate health RPC per job.
            self.health = expected_runtime(self.cfg)
            self.control = modal.Function.from_name(app, "integrated_control")
        tier = self.cfg.get("gpu_tier")
        if not recovery and tier not in ("auto", "cheap", "primary", "top"):
            raise RuntimeError("Select Auto, Cheap, Primary or Top in Modal Setup")
        if not recovery and self.cfg.get("use_sage_attention"):
            raise RuntimeError("Pure runtime does not install SageAttention; disable that setting")
        self.tier = tier
        self.volume = modal.Volume.from_name(self.health["transfer_volume"], create_if_missing=False)
        self.cache = LocalCache(config._config_path().parent / "integrated")
        self.remote_identity = {"app": app, "workspace": self.cfg.get("modal_workspace", ""),
                                "volume": self.health["transfer_volume"]}

    def _pin_route(self, jid):
        """Remember this job's route for a later cancel. Local only: never part of the request or its digest."""
        if self.cfg.get(modal_comm.PROFILE_KEY):    # without a selection nothing can be sent anyway
            job_routes.pin(config._config_path().parent / job_routes.FILE_NAME, jid, self.cfg, atomic_write_json)

    def _finish_route(self, jid, dg):
        try:
            if self.cache.status(jid, dg) in TERMINAL:
                job_routes.finish(config._config_path().parent / job_routes.FILE_NAME, jid, atomic_write_json)
        except Exception as exc:
            print("[modal_bridge] job route cleanup deferred:", type(exc).__name__, flush=True)

    def call(self, action, identity=None, **kwargs):
        data = dict(identity or {}, **kwargs)
        result = self.control.remote(action, data)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(result["error"])
        return result

    def prepare_models(self, request):
        from .routes import _local_model_resolver
        required = [{"type": kind, "filename": name} for kind, name in required_models(request)]
        with _PREP_LOCK:
            check = modal_volume.check_models(self.cfg, required, _local_model_resolver())
            if check["downloading"] or check["missing_no_source"]:
                raise RuntimeError("Required model missing or still downloading")
            if check["missing_local"]:
                if not self.cfg.get("auto_sync_models", True):
                    raise RuntimeError("Model sync required before generating")
                modal_volume.upload_models(self.cfg, check["missing_local"])
                check = modal_volume.check_models(self.cfg, required, _local_model_resolver())
                if len(check["present"]) != len(required):
                    raise RuntimeError("Model sync did not complete")
            if request["snapref"]["source_hashes"]:
                local = local_nodes.expected_digests(["snapref"], HERE.parent)
                remote = local_nodes.volume_digests(self.cfg, ["snapref"])
                if local != remote:
                    if not self.cfg.get("auto_check_nodes", True):
                        raise RuntimeError("SnapRef source sync required")
                    uploaded = local_nodes.upload_local_nodes(self.cfg, ["snapref"], HERE.parent)
                    if uploaded["failed"] or not uploaded["uploaded"]:
                        raise RuntimeError("SnapRef source sync failed")
                    if snapref_hashes() != request["snapref"]["source_hashes"]:
                        raise RuntimeError("SnapRef changed during preparation")

    def _prepare_assets(self, missing, identity, encoded):
        staged = []
        payload_bytes = 0
        if missing:
            with self.volume.batch_upload() as batch:
                for aid in missing:
                    manifest, blob = encoded[aid]
                    upload = uuid.uuid4().hex + uuid.uuid4().hex
                    batch.put_file(io.BytesIO(blob), "/_staging/" + upload + "/data")
                    staged.append({"upload_id": upload, "manifest": manifest})
                    payload_bytes += len(blob)
        result = self.call("prepare", identity, staged=staged,
                           half_life_days=float(self.cfg.get("asset_cache_frequency_half_life_days", 14)))
        return result, payload_bytes

    def _gc(self):
        policy = dict(half_life_days=float(self.cfg.get("asset_cache_frequency_half_life_days", 14)),
                      recency_days=float(self.cfg.get("asset_cache_recency_half_life_days", 2)),
                      recency_weight=float(self.cfg.get("asset_cache_recency_weight", 2)))
        try:
            self.cache.gc(max_entries=int(self.cfg.get("asset_cache_nas_max_entries", 200)), **policy)
            self.call("gc", max_entries=int(self.cfg.get("asset_cache_modal_max_entries", 1000)), **policy)
        except Exception as exc:
            print("[modal_bridge] integrated cache GC deferred:", type(exc).__name__, flush=True)

    def _record_acceptance(self, jid, dg, history, accepted):
        if self.cache.history_done(jid, dg):
            return
        if history and accepted is None:
            return
        try:
            if accepted:
                accepted(jid, history)
            self.cache.mark_history_done(jid, dg)
        except Exception as exc:
            print("[modal_bridge] integrated history update deferred:", type(exc).__name__, flush=True)

    def _receive(self, jid, dg, job):
        identity = dict(job_id=jid, digest=dg)
        meta = job.get("result")
        if meta is None or job.get("result_deleting"):
            raise RuntimeError("Previously received result expired; refusing to regenerate job " + jid)
        if meta["job_id"] != jid or meta["request_digest"] != dg:
            raise RuntimeError("Modal result identity mismatch")
        blob = b"".join(self.volume.read_file("/_integrated_outputs/" + jid + "/data"))
        execution = {k: meta[k] for k in ("gpu", "comfyui_tag", "timings_s", "worker_entered_at",
                                          "sampling_start_s", "worker_s", "setup_timings_s",
                                          "cold_runtime", "snapref_cache_hit", "worker_progress") if k in meta}
        execution["result_shape"] = meta["manifest"]["asset"]["shape"]
        result = self.cache.save_result(jid, dg, meta["manifest"], blob, metadata=execution)
        try:
            if self.call("ack", identity):
                self.cache.status(jid, dg, "received")
        except Exception:
            print("[modal_bridge] result saved; ACK pending", flush=True)
        return result

    @classmethod
    def result_settings(cls, jid):
        return LocalCache(config._config_path().parent / "integrated").settings(jid)

    @classmethod
    def recover(cls, jid, accepted=None):
        """Observe and receive an existing job. Never reserve, prepare or spawn."""
        import re
        if not isinstance(jid, str) or not re.fullmatch(r"[0-9a-f]{64}", jid):
            raise ValueError("Enter the existing integrated job ID")
        cache = LocalCache(config._config_path().parent / "integrated")
        job = cache.lookup(jid)
        dg = job["digest"]
        result = cache.result(jid, dg)
        if result is not None and job["status"] == "received":
            if not cache.history_done(jid, dg) and (accepted or not job["history"]):
                if accepted:
                    accepted(jid, job["history"])
                cache.mark_history_done(jid, dg)
            return result
        client = cls(recovery=True)
        if client.remote_identity != job["remote"]:
            raise RuntimeError("Recovery requires the original Modal app and Transfer Volume")
        identity = dict(job_id=jid, digest=dg)
        if result is not None:
            if client.call("ack", identity):
                cache.status(jid, dg, "received")
            client._record_acceptance(jid, dg, job["history"], accepted)
            return result
        remote = client.call("status", identity)
        if not remote:
            raise RuntimeError("Existing job is not visible on Modal; no job submitted")
        state = remote["status"]
        cache.status(jid, dg, state)
        if state in ("queued", "running", "completed", "received") or remote.get("call_id"):
            client._record_acceptance(jid, dg, job["history"], accepted)
        try:
            if state in ("completed", "received"):
                return client._receive(jid, dg, remote)
        finally:
            client._finish_route(jid, dg)
        raise RuntimeError("Existing job " + jid + " is " + state + "; recovery never submits GPU work")

    @classmethod
    def cancel(cls, jid, cfg=None):
        """Cancel an existing job on cfg's route (chosen by routes._cancel). Never submits."""
        cache = LocalCache(config._config_path().parent / "integrated")
        job = cache.lookup(jid)
        client = cls(cfg, recovery=True)
        if client.remote_identity != job["remote"]:
            raise RuntimeError("Cancellation requires the original Modal app and Transfer Volume")
        remote = client.call("cancel", dict(job_id=jid, digest=job["digest"]))
        if not remote:
            return {"status": "not_found"}
        if remote["status"] in _TERMINAL:
            cache.status(jid, job["digest"], remote["status"])
        return {"status": remote["status"]}

    def generate(self, request, encoded, history=(), accepted=None, progress=None,
                 started_at=None, refresh_ids=None):
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.model_management import InterruptProcessingException
        started_at = time.monotonic() if started_at is None else started_at
        trace = {"asset_hits": None, "asset_misses": None, "upload_payload_bytes": None,
                 "nas_asset_hits": len(encoded) - len(refresh_ids) if refresh_ids is not None else None,
                 "nas_asset_misses": len(refresh_ids) if refresh_ids is not None else None}
        request["runtime_version"] = self.health["runtime_id"]
        selected_tier = select_gpu_tier(self.tier, self.health.get("tiers", {}), request["sampling"]["batch_size"])
        request["gpu_tier"] = selected_tier
        print(f"[modal_bridge] Integrated GPU routing: {self.tier} -> {selected_tier} "
              f"({self.health.get('tiers', {}).get(selected_tier, '?')}; batch {request['sampling']['batch_size']})", flush=True)
        dg, jid = request_digest(request), request["job_id"]
        identity = dict(job_id=jid, digest=dg)
        self.cache.reserve(request, encoded, history,
                           float(self.cfg.get("asset_cache_frequency_half_life_days", 14)), self.remote_identity,
                           refresh_ids=refresh_ids)
        print("[modal_bridge] integrated job:", jid, flush=True)
        result = self.cache.result(jid, dg)
        if result is not None:
            if accepted and not self.cache.history_done(jid, dg):
                accepted(jid, self.cache.history(jid, dg))
                self.cache.mark_history_done(jid, dg)
            # A previous ACK may have been lost; never regenerate an already received result.
            try:
                if self.call("ack", identity):
                    self.cache.status(jid, dg, "received")
            except Exception:
                pass
            return result
        self._pin_route(jid)        # before anything is sent for this job
        def report(stage, detail=None):
            throw_exception_if_processing_interrupted()
            if progress:
                progress(stage, detail)
        owned_preparation = False
        try:
            report("preparing")
            job = self.call("reserve", request=request)
            state = job["status"]
            if state == "preparing":
                owned_preparation = bool(job.get("new"))
                self.prepare_models(request)
                prepared, payload_bytes = self._prepare_assets(job["missing"], identity, encoded)
                state = prepared["status"]
                owned_preparation = False
                trace.update(asset_hits=len(job["assets"]) - len(job["missing"]),
                             asset_misses=len(job["missing"]), upload_payload_bytes=payload_bytes,
                             ready_s=time.monotonic() - started_at)
            if state == "prepared" and self.cache.status(jid, dg) not in ("submitting", "unknown", "queued", "running"):
                report("submitting")
                self.cache.status(jid, dg, "submitting")
                try:
                    self.call("submit", identity, request=request)
                except Exception as exc:
                    if isinstance(exc, modal_comm.CommError) and not exc.sent:
                        # Refused before leaving the NAS: nothing to observe, and no GPU was started.
                        self.cache.status(jid, dg, "prepared")
                        raise
                    # The request may have crossed the network. Observe only; no new ID/spawn.
                    self.cache.status(jid, dg, "unknown")
            timeout = max(180, int(self.cfg.get("worker_timeout_sec", 1200)) + 360)
            deadline = time.monotonic() + timeout
            last_contact = time.monotonic()
            # Queue wait is not worker execution time. Begin the bound on observed running.
            seen_accept = False
            last_state = None
            last_progress = None
            progress_updates = 0
            status_polls = status_errors = 0
            last_sampling_progress = None
            last_error = None
            while deadline is None or time.monotonic() < deadline:
                throw_exception_if_processing_interrupted()
                status_polls += 1
                try:
                    job = self.call("status", identity)
                except Exception as exc:
                    status_errors += 1
                    last_error = exc
                    if time.monotonic() - last_contact >= timeout:
                        break
                    time.sleep(1.5)
                    continue
                last_contact = time.monotonic()
                last_error = None
                if not job:
                    time.sleep(1.5)
                    continue
                state = job["status"]
                if state == "running" and last_state != "running":
                    deadline = time.monotonic() + timeout
                if state in ("unknown", "submitting", "prepared") and deadline is None:
                    # Ambiguous submission must not block the Queue forever.
                    deadline = time.monotonic() + timeout
                if state == "queued":
                    deadline = None
                changed = state != last_state
                if changed:
                    self.cache.status(jid, dg, state)
                    last_state = state
                detail = job.get("progress")
                if state == "running" and isinstance(detail, dict):
                    # Only new observed counts reach ComfyUI's native bar.
                    if detail != last_progress:
                        report("running", detail)
                        last_progress = detail
                        progress_updates += 1
                        if detail.get("stage") in ("sampling", "decode", "result_encode", "persisting"):
                            step, total = detail.get("step"), detail.get("total")
                            if type(step) is int and type(total) is int and 0 <= step <= total and total > 0:
                                last_sampling_progress = {"step": step, "total": total}
                elif changed:
                    report(state)
                if (state in ("queued", "running", "completed", "received")
                        or job.get("call_id")) and not seen_accept:
                    if accepted:
                        try:
                            accepted(jid, history)
                            self.cache.mark_history_done(jid, dg)
                            seen_accept = True
                        except Exception as exc:
                            print("[modal_bridge] integrated history update deferred:", type(exc).__name__, flush=True)
                    else:
                        self.cache.mark_history_done(jid, dg)
                        seen_accept = True
                if state in _TERMINAL:
                    raise RuntimeError("Modal job " + jid + " " + state)
                if state in ("completed", "received"):
                    report("fetching")
                    meta = job.get("result") or {}
                    result = self._receive(jid, dg, job)
                    trace.update(job_id=jid, gpu=meta.get("gpu"), tier=selected_tier,
                                 receive_s=time.monotonic() - started_at,
                                 output_payload_bytes=(meta.get("manifest") or {}).get("byte_length"),
                                 worker_entered_at=meta.get("worker_entered_at"),
                                 worker_sampling_start_s=meta.get("sampling_start_s"),
                                 worker_before_commit_s=meta.get("worker_s"),
                                 worker_stages_s=meta.get("timings_s"),
                                 worker_setup_s=meta.get("setup_timings_s"),
                                 worker_cold_runtime=meta.get("cold_runtime"),
                                 worker_snapref_cache_hit=meta.get("snapref_cache_hit"),
                                 progress_updates=progress_updates,
                                 status_polls=status_polls, status_errors=status_errors,
                                 last_remote_progress=last_progress,
                                 last_sampling_progress=last_sampling_progress,
                                 worker_progress=meta.get("worker_progress"),
                                 images=int(result.shape[0]))
                    print("[modal_bridge] integrated job trace:",
                          json.dumps(trace, separators=(",", ":")), flush=True)
                    self._gc()
                    return result
                time.sleep(max(0.5, float(self.cfg.get("poll_interval_sec", 1.5))))
            self.cache.status(jid, dg, "unknown")
            why = f" ([{last_error.kind}] {last_error})" if isinstance(last_error, modal_comm.CommError) else ""
            raise RuntimeError("Modal job outcome unresolved; retained job ID " + jid + why)
        except InterruptProcessingException:
            try:
                job = self.call("cancel", identity)
                if job and job["status"] in _TERMINAL:
                    self.cache.status(jid, dg, job["status"])
            finally:
                raise
        except Exception:
            if owned_preparation:
                try:
                    job = self.call("abort_preparation", identity)
                    if job and job["status"] in _TERMINAL:
                        self.cache.status(jid, dg, job["status"])
                except Exception:
                    # The original error remains authoritative; never release
                    # local pins if the coordinator outcome is uncertain.
                    pass
            raise
        finally:
            self._finish_route(jid, dg)


def encode_inputs(values, cache):
    descriptors, encoded, refresh_ids = {}, {}, set()
    for socket in (*SOCKETS, *sorted(k for k in values if STYLE_ASSET.fullmatch(k))):
        value = values.get(socket)
        if value is None:
            continue
        asset, raw = identify(value.detach().cpu().numpy(), "BHW" if socket == "init_mask" else "BHWC")
        aid = asset["id"]
        descriptors[socket] = asset
        if aid in encoded:
            continue
        cached = cache.cached_asset(asset)
        if cached is None:
            cached = encode_raw(asset, raw)
            refresh_ids.add(aid)
        encoded[aid] = cached
    return descriptors, encoded, refresh_ids


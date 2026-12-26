"""CPU-side durable job reservation and asset pin/GC transaction core.

All mutators must use this coordinator, with the SAME named Modal Dict and
Transfer Volume across deployments. Only the coordinator writes the journal.
Workers write immutable, job-specific result objects, never the journal.
Do not mount this as a writable SQLite database across containers.
"""
from __future__ import annotations
import contextlib
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import time
import uuid
try:
    from .generation_contract import HEX, JOB, canonical
    from .tensor_codec import decode
    from .video_contract import request_digest
except ImportError:
    from generation_contract import HEX, JOB, canonical
    from tensor_codec import decode
    from video_contract import request_digest

TERMINAL = {"completed", "received", "failed", "cancelled"}
LOCK = "integrated-v1:journal"
ACTIVE = {"preparing", "prepared", "submitting", "queued", "running", "unknown"}


class Busy(RuntimeError):
    pass


class Coordinator:
    def __init__(self, root, volume, locks, owner=None):
        self.root = Path(root)
        self.volume = volume
        self.locks = locks
        self.journal = self.root / "_control/v1.json"
        self.owner = owner
        self._mutating = False

    def _read_state(self):
        self.volume.reload()
        if not self.journal.exists():
            return {"version": 1, "jobs": {}, "assets": {}}
        state = json.loads(self.journal.read_bytes())
        if (state.get("version") != 1 or not isinstance(state.get("jobs"), dict)
                or not isinstance(state.get("assets"), dict)):
            raise RuntimeError("Invalid coordinator journal")
        return state

    def _mark_dirty(self):
        # Record the possibility of pending Volume writes BEFORE touching the
        # Volume. A lost commit response must never be mistaken for a clean lock.
        if self._mutating:
            return
        self._mutating = True
        self._phase("dirty")

    def _phase(self, phase):
        if self.locks.get(LOCK) != self._token:
            raise RuntimeError("Coordinator ownership lost")
        token = dict(self._token, phase=phase)
        self.locks.put(LOCK, token)
        self._token = token

    def recover_clean_lock(self, owner_finished):
        """Reclaim only a clean lock whose exact owner is positively terminal.

        Modal Dict has atomic put-if-absent, not compare-and-delete. A claim
        scoped to the old nonce prevents two recoverers from deleting a new
        owner's lock. Dirty/old-format locks and ambiguous observations remain
        fail-closed, since a pending Volume commit may still become visible.
        """
        old = self.locks.get(LOCK)
        if (not isinstance(old, dict) or old.get("phase") != "clean"
                or not old.get("owner") or not isinstance(old.get("nonce"), str)
                or not re.fullmatch(r"[0-9a-f]{32}", old["nonce"])):
            return False
        if not owner_finished(old["owner"]):
            return False
        claim_key = LOCK + ":recovery:" + old["nonce"]
        claim = {"nonce": uuid.uuid4().hex, "owner": self.owner}
        if not self.locks.put(claim_key, claim, skip_if_exists=True):
            return False
        removing = False
        try:
            if self.locks.get(LOCK) != old:
                return False
            self._read_state()
            if self.locks.get(LOCK) != old:
                return False
            removing = True
            self.locks.pop(LOCK)
            removing = False
            return True
        finally:
            # If remove had an ambiguous outcome, keep the claim. A new
            # transaction can still acquire LOCK once it is actually absent.
            if not removing and self.locks.get(claim_key) == claim:
                self.locks.pop(claim_key)

    @contextlib.contextmanager
    def transaction(self):
        self._token = {"nonce": uuid.uuid4().hex, "owner": self.owner,
                       "at": time.time(), "phase": "clean"}
        self._mutating = False
        if not self.locks.put(LOCK, self._token, skip_if_exists=True):
            raise Busy("Coordinator busy; retry observation only")
        clean = False
        try:
            yield self._read_state()
            clean = True
        finally:
            if clean or not self._mutating:
                if self._mutating:
                    # Every mutation returned after its explicit commit.
                    self._phase("clean")
                if self.locks.get(LOCK) != self._token:
                    raise RuntimeError("Coordinator ownership lost")
                self.locks.pop(LOCK)

    def save(self, state):
        self._mark_dirty()
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        temp = self.journal.with_name(".journal-" + uuid.uuid4().hex)
        with temp.open("xb") as f:
            f.write(canonical(state))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, self.journal)
        self.volume.commit()

    def asset_path(self, asset_id):
        if not isinstance(asset_id, str) or not HEX.fullmatch(asset_id):
            raise ValueError("Invalid asset ID")
        return self.root / "_assets/v1" / asset_id[:2] / asset_id

    def _asset_present(self, state, aid, verify_bytes=False):
        entry = state["assets"].get(aid)
        if not entry or entry.get("deleting"):
            return False
        target = self.asset_path(aid)
        manifest = entry["manifest"]
        try:
            if json.loads((target / "manifest.json").read_bytes()) != manifest:
                return False
            data = target / "data"
            if data.stat().st_size != manifest["byte_length"]:
                return False
            if verify_bytes:
                checksum = hashlib.sha256()
                with data.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(chunk)
                if checksum.hexdigest() != manifest["sha256"]:
                    return False
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return True

    def _missing(self, state, job):
        return [aid for aid in job["assets"] if not self._asset_present(state, aid, verify_bytes=True)]

    def reserve(self, request):
        """Pin all requested IDs, even misses, before staging or GC can run."""
        digest = request_digest(request)
        jid = request["job_id"]
        assets = {a["id"]: a for a in request["assets"].values()}
        if any(assets[a["id"]] != a for a in request["assets"].values()):
            raise ValueError("Conflicting descriptors")
        with self.transaction() as state:
            previous = state["jobs"].get(jid)
            if previous:
                if previous["digest"] != digest:
                    return {"error": "request digest conflict"}
                response = {"new": False, **previous}
                if previous["status"] == "preparing":
                    response["missing"] = self._missing(state, previous)
                return response
            for aid, descriptor in assets.items():
                entry = state["assets"].get(aid)
                if entry and entry["manifest"]["asset"] != descriptor:
                    return {"error": "asset descriptor conflict"}
            job = dict(digest=digest, status="preparing", assets=sorted(assets),
                       descriptors=assets, created_at=time.time(), call_id=None,
                       cancel_requested=False)
            state["jobs"][jid] = job
            missing = self._missing(state, job)
            self.save(state)
            return {"new": True, **job, "missing": missing}

    def prepare(self, jid, digest, half_life_days=14, staged=None):
        """Publish all misses and prepare once, under the same journal lock.

        The NAS uploads the batch before calling this method. Validate the
        entire set before touching the Volume. Existing valid objects can be
        shared by overlapping jobs without replacing or recounting them.
        """
        if not math.isfinite(half_life_days) or half_life_days <= 0:
            raise ValueError("Invalid frequency half-life")
        staged = [] if staged is None else staged
        if not isinstance(staged, list):
            raise ValueError("Invalid staged batch")
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job:
                return {"error": "unknown job or digest"}
            if job["status"] != "preparing":
                return dict(job)
            uploads = {}
            upload_ids = set()
            for item in staged:
                upload, manifest = item["upload_id"], item["manifest"]
                aid = manifest["asset"]["id"]
                if (not isinstance(upload, str) or not HEX.fullmatch(upload)
                        or upload in upload_ids or aid in uploads
                        or job["descriptors"].get(aid) != manifest["asset"]):
                    return {"error": "invalid staged batch identity"}
                upload_ids.add(upload)
                uploads[aid] = (upload, manifest)
            replacements = {}
            for aid, descriptor in job["descriptors"].items():
                entry = state["assets"].get(aid)
                if entry and entry["manifest"]["asset"] != descriptor:
                    return {"error": "asset descriptor conflict"}
                if self._asset_present(state, aid, verify_bytes=aid in uploads):
                    continue
                if aid not in uploads:
                    return {"error": "asset no longer present; reserve again", "asset": aid}
                upload, manifest = uploads[aid]
                source = self.root / "_staging" / upload / "data"
                try:
                    blob = source.read_bytes()
                    decode(manifest, blob)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    return {"error": "invalid staged object: " + type(exc).__name__}
                replacements[aid] = (source, manifest)
            now = time.time()
            self._mark_dirty()
            for aid, (source, manifest) in replacements.items():
                target = self.asset_path(aid)
                target.mkdir(parents=True, exist_ok=True)
                temp = target / (".manifest-" + uuid.uuid4().hex)
                temp.write_bytes(canonical(manifest))
                os.replace(source, target / "data")
                os.replace(temp, target / "manifest.json")
                entry = state["assets"].get(aid, {})
                entry.update(manifest=manifest, frequency=entry.get("frequency", 0.0),
                             last_used=entry.get("last_used", 0.0), score_at=entry.get("score_at", now))
                entry.pop("deleting", None)
                state["assets"][aid] = entry
            for aid in job["assets"]:
                entry = state["assets"][aid]
                elapsed = max(0.0, now - entry["score_at"])
                entry["frequency"] = entry["frequency"] * 2**(-elapsed/(86400*half_life_days)) + 1
                entry.update(last_used=now, score_at=now)
            for upload in upload_ids:
                source_dir = self.root / "_staging" / upload
                if source_dir.exists():
                    shutil.rmtree(source_dir)
            job.update(status="prepared", prepared_at=now)
            job.pop("descriptors", None)
            # One Volume commit publishes the objects and the prepared journal.
            self.save(state)
            return dict(job)

    def _job(self, state, jid, digest):
        if not isinstance(jid, str) or not JOB.fullmatch(jid):
            raise ValueError("Invalid job ID")
        job = state["jobs"].get(jid)
        if not job or job["digest"] != digest:
            return None
        return job

    def abort_preparation(self, jid, digest):
        """Release pins only before begin_spawn, under its same lock."""
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job:
                return None
            if job["status"] in ("preparing", "prepared"):
                job.update(status="failed", completed_at=time.time())
                self.save(state)
            return dict(job)

    def begin_spawn(self, jid, digest):
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job or job["status"] != "prepared" or job["cancel_requested"]:
                return False
            job.update(status="submitting", spawn_at=time.time())
            self.save(state)
            return True

    def observe_spawn(self, jid, digest, call_id=None):
        """Unknown is durable. Neither unknown nor queued may re-enter begin_spawn."""
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job:
                return {"error": "unknown job or digest"}
            if call_id:
                if job["call_id"] and job["call_id"] != call_id:
                    return {"error": "call ID conflict"}
                job["call_id"] = call_id
            if job["status"] in ("submitting", "unknown"):
                job["status"] = "queued" if call_id else "unknown"
            self.save(state)
            return dict(job)

    def begin_compute(self, jid, digest, call_id):
        """Worker must obtain this durable transition before starting any compute."""
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job or job["status"] not in ("submitting", "queued", "unknown"):
                return False
            if not call_id or (job["call_id"] and job["call_id"] != call_id):
                return False
            job["call_id"] = call_id
            if job["cancel_requested"]:
                job.update(status="cancelled", completed_at=time.time())
                self.save(state)
                return False
            job.update(status="running", started_at=time.time())
            self.save(state)
            return True

    def finish(self, jid, digest, call_id, status, result=None):
        """Completed is legal only after immutable result object was committed by worker."""
        if status not in ("completed", "failed", "cancelled"):
            raise ValueError("Invalid terminal status")
        if status == "completed" and not isinstance(result, dict):
            raise ValueError("Result manifest required")
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job or job["call_id"] != call_id:
                return False
            # A Volume commit may become visible after a terminal SDK result
            # or cancellation. Recover the immutable result, not a new run.
            late_result = (status == "completed" and job["status"] in ("failed", "cancelled")
                           and job.get("started_at") and not job.get("result"))
            if job["status"] != "running" and not late_result:
                return False
            job.update(status=status, completed_at=time.time(), result=result)
            self.save(state)
            return True

    def reconcile_terminal(self, jid, digest, call_id, status):
        if status not in ("failed", "cancelled"):
            raise ValueError("Invalid terminal observation")
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job or job["status"] not in ("submitting", "queued", "running", "unknown") or job["call_id"] != call_id:
                return False
            job.update(status=status, completed_at=time.time())
            self.save(state)
            return True

    def request_cancel(self, jid, digest):
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job:
                return {"error": "unknown job or digest"}
            if job["status"] not in TERMINAL:
                job["cancel_requested"] = True
                if job["status"] in ("preparing", "prepared"):
                    job.update(status="cancelled", completed_at=time.time())
                self.save(state)
            return dict(job)

    def acknowledge(self, jid, digest):
        """Call only after NAS durable receipt. Keep the identity tombstone indefinitely."""
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            if not job or job["status"] not in ("completed", "received"):
                return False
            job.update(status="received", received_at=job.get("received_at") or time.time())
            self.save(state)
            return True

    def status(self, jid, digest):
        with self.transaction() as state:
            job = self._job(state, jid, digest)
            return dict(job) if job else None

    def gc(self, max_entries=1000, half_life_days=14, recency_days=2, recency_weight=2):
        if (type(max_entries) is not int or max_entries < 0
                or not all(math.isfinite(x) and x > 0 for x in (half_life_days, recency_days))
                or not math.isfinite(recency_weight) or recency_weight < 0):
            raise ValueError("Invalid cache policy")
        with self.transaction() as state:
            pinned = {a for j in state["jobs"].values() if j["status"] in ACTIVE
                      for a in j["assets"]}
            assets = state["assets"]
            now = time.time()
            def score(aid):
                e = assets[aid]
                f = e["frequency"] * 2**(-max(0, now-e["score_at"])/(86400*half_life_days))
                r = 2**(-max(0, now-e["last_used"])/(86400*recency_days))
                return (f + recency_weight*r, e["last_used"], aid)
            count = max(0, len(assets)-max_entries)
            victims = sorted((a for a in assets if a not in pinned), key=score)[:count]
            # Retain unreceived results without a TTL. Acknowledged result bytes
            # can expire; retain the job identity and digest forever.
            result_victims = [jid for jid, job in state["jobs"].items()
                              if job["status"] == "received" and job.get("result")
                              and now - job.get("received_at", now) >= 86400][:20]
            if not victims and not result_victims:
                return []
            for jid in result_victims:
                state["jobs"][jid]["result_deleting"] = True
            for aid in victims:
                assets[aid]["deleting"] = True
            self.save(state)
            for aid in victims:
                p = self.asset_path(aid)
                if p.exists():
                    shutil.rmtree(p)
            for jid in result_victims:
                if not JOB.fullmatch(jid):
                    raise ValueError("Invalid result job ID in journal")
                p = self.root / "_integrated_outputs" / jid
                if p.exists():
                    shutil.rmtree(p)
            self.volume.commit()
            for jid in result_victims:
                state["jobs"][jid].update(result=None, result_gc_at=now)
                state["jobs"][jid].pop("result_deleting", None)
            for aid in victims:
                del assets[aid]
            self.save(state)
            return victims

"""NAS-side lossless asset cache and durable job receipts.

SQLite is local to the NAS (not shared through Modal). The same transaction
reserves job IDs, pins assets, and updates frequency/recency. Cached binary
payloads are derived tensor representations; originals are never modified.
"""
from __future__ import annotations
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import uuid

from .modal_app.generation_contract import HEX, canonical
from .modal_app.tensor_codec import decode
from .modal_app.video_contract import (file_sha256, is_video, is_video_manifest, request_digest,
                                       validate_manifest)
from .private_json import _fsync_dir

TERMINAL = ("received", "failed", "cancelled")


@dataclass(frozen=True)
class VideoResult:
    """A received video file and its receipt (LocalCache.settings as a dict)."""
    path: Path
    receipt: dict

    def open(self):
        """ComfyUI's standard VIDEO, read from the file when used."""
        from comfy_api.latest import InputImpl
        return InputImpl.VideoFromFile(str(self.path))


class LocalCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.root / "cache.sqlite3"
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY, manifest BLOB NOT NULL, data BLOB NOT NULL,
                frequency REAL NOT NULL, score_at REAL NOT NULL, last_used REAL NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, digest TEXT NOT NULL, status TEXT NOT NULL,
                created REAL NOT NULL, updated REAL NOT NULL,
                request BLOB NOT NULL, history BLOB,
                result_manifest BLOB, result_data BLOB, history_done INTEGER NOT NULL DEFAULT 0
            )""")
            columns = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
            if "history_done" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN history_done INTEGER NOT NULL DEFAULT 0")
            if "remote" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN remote BLOB")
            if "result_meta" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN result_meta BLOB")
            db.execute("""CREATE TABLE IF NOT EXISTS pins (
                job TEXT NOT NULL, asset TEXT NOT NULL, PRIMARY KEY(job, asset),
                FOREIGN KEY(job) REFERENCES jobs(id),
                FOREIGN KEY(asset) REFERENCES assets(id)
            )""")

    @contextlib.contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def reserve(self, request, encoded, history=(), half_life_days=14, remote=None, refresh_ids=None):
        if not math.isfinite(half_life_days) or half_life_days <= 0:
            raise ValueError("Invalid cache frequency half-life")
        jid, dg = request["job_id"], request_digest(request)
        now = time.time()
        assets = {a["id"]: a for a in request["assets"].values()}
        if set(encoded) != set(assets):
            raise ValueError("Local assets do not match the request")
        refresh_ids = set(assets) if refresh_ids is None else set(refresh_ids)
        if not refresh_ids <= set(assets):
            raise ValueError("Invalid local cache repair set")
        with self.transaction() as db:
            row = db.execute("SELECT digest,status,remote FROM jobs WHERE id=?", (jid,)).fetchone()
            if row:
                if row[0] != dg or row[2] != canonical(remote):
                    raise ValueError("Existing local job has a different request digest")
                if row[1] in TERMINAL:
                    return row[1]
            else:
                db.execute("INSERT INTO jobs(id,digest,status,created,updated,request,history,remote) VALUES (?,?,?,?,?,?,?,?)",
                           (jid, dg, "preparing", now, now, canonical(request), canonical(list(history)), canonical(remote)))
            for aid, descriptor in assets.items():
                manifest, blob = encoded[aid]
                if manifest["asset"] != descriptor:
                    raise ValueError("Local asset descriptor mismatch")
                existing = db.execute("SELECT manifest,frequency,score_at FROM assets WHERE id=?", (aid,)).fetchone()
                if existing:
                    if aid in refresh_ids:
                        # Only misses or known corrupt derived objects are re-encoded.
                        db.execute("UPDATE assets SET manifest=?,data=? WHERE id=?",
                                   (canonical(manifest), blob, aid))
                    elif json.loads(existing[0])["asset"] != descriptor:
                        raise ValueError("Existing local asset descriptor mismatch")
                    if row is None:
                        f = existing[1] * 2**(-max(0, now-existing[2])/(86400*half_life_days)) + 1
                        db.execute("UPDATE assets SET frequency=?,score_at=?,last_used=? WHERE id=?", (f, now, now, aid))
                else:
                    db.execute("INSERT INTO assets VALUES (?,?,?,?,?,?)",
                               (aid, canonical(manifest), blob, 1.0, now, now))
                db.execute("INSERT OR IGNORE INTO pins VALUES (?,?)", (jid, aid))
        return row[1] if row else "preparing"

    def cached_asset(self, descriptor):
        """Return an intact encoded payload or signal that the live tensor must be packed."""
        try:
            manifest, data = self.asset(descriptor["id"])
            if (manifest["asset"] == descriptor and len(data) == manifest["byte_length"]
                    and hashlib.sha256(data).hexdigest() == manifest["sha256"]):
                return manifest, data
        except (KeyError, TypeError, ValueError):
            pass
        return None

    def asset(self, aid):
        with self.transaction() as db:
            row = db.execute("SELECT manifest,data FROM assets WHERE id=?", (aid,)).fetchone()
            if not row:
                raise KeyError("Pinned asset missing")
            return json.loads(row[0]), row[1]

    def status(self, jid, dg, status=None):
        with self.transaction() as db:
            row = db.execute("SELECT digest,status FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row or row[0] != dg:
                raise ValueError("Unknown local job or digest")
            if status is None:
                return row[1]
            if row[1] == "received" and status != "received":
                return row[1]
            db.execute("UPDATE jobs SET status=?,updated=? WHERE id=?", (status, time.time(), jid))
            if status in TERMINAL:
                db.execute("DELETE FROM pins WHERE job=?", (jid,))
            return status

    def lookup(self, jid):
        """Lookup a previously reserved identity; recovery never reserves new jobs."""
        with self.transaction() as db:
            row = db.execute("SELECT digest,status,history,remote,request FROM jobs WHERE id=?", (jid,)).fetchone()
            if row is None:
                raise ValueError("Unknown local job ID")
            return dict(digest=row[0], status=row[1], history=json.loads(row[2]),
                        remote=json.loads(row[3]) if row[3] is not None else None,
                        output="VIDEO" if is_video(json.loads(row[4])) else "IMAGE")

    def settings(self, jid):
        """Read the original resolved request without reading image data or using Modal."""
        with self.transaction() as db:
            row = db.execute("SELECT digest,status,request,history,result_manifest,result_meta FROM jobs WHERE id=?",
                             (jid,)).fetchone()
        if row is None:
            raise ValueError("Unknown local job ID")
        dg, status, stored, history, result, result_meta = row
        request = json.loads(stored)
        shape = json.loads(result).get("asset", {}).get("shape") if result else None
        if shape is None and result_meta:
            shape = json.loads(result_meta).get("result_shape")
        if request["job_id"] != jid or request_digest(request) != dg:
            raise ValueError("Local job request identity mismatch")
        return json.dumps({"job_id": jid, "request_digest": dg, "job_status": status,
                           "request": request,
                           "history_post_ids": json.loads(history),
                           "result_shape": shape,
                           "execution": json.loads(result_meta) if result_meta else None},
                          ensure_ascii=False, indent=2)

    def history(self, jid, dg):
        with self.transaction() as db:
            row = db.execute("SELECT history FROM jobs WHERE id=? AND digest=?", (jid, dg)).fetchone()
            if not row:
                raise ValueError("Unknown local job")
            return json.loads(row[0])

    def history_done(self, jid, dg):
        with self.transaction() as db:
            row = db.execute("SELECT history_done FROM jobs WHERE id=? AND digest=?", (jid, dg)).fetchone()
            return bool(row and row[0])

    def mark_history_done(self, jid, dg):
        with self.transaction() as db:
            db.execute("UPDATE jobs SET history_done=1 WHERE id=? AND digest=?", (jid, dg))

    def pending_history(self):
        with self.transaction() as db:
            return [(jid, dg, json.loads(history)) for jid, dg, history in db.execute(
                "SELECT id,digest,history FROM jobs WHERE history_done=0 AND status IN ('queued','running','completed','result_saved','received')")]

    def save_result(self, jid, dg, manifest, blob, metadata=None):
        result = decode(manifest, blob)
        with self.transaction() as db:
            row = db.execute("SELECT digest,result_manifest FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row or row[0] != dg:
                raise ValueError("Unknown local receipt")
            if row[1] and json.loads(row[1]) != manifest:
                raise ValueError("Conflicting local receipt")
            db.execute("UPDATE jobs SET result_manifest=?,result_data=?,status=?,updated=?,"
                       "result_meta=COALESCE(?,result_meta) WHERE id=?",
                       (canonical(manifest), blob, "result_saved", time.time(),
                        canonical(metadata) if metadata is not None else None, jid))
        return result

    def _video_path(self, jid, manifest):
        if not HEX.fullmatch(jid):
            raise ValueError("Invalid video job ID")
        return self.root / "videos" / (jid + "." + validate_manifest(manifest)["container"])

    def video_part(self, jid):
        """A new private file name for one download attempt. The caller removes it."""
        folder = self.root / "videos"
        folder.mkdir(mode=0o700, exist_ok=True)
        return folder / (jid + "." + uuid.uuid4().hex + ".part")

    def save_video(self, jid, dg, manifest, part, metadata):
        """Verify a downloaded .part, publish it under its final name and record the receipt."""
        path = self._video_path(jid, manifest)
        if part.stat().st_size != manifest["byte_length"]:
            raise ValueError("Video size mismatch")
        if file_sha256(part) != manifest["sha256"]:
            raise ValueError("Video checksum mismatch")
        with open(part, "r+b") as f:
            os.fsync(f.fileno())
        with self.transaction() as db:
            row = db.execute("SELECT digest,result_manifest FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row or row[0] != dg:
                raise ValueError("Unknown local receipt")
            if row[1] and json.loads(row[1]) != manifest:
                raise ValueError("Conflicting local receipt")
            # A file without a committed row is never used; the next attempt replaces it.
            os.replace(part, path)
            _fsync_dir(path.parent)
            db.execute("UPDATE jobs SET result_manifest=?,status=?,updated=?,result_meta=? WHERE id=?",
                       (canonical(manifest), "result_saved", time.time(), canonical(metadata), jid))
        return VideoResult(path, json.loads(self.settings(jid)))

    def _video(self, jid, manifest):
        """None if the file is gone or damaged: it can be fetched again, never generated again."""
        path = self._video_path(jid, manifest)
        try:
            if path.stat().st_size != manifest["byte_length"] or file_sha256(path) != manifest["sha256"]:
                return None
        except OSError:
            return None
        return VideoResult(path, json.loads(self.settings(jid)))

    def result(self, jid, dg):
        with self.transaction() as db:
            row = db.execute("SELECT digest,result_manifest,result_data FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row:
                return None
            if row[0] != dg:
                raise ValueError("Existing local receipt has a different digest")
            if row[1] is None:
                return None
            manifest = json.loads(row[1])
            if not is_video_manifest(manifest):
                return decode(manifest, row[2])
        return self._video(jid, manifest)

    def gc(self, max_entries=200, half_life_days=14, recency_days=2, recency_weight=2):
        if type(max_entries) is not int or max_entries < 0:
            raise ValueError("Invalid cache capacity")
        if not all(math.isfinite(x) and x > 0 for x in (half_life_days, recency_days)):
            raise ValueError("Invalid cache policy")
        if not math.isfinite(recency_weight) or recency_weight < 0:
            raise ValueError("Invalid recency weight")
        now = time.time()
        with self.transaction() as db:
            count = db.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
            candidates = db.execute("""SELECT id,frequency,score_at,last_used FROM assets
                                     WHERE NOT EXISTS (SELECT 1 FROM pins WHERE pins.asset=assets.id)""").fetchall()
            def score(row):
                aid, f, at, used = row
                return (f*2**(-max(0, now-at)/(86400*half_life_days))
                        + recency_weight*2**(-max(0, now-used)/(86400*recency_days)), used, aid)
            victims = [r[0] for r in sorted(candidates, key=score)[:max(0, count-max_entries)]]
            db.executemany("DELETE FROM assets WHERE id=?", ((x,) for x in victims))
            # Preserve identity, digest and pending history, but do not retain
            # full generated tensors or videos indefinitely after acknowledged receipt.
            for jid, manifest in db.execute(
                    "SELECT id,result_manifest FROM jobs WHERE status='received' AND history_done=1 "
                    "AND updated<? AND result_manifest IS NOT NULL", (now-30*86400,)).fetchall():
                manifest = json.loads(manifest)
                if is_video_manifest(manifest):
                    self._video_path(jid, manifest).unlink(missing_ok=True)
            for part in (self.root / "videos").glob("*.part"):
                if now - part.stat().st_mtime > 86400:      # left by a killed process
                    part.unlink(missing_ok=True)
            db.execute("UPDATE jobs SET result_manifest=NULL,result_data=NULL WHERE status='received' AND history_done=1 AND updated<?", (now-30*86400,))
            return victims

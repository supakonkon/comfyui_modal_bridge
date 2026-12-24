"""Route pins for the legacy job API, whose submit/poll/fetch/cancel are separate requests.

Only {job_id: profile name} is persisted. The exact endpoint is kept in memory so that editing the
mapping does not move a running job; after a restart the name is resolved again, never guessed.
"""
import json
import threading
import time
from pathlib import Path

from . import PROFILE_KEY, PROFILES_KEY, resolve, with_route_of

_MAX = 1000
_lock = threading.Lock()
_snapshots: dict = {}


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        # Guessing the current selection here could silently move a job to another VPN.
        raise RuntimeError(f"cannot read job routes ({type(e).__name__}): {path}") from None
    return data if isinstance(data, dict) else {}


def _key(path, job_id):
    return str(path), job_id


def pin(path: Path, job_id: str, cfg: dict, write) -> bool:
    """Record cfg's route for job_id; True if the job had none. write is private_json.atomic_write_json."""
    resolve(cfg)
    snapshot = with_route_of({}, cfg)
    with _lock:
        if _snapshots.get(_key(path, job_id)) == snapshot:
            return False
        jobs = _load(path)
        new = jobs.pop(job_id, None) is None
        jobs[job_id] = {"profile": snapshot[PROFILE_KEY], "at": time.time()}
        for old in list(jobs)[:-_MAX]:
            del jobs[old]
        write(path, jobs)
        _snapshots[_key(path, job_id)] = snapshot
        for old in list(_snapshots)[:-_MAX]:
            del _snapshots[old]
        return new


def unpin(path: Path, job_id: str, write) -> None:
    with _lock:
        jobs = _load(path)
        _snapshots.pop(_key(path, job_id), None)
        if jobs.pop(job_id, None) is not None:
            write(path, jobs)


def config_for(path: Path, job_id: str, cfg: dict) -> dict:
    """cfg on the job's own route; unpinned jobs (submitted elsewhere) use the current selection."""
    with _lock:
        snapshot = _snapshots.get(_key(path, job_id))
        if snapshot is None:
            entry = _load(path).get(job_id)
            if not isinstance(entry, dict):
                return cfg
            snapshot = with_route_of({}, {PROFILE_KEY: entry.get("profile"), PROFILES_KEY: cfg.get(PROFILES_KEY)})
    return {**cfg, **snapshot}

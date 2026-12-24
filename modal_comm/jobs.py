"""Route pins: which profile a job was started on, for the later requests that only carry its ID
(legacy poll/fetch/cancel, and cancelling a standard Queue job, also after a restart).

Only the profile name and timestamps are persisted. The exact endpoint is kept in memory so that editing the
mapping does not move a running job; after a restart the name is resolved again, never guessed.
"""
import json
import threading
import time
from pathlib import Path

from . import PROFILE_KEY, PROFILES_KEY, resolve, with_route_of

FILE_NAME = "communication_jobs.json"
# A pin is dropped only if its job cannot be running any more: it was seen in a final state (the newest
# ones are kept for fetching results), or it is far older than Modal's 24 h limit for one execution.
_KEEP_DONE = 1000
_UNFINISHED_MAX_AGE_S = 30 * 86400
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


def _prune(path, jobs):
    now = time.time()
    done = [k for k, v in jobs.items() if isinstance(v, dict) and v.get("done")]
    old = [k for k, v in jobs.items() if isinstance(v, dict) and not v.get("done")
           and isinstance(v.get("at"), (int, float)) and now - v["at"] > _UNFINISHED_MAX_AGE_S]
    for job_id in done[:-_KEEP_DONE] + old:
        del jobs[job_id]
        _snapshots.pop(_key(path, job_id), None)


def pin(path: Path, job_id: str, cfg: dict, write) -> bool:
    """Record cfg's route for job_id; True if the job had none. write is private_json.atomic_write_json."""
    resolve(cfg)
    snapshot = with_route_of({}, cfg)
    with _lock:
        jobs = _load(path)
        entry = jobs.pop(job_id, None)
        if isinstance(entry, dict) and not entry.get("done") and _snapshots.get(_key(path, job_id)) == snapshot:
            return False
        jobs[job_id] = {"profile": snapshot[PROFILE_KEY], "at": time.time()}
        _prune(path, jobs)
        write(path, jobs)
        _snapshots[_key(path, job_id)] = snapshot
        return entry is None


def finish(path: Path, job_id: str, write) -> None:
    """The job was seen in a final state: its pin may be dropped once enough newer jobs have finished."""
    with _lock:
        jobs = _load(path)
        entry = jobs.get(job_id)
        if not isinstance(entry, dict) or entry.get("done"):
            return
        del jobs[job_id]                       # re-insert: the file is ordered by completion
        jobs[job_id] = {**entry, "done": time.time()}
        _prune(path, jobs)
        write(path, jobs)


def unpin(path: Path, job_id: str, write) -> None:
    with _lock:
        jobs = _load(path)
        _snapshots.pop(_key(path, job_id), None)
        if jobs.pop(job_id, None) is not None:
            write(path, jobs)


def config_for(path: Path, job_id: str, cfg: dict) -> dict:
    """cfg on the job's own route; unpinned jobs (submitted elsewhere or by an older version) use the current selection."""
    with _lock:
        snapshot = _snapshots.get(_key(path, job_id))
        if snapshot is None:
            entry = _load(path).get(job_id)
            if not isinstance(entry, dict):
                return cfg
            snapshot = with_route_of({}, {PROFILE_KEY: entry.get("profile"), PROFILES_KEY: cfg.get(PROFILES_KEY)})
    return {**cfg, **snapshot}

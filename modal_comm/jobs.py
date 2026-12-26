"""Route records: which profile a job was started on, for the later requests that only carry its ID
(legacy poll/fetch/cancel, a standard Queue job processed again or cancelled, also after a restart).

One small file per job, so that a damaged one concerns that job only. The first record wins; only a
confirmed explicit recovery replaces it. A record holds just the profile name: the exact endpoint is kept
in memory, so that editing the mapping does not move a running job, and after a restart the name is
resolved again, never guessed.
"""
import hashlib
import json
import threading
import time
from pathlib import Path

from . import PROFILE_KEY, PROFILES_KEY, CommError, resolve, with_route_of

DIR_NAME = "communication_jobs"
# Far more than Modal's 24 h limit for one execution plus the time results are kept for fetching.
_MAX_AGE_S = 30 * 86400
_lock = threading.Lock()
_snapshots: dict = {}


class RecordUnreadable(CommError):
    """The job has a record, but its route is unknown. Only an explicit recovery may choose one."""

    def __init__(self, path):
        super().__init__("profile", f"The communication mode this job was started on cannot be read ({path}); "
                                    "nothing was sent to Modal")


def _path(directory: Path, job_id: str) -> Path:
    return directory / (hashlib.sha256(job_id.encode("utf-8", "surrogatepass")).hexdigest() + ".json")


def _recorded(path: Path, cfg: dict):
    """cfg on the recorded route (cfg itself if that is the same route), None without a record."""
    try:
        name = json.loads(path.read_text(encoding="utf-8"))["profile"]
        if not isinstance(name, str) or not name:
            raise ValueError
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError):
        raise RecordUnreadable(path) from None
    snapshot = _snapshots.get(path)
    if snapshot is None or snapshot[PROFILE_KEY] != name:
        snapshot = with_route_of({}, {PROFILE_KEY: name, PROFILES_KEY: cfg.get(PROFILES_KEY)})
    return cfg if snapshot == with_route_of({}, cfg) else {**cfg, **snapshot}


def _write(path: Path, cfg: dict, write) -> None:
    resolve(cfg)
    write(path, {"profile": cfg[PROFILE_KEY]})
    _snapshots[path] = with_route_of({}, cfg)


def _prune(directory: Path) -> None:
    """By age only: neither the number of jobs nor a final state says that a result was fetched."""
    limit = time.time() - _MAX_AGE_S
    for path in list(directory.iterdir()):
        try:
            if path.stat().st_mtime < limit:
                path.unlink()
                _snapshots.pop(path, None)
        except OSError:
            pass        # housekeeping only; tried again with the next new job


def start(directory: Path, job_id: str, cfg: dict, write) -> dict:
    """cfg on the job's route, recording cfg's own route if the job has none. Call before sending anything.
    Without a selection nothing is recorded: nothing can be sent either.
    write is private_json.atomic_write_json."""
    path = _path(directory, job_id)
    with _lock:
        recorded = _recorded(path, cfg)
        if recorded is not None:
            return recorded
        if cfg.get(PROFILE_KEY):
            _write(path, cfg, write)
            _prune(directory)
        return cfg


def config_for(directory: Path, job_id: str, cfg: dict) -> dict:
    """cfg on the job's route; jobs without a record (submitted elsewhere or by an older version) use cfg."""
    with _lock:
        recorded = _recorded(_path(directory, job_id), cfg)
    return cfg if recorded is None else recorded


def replace(directory: Path, job_id: str, cfg: dict, write) -> None:
    """Move the job to cfg's route. Only for an explicit recovery that has just seen the job there."""
    with _lock:
        _write(_path(directory, job_id), cfg, write)

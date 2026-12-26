"""Tasks, Adapters and Profiles that a version 2 request can select.

The same code runs on the NAS (candidates, validation before upload), on the CPU coordinator
(admission before a GPU is started) and in the worker. Therefore an Adapter object is light: it must
not import torch or ComfyUI before load(), which only the worker calls, for the selected Adapter only.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
try:
    from .generation_contract import model_name
    from .video_contract import NAME, TIERS, VERSION, Refused, validate
except ImportError:
    from generation_contract import model_name
    from video_contract import NAME, TIERS, VERSION, Refused, validate


@dataclass(frozen=True)
class Task:
    """What goes in: the picture sockets, one BHWC picture each. The output is one video file."""
    name: str
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()


@dataclass(frozen=True)
class Profile:
    """A declarative variant of one Adapter: checkpoints, precision, steps, LoRA defaults, GPUs."""
    name: str
    label: str
    defaults: Mapping[str, Any] = field(default_factory=dict)       # over the settings' own defaults
    gpus: tuple[str, ...] = ()      # Modal GPU names, in order of preference


@dataclass(frozen=True)
class Job:
    """A resolved request."""
    id: str
    task: Task
    adapter: Adapter
    profile: Profile
    settings: Any                   # instance of adapter.settings
    assets: Mapping[str, dict]


class Runtime(Protocol):
    def generate(self, job: Job, context: Any) -> Path:
        """Write one video file into context.workdir and return its path (see video_runtime.Context)."""
        ...


class Adapter(Protocol):
    name: str
    schema: int                     # raise it when the meaning of the settings changes
    tasks: tuple[str, ...]
    # A frozen dataclass with a default for every field. Its __post_init__ raises ValueError on invalid
    # values. Field metadata is passed on to the Node as is (min, max, step, choices, ...).
    settings: type

    def check(self, job: Job) -> None:
        """Raise ValueError if the Profile, settings and pictures do not fit together."""
        ...

    def models(self, job: Job) -> Sequence[tuple[str, str]]:
        """Every (model folder, file name) this job loads."""
        ...

    def gpus(self, job: Job) -> Sequence[str]:
        """Modal GPU names able to run this job, in order of preference. Usually job.profile.gpus."""
        ...

    def load(self) -> Runtime:
        ...


def _gpu(name):
    return str(name).strip().upper()


def _adapter_call(fn, *args, **kwargs):
    """An Adapter rejects values with ValueError; a wrong JSON type may also surface as TypeError."""
    try:
        return fn(*args, **kwargs)
    except Refused:
        raise
    except (ValueError, TypeError) as exc:
        raise Refused("settings", str(exc)) from exc


class Registry:
    def __init__(self):
        self.tasks: dict[str, Task] = {}
        self.adapters: dict[str, Adapter] = {}
        self.profiles: dict[tuple[str, str], Profile] = {}

    def register_task(self, task):
        if not NAME.fullmatch(task.name) or task.name in self.tasks:
            raise ValueError("Invalid or duplicate task: " + task.name)
        self.tasks[task.name] = task

    def register(self, adapter, profiles):
        """Add one Adapter with its Profiles. Invalid defaults fail here, not in a user's job."""
        if not NAME.fullmatch(adapter.name) or adapter.name in self.adapters:
            raise ValueError("Invalid or duplicate adapter: " + adapter.name)
        if not adapter.tasks or not set(adapter.tasks) <= set(self.tasks):
            raise ValueError("Unknown task for adapter " + adapter.name)
        added = {}
        for profile in profiles:
            if not NAME.fullmatch(profile.name) or (adapter.name, profile.name) in added:
                raise ValueError("Invalid or duplicate profile: " + profile.name)
            adapter.settings(**profile.defaults)
            added[adapter.name, profile.name] = profile
        if not added:
            raise ValueError("Adapter without a profile: " + adapter.name)
        self.adapters[adapter.name] = adapter
        self.profiles.update(added)

    def candidates(self, task):
        """What a Node of this task can offer, with the complete default settings of each choice."""
        result = []
        for (adapter_name, _), profile in self.profiles.items():
            adapter = self.adapters[adapter_name]
            if task in adapter.tasks:
                result.append({
                    "task": task, "adapter": adapter.name, "profile": profile.name,
                    "label": profile.label, "schema": adapter.schema,
                    "defaults": dataclasses.asdict(adapter.settings(**profile.defaults)),
                    "fields": {f.name: dict(f.metadata) for f in dataclasses.fields(adapter.settings)}})
        return result

    def new_request(self, job_id, task, adapter, profile, settings, assets):
        """Request with every setting explicit. Client.generate fills in the runtime and the GPU tier."""
        _, spec, variant = self._select(task, adapter, profile)
        chosen = _adapter_call(spec.settings, **{**variant.defaults, **settings})
        return {"version": VERSION, "job_id": job_id, "runtime_version": "0" * 64, "gpu_tier": "top",
                "task": task, "adapter": adapter, "profile": profile, "schema": spec.schema,
                "settings": dataclasses.asdict(chosen), "assets": assets}

    def _select(self, task, adapter, profile):
        found = self.tasks.get(task), self.adapters.get(adapter), self.profiles.get((adapter, profile))
        if found[0] is None or found[1] is None or found[2] is None or task not in found[1].tasks:
            raise Refused("unregistered", f"{task} / {adapter} / {profile} is not available in this runtime")
        return found[0], found[1], found[2]

    def resolve(self, request):
        validate(request)
        task, adapter, profile = self._select(request["task"], request["adapter"], request["profile"])
        if request["schema"] != adapter.schema:
            raise Refused("schema", f"{adapter.name} settings schema {request['schema']} is not supported "
                                    f"(this runtime: {adapter.schema})")
        names = {f.name for f in dataclasses.fields(adapter.settings)}
        if set(request["settings"]) != names:
            # A silently assumed default would not be part of the digest or the receipt.
            raise Refused("settings", "Unknown or missing settings: "
                          + ", ".join(sorted(set(request["settings"]) ^ names)))
        settings = _adapter_call(adapter.settings, **request["settings"])
        assets = request["assets"]
        if not set(task.required) <= set(assets) <= {*task.required, *task.optional}:
            raise Refused("inputs", f"{task.name} requires {', '.join(task.required) or 'no pictures'}")
        if any(a["layout"] != "BHWC" or a["shape"][0] != 1 for a in assets.values()):
            raise Refused("inputs", "Each input must be a single picture")
        job = Job(request["job_id"], task, adapter, profile, settings, assets)
        _adapter_call(adapter.check, job)
        return job

    def required_models(self, job):
        items = _adapter_call(job.adapter.models, job)
        for kind, name in items:
            if not NAME.fullmatch(kind):
                raise Refused("settings", "Invalid model folder")
            _adapter_call(model_name, name)
        return list(dict.fromkeys((kind, name) for kind, name in items))

    def _gpus(self, job):
        return [_gpu(name) for name in _adapter_call(job.adapter.gpus, job)]

    def check_gpu(self, job, tier, tiers):
        """An explicit choice is never replaced by another GPU."""
        eligible, name = self._gpus(job), _gpu(tiers.get(tier, ""))
        if name not in eligible:
            raise Refused("gpu", f"{tier} ({name or 'not deployed'}) cannot run {job.adapter.name} / "
                                 f"{job.profile.name}; eligible: {', '.join(eligible) or 'none'}")

    def select_tier(self, request, choice, tiers):
        """GPU tier for a request. Auto takes the first deployed GPU in the Adapter's own order."""
        job = self.resolve(request)
        if choice != "auto":
            self.check_gpu(job, choice, tiers)
            return choice
        eligible = self._gpus(job)
        for name in eligible:
            for tier in reversed(TIERS):
                if _gpu(tiers.get(tier, "")) == name:
                    return tier
        raise Refused("gpu", f"No deployed GPU can run {job.adapter.name} / {job.profile.name}; "
                             f"eligible: {', '.join(eligible) or 'none'}")

    def admit(self, request, runtime_id, tiers):
        """Everything a worker relies on, checked without a GPU. Returns the resolved job."""
        validate(request)
        if request["runtime_version"] != runtime_id:
            raise Refused("runtime", "Integrated runtime or setup settings changed; redeploy from Modal Setup")
        job = self.resolve(request)
        self.check_gpu(job, request["gpu_tier"], tiers)
        return job

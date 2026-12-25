"""An in-memory Modal account that runs this repository's real cloud functions (modal_app/) on the CPU.

Only the `modal` package and the image generation itself are replaced.
"""
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

from conftest import ROOT
from comfyui_modal_bridge import modal_comm


class Died(BaseException):
    """The process stopped right here; ordinary error handling does not run."""


class Dict:
    def __init__(self):
        self.data, self.fail = {}, None

    def get(self, key, default=None):
        return copy.deepcopy(self.data.get(key, default))

    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self.data:
            return False
        self.data[key] = copy.deepcopy(value)
        return True

    def pop(self, key):
        if self.fail:
            error, self.fail = self.fail, None
            raise error
        return self.data.pop(key)

    __getitem__, __setitem__ = get, put

    def __delitem__(self, key):
        del self.data[key]

    def items(self):
        return list(copy.deepcopy(self.data).items())


class Volume:
    def __init__(self, root):
        self.root, self.fail, self.uploaded, self.damage = root, None, [], lambda data: data
        root.mkdir(parents=True)

    def with_mount_options(self, **_kw):
        return self

    def reload(self):
        pass

    def commit(self):
        if self.fail:
            error, self.fail = self.fail, None
            raise error

    def listdir(self, path, recursive=False):
        return [types.SimpleNamespace(path=str(p.relative_to(self.root)), size=p.stat().st_size,
                                      type=types.SimpleNamespace(name="FILE"))
                for p in (self.root / path).rglob("*") if p.is_file()]

    def read_file(self, path):
        yield self.damage((self.root / path.lstrip("/")).read_bytes())

    def remove_file(self, path, recursive=False):
        shutil.rmtree(self.root / path)

    def batch_upload(self, force=False):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def put_file(self, source, path):
        target = self.root / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read())
        self.uploaded.append(path)


class _Anything:
    """Image definitions and function options: accepted and ignored."""
    def __getattr__(self, _name):
        return lambda *a, **kw: self


def _decorator(*_a, **_kw):
    return lambda wrapped: wrapped


class Account:
    def __init__(self, home, monkeypatch):
        self.monkeypatch = monkeypatch
        self.volumes, self.dicts, self.services = {}, {}, {}
        self.home = home
        self.current = "fc-none"                # the function call that is running now
        self.calls = {}                         # call ID → "pending", "finished" or "cancelled"
        self.spawned = []                       # arguments of every GPU job that was started
        self.cancelled, self.refuse_cancel = [], None
        self.actions = []                       # (action, VPN) of every coordinator request from the NAS
        self.on_action = lambda action, phase: None
        self.worker = None                      # None: a spawned job waits; otherwise it runs at once
        self._install()

    # what the cloud code imports
    def _install(self):
        account = self
        m = types.ModuleType("modal")
        m.App = lambda *a: types.SimpleNamespace(function=_decorator, cls=_decorator, local_entrypoint=_decorator)
        m.is_local = lambda: False
        m.concurrent = m.enter = m.exit = m.fastapi_endpoint = _decorator
        m.method = lambda: lambda f: types.SimpleNamespace(spawn=lambda *a: account.spawn(None, *a))
        m.Image = _Anything()
        m.Secret = types.SimpleNamespace(from_name=lambda *a, **kw: None)
        m.Volume = types.SimpleNamespace(from_name=lambda name, **kw: account.volume(name))
        m.Dict = types.SimpleNamespace(from_name=lambda name, **kw: account.dicts.setdefault(name, Dict()))
        m.current_function_call_id = lambda: account.current
        m.FunctionCall = types.SimpleNamespace(from_id=lambda cid: types.SimpleNamespace(
            get=lambda timeout=None: account.output(cid), cancel=lambda: account.cancel(cid)))
        m.Function = types.SimpleNamespace(from_name=lambda app, name: types.SimpleNamespace(
            spawn=lambda *a: account.spawn(name, *a), remote=lambda *a: account.invoke(name, *a)))
        m.exception = types.SimpleNamespace(**{name: type(name, (Exception,), {}) for name in (
            "FunctionTimeoutError", "InputCancellation", "TimeoutError")})
        self.modal = m
        api = types.ModuleType("fastapi")
        api.Header = lambda default=None, **kw: default
        api.responses = types.ModuleType("fastapi.responses")
        api.responses.JSONResponse = lambda body, status_code=200: types.SimpleNamespace(
            body=body, status_code=status_code)
        api.responses.FileResponse = lambda path, **kw: types.SimpleNamespace(path=path, status_code=200)
        image = types.ModuleType("modal_image")
        image.cuda_image = None
        for name, module in {"modal": m, "fastapi": api, "fastapi.responses": api.responses,
                             "modal_image": image}.items():
            self.monkeypatch.setitem(sys.modules, name, module)
        self.monkeypatch.syspath_prepend(str(ROOT / "modal_app"))
        if not hasattr(hashlib, "file_digest"):     # the cloud image has Python 3.12
            self.monkeypatch.setattr(hashlib, "file_digest", lambda f, name: hashlib.new(name, f.read()), raising=False)

    def volume(self, name):
        if name not in self.volumes:
            self.volumes[name] = Volume(self.home / "volumes" / name)
        return self.volumes[name]

    def deploy(self, name):
        """Imports modal_app/<name>.py as Modal would."""
        spec = importlib.util.spec_from_file_location("deployed_" + name, ROOT / "modal_app" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.services[name] = module
        return module

    # what the platform does
    def spawn(self, name, *args):
        cid = f"fc-gpu-{len(self.spawned) + 1}"
        self.spawned.append(copy.deepcopy(args))
        self.calls[cid] = "pending"
        if name and self.worker:
            self.run_worker(cid, name)
        return types.SimpleNamespace(object_id=cid)

    def run_worker(self, cid, name="integrated_gpu_cheap"):
        args = self.spawned[int(cid.rpartition("-")[2]) - 1]
        self.invoke(name, *args, cid=cid)

    def invoke(self, name, *args, cid=None):
        cid = cid or f"fc-cpu-{len(self.calls) + 1}"
        previous, self.current = self.current, cid
        self.calls[cid] = "pending"
        try:
            return getattr(self.services["integrated_service"], name)(*copy.deepcopy(args))
        finally:
            self.current = previous
            if self.calls[cid] == "pending":
                self.calls[cid] = "finished"

    def output(self, cid):
        state = self.calls[cid]
        if state == "cancelled":
            raise self.modal.exception.InputCancellation()
        if state == "pending":
            raise TimeoutError()
        return {"completed": True}

    def cancel(self, cid):
        if self.refuse_cancel:
            raise self.refuse_cancel
        self.cancelled.append(cid)
        self.calls[cid] = "cancelled"

    # what the NAS sees through the communication process
    def sdk(self, cfg):
        vpn = modal_comm.resolve(cfg).name

        def remote(action, payload):
            self.actions.append((action, vpn))
            self.on_action(action, "before")
            result = self.invoke("integrated_control", action, json.loads(json.dumps(payload)))
            self.on_action(action, "after")
            return result
        return types.SimpleNamespace(
            Function=types.SimpleNamespace(from_name=lambda app, name: types.SimpleNamespace(remote=remote)),
            Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing=False: self.volume(name)))


def install_generation(monkeypatch, generate):
    """The GPU worker without a GPU: generate(request) returns the image as an array."""
    import tensor_codec
    gpu = types.ModuleType("gpu_runtime")
    gpu.ProgressPublisher = lambda write: types.SimpleNamespace(publish=lambda update: None, stats=dict)
    gpu.bootstrap = lambda *a: "nodes"
    gpu.generate = lambda nodes, request, *a, **kw: (*tensor_codec.encode(generate(request), "BHWC"), {})
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(get_device_name=lambda: "test GPU")
    monkeypatch.setitem(sys.modules, "gpu_runtime", gpu)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(sys.modules["folder_paths"], "add_model_folder_path", lambda *a: None, raising=False)


def write_models(volume, models):
    for kind, name in models:
        path = Path(volume.root) / "models" / kind / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")

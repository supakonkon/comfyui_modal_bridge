"""ComfyUI-side client of the Modal communication process (see docs/COMMUNICATION_PROFILES.md).

This process never opens a Modal connection. Everything is requested over local pipes from
child.py, which is bound to the VPN profile stored in the caller's config snapshot. A job that
keeps using one snapshot therefore keeps using one route. There is no direct fallback.

Standard library only: bridge_cli.py and mcp_server.py use it without ComfyUI.
"""
import asyncio
import atexit
import importlib.metadata
import importlib.util
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit

from . import wire
from .guard import EXIT_BLOCKED, is_bypass_var, redact

PROFILE_KEY = "communication_profile"        # selected profile name
PROFILES_KEY = "communication_profiles"      # {name: "host:port" | {"endpoint", "username", "password"}}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_IDLE_S = 300
_CHILD = Path(__file__).resolve().parent / "child.py"


class CommError(RuntimeError):
    """kind: profile | proxy | proxy_auth | blocked | auth | connection | timeout | not_found |
    file_not_found | redirect | lost | modal. sent=False: the request definitely never left the NAS."""
    # Retrying cannot help until the user changes the configuration.
    PERMANENT = frozenset({"profile", "blocked", "proxy_auth"})
    PROXY = frozenset({"profile", "blocked", "proxy", "proxy_auth"})

    def __init__(self, kind, message, sent=False, remote_type=""):
        RuntimeError.__init__(self, message)
        self.kind, self.sent, self.remote_type = kind, sent, remote_type

    def __str__(self):
        return str(self.args[0]) if self.args else self.kind


class NotFoundError(CommError):
    """Same class name as the SDK's: callers distinguish 'absent' from 'unreadable' by it."""


class FileMissing(CommError, FileNotFoundError):
    pass


class CommTimeout(CommError, asyncio.TimeoutError):
    pass


_ERRORS = {"not_found": NotFoundError, "file_not_found": FileMissing, "timeout": CommTimeout}


# ── static routing ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Route:
    name: str
    host: str
    port: int
    username: str = field(default="", repr=False)
    password: str = field(default="", repr=False)
    token_id: str = field(default="", repr=False)
    token_secret: str = field(default="", repr=False)

    @property
    def proxy_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        auth = f"{quote(self.username, safe='')}:{quote(self.password, safe='')}@" if self.username else ""
        return f"http://{auth}{host}:{self.port}"


def profile_names(cfg) -> list:
    """Registered names in file order. Endpoints and credentials never leave the NAS config."""
    profiles = cfg.get(PROFILES_KEY)
    return [n for n in profiles if _NAME.fullmatch(n)] if isinstance(profiles, dict) else []


def resolve(cfg) -> Route:
    """Config snapshot → route. Never guesses: anything incomplete is refused."""
    name = cfg.get(PROFILE_KEY)
    if not isinstance(name, str) or not name:
        raise CommError("profile", "Communication mode is not selected in Modal Setup; nothing was sent to Modal")
    if name not in profile_names(cfg):
        raise CommError("profile", f"Communication mode {name[:64]!r} is not registered on this NAS; "
                                   "nothing was sent to Modal")
    entry = cfg[PROFILES_KEY][name]
    entry = {"endpoint": entry} if isinstance(entry, str) else entry
    try:
        endpoint = entry["endpoint"].strip()
        parts = urlsplit(endpoint if "://" in endpoint else "http://" + endpoint)
        if (parts.scheme != "http" or not parts.hostname or not parts.port
                or parts.path not in ("", "/") or parts.query or parts.fragment):
            raise ValueError
        username = entry.get("username") or unquote(parts.username or "")
        password = entry.get("password") or unquote(parts.password or "")
        if not isinstance(username, str) or not isinstance(password, str):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError):
        # Do not echo the entry: it may contain credentials.
        raise CommError("profile", f"Communication mode {name!r} has an invalid proxy endpoint "
                                   "(expected host:port); nothing was sent to Modal") from None
    return Route(name, parts.hostname, parts.port, username, password,
                 str(cfg.get("modal_token_id") or ""), str(cfg.get("modal_token_secret") or ""))


def with_route_of(cfg, source) -> dict:
    """cfg with the communication profile frozen from another snapshot."""
    name = source.get(PROFILE_KEY) or ""
    profiles = source.get(PROFILES_KEY)
    entry = profiles.get(name) if isinstance(profiles, dict) else None
    return {**cfg, PROFILE_KEY: name, PROFILES_KEY: {name: entry} if entry is not None else {}}


def load_nas_config() -> dict:
    """The plugin config for stand-alone tools. Read-only; a missing file means no profile."""
    if __package__ and "." in __package__:
        from .. import config
    else:
        import config
    override = os.environ.get("MODAL_BRIDGE_LOCAL_CONFIG", "").strip()
    return config._read_config_file(Path(override) if override else config._config_path()) or {}


def _git_environment(env) -> dict:
    """The SDK reads commit metadata with local git commands. The user's git config must not make those
    start another program (fsmonitor, hooks, signature check), fetch missing objects or ask for a password."""
    try:
        count = int(env.get("GIT_CONFIG_COUNT") or 0)
    except ValueError:
        count = 0
    out = {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_OPTIONAL_LOCKS": "0", "GIT_PAGER": "cat",
           "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none"}
    for key, value in (("core.fsmonitor", "false"), ("core.hooksPath", os.devnull),
                       ("log.showSignature", "false"), ("credential.helper", "")):
        out[f"GIT_CONFIG_KEY_{count}"], out[f"GIT_CONFIG_VALUE_{count}"] = key, value
        count += 1
    return {**out, "GIT_CONFIG_COUNT": str(count)}


def child_environment(route: Route, base=None) -> dict:
    """A separate environment for one route. os.environ itself is never modified."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if not is_bypass_var(k)}
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        env[name] = env[name.lower()] = route.proxy_url
    # Explicit, because the SDK would otherwise honour disable_api_proxy from ~/.modal.toml.
    env["MODAL_DISABLE_API_PROXY"] = "0"
    if route.token_id:
        env["MODAL_TOKEN_ID"] = route.token_id
    if route.token_secret:
        env["MODAL_TOKEN_SECRET"] = route.token_secret
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(_git_environment(env))
    return env


# ── process management ──────────────────────────────────────────────────────
class _Worker:
    def __init__(self, route):
        self.route = route
        self.active, self.used, self.dead = 0, time.monotonic(), False
        self.pending, self.counter = {}, 0
        self.lock, self.write_lock = threading.Lock(), threading.Lock()
        self.proc = subprocess.Popen([sys.executable, str(_CHILD)], env=child_environment(route),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._log, daemon=True).start()

    def _clean(self, text):
        return redact(text, self.route.proxy_url, (self.route.token_id, self.route.token_secret))

    def _log(self):
        for line in io.TextIOWrapper(self.proc.stderr, encoding="utf-8", errors="replace"):
            print(self._clean(line.rstrip()), file=sys.stderr, flush=True)

    def _read(self):
        try:
            while True:
                header, blobs = wire.read(self.proc.stdout)
                with self.lock:
                    waiter = self.pending.get(header["id"])
                if waiter is not None:
                    waiter.put((header, blobs))
        except (EOFError, OSError, ValueError):
            pass
        with self.lock:
            self.dead = True
            waiters = list(self.pending.values())
        for waiter in waiters:
            waiter.put(None)

    def _exit_error(self, sent):
        try:
            code = self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = None
        if code == EXIT_BLOCKED:
            return CommError("blocked", f"Modal communication via {self.route.name} was aborted: "
                                        "traffic outside the selected proxy was blocked", sent=sent)
        return CommError("lost", f"Modal communication process ended ({code})", sent=sent)

    def call(self, op, params, blobs=(), on_line=None):
        waiter = queue.Queue()
        with self.lock:
            self.counter += 1
            rid = self.counter
            if not self.dead:
                self.pending[rid] = waiter
        try:
            if self.dead:
                raise self._exit_error(sent=False)
            try:
                with self.write_lock:
                    wire.write(self.proc.stdin, {"id": rid, "op": op, "params": params}, blobs)
            except (OSError, ValueError):
                # An incomplete frame is never dispatched by the child.
                raise self._exit_error(sent=False) from None
            while True:
                reply = waiter.get()
                if reply is None:
                    raise self._exit_error(sent=True)
                header, parts = reply
                if "line" in header:
                    if on_line:
                        on_line(header["line"])
                    continue
                if header["ok"]:
                    return header["result"], parts
                kind = header["kind"]
                message = header["message"]
                if kind in CommError.PROXY:
                    message = f"VPN profile {self.route.name}: {message}; no other route was tried"
                raise _ERRORS.get(kind, CommError)(kind, message, header["sent"], header["type"])
        finally:
            with self.lock:
                self.pending.pop(rid, None)

    def close(self):
        try:
            self.proc.stdin.close()         # the child stops on EOF
        except (OSError, ValueError):
            pass


_workers: dict = {}
_workers_lock = threading.Lock()
_reaper = None


def _reap():
    global _reaper
    while True:
        time.sleep(min(30, _IDLE_S))
        with _workers_lock:
            for route, worker in list(_workers.items()):
                if worker.dead or (not worker.active and time.monotonic() - worker.used > _IDLE_S):
                    del _workers[route]
                    worker.close()
            if not _workers:
                _reaper = None
                return


def close_all():
    with _workers_lock:
        workers = list(_workers.values())
        _workers.clear()
    for worker in workers:
        worker.close()
        try:
            worker.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.proc.kill()


atexit.register(close_all)


def call(cfg, op, params, blobs=(), on_line=None):
    """Run one operation on the route in cfg. Returns (result, blobs). Blocking."""
    global _reaper
    route = resolve(cfg)
    with _workers_lock:
        worker = _workers.get(route)
        if worker is None or worker.dead:
            try:
                worker = _workers[route] = _Worker(route)
            except OSError as e:
                raise CommError("lost", f"cannot start the Modal communication process ({type(e).__name__})") from None
        worker.active += 1
        if _reaper is None:
            _reaper = threading.Thread(target=_reap, daemon=True)
            _reaper.start()
    try:
        return worker.call(op, params, blobs, on_line)
    finally:
        with _workers_lock:
            worker.active -= 1
            worker.used = time.monotonic()


# ── SDK facade ──────────────────────────────────────────────────────────────
class _Function:
    def __init__(self, cfg, app, name):
        self._cfg, self._id = cfg, {"app": app, "name": name}

    def remote(self, *args):
        return call(self._cfg, "fn_remote", {**self._id, "args": args})[0]

    def get_web_url(self):
        return call(self._cfg, "fn_url", self._id)[0]


class _Dict:
    def __init__(self, cfg, name, create):
        self._cfg, self._id = cfg, {"name": name, "create": create}

    def get(self, key):
        return call(self._cfg, "dict_get", {**self._id, "key": key})[0]

    def __setitem__(self, key, value):
        call(self._cfg, "dict_set", {**self._id, "key": key, "value": value})


class _Batch:
    def __init__(self, volume, force):
        self._volume, self._force, self._files, self._blobs = volume, force, [], []

    def __enter__(self):
        return self

    def put_file(self, source, remote):
        if hasattr(source, "read"):
            self._files.append({"remote": remote, "blob": len(self._blobs)})
            self._blobs.append(source.read())
        else:
            self._files.append({"remote": remote, "path": os.path.abspath(source)})

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None and self._files:
            self._volume._call("vol_upload", self._blobs, files=self._files, force=self._force)


class _Volume:
    def __init__(self, cfg, name, create):
        self._cfg, self._id = cfg, {"name": name, "create": create}

    def _call(self, op, blobs=(), **params):
        return call(self._cfg, op, {**self._id, **params}, blobs)

    def reload(self):
        self._call("vol_reload")

    def listdir(self, path, recursive=False):
        entries = self._call("vol_listdir", path=path, recursive=recursive)[0]
        return [types.SimpleNamespace(**{**e, "type": types.SimpleNamespace(name=e["type"])}) for e in entries]

    def remove_file(self, path, recursive=False):
        self._call("vol_remove", path=path, recursive=recursive)

    def batch_upload(self, force=False):
        return _Batch(self, force)

    def read_file(self, path):
        yield self._call("vol_read", path=path)[1][0]

    def read_file_into_fileobj(self, path, fileobj):
        name = getattr(fileobj, "name", None)
        if isinstance(name, str) and os.path.isfile(name):
            # Large results go straight into the caller's .part file, which progress sampling watches.
            return self._call("vol_read", path=path, to=os.path.abspath(name))[0]
        data = self._call("vol_read", path=path)[1][0]
        fileobj.write(data)
        return len(data)


def sdk(cfg):
    """The part of the `modal` module this plugin uses, executed on cfg's route."""
    return types.SimpleNamespace(
        Function=types.SimpleNamespace(from_name=lambda app, name: _Function(cfg, app, name)),
        Dict=types.SimpleNamespace(
            from_name=lambda name, create_if_missing=False: _Dict(cfg, name, create_if_missing)),
        Volume=types.SimpleNamespace(
            from_name=lambda name, create_if_missing=False: _Volume(cfg, name, create_if_missing)),
        exception=types.SimpleNamespace(NotFoundError=NotFoundError))


_REQUIRED = ("modal", "python_socks", "aiohttp_socks", "aiohttp")


def available() -> bool:
    """The SDK and its proxy extra are installed. Does not import them."""
    try:
        return all(importlib.util.find_spec(name) for name in _REQUIRED)
    except (ImportError, ValueError):
        return False


def sdk_version() -> str:
    try:
        return importlib.metadata.version("modal")
    except importlib.metadata.PackageNotFoundError:
        return ""


def run_cli(cfg, cmd, cwd=None, env=None, on_line=None) -> int:
    """Run [python, -m, modal, ...] (or the Secret update) under the communication process.

    env may contain the caller's whole environment: only differences are forwarded."""
    extra = {k: v for k, v in (env or {}).items() if os.environ.get(k) != v}
    return call(cfg, "cli", {"args": list(cmd[1:]), "cwd": str(cwd or os.getcwd()), "env": extra},
                on_line=on_line)[0]


# ── HTTP facades ────────────────────────────────────────────────────────────
class _Headers(dict):
    """Case-insensitive get, as urllib and aiohttp responses provide."""
    def __init__(self, items):
        super().__init__((k.lower(), v) for k, v in items)

    def get(self, key, default=None):
        return super().get(key.lower(), default)


def _http(cfg, method, url, headers, body, timeout, redirects, per_read=False):
    try:
        fd, spool = tempfile.mkstemp(prefix="modal-bridge-")     # used only for bodies over a few MB
        os.close(fd)
    except OSError as e:
        raise CommError("lost", f"cannot create a temporary file ({type(e).__name__}); nothing was sent") from None
    try:
        result, blobs = call(cfg, "http", {
            "method": method, "url": url, "headers": dict(headers or {}), "timeout": timeout,
            "per_read": per_read, "redirects": redirects, "spool": spool}, [body] if body is not None else ())
        body = open(spool, "rb") if result["spooled"] else io.BytesIO(blobs[0])
        if result["spooled"] and os.name == "nt":            # an open file cannot be unlinked there
            with body:
                body = io.BytesIO(body.read())
        return result["status"], _Headers(result["headers"]), body, result["redirected"]
    finally:
        os.unlink(spool)


class _UrlResponse:
    def __init__(self, status, headers, body, redirected):
        self.status, self.headers, self._body, self.redirected = status, headers, body, redirected
        self.read = body.read

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._body.close()


def open_url(cfg, req, timeout):
    """urllib-style open for Modal endpoints: timeout per socket operation (large downloads may take
    longer), same-origin redirects only, HTTPError for >= 300,
    URLError only when the request definitely was not sent (see bridge_client.never_sent).
    The response and the HTTPError carry .redirected: they answer a followed redirect, not req itself."""
    try:
        status, headers, body, redirected = _http(cfg, req.get_method(), req.full_url, dict(req.header_items()),
                                             req.data, timeout, "same-origin", per_read=True)
    except CommError as e:
        if e.kind == "redirect":
            raise ValueError(str(e)) from None
        if e.sent:
            raise
        raise urllib.error.URLError(NotSent(f"Tunnel connection failed: {e}")) from e
    if status >= 300:
        error = urllib.error.HTTPError(req.full_url, status, f"HTTP {status}", headers, body)
        error.redirected = redirected
        raise error
    return _UrlResponse(status, headers, body, redirected)


class NotSent(OSError):
    """Reason inside URLError: the communication process did not send the request."""


class _Response:
    def __init__(self, status, headers, body, _redirected):
        self.status, self.headers, self._body = status, headers, body

    async def read(self):
        return await asyncio.to_thread(self._body.read)

    async def text(self, errors="strict"):
        return (await self.read()).decode("utf-8", errors)

    async def json(self, content_type=None):
        return json.loads(await self.read())


class _Request:
    def __init__(self, *args):
        self._args, self._response = args, None

    async def __aenter__(self):
        self._response = _Response(*await asyncio.to_thread(_http, *self._args))
        return self._response

    async def __aexit__(self, *exc):
        self._response._body.close()


class _Session:
    """The subset of aiohttp.ClientSession used for Modal endpoints and signed result URLs."""
    def __init__(self, cfg, timeout):
        self._cfg, self._timeout = cfg, timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def _request(self, method, url, params=None, headers=None, body=None, allow_redirects=True, timeout=None):
        if params:
            url += ("&" if "?" in url else "?") + urlencode(params)
        total = getattr(timeout, "total", timeout)
        return _Request(self._cfg, method, url, headers, body, total or self._timeout,
                        "follow" if allow_redirects else "none")

    def get(self, url, **kw):
        return self._request("GET", url, **kw)

    def post(self, url, json=None, headers=None, **kw):
        headers = {"Content-Type": "application/json", **(headers or {})}
        return self._request("POST", url, body=_dumps(json), headers=headers, **kw)


def _dumps(value) -> bytes:
    return json.dumps(value).encode()


def session(cfg, timeout=300):
    """aiohttp-like session on cfg's route. Creating it does not start or contact anything."""
    return _Session(cfg, timeout)

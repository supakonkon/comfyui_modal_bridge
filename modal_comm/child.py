"""Modal communication process: the only NAS process that opens Modal connections.

  python child.py                    serve IPC requests on stdin/stdout
  python child.py --cli -m modal ... run one CLI command under the same guard

One process serves exactly one VPN profile. Started and stopped by modal_comm/__init__.py.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# Isolated interpreters (Windows portable ComfyUI) do not add the script directory themselves.
sys.path[:] = [_HERE] + [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
import guard  # noqa: E402
import wire  # noqa: E402
sys.path.pop(0)

import io  # noqa: E402
import socket  # noqa: E402
import ssl  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from urllib.parse import urljoin, urlsplit  # noqa: E402

PROXY = ""
_PROBE_MAX_AGE_S = 60
_SPOOL_BYTES = 4 << 20
_MAX_REDIRECTS = 5


class Failure(Exception):
    """An error with a stable kind. sent=False only if no request can have reached Modal."""
    def __init__(self, kind, message, sent=True, remote_type=""):
        super().__init__(message)
        self.kind, self.sent, self.remote_type = kind, sent, remote_type


def redact(text, extra=()) -> str:
    """The parent puts the route's Modal token into our environment; the SDK may instead have read one
    from ~/.modal.toml."""
    secrets = [os.environ.get("MODAL_TOKEN_ID"), os.environ.get("MODAL_TOKEN_SECRET"), *extra]
    config = getattr(sys.modules.get("modal.config"), "config", None)
    if config is not None:
        try:
            secrets += [config.get("token_id"), config.get("token_secret")]
        except Exception as e:
            print(f"[modal_comm] SDK token lookup failed ({type(e).__name__})", file=sys.stderr)
    return guard.redact(text, PROXY, secrets)


# ── proxy reachability ──────────────────────────────────────────────────────
class Probe:
    """CONNECT through the proxy without sending anything to Modal: tells VPN/proxy failures apart."""
    def __init__(self):
        self.lock = threading.Lock()
        self.ok_at = None

    def ensure(self):
        with self.lock:
            if self.ok_at is None or time.monotonic() - self.ok_at > _PROBE_MAX_AGE_S:
                self._connect()
                self.ok_at = time.monotonic()

    def succeeded(self):
        self.ok_at = time.monotonic()

    def recheck(self):
        with self.lock:
            self.ok_at = None
            self._connect()

    @staticmethod
    def _connect(timeout=10):
        import base64
        server = urlsplit(os.environ.get("MODAL_SERVER_URL", "").split(",")[0] or "https://api.modal.com")
        target = f"{server.hostname}:{server.port or (443 if server.scheme == 'https' else 80)}"
        proxy = urlsplit(PROXY)
        lines = [f"CONNECT {target} HTTP/1.1", f"Host: {target}"]
        auth = guard.proxy_auth(PROXY)
        if auth:
            lines.append("Proxy-Authorization: Basic " + base64.b64encode(":".join(auth).encode()).decode())
        try:
            with socket.create_connection((proxy.hostname, proxy.port), timeout=timeout) as sock:
                sock.settimeout(timeout)
                sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
                status = sock.makefile("rb").readline(1024).split()
        except OSError as e:
            raise Failure("proxy", f"proxy is unreachable ({type(e).__name__})", sent=False) from None
        code = status[1].decode("ascii", "replace") if len(status) > 1 else "no reply"
        if code == "407":
            raise Failure("proxy_auth", "proxy rejected its credentials (407)", sent=False)
        if code != "200":
            raise Failure("proxy", f"proxy could not open a tunnel ({code})", sent=False)


def _chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def classify(exc, probe) -> Failure:
    """SDK exception → Failure. Uses public exception classes and the proxy probe only."""
    for item in _chain(exc):
        if isinstance(item, Failure):
            return item
    name = type(exc).__name__
    message = redact(exc)[:1000] or name
    try:
        from modal import exception as me
    except ImportError:
        me = None
    if me is not None:
        if isinstance(exc, me.AuthError):
            return Failure("auth", f"Modal authentication failed: {message}", remote_type=name)
        if isinstance(exc, me.NotFoundError):
            return Failure("not_found", message, remote_type=name)
    if isinstance(exc, FileNotFoundError):
        return Failure("file_not_found", message, remote_type=name)
    transport = any(isinstance(item, (OSError, TimeoutError)) or type(item).__name__ == "ConnectionError"
                    or type(item).__module__.partition(".")[0] in ("python_socks", "aiohttp_socks")
                    for item in _chain(exc))
    if transport:
        try:
            probe.recheck()
        except Failure as proxy_failure:
            # The operation itself had started: its outcome stays unknown to the caller.
            return Failure(proxy_failure.kind, str(proxy_failure), sent=True, remote_type=name)
        return Failure("connection", f"{name}: {message}", remote_type=name)
    return Failure("modal", message, remote_type=name)


# ── Modal SDK ───────────────────────────────────────────────────────────────
class Sdk:
    """Handles are cached so that every poll reuses the SDK client and its connections."""
    def __init__(self):
        self.handles = {}

    def _get(self, kind, *name, **kw):
        import modal
        key = (kind, name, tuple(sorted(kw.items())))
        if key not in self.handles:
            self.handles[key] = getattr(modal, kind).from_name(*name, **kw)
        return self.handles[key]

    def _volume(self, p):
        return self._get("Volume", p["name"], create_if_missing=bool(p["create"]))

    def fn_remote(self, p, blobs, emit):
        return self._get("Function", p["app"], p["name"]).remote(*p["args"])

    def fn_url(self, p, blobs, emit):
        return self._get("Function", p["app"], p["name"]).get_web_url()

    def dict_get(self, p, blobs, emit):
        value = self._get("Dict", p["name"], create_if_missing=bool(p["create"])).get(p["key"])
        return value

    def dict_set(self, p, blobs, emit):
        self._get("Dict", p["name"], create_if_missing=bool(p["create"]))[p["key"]] = p["value"]

    def vol_reload(self, p, blobs, emit):
        self._volume(p).reload()

    def vol_listdir(self, p, blobs, emit):
        return [{"path": e.path, "type": getattr(e.type, "name", str(e.type)),
                 "size": int(getattr(e, "size", 0) or 0), "mtime": getattr(e, "mtime", 0)}
                for e in self._volume(p).listdir(p["path"], recursive=bool(p["recursive"]))]

    def vol_remove(self, p, blobs, emit):
        self._volume(p).remove_file(p["path"], recursive=bool(p["recursive"]))

    def vol_upload(self, p, blobs, emit):
        with self._volume(p).batch_upload(force=bool(p["force"])) as batch:
            for item in p["files"]:
                source = io.BytesIO(blobs[item["blob"]]) if "blob" in item else item["path"]
                batch.put_file(source, item["remote"])

    def vol_read(self, p, blobs, emit):
        volume = self._volume(p)
        if p.get("to"):
            # The caller already created this staging file; write it in place.
            with open(p["to"], "r+b") as f:
                f.truncate(0)
                return volume.read_file_into_fileobj(p["path"], f)
        buffer = io.BytesIO()
        volume.read_file_into_fileobj(p["path"], buffer)
        return None, [buffer.getbuffer()]


# ── HTTP ────────────────────────────────────────────────────────────────────
class Http:
    """aiohttp on one background loop. The proxy is explicit; the environment is never consulted."""
    def __init__(self):
        import asyncio
        self.asyncio = asyncio
        self.loop = asyncio.new_event_loop()
        self.sessions = {}
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def _session(self, method):
        import aiohttp
        # Reusing an idle connection for a non-idempotent request can lose it ambiguously.
        fresh = method != "GET"
        if fresh not in self.sessions:
            context = ssl.create_default_context()
            trace = aiohttp.TraceConfig()       # not called for the proxy's own CONNECT request
            trace.on_request_headers_sent.append(self._headers_sent)
            self.sessions[fresh] = aiohttp.ClientSession(
                trust_env=False, trace_configs=[trace], cookie_jar=aiohttp.DummyCookieJar(),
                connector=aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver(), ssl=context,
                                               force_close=fresh))
        return self.sessions[fresh]

    @staticmethod
    async def _headers_sent(_session, context, _params):
        context.trace_request_ctx["sent"] = True

    def request(self, p, blobs, emit):
        future = self.asyncio.run_coroutine_threadsafe(self._request(p, blobs), self.loop)
        return future.result()

    async def _request(self, p, blobs):
        import aiohttp
        from yarl import URL
        url, method, body = p["url"], p["method"], blobs[0] if blobs else None
        proxy = urlsplit(PROXY)
        auth = guard.proxy_auth(PROXY)
        limit = p.get("timeout")
        timeout = (aiohttp.ClientTimeout(total=None, sock_connect=limit, sock_read=limit) if p.get("per_read")
                   else aiohttp.ClientTimeout(total=limit))
        options = {"proxy": f"http://{proxy.netloc.rpartition('@')[2]}",
                   "proxy_auth": aiohttp.BasicAuth(*auth) if auth else None,
                   "allow_redirects": False,
                   "timeout": timeout}
        headers = {**p["headers"], "Accept-Encoding": "identity"}
        # Covers the whole operation: once any request may have left, a later failure (redirect target,
        # aiohttp's own retry on a reused connection) must not be reported as "nothing was sent".
        state = {"sent": False}
        redirected = False
        for _ in range(_MAX_REDIRECTS + 1):
            if not urlsplit(url).path:
                url = urlsplit(url)._replace(path="/").geturl()
            if urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
                raise Failure("blocked", "only https:// is allowed on the Modal route", sent=state["sent"])
            try:
                async with self._session(method).request(method, URL(url, encoded=True), headers=headers,
                                                         data=body, trace_request_ctx=state, **options) as r:
                    state["sent"] = True
                    location = r.headers.get("Location")
                    keeps_method = method == "GET" or r.status in (301, 302, 303)
                    if 300 <= r.status < 400 and location and p["redirects"] != "none" and keeps_method:
                        target = urljoin(url, location)
                        if p["redirects"] == "same-origin" and _origin(target) != _origin(url):
                            raise Failure("redirect", "refusing cross-origin or HTTPS-downgrade redirect")
                        redirected, url, method, body = True, target, "GET", None
                        headers.pop("Content-Type", None)
                        continue
                    result, parts = await self._body(r, p.get("spool"))
                    return {**result, "redirected": redirected}, parts
            except aiohttp.ClientHttpProxyError as e:
                kind = "proxy_auth" if e.status == 407 else "proxy"
                raise Failure(kind, f"proxy could not open a tunnel ({e.status})", sent=state["sent"]) from None
            except aiohttp.ClientProxyConnectionError as e:
                raise Failure("proxy", f"proxy is unreachable ({type(e.os_error).__name__})",
                              sent=state["sent"]) from None
            except aiohttp.ClientConnectorError as e:
                raise Failure("connection", redact(e), sent=state["sent"], remote_type=type(e).__name__) from None
            except self.asyncio.TimeoutError:
                raise Failure("timeout", "request timed out", remote_type="TimeoutError") from None
            except aiohttp.ClientError as e:
                raise Failure("connection", f"{type(e).__name__}: {redact(e)}", remote_type=type(e).__name__) from None
        raise Failure("redirect", "too many redirects")

    @staticmethod
    async def _body(response, spool):
        data, size, out = bytearray(), 0, None
        try:
            async for chunk in response.content.iter_chunked(1 << 20):
                size += len(chunk)
                if out is None and spool and size > _SPOOL_BYTES:
                    out = open(spool, "r+b")
                    out.write(data)
                    data = bytearray()
                if out is None:
                    data += chunk
                else:
                    out.write(chunk)
        finally:
            if out is not None:
                out.close()
        result = {"status": response.status, "headers": list(response.headers.items()), "spooled": out is not None}
        return result, [data]


def _origin(url):
    u = urlsplit(url)
    return u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80)


# ── CLI ─────────────────────────────────────────────────────────────────────
class Cli:
    def __init__(self):
        self.running = set()

    def run(self, p, blobs, emit):
        env = dict(os.environ)
        for name, value in p["env"].items():
            if guard.is_bypass_var(name):
                raise Failure("blocked", f"{name} may not be overridden for the Modal CLI", sent=False)
            env[name] = value
        # A first deployment passes a token that is not in the route yet.
        tokens = [p["env"].get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")]
        proc = subprocess.Popen(
            [sys.executable, os.path.join(_HERE, "child.py"), "--cli", *p["args"]],
            cwd=p.get("cwd") or None, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace")
        self.running.add(proc)
        try:
            for line in proc.stdout:
                emit(redact(line, tokens))
            return proc.wait()
        finally:
            self.running.discard(proc)

    def stop(self):
        for proc in list(self.running):
            proc.terminate()


def run_cli(args) -> int:
    """Only the Modal CLI, the plugin's own Secret update and its GPU smoke test are accepted."""
    import runpy
    if args[:2] == ["-m", "modal"]:
        sys.path[0:0] = [os.getcwd()]       # same import path as `python -m modal`
        sys.argv = ["modal", *args[2:]]
        runpy.run_module("modal", run_name="__main__", alter_sys=True)
        return 0
    if len(args) >= 5 and args[0] == "-c" and args[3] == "secret-upsert":
        sys.path.insert(0, args[2])
        import node_sync
        return node_sync._secret_upsert_main(args[4:])
    probe = os.path.join(os.path.dirname(_HERE), "modal_app", "pure_gpu_probe.py")
    if args and os.path.realpath(args[0]) == os.path.realpath(probe):
        sys.argv = list(args)
        runpy.run_path(probe, run_name="__main__")
        return 0
    print("unsupported Modal CLI command")
    return 2


# ── server ──────────────────────────────────────────────────────────────────
def serve(stdin, stdout) -> None:
    from concurrent.futures import ThreadPoolExecutor
    lock, probe, sdk, http, cli = threading.Lock(), Probe(), Sdk(), Http(), Cli()
    operations = {name: getattr(sdk, name) for name in
                  ("fn_remote", "fn_url", "dict_get", "dict_set", "vol_reload", "vol_listdir",
                   "vol_remove", "vol_upload", "vol_read")}
    operations.update(http=http.request, cli=cli.run)

    def send(header, blobs=()):
        with lock:
            wire.write(stdout, header, blobs)

    def handle(header, blobs):
        rid, started = header["id"], False
        try:
            operation = operations[header["op"]]
            probe.ensure()
            started = True
            result = operation(header["params"], blobs, lambda line: send({"id": rid, "line": line}))
            has_body = header["op"] in ("http", "vol_read") and isinstance(result, tuple)
            result, parts = result if has_body else (result, ())
            if header["op"] != "cli":
                probe.succeeded()
            send({"id": rid, "ok": True, "result": result}, parts)
        except BaseException as e:
            failure = e if isinstance(e, Failure) else classify(e, probe)
            send({"id": rid, "ok": False, "kind": failure.kind, "message": redact(failure),
                  "sent": bool(started and failure.sent), "type": failure.remote_type})

    pool = ThreadPoolExecutor(max_workers=32)
    try:
        while True:
            pool.submit(handle, *wire.read(stdin))
    except EOFError:
        cli.stop()          # the parent closed us or died


def main() -> int:
    global PROXY
    try:
        PROXY = guard.install()
    except guard.UnsafeEnvironment as e:
        print(f"[modal_comm] refused: {e}", file=sys.stderr, flush=True)
        return guard.EXIT_BLOCKED
    if sys.argv[1:2] == ["--cli"]:
        return run_cli(sys.argv[2:])
    # Keep the IPC stream private: anything the SDK prints goes to stderr instead.
    stdout = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    serve(sys.stdin.buffer, stdout)
    sys.stderr.flush()
    os._exit(0)             # do not wait for in-flight SDK threads


if __name__ == "__main__":
    sys.exit(main())

"""NAS → Modal communication contract (issue #8, docs/COMMUNICATION_PROFILES.md).

Real child processes and real sockets, loopback only: a dummy CONNECT proxy, a dummy TLS origin
standing in for Modal, and a plain listener that must never be reached directly.
Tests that need the pinned SDK are skipped without it; the CI job `modal-sdk` installs it.
"""
import ast
import asyncio
import importlib.util
import json
import os
import shutil
import socket
import socketserver
import ssl
import subprocess
import sys
import textwrap
import threading
import time
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bridge_client as bc  # noqa: E402
import modal_client as mc  # noqa: E402
import modal_comm as comm  # noqa: E402
import node_sync  # noqa: E402
from modal_comm import guard, jobs  # noqa: E402
from private_json import atomic_write_json  # noqa: E402

BASE = "https://ws--app"
WF = {"1": {"class_type": "X", "inputs": {}}}


# ── dummy network ───────────────────────────────────────────────────────────
class _ProxyHandler(socketserver.StreamRequestHandler):
    def handle(self):
        srv = self.server
        target = self.rfile.readline().split()[1].decode()
        auth = ""
        while (line := self.rfile.readline().strip()):
            if line.lower().startswith(b"proxy-authorization:"):
                auth = line.split(b":", 1)[1].strip().decode()
        srv.seen.append((target, auth))
        if srv.refuse and (len(srv.seen) > srv.refuse_after):
            self.wfile.write(f"HTTP/1.1 {srv.refuse} Refused\r\nContent-Length: 0\r\n\r\n".encode())
            return
        with socket.create_connection(srv.origin) as up:
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")

            def pump(src, dst):
                try:
                    while (data := src.recv(65536)):
                        dst.sendall(data)
                except OSError:
                    pass
                for s in (src, dst):
                    try:
                        s.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            back = threading.Thread(target=pump, args=(up, self.connection), daemon=True)
            back.start()
            pump(self.connection, up)
            back.join(5)


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        pass


class _Origin(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


class _OriginHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_a):
        pass

    def _serve(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.requests.append(types.SimpleNamespace(
            host=self.headers["Host"], path=self.path, body=body, peer=self.client_address,
            headers=self.headers))
        reply = self.server.reply(self, body)
        if reply is None:                      # drop the connection without an answer
            self.close_connection = True
            self.connection.close()
            return
        status, data, headers = reply
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _serve


@pytest.fixture(scope="session")
def tls_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("tls")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(d / "key.pem"),
                    "-out", str(d / "cert.pem"), "-days", "2", "-subj", "/CN=test",
                    "-addext", "subjectAltName=DNS:*.modal.run,DNS:*.modal.com",
                    "-addext", "keyUsage=critical,digitalSignature,keyCertSign"],
                   check=True, capture_output=True)
    return d


@pytest.fixture
def net(tls_files, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", str(tls_files / "cert.pem"))
    servers = []

    def start(server):
        servers.append(server)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return server

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tls_files / "cert.pem", tls_files / "key.pem")
    origin = _Origin(("127.0.0.1", 0), _OriginHandler)
    origin.socket = context.wrap_socket(origin.socket, server_side=True, do_handshake_on_connect=False)
    origin.requests = []
    origin.reply = lambda h, body: (200, b'{"status": "running"}', {})
    start(origin)

    def proxy(refuse=None, refuse_after=0):
        p = _Server(("127.0.0.1", 0), _ProxyHandler)
        p.seen, p.refuse, p.refuse_after, p.origin = [], refuse, refuse_after, origin.server_address
        p.endpoint = f"127.0.0.1:{p.server_address[1]}"
        return start(p)

    comm.close_all()
    yield types.SimpleNamespace(origin=origin, proxy=proxy)
    comm.close_all()
    for s in servers:
        s.shutdown()
        s.server_close()


def _cfg(selected="vpn-a", **profiles):
    return {"communication_profile": selected, "modal_endpoint_base": BASE, "bridge_api_key": "k",
            "communication_profiles": {k.replace("_", "-"): v for k, v in profiles.items()}}


def _closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(cfg, label="status", **kw):
    async def go():
        async with comm.session(cfg, timeout=30) as s:
            async with s.get(f"{BASE}-{label}.modal.run", **kw) as r:
                return r.status, await r.read()
    return asyncio.run(go())


# ── routing, reuse, switching ───────────────────────────────────────────────
def test_requests_use_the_selected_proxy_and_reuse_one_process_and_connection(net):
    a, b = net.proxy(), net.proxy()
    cfg = _cfg(vpn_a=a.endpoint, vpn_b=b.endpoint)
    before = dict(os.environ)
    for _ in range(3):
        assert _get(cfg, params={"job_id": "j"}, headers={"X-Bridge-Key": "k"}) == (200, b'{"status": "running"}')
    assert dict(os.environ) == before, "the ComfyUI process environment must not change"
    assert len(comm._workers) == 1, "one process for all polls"
    assert [r.path for r in net.origin.requests] == ["/?job_id=j"] * 3
    assert net.origin.requests[0].headers["X-Bridge-Key"] == "k"
    assert len({r.peer for r in net.origin.requests}) == 1, "polls must reuse the connection"
    assert "ws--app-status.modal.run:443" in [t for t, _ in a.seen]
    assert b.seen == []


def test_switching_opens_a_new_route_and_keeps_the_running_one(net):
    a, b, a2 = net.proxy(), net.proxy(), net.proxy()
    job1 = _cfg(vpn_a=a.endpoint, vpn_b=b.endpoint)
    _get(job1)
    worker_a = next(iter(comm._workers.values()))
    _get({**job1, "communication_profile": "vpn-b"})
    seen_a = len(a.seen)
    assert len(comm._workers) == 2 and b.seen, "the new selection has its own process"
    assert worker_a.proc.poll() is None, "the running job's process survives the switch"
    _get(job1)
    assert next(iter(comm._workers.values())) is worker_a and len(a.seen) == seen_a, "same connection as before"
    # The same name with another endpoint must not reuse the old connection either.
    _get(_cfg(vpn_a=a2.endpoint))
    assert a2.seen and len(comm._workers) == 3


def test_binary_and_large_bodies_are_intact(net):
    payload, big = bytes(range(256)) * 40, os.urandom(6 << 20)
    net.origin.reply = lambda h, body: (200, big if h.command == "GET" else body, {})
    cfg = _cfg(vpn_a=net.proxy().endpoint)
    assert _get(cfg)[1] == big
    req = urllib.request.Request(f"{BASE}-run.modal.run/", data=payload, method="POST")
    with comm.open_url(cfg, req, timeout=30) as r:
        assert r.read() == payload
    assert net.origin.requests[-1].body == payload


def test_redirects_and_plain_http_stay_refused(net):
    net.origin.reply = lambda h, body: (302, b"", {"Location": "https://other--app-status.modal.run/"})
    cfg = _cfg(vpn_a=net.proxy().endpoint)
    with pytest.raises(ValueError):
        comm.open_url(cfg, urllib.request.Request(f"{BASE}-status.modal.run/"), timeout=30)
    assert _get(cfg, allow_redirects=False)[0] == 302
    assert {r.host for r in net.origin.requests} == {"ws--app-status.modal.run"}
    with pytest.raises(comm.CommError) as e:
        comm.call(cfg, "http", {"method": "GET", "url": "http://ws--app-status.modal.run/", "headers": {},
                                "redirects": "none"})
    assert e.value.kind == "blocked" and not e.value.sent


# ── fail closed ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cfg", [
    {}, _cfg("", vpn_a="127.0.0.1:1"), _cfg("nope", vpn_a="127.0.0.1:1"), _cfg("Direct", vpn_a="127.0.0.1:1"),
    _cfg(vpn_a="no-port"), _cfg(vpn_a="socks5://127.0.0.1:1"), _cfg(vpn_a={"username": "u"}), _cfg(vpn_a=None),
])
def test_missing_unknown_or_invalid_profile_starts_nothing(cfg):
    comm.close_all()
    for action in (lambda: _get(cfg), lambda: comm.sdk(cfg).Volume.from_name("v").reload(),
                   lambda: comm.run_cli(cfg, [sys.executable, "-m", "modal", "deploy"])):
        with pytest.raises(comm.CommError) as e:
            action()
        assert e.value.kind == "profile" and e.value.sent is False
    assert not comm._workers


@pytest.mark.parametrize("failure, kind", [("down", "proxy"), (407, "proxy_auth"), (502, "proxy")])
def test_proxy_failure_never_falls_back(net, capfd, failure, kind):
    other = net.proxy()
    endpoint = f"127.0.0.1:{_closed_port()}" if failure == "down" else net.proxy(refuse=failure).endpoint
    cfg = _cfg(vpn_a={"endpoint": endpoint, "username": "someone", "password": "pr0xy-pass word"},
               vpn_b=other.endpoint)
    for action in (lambda: _get(cfg), lambda: comm.sdk(cfg).Function.from_name("a", "f").remote("submit", {}),
                   lambda: comm.run_cli(cfg, [sys.executable, "-m", "modal", "deploy"])):
        with pytest.raises(comm.CommError) as e:
            action()
        assert e.value.kind == kind and e.value.sent is False, "failed before anything reached Modal"
        assert "vpn-a" in str(e.value) and "pr0xy" not in str(e.value) and "someone" not in str(e.value)
    assert other.seen == [] and net.origin.requests == []
    comm.close_all()
    assert "pr0xy" not in "".join(capfd.readouterr())


def test_proxy_credentials_are_sent_only_to_the_proxy(net):
    import base64
    a = net.proxy()
    _get(_cfg(vpn_a={"endpoint": a.endpoint, "username": "u", "password": "p:w"}))
    assert {auth for _, auth in a.seen} == {"Basic " + base64.b64encode(b"u:p:w").decode()}
    assert net.origin.requests[0].headers["Proxy-Authorization"] is None
    assert "p:w" not in repr(next(iter(comm._workers)))


def test_inherited_bypass_settings_are_removed(net, monkeypatch):
    a = net.proxy()
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "*")
    monkeypatch.setenv("MODAL_DISABLE_API_PROXY", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    assert _get(_cfg(vpn_a=a.endpoint))[0] == 200 and a.seen
    assert os.environ["NO_PROXY"] == "*" and os.environ["MODAL_DISABLE_API_PROXY"] == "1"


@pytest.mark.parametrize("change", [
    {"NO_PROXY": "modal.com"}, {"no_proxy": "*"}, {"MODAL_DISABLE_API_PROXY": "1"},
    {"HTTPS_PROXY": None}, {"https_proxy": "http://127.0.0.1:1"},
    {k: None for n in guard.PROXY_VARS for k in (n, n.lower())},
])
def test_child_refuses_an_unsafe_environment(change):
    env = comm.child_environment(comm.resolve(_cfg(vpn_a="127.0.0.1:9")))
    for k, v in change.items():
        env.pop(k, None) if v is None else env.update({k: v})
    r = subprocess.run([sys.executable, str(comm._CHILD)], env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == guard.EXIT_BLOCKED and "refused" in r.stderr
    assert "127.0.0.1" not in r.stderr


# ── the guard, against real sockets ─────────────────────────────────────────
def _guarded(code, proxy_endpoint, **env):
    prefix = f"import os, socket, sys\nsys.path.insert(0, {str(ROOT / 'modal_comm')!r})\nimport guard\nguard.install()\n"
    full = {**comm.child_environment(comm.resolve(_cfg(vpn_a=proxy_endpoint))), **env}
    return subprocess.run([sys.executable, "-c", prefix + textwrap.dedent(code)], env=full,
                          capture_output=True, text=True, timeout=60)


@pytest.fixture
def forbidden():
    """A listener outside the proxy: any accepted connection or datagram is a leak."""
    tcp, udp = socket.create_server(("127.0.0.1", 0)), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))
    for s in (tcp, udp):
        s.settimeout(0.3)
    yield types.SimpleNamespace(tcp=tcp.getsockname()[1], udp=udp.getsockname()[1])
    for s, read in ((tcp, tcp.accept), (udp, lambda: udp.recvfrom(10))):
        with pytest.raises(socket.timeout):
            read()
        s.close()


@pytest.mark.parametrize("code", [
    "socket.create_connection(('127.0.0.1', TCP))",
    "socket.socket().connect_ex(('127.0.0.1', TCP))",
    "import asyncio; asyncio.run(asyncio.open_connection('127.0.0.1', TCP))",
    "import threading; t = threading.Thread(target=lambda: socket.create_connection(('127.0.0.1', TCP))); "
    "t.start(); t.join()",
    "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({}))"
    ".open('http://127.0.0.1:TCP/')",
    "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', UDP))",
    "socket.getaddrinfo('api.modal.com', 443)",
    "socket.gethostbyname('api.modal.com')",
    "import asyncio; asyncio.run(asyncio.open_connection('api.modal.com', 443))",
    # Swallowing exceptions must not help: the process is gone.
    "try:\n    socket.create_connection(('127.0.0.1', TCP))\nexcept BaseException:\n    pass",
    "pid = os.fork()\nif pid == 0:\n    socket.create_connection(('127.0.0.1', TCP))\n"
    "sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))",
])
def test_guard_aborts_before_any_direct_traffic(forbidden, code):
    r = _guarded(code.replace("TCP", str(forbidden.tcp)).replace("UDP", str(forbidden.udp)),
                 f"127.0.0.1:{_closed_port()}")
    assert r.returncode == guard.EXIT_BLOCKED, r.stderr
    assert "blocked direct" in r.stderr or "blocked local DNS" in r.stderr


def test_guard_blocks_direct_aiohttp(forbidden):
    pytest.importorskip("aiohttp")
    r = _guarded(f"""
        import asyncio, aiohttp
        async def go():
            async with aiohttp.ClientSession() as s:
                await s.get("http://127.0.0.1:{forbidden.tcp}/")
        asyncio.run(go())
    """, f"127.0.0.1:{_closed_port()}")
    assert r.returncode == guard.EXIT_BLOCKED, r.stderr


@pytest.mark.parametrize("code", [
    "import subprocess; subprocess.run([sys.executable, '-c', 'pass'])",
    "import subprocess; subprocess.run(['git', 'ls-remote', 'https://example.com/x'])",
    "import subprocess; subprocess.run(['git', 'remote', 'update'])",
    "os.system('true')",
    "os.execv(sys.executable, [sys.executable, '-c', 'pass'])",
    "import multiprocessing as m; m.get_context('spawn').Process(target=print).start()",
    "import multiprocessing as m; m.get_context('forkserver').Process(target=print).start()",
    "import uvloop", "import pycares", "import grpc",
])
def test_guard_refuses_unguarded_processes_and_network_stacks(code):
    r = _guarded(f"try:\n    {code}\nexcept (PermissionError, ImportError) as e:\n"
                 "    print(type(e).__name__, e)\n    sys.exit(41)", f"127.0.0.1:{_closed_port()}")
    assert r.returncode == 41 and ("not allowed" in r.stdout or "disabled" in r.stdout), r.stdout + r.stderr


def test_guard_allows_the_proxy_and_local_git(net):
    a = net.proxy()
    host, port = a.endpoint.split(":")
    r = _guarded(f"""
        import subprocess
        s = socket.create_connection(({host!r}, {port}))
        s.sendall(b"CONNECT api.modal.com:443 HTTP/1.1\\r\\n\\r\\n")
        assert s.recv(100).startswith(b"HTTP/1.1 200")
        subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True)
    """, a.endpoint)
    assert r.returncode == 0, r.stderr
    assert a.seen == [("api.modal.com:443", "")]


# ── CLI ─────────────────────────────────────────────────────────────────────
@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    pkg = tmp_path / "fake" / "modal"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(textwrap.dedent("""
        import os, socket, sys
        if sys.argv[1] == "direct":
            socket.create_connection(("127.0.0.1", int(sys.argv[2])))
        print("argv", *sys.argv[1:], flush=True)
        print("env", os.environ["EXTRA"], os.environ["MODAL_DISABLE_API_PROXY"], os.environ.get("NO_PROXY"), flush=True)
        print(os.environ["HTTPS_PROXY"], flush=True)
        sys.exit(3)
    """), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(pkg.parent))
    return tmp_path


def test_cli_runs_under_the_same_route(net, fake_cli, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    a = net.proxy()
    cfg = _cfg(vpn_a={"endpoint": a.endpoint, "username": "u", "password": "s3cret"})
    lines = []
    rc = comm.run_cli(cfg, [sys.executable, "-m", "modal", "deploy", "x.py"], cwd=str(fake_cli),
                      env={**os.environ, "EXTRA": "e1"}, on_line=lines.append)
    assert rc == 3
    assert [ln.strip() for ln in lines] == ["argv deploy x.py", "env e1 0 None", "<proxy>"]


def test_cli_direct_connection_and_bypass_env_are_stopped(net, fake_cli, forbidden):
    cfg = _cfg(vpn_a=net.proxy().endpoint)
    lines = []
    assert comm.run_cli(cfg, [sys.executable, "-m", "modal", "direct", str(forbidden.tcp)],
                        on_line=lines.append) == guard.EXIT_BLOCKED
    assert "blocked direct connection" in "".join(lines)
    for name in ("NO_PROXY", "https_proxy", "MODAL_DISABLE_API_PROXY"):
        with pytest.raises(comm.CommError) as e:
            comm.run_cli(cfg, [sys.executable, "-m", "modal", "deploy"], env={**os.environ, name: "1"})
        assert e.value.kind == "blocked" and not e.value.sent
    assert comm.run_cli(cfg, [sys.executable, "-c", "print(1)"], on_line=lines.append) == 2


# ── no double submit ────────────────────────────────────────────────────────
def _submit(cfg, monkeypatch, job_id="job-1"):
    real = asyncio.sleep
    monkeypatch.setattr(mc.asyncio, "sleep", lambda s, *a: real(0))

    async def go():
        async with comm.session(cfg, timeout=30) as s:
            try:
                return await mc.submit_job(s, cfg, WF, job_id=job_id)
            except RuntimeError as e:
                return e
    return asyncio.run(go())


def test_submit_with_a_dead_proxy_is_definitely_not_sent(net, monkeypatch):
    e = _submit(_cfg(vpn_a=f"127.0.0.1:{_closed_port()}"), monkeypatch)
    assert isinstance(e, RuntimeError) and not isinstance(e, mc.SubmitUnknown), e
    assert net.origin.requests == []


def test_lost_submit_reply_is_unknown_and_keeps_the_job_id(net, monkeypatch):
    net.origin.reply = lambda h, body: None
    e = _submit(_cfg(vpn_a=net.proxy().endpoint), monkeypatch)
    assert isinstance(e, mc.SubmitUnknown) and e.job_id == "job-1", e
    assert {json.loads(r.body)["job_id"] for r in net.origin.requests} == {"job-1"}, "retries stay idempotent"


def test_bridge_client_keeps_a_job_on_its_first_route(net, monkeypatch, tmp_path):
    a, b = net.proxy(), net.proxy()
    path = tmp_path / "config.json"
    monkeypatch.setenv("MODAL_BRIDGE_LOCAL_CONFIG", str(path))
    net.origin.reply = lambda h, body: (200, b'{"id": "j1", "status": "running"}', {})
    cfg = _cfg(vpn_a=a.endpoint, vpn_b=b.endpoint)
    path.write_text(json.dumps(cfg), encoding="utf-8")
    c = bc.BridgeClient(BASE, "k", timeout=30)
    c.submit(WF, job_id="j1")
    path.write_text(json.dumps({**cfg, "communication_profile": "vpn-b"}), encoding="utf-8")
    c.status("j1")
    assert b.seen == [], "a selection change applies to the next job"
    c.submit(WF, job_id="j2")
    assert b.seen
    path.write_text(json.dumps({**cfg, "communication_profile": ""}), encoding="utf-8")
    c._SUBMIT_RETRY_DELAYS = ()
    with pytest.raises(bc.BridgeError) as e:
        c.submit(WF, job_id="j3")
    assert not isinstance(e.value, bc.SubmitUnknown), "refused before sending = definitely not submitted"


def test_bridge_client_never_goes_direct_inside_the_plugin(monkeypatch, tmp_path):
    def load(folder):
        spec = importlib.util.spec_from_file_location("bridge_client_copy", folder / "bridge_client.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def direct(*a, **k):
        raise AssertionError("direct connection attempted")
    monkeypatch.setattr(urllib.request, "build_opener", direct)
    monkeypatch.setitem(sys.modules, "modal_comm", None)          # import modal_comm → ImportError
    req = urllib.request.Request(f"{BASE}-health.modal.run/")
    for marker in ("modal_app", "node_sync.py"):
        plugin = tmp_path / marker
        plugin.mkdir()
        (plugin / marker).mkdir()
        shutil.copy(ROOT / "bridge_client.py", plugin)
        with pytest.raises(ImportError):
            load(plugin)._open_http(req, timeout=5)
    alone = tmp_path / "vendored"
    alone.mkdir()
    shutil.copy(ROOT / "bridge_client.py", alone)
    assert load(alone)._modal_comm() is None


# ── job pins ────────────────────────────────────────────────────────────────
def test_job_pins_survive_switch_and_restart_without_storing_the_endpoint(tmp_path):
    path = tmp_path / "communication_jobs.json"
    cfg = _cfg(vpn_a={"endpoint": "127.0.0.1:1", "password": "hidden", "username": "u"}, vpn_b="127.0.0.1:2")
    assert jobs.pin(path, "j1", cfg, atomic_write_json) is True
    assert jobs.pin(path, "j1", cfg, atomic_write_json) is False
    assert "127.0.0.1" not in path.read_text() and "hidden" not in path.read_text()
    switched = {**cfg, "communication_profile": "vpn-b"}
    assert comm.resolve(jobs.config_for(path, "j1", switched)).name == "vpn-a"
    assert comm.resolve(jobs.config_for(path, "new", switched)).name == "vpn-b"
    jobs._snapshots.clear()                                       # NAS restart
    assert comm.resolve(jobs.config_for(path, "j1", switched)).port == 1
    # The job's profile was removed: refuse, never move to the current selection.
    gone = _cfg("vpn-b", vpn_b="127.0.0.1:2")
    with pytest.raises(comm.CommError) as e:
        comm.resolve(jobs.config_for(path, "j1", gone))
    assert e.value.kind == "profile"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(RuntimeError):
        jobs.config_for(path, "j1", switched)


def test_selection_is_not_part_of_the_deployment():
    cfg = {"modal_app_name": "a", "comfyui_tag": "v1"}
    before = node_sync.deploy_env(cfg)
    after = node_sync.deploy_env({**cfg, **_cfg("vpn-b", vpn_b="127.0.0.1:2"), "modal_endpoint_base": "",
                                  "bridge_api_key": ""})
    assert before == after


# ── local routes ────────────────────────────────────────────────────────────
@pytest.fixture
def web_app(monkeypatch):
    pytest.importorskip("aiohttp")
    import test_routes as harness
    rt = sys.modules["comfyui_modal_bridge.routes"]
    state = types.SimpleNamespace(harness=harness, rt=rt, used=[], down=set(), submits=0)

    class Reply:
        status = 200

        async def json(self, content_type=None):
            return {"status": "running"}

    class Context:
        async def __aenter__(self):
            return Reply()

        async def __aexit__(self, *a):
            return False

    class Session:
        def __init__(self, cfg, timeout=300):
            self.name = rt.modal_comm.resolve(cfg).name

        async def __aenter__(self):
            state.used.append(self.name)
            if self.name in state.down:
                raise rt.modal_comm.CommError("proxy", f"VPN profile {self.name}: proxy is unreachable")
            return self

        async def __aexit__(self, *a):
            return False

        def get(self, url, **kw):
            return Context()

    async def submit(session, cfg, **kw):
        state.submits += 1
        return {"id": kw["job_id"], "gpu": "test"}

    async def cancel(session, cfg, job_id):
        return {"id": job_id, "status": "cancelled"}
    monkeypatch.setattr(rt.modal_comm, "session", Session)
    monkeypatch.setattr(rt.modal_client, "submit_job", submit)
    monkeypatch.setattr(rt.modal_client, "cancel", cancel)
    monkeypatch.setattr(rt.node_sync, "plan_node_sync", lambda prompt: {})
    harness._set_cfg(gpu_tier="primary")
    yield state
    harness._set_cfg()


async def _post(c, path, **body):
    r = await c.post("/modal_bridge/" + path, json=body)
    return r.status, await r.json()


async def _poll(c, job, extra=""):
    r = await c.get(f"/modal_bridge/poll?job_id={job}{extra}")
    return r.status, await r.json()


def test_route_is_fixed_at_submit_and_only_explicit_recovery_moves_it(web_app):
    w, (one, two) = web_app, (f"c-{time.time_ns()}", f"d-{time.time_ns()}")

    async def go(c):
        assert (await _post(c, "submit", prompt={}, local_nodes={}, job_id=one))[0] == 200
        assert (await _post(c, "config", communication_profile="vpn-b"))[0] == 200
        assert (await _poll(c, one))[1]["status"] == "running"
        assert w.used == ["vpn-a", "vpn-a"], "the running job stays on its route"
        assert (await _post(c, "submit", prompt={}, local_nodes={}, job_id=two))[0] == 200
        assert w.used[-1] == "vpn-b", "the next job uses the new selection"

        w.down.add("vpn-a")
        w.used.clear()
        status, body = await _poll(c, one)
        assert status == 502 and body["kind"] == "proxy" and body["recovery_profile"] == "vpn-b"
        status, body = await _post(c, "cancel", job_id=one)
        assert status == 502 and body["still_billing"] is True
        assert w.used == ["vpn-a", "vpn-a"], "no automatic fallback to the other VPN"

        assert (await _post(c, "cancel", job_id=one, recovery=True))[1]["status"] == "cancelled"
        assert (await _poll(c, one, "&recovery=1"))[1]["status"] == "running"
        assert (await _poll(c, one))[1]["status"] == "running"
        assert w.used[2:] == ["vpn-b"] * 3, "explicit recovery re-pins the same job"
        assert w.submits == 2, "recovery never submits"
    w.harness._run(go)


def test_nothing_is_submitted_without_a_profile(web_app):
    async def go(c):
        for selected in ("", "unknown"):
            web_app.harness._set_cfg(gpu_tier="primary", communication_profile=selected)
            status, body = await _post(c, "submit", prompt={}, local_nodes={})
            assert status == 502 and "nothing was sent" in body["error"]
    web_app.harness._run(go)
    assert web_app.submits == 0 and web_app.used == []


def test_config_api_exposes_names_only_and_accepts_registered_profiles(web_app):
    profiles = {"vpn-a": {"endpoint": "proxy.example:8888", "username": "u", "password": "proxy-secret"},
                "vpn-b": "proxy.example:8889"}
    w = web_app
    before = w.harness._set_cfg(communication_profiles=profiles, communication_profile="gone")

    async def go(c):
        body = await (await c.get("/modal_bridge/config")).json()
        assert body["communication_profiles"] == ["vpn-a", "vpn-b"] and body["communication_profile"] == ""
        assert "proxy.example" not in json.dumps(body) and "proxy-secret" not in json.dumps(body)
        for bad in ("Direct", "", None, 1):
            assert (await _post(c, "config", communication_profile=bad))[0] == 400
        assert (await _post(c, "config", communication_profiles={}))[0] == 400, "the mapping is edited on the NAS only"
        status, body = await _post(c, "config", communication_profile="vpn-b")
        assert status == 200 and body["communication_profile"] == "vpn-b"
    w.harness._run(go)
    after = json.loads(w.harness.cfg_mod._config_path().read_text(encoding="utf-8"))
    assert {k: after[k] for k in before} == {**before, "communication_profile": "vpn-b"}


# ── no entry point left in the ComfyUI process ──────────────────────────────
def test_no_modal_entry_point_outside_the_communication_process():
    """Every network / process primitive in NAS code must be on this list, with a reason."""
    allowed = {
        ("node_sync.py", "urlopen"): 2,            # Comfy Registry metadata and archive
        ("node_sync.py", "subprocess.run"): 3,     # git ls-remote (GitHub), local git, "is modal importable"
        ("node_sync.py", "subprocess.call"): 1,    # _secret_upsert_main: runs inside the guarded CLI only
        ("node_sync.py", "import modal"): 1,       # the same function
        ("bridge_client.py", "build_opener"): 1,   # local ComfyUI, or a vendored copy without the plugin
        ("modal_app/pure_gpu_probe.py", "import modal"): 1,     # main() runs inside the guarded CLI only
    }
    primitives = {"urlopen", "build_opener", "ClientSession", "HTTPSConnection", "HTTPConnection",
                  "create_connection", "open_connection", "create_subprocess_exec", "create_subprocess_shell",
                  "Popen", "system", "check_output", "check_call"}
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    found = {}
    for rel in tracked:
        if rel.startswith(("tests/", "modal_comm/")) or (
                rel.startswith("modal_app/") and rel != "modal_app/pure_gpu_probe.py"):
            continue
        for node in ast.walk(ast.parse((ROOT / rel).read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = ["import " + a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = ["import " + (node.module or "")]
            names = [n for n in names if n.split()[1].split(".")[0] in ("modal", "requests", "httpx", "grpclib")]
            if isinstance(node, ast.Call):
                call = ast.unparse(node.func)
                if call.startswith("subprocess."):
                    names = [call]
                elif call.rpartition(".")[2] in primitives and rel != "modal_app/pure_gpu_probe.py":
                    names = [call.rpartition(".")[2]]
                assert not call.startswith(("os.environ.update", "os.environ.setdefault", "os.putenv")), rel
            if isinstance(node, (ast.Assign, ast.Delete)) and rel != "modal_app/pure_gpu_probe.py":
                assert not any(ast.unparse(t).startswith("os.environ[") for t in node.targets), rel
            for name in names:
                if rel != "modal_app/pure_gpu_probe.py" or name == "import modal":
                    found[rel, name] = found.get((rel, name), 0) + 1
    assert found == allowed


def test_gpu_probe_only_runs_inside_the_guard(tmp_path):
    src = (ROOT / "modal_app" / "pure_gpu_probe.py").read_text(encoding="utf-8")
    assert 'getattr(sys.modules.get("guard"), "installed", False)' in src.split('if __name__ == "__main__":')[1]
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "modal_app" / "pure_gpu_probe.py"),
                        "--config", str(tmp_path / "config.json")], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "Communication mode is not selected" in r.stderr, r.stderr


# ── the pinned SDK ──────────────────────────────────────────────────────────
def _pinned():
    line = next(ln for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if ln.startswith("modal["))
    assert f'"{line}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8"), "both files must pin the same SDK"
    return line.partition("==")[2]


def test_sdk_is_pinned_with_the_proxy_extra():
    assert tuple(map(int, _pinned().split("."))) >= (1, 5, 1)


_GRPC = """
    import asyncio
    from modal._utils.grpc_utils import create_channel
    async def go():
        channel = create_channel("https://api.modal.com")
        try:
            await asyncio.wait_for(channel.__connect__(), 20)
        except Exception as e:
            print("ended:", type(e).__name__)
"""
_BLOB = """
    import asyncio
    from modal._utils.http_utils import _http_client_with_tls
    async def go():
        async with _http_client_with_tls(20) as s:
            try:
                await s.put("https://bucket.example.com/signed", data=b"x")
            except Exception as e:
                print("ended:", type(e).__name__)
"""


def test_sdk_surface_used_by_the_child():
    modal = pytest.importorskip("modal")
    assert modal.__version__ == _pinned() and comm.available()
    for owner, names in ((modal.Function, "from_name remote get_web_url"), (modal.Dict, "from_name get"),
                         (modal.Volume, "from_name reload listdir remove_file batch_upload read_file_into_fileobj"),
                         (modal.Secret, "from_name update objects"),
                         (modal.exception, "AuthError NotFoundError")):
        assert all(hasattr(owner, n) for n in names.split()), owner


@pytest.mark.parametrize("code, target", [(_GRPC, "api.modal.com:443"), (_BLOB, "bucket.example.com:443")])
def test_sdk_grpc_and_blob_go_through_the_proxy(net, code, target):
    pytest.importorskip("modal")
    a = net.proxy()
    r = _guarded(textwrap.dedent(code) + "\nasyncio.run(go())", a.endpoint)
    # The dummy origin is not Modal, so TLS / HTTP2 fails after the tunnel; only the path matters here.
    assert r.returncode == 0, r.stderr
    assert target in [t for t, _ in a.seen]


@pytest.mark.parametrize("code, leak", [
    (_GRPC, "[os.environ.pop(k) for k in list(os.environ) if k.lower().endswith('_proxy')]"),
    (_GRPC, "os.environ['NO_PROXY'] = os.environ['no_proxy'] = '*'"),
    (_GRPC, "os.environ['MODAL_DISABLE_API_PROXY'] = '1'"),
    (_BLOB, "[os.environ.pop(k) for k in list(os.environ) if k.lower().endswith('_proxy')]"),
    (_BLOB, "os.environ['MODAL_DISABLE_API_PROXY'] = '1'"),
])
def test_sdk_leaks_introduced_after_startup_are_aborted(net, code, leak):
    pytest.importorskip("modal")
    a = net.proxy()
    r = _guarded(textwrap.dedent(code) + f"\n{leak}\nasyncio.run(go())", a.endpoint)
    assert r.returncode == guard.EXIT_BLOCKED, r.stdout + r.stderr
    assert a.seen == [] and net.origin.requests == []


def test_real_modal_cli_starts_under_the_guard(net):
    pytest.importorskip("modal")
    lines = []
    rc = comm.run_cli(_cfg(vpn_a=net.proxy().endpoint), [sys.executable, "-m", "modal", "--version"],
                      on_line=lines.append)
    assert rc == 0 and _pinned() in "".join(lines), lines

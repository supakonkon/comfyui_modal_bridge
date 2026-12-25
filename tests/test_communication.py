"""NAS → Modal only through the communication mode selected in Modal Setup (issue #8).

Real communication process, sockets and TLS on loopback; only the VPN proxies and Modal are stand-ins.

Acceptance criterion → test
  All traffic uses the selected VPN, whatever the environment says     submit_poll_and_cancel, real_modal_cli
  Unset or unregistered mode: nothing is sent                          nothing_is_sent
  VPN down: fail before a GPU starts, no other route, no secrets       failing_proxy, queue_job, cli_output
  Switching: running jobs keep their VPN, new jobs use the new one     running_job, queue_job
  Recovery only on request, for the same job, through the agreed mode  recovery
  Traffic beside the proxy is stopped before it leaves                 direct_traffic
  Real-size transfers                                                  large_uploads
  Proxy, authentication and version problems are told apart            problems
  Setup offers the registered names only                               setup_api
"""
import asyncio
import importlib
import json
import os
import socket
import socketserver
import ssl
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

import pytest

pytest.importorskip("modal", reason="needs the pinned SDK (requirements.txt)")

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

import test_routes as harness  # noqa: E402
from test_integrated_runtime import request as queue_request  # noqa: E402
from comfyui_modal_bridge import config, integrated_client, modal_client, modal_comm  # noqa: E402

MODAL_CLI = [sys.executable, "-m", "modal"]
# Inherited settings that would lead around the selected proxy.
BYPASS = {"NO_PROXY": "*", "MODAL_DISABLE_API_PROXY": "1", "HTTPS_PROXY": "http://127.0.0.1:1"}


class Proxy(socketserver.ThreadingTCPServer):
    """One VPN: an HTTP CONNECT proxy whose tunnels all end at the stand-in for Modal."""
    daemon_threads = True

    def __init__(self, name, modal):
        super().__init__(("127.0.0.1", 0), _Tunnel)
        self.name, self.modal = name, modal
        self.endpoint = f"127.0.0.1:{self.server_address[1]}"
        self.targets, self.refuse, self.open = [], None, []

    def stop(self):
        """The VPN goes down: no new connection, and the open ones break."""
        self.shutdown()
        self.server_close()
        for sock in self.open:
            _shut(sock)


def _shut(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class _Tunnel(socketserver.StreamRequestHandler):
    def handle(self):
        proxy = self.server
        target = self.rfile.readline().split()[1].decode()
        while self.rfile.readline().strip():
            pass
        proxy.targets.append(target)
        if proxy.refuse:
            self.wfile.write(f"HTTP/1.1 {proxy.refuse} Refused\r\nContent-Length: 0\r\n\r\n".encode())
            return
        with socket.create_connection(proxy.modal.server_address) as upstream:
            proxy.modal.tunnels[upstream.getsockname()] = proxy.name
            proxy.open += [self.connection, upstream]
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            back = threading.Thread(target=self._pump, args=(upstream, self.connection), daemon=True)
            back.start()
            self._pump(self.connection, upstream)
            back.join(5)

    @staticmethod
    def _pump(source, target):
        try:
            while data := source.recv(65536):
                target.sendall(data)
        except OSError:
            pass
        _shut(source)
        _shut(target)


class Modal(ThreadingHTTPServer):
    """The deployed endpoints. answers[label]: JSON value, bytes, (status, value) or a function returning one."""
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Endpoint)
        self.tunnels, self.requests = {}, []
        self.answers = {
            "run": lambda r: {"id": r.body["job_id"], "status": "queued", "gpu": "H100"},
            "status": lambda r: {"id": r.query["job_id"], "status": "running"},
            "cancel": lambda r: {"id": r.body["job_id"], "status": "cancelled"},
            "health": {"healthy": True, "deployed_version": "0"},
        }

    def handle_error(self, request, client_address):
        pass

    def routes(self):
        """(endpoint, VPN it came through) of every request so far."""
        return [(r.label, r.via) for r in self.requests]


class _Endpoint(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def _serve(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        label = self.headers["Host"].split(".")[0].rpartition("-")[2]
        request = types.SimpleNamespace(
            label=label, query=dict(parse_qsl(urlsplit(self.path).query)),
            body=json.loads(raw) if raw else None, via=self.server.tunnels.get(self.client_address))
        self.server.requests.append(request)
        answer = self.server.answers.get(label, (404, {}))
        answer = answer(request) if callable(answer) else answer
        status, value = answer if isinstance(answer, tuple) else (200, answer)
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _serve


@pytest.fixture(scope="session")
def certificate(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tls")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=test",
                    "-keyout", str(folder / "key.pem"), "-out", str(folder / "cert.pem"),
                    "-addext", "subjectAltName=DNS:*.modal.run,DNS:*.modal.com",
                    "-addext", "keyUsage=critical,digitalSignature,keyCertSign"], check=True, capture_output=True)
    return folder


@pytest.fixture
def net(certificate, monkeypatch):
    """net.modal, and net.vpn(name) which starts another proxy."""
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate / "cert.pem"))
    monkeypatch.delenv("MODAL_SERVER_URL", raising=False)       # the proxy check names the real host
    servers = []

    def start(server):
        servers.append(server)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return server
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate / "cert.pem", certificate / "key.pem")
    modal = Modal()
    modal.socket = context.wrap_socket(modal.socket, server_side=True, do_handshake_on_connect=False)
    start(modal)
    modal_comm.close_all()
    yield types.SimpleNamespace(modal=modal, vpn=lambda name: start(Proxy(name, modal)))
    modal_comm.close_all()
    for server in servers:
        server.shutdown()
        server.server_close()


class Http:
    """What the browser does: requests to /modal_bridge/..."""

    def __init__(self, client):
        self.client = client

    async def get(self, path, method="GET", body=None, **query):
        async with self.client.request(method, "/modal_bridge/" + path, params=query, json=body) as r:
            text = await r.text()
            return types.SimpleNamespace(status=r.status, text=text, body=json.loads(text))

    async def post(self, path, **body):
        return await self.get(path, "POST", body)

    async def submit(self, job_id, text=""):
        return await self.post("submit", job_id=job_id, local_nodes={},
                               prompt={"1": {"class_type": "Note", "inputs": {"text": text}}})


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    """The plugin with its real network code. configure() registers proxies as modes and selects the first."""
    async def no_wait(_seconds):
        pass

    def configure(*vpns, **values):
        harness._set_cfg(**{"gpu_tier": "primary", "communication_profiles": {v.name: v.endpoint for v in vpns},
                            "communication_profile": vpns[0].name, **values})
        return config.load_config()

    def run(scenario):
        async def main():
            app = web.Application(client_max_size=64 << 20)
            app.add_routes(harness._ROUTES)
            async with TestClient(TestServer(app),
                                  headers={"X-Modal-Bridge-Capability": "cap-secret-value"}) as client:
                return await scenario(Http(client))
        return asyncio.run(asyncio.wait_for(main(), 50))
    for name in ("user", "output"):
        monkeypatch.setattr(sys.modules["folder_paths"], f"get_{name}_directory",
                            lambda name=name: str(tmp_path / name), raising=False)
    monkeypatch.setattr(modal_comm, "session", harness.real_session)
    monkeypatch.setattr(modal_client, "asyncio", types.SimpleNamespace(**{**vars(asyncio), "sleep": no_wait}))
    return types.SimpleNamespace(configure=configure, run=run, output=tmp_path / "output")


def test_submit_poll_and_cancel_go_only_through_the_selected_vpn(net, plugin, monkeypatch):
    for name, value in BYPASS.items():
        monkeypatch.setenv(name, value)
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    plugin.configure(a, b)

    async def scenario(http):
        assert (await http.submit("job-1")).body["job_id"] == "job-1"
        assert (await http.get("poll", job_id="job-1")).body["status"] == "running"
        assert (await http.post("cancel", job_id="job-1")).body["ok"] is True
    plugin.run(scenario)
    assert net.modal.routes() == [("run", "vpn-a"), ("status", "vpn-a"), ("cancel", "vpn-a")]
    assert b.targets == []


@pytest.mark.parametrize("selected", ["", "removed-vpn"])
def test_nothing_is_sent_without_a_registered_selection(net, plugin, selected):
    a = net.vpn("vpn-a")
    plugin.configure(a, communication_profile=selected)

    async def scenario(http):
        refused = await http.submit("job-1")
        assert refused.status == 502 and "outcome" not in refused.body
        assert (await http.get("health")).status == 502
        assert (await http.get("poll", job_id="job-1")).status == 502
        assert (await http.post("cancel", job_id="job-1")).status == 502
    plugin.run(scenario)
    assert a.targets == [] and net.modal.requests == []


@pytest.mark.parametrize("failure", ["stopped", "credentials refused"])
def test_a_failing_proxy_ends_the_submit_without_another_route(net, plugin, failure):
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    if failure == "stopped":
        a.stop()
    else:
        a.refuse = 407
    plugin.configure(a, b, communication_profiles={
        "vpn-a": {"endpoint": a.endpoint, "username": "vpn-user", "password": "vpn-pass"}, "vpn-b": b.endpoint})
    answer = plugin.run(lambda http: http.submit("job-1"))
    assert answer.status == 502
    assert "outcome" not in answer.body, "nothing was sent, so the outcome is known"
    assert "vpn-user" not in answer.text and "vpn-pass" not in answer.text
    assert b.targets == [] and net.modal.requests == []


def test_a_running_job_keeps_its_vpn_and_the_next_job_uses_the_new_one(net, plugin):
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    plugin.configure(a, b)

    async def scenario(http):
        await http.submit("job-1")
        assert (await http.post("config", communication_profile="vpn-b")).status == 200
        await http.get("poll", job_id="job-1")
        await http.submit("job-2")
        importlib.reload(modal_comm.jobs)                       # ComfyUI restarts: only the files are left
        await http.get("poll", job_id="job-1")
        await http.get("poll", job_id="job-2")
    plugin.run(scenario)
    assert net.modal.routes() == [("run", "vpn-a"), ("status", "vpn-a"), ("run", "vpn-b"),
                                  ("status", "vpn-a"), ("status", "vpn-b")]


def test_recovery_moves_the_same_job_only_on_request_and_only_to_the_agreed_mode(net, plugin):
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    plugin.configure(a, b)

    async def scenario(http):
        await http.submit("job-1")
        await http.post("config", communication_profile="vpn-b")
        a.stop()
        failed = await http.get("poll", job_id="job-1")
        assert (failed.status, failed.body["recovery_profile"]) == (502, "vpn-b")
        assert (await http.get("poll", job_id="job-1", recovery="1", recovery_profile="vpn-c")).status == 409
        assert b.targets == [], "the other VPN is offered, not used"
        recovered = await http.get("poll", job_id="job-1", recovery="1", recovery_profile="vpn-b")
        assert recovered.body == {"id": "job-1", "status": "running"}
        assert (await http.post("cancel", job_id="job-1")).body["ok"] is True
    plugin.run(scenario)
    assert net.modal.routes() == [("run", "vpn-a"), ("status", "vpn-b"), ("cancel", "vpn-b")]


def test_a_queue_job_fails_without_its_vpn_and_never_moves_to_another(net, plugin, monkeypatch):
    comfy = types.ModuleType("comfy")
    comfy.model_management = types.ModuleType("comfy.model_management")
    comfy.model_management.throw_exception_if_processing_interrupted = lambda: None
    comfy.model_management.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy.model_management)
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    a.stop()
    for selected in ("vpn-a", "vpn-b"):                         # the same job again after switching
        plugin.configure(a, b, communication_profile=selected, gpu_tier="cheap", comfyui_tag="v0.3.0")
        with pytest.raises(modal_comm.CommError) as failure:
            integrated_client.Client().generate(queue_request(), {})
        assert (failure.value.kind, failure.value.sent) == ("proxy", False)
    assert b.targets == []


def _run_fake_cli(cfg, folder, code):
    """Runs a script in the place of the `modal` program, as a deployment would. Returns (exit code, output)."""
    (folder / "modal").mkdir()
    (folder / "modal" / "__init__.py").write_text("", encoding="utf-8")
    (folder / "modal" / "__main__.py").write_text(code, encoding="utf-8")
    output = []
    return modal_comm.run_cli(cfg, [*MODAL_CLI, "deploy"], cwd=folder, on_line=output.append), "".join(output)


@pytest.mark.parametrize("attempt", [
    "socket.create_connection(('127.0.0.1', PORT))",
    "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', PORT))",
    "socket.getaddrinfo('localhost', PORT)",
    "subprocess.run([sys.executable, '-c', 'pass'], check=True)",
], ids=["tcp", "udp", "dns", "other program"])
def test_direct_traffic_is_stopped_before_it_leaves(net, plugin, tmp_path, attempt):
    cfg = plugin.configure(net.vpn("vpn-a"))
    attempt = attempt.replace("PORT", str(net.modal.server_address[1]))     # reachable, but not the proxy
    code, output = _run_fake_cli(cfg, tmp_path, f"""
import socket, subprocess, sys
print("started", flush=True)
{attempt}
print("got out", flush=True)
""")
    assert code != 0 and "started" in output and "got out" not in output


def test_the_real_modal_cli_contacts_modal_through_the_proxy(net, plugin, monkeypatch):
    for name, value in BYPASS.items():
        monkeypatch.setenv(name, value)
    a = net.vpn("vpn-a")
    cfg = plugin.configure(a)
    output = []

    def run():
        try:
            modal_comm.run_cli(cfg, [*MODAL_CLI, "app", "list"], on_line=output.append)
        except modal_comm.CommError:
            pass                                        # stopped below: the stand-in does not speak Modal's protocol
    command = threading.Thread(target=run, daemon=True)
    command.start()
    deadline = time.monotonic() + 40
    while len(a.targets) < 2 and command.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)                                # the first connection is the plugin's own proxy check
    modal_comm.close_all()
    command.join(10)
    assert len(a.targets) >= 2 and set(a.targets) == {"api.modal.com:443"}, "".join(output)


def test_large_uploads_and_downloads_arrive_unchanged(net, plugin):
    plugin.configure(net.vpn("vpn-a"))
    text, image = os.urandom(3 << 20).hex(), os.urandom(6 << 20)
    net.modal.answers["results"] = lambda r: image

    async def scenario(http):
        assert (await http.submit("job-1", text)).status == 200
        done = {"status": "completed", "completed_at": time.time(), "filename": "big.png",
                "image_url": "https://results.modal.run/big.png"}
        return await http.post("fetch_result", job_id="job-1", modal_state=done)
    (saved,) = plugin.run(scenario).body["outputs"]
    assert net.modal.requests[0].body["workflow"]["1"]["inputs"]["text"] == text
    assert (plugin.output / saved["subfolder"] / saved["filename"]).read_bytes() == image
    assert {via for _, via in net.modal.routes()} == {"vpn-a"}


def test_cli_output_hides_proxy_credentials_and_modal_tokens(net, plugin, tmp_path):
    a = net.vpn("vpn-a")
    cfg = plugin.configure(a, modal_token_id="ak-real-id", modal_token_secret="as-real-secret", communication_profiles={
        "vpn-a": {"endpoint": a.endpoint, "username": "vpn-user", "password": "vpn-pass"}})
    code, output = _run_fake_cli(cfg, tmp_path, """
import os
for name in ("HTTPS_PROXY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
    print("value:", os.environ[name])
""")
    assert code == 0 and output.count("value:") == 3
    assert not [s for s in ("vpn-user", "vpn-pass", "ak-real-id", "as-real-secret") if s in output]


def test_proxy_authentication_and_version_problems_are_told_apart(net, plugin):
    a = net.vpn("vpn-a")
    plugin.configure(a)

    async def scenario(http):
        outdated = (await http.get("version")).body
        net.modal.answers["health"] = (401, {"error": "unauthorized"})
        wrong_key = (await http.get("version")).body
        a.stop()
        return outdated, wrong_key, (await http.get("version")).body
    outdated, wrong_key, no_vpn = plugin.run(scenario)
    assert (outdated["reachable"], outdated["match"], outdated["err_kind"]) == (True, False, None)
    assert (wrong_key["reachable"], wrong_key["err_kind"]) == (False, "unauthorized")
    assert (no_vpn["reachable"], no_vpn["err_kind"]) == (False, "proxy")


def test_setup_api_offers_names_only_and_keeps_a_registered_choice(plugin):
    vpns = [types.SimpleNamespace(name=n, endpoint=f"{n}.example:8888") for n in ("vpn-a", "vpn-b")]
    plugin.configure(*vpns)

    async def scenario(http):
        shown = await http.get("config")
        assert shown.body["communication_profiles"] == ["vpn-a", "vpn-b"]
        assert "example:8888" not in shown.text
        for refused in ("Direct", "", None):
            assert (await http.post("config", communication_profile=refused)).status == 400
        assert (await http.post("config", communication_profiles={"x": "y:1"})).status == 400
        assert (await http.post("config", communication_profile="vpn-b")).status == 200
        return (await http.get("config")).body["communication_profile"]
    assert plugin.run(scenario) == "vpn-b"

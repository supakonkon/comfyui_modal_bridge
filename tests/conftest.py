"""Stand-ins shared by the Python tests: ComfyUI, the selected VPN's HTTP CONNECT proxies, and Modal.

The plugin runs for real: its HTTP routes, its communication process, real sockets, TLS on loopback.
Real credentials are always replaced and nothing here can reach the network.
"""
import asyncio
import json
import os
import socket
import socketserver
import ssl
import subprocess
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.update(MODAL_TOKEN_ID="ak-test-no-network", MODAL_TOKEN_SECRET="as-test-no-network",
                  MODAL_CONFIG_PATH=os.devnull)

import pytest  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_comfy = {"home": Path(tempfile.mkdtemp(prefix="modal-bridge-test-"))}


def _install_comfyui():
    paths = types.ModuleType("folder_paths")
    for name in ("user", "input", "output"):
        setattr(paths, f"get_{name}_directory", lambda name=name: str(_comfy["home"] / name))
    paths.folder_names_and_paths = {}
    paths.get_folder_paths = lambda kind: []
    paths.get_full_path = lambda kind, name: None
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=web.RouteTableDef()))
    sys.modules.update(folder_paths=paths, server=server)
    sys.path.insert(0, str(ROOT.parent))


_install_comfyui()
import comfyui_modal_bridge.routes  # noqa: E402,F401  (importing it registers the HTTP API)
from comfyui_modal_bridge import config, modal_client, modal_comm  # noqa: E402

ROUTES = sys.modules["server"].PromptServer.instance.routes


# ── the network ─────────────────────────────────────────────────────────────
class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        pass


class Proxy(_Server):
    """One VPN: an HTTP CONNECT proxy whose tunnels all end at the stand-in for Modal."""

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
    """Stand-in for the deployed endpoints. answers[label] is a JSON value, bytes, (status, value, headers),
    None (the connection breaks without an answer) or a function of the request returning one of these."""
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

    def calls(self, label):
        return [r for r in self.requests if r.label == label]

    def routes(self):
        """(endpoint, VPN it came through) of every request so far."""
        return [(r.label, r.via) for r in self.requests]


class _Endpoint(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def _serve(self):
        from urllib.parse import parse_qsl, urlsplit
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        label = self.headers["Host"].split(".")[0].rpartition("-")[2]
        request = types.SimpleNamespace(
            label=label, query=dict(parse_qsl(urlsplit(self.path).query)), headers=self.headers,
            body=json.loads(raw) if raw else None, via=self.server.tunnels.get(self.client_address))
        self.server.requests.append(request)
        answer = self.server.answers.get(label, (404, {}))
        answer = answer(request) if callable(answer) else answer
        if answer is None:
            self.close_connection = True
            _shut(self.connection)
            return
        status, value, headers = (*answer, {})[:3] if isinstance(answer, tuple) else (200, answer, {})
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        for name, text in headers.items():
            self.send_header(name, text)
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


# ── the plugin's local HTTP API ─────────────────────────────────────────────
class Http:
    """What the browser does: requests to /modal_bridge/..., answered as (status, body, headers)."""

    def __init__(self, client):
        self.client = client

    async def request(self, method, path, **kw):
        async with self.client.request(method, "/modal_bridge/" + path, **kw) as r:
            return types.SimpleNamespace(status=r.status, headers=r.headers, text=await r.text(),
                                         body=await r.json(content_type=None))

    async def get(self, path, **query):
        return await self.request("GET", path, params=query)

    async def post(self, path, **body):
        return await self.request("POST", path, json=body)

    async def submit(self, job_id, prompt=None):
        # local_nodes: custom nodes are already in sync, as the front end reports after its own check
        return await self.post("submit", job_id=job_id, local_nodes={},
                               prompt=prompt or {"1": {"class_type": "Note", "inputs": {}}})


class Plugin:
    def __init__(self, home):
        self.home, self.output = home, home / "output"
        self.config_file = home / "user" / "default" / "modal_bridge" / "config.json"

    def configure(self, *vpns, **values):
        """Registers the given proxies as communication modes and selects the first one."""
        cfg = {"modal_endpoint_base": "https://ws--app", "bridge_api_key": "bridge-key", "gpu_tier": "primary",
               "communication_profiles": {v.name: v.endpoint for v in vpns},
               "communication_profile": vpns[0].name if vpns else "", **values}
        config.save_config(cfg)
        return config.load_config()

    def run(self, scenario):
        async def main():
            app = web.Application(client_max_size=64 << 20)
            app.add_routes(ROUTES)
            async with TestClient(TestServer(app)) as client:
                return await scenario(Http(client))
        return asyncio.run(asyncio.wait_for(main(), 50))


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setitem(_comfy, "home", tmp_path)

    async def no_wait(_seconds):
        pass
    monkeypatch.setattr(modal_client, "asyncio", types.SimpleNamespace(**{**vars(asyncio), "sleep": no_wait}))
    return Plugin(tmp_path)

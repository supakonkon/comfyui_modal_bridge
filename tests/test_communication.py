"""NAS → Modal only through the selected VPN (issue #8).

Specification → behaviour
  Security / fail-closed  submit, poll and cancel use the selected proxy; ComfyUI itself never connects to Modal
  Setup / unknown mode    nothing is sent while no registered mode is selected
  Fail-closed             a stopped or refusing proxy ends the request; no other VPN, nothing sent, no credentials shown
  Switching               a running job keeps its mode, also after a restart; the next job uses the new selection
  Recovery                only after an explicit request, for the same job, and only through the mode agreed to
  Bypass prevention       direct TCP, UDP, DNS and unguarded programs are stopped; bypass settings are ignored
  SDK / CLI / Blob        the pinned SDK (RPC and Blob) and the modal CLI use the proxy; bodies arrive unchanged
  Secrets                 proxy credentials and Modal tokens do not appear in CLI output
  Diagnosis               proxy, authentication and version problems are reported as different things
  Setup API               lists names only, accepts registered names only, keeps the choice
"""
import importlib
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
import types

import pytest

from conftest import ROOT
from comfyui_modal_bridge import modal_comm

MODAL_CLI = [sys.executable, "-m", "modal"]


def test_submit_poll_and_cancel_go_only_through_the_selected_vpn(net, plugin):
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    plugin.configure(a, b)
    connected, recording = [], [True]
    sys.addaudithook(lambda event, args: connected.append(args[1]) if recording and event == "socket.connect" else None)

    async def scenario(http):
        assert (await http.submit("job-1")).body["job_id"] == "job-1"
        assert (await http.get("poll", job_id="job-1")).body["status"] == "running"
        assert (await http.post("cancel", job_id="job-1")).body["ok"] is True
        return http.client.server.port
    local = plugin.run(scenario)
    recording.clear()
    assert net.modal.routes() == [("run", "vpn-a"), ("status", "vpn-a"), ("cancel", "vpn-a")]
    assert b.targets == []
    # This process holds ComfyUI, the test browser and the proxy's own upstream side, and nothing else connects.
    assert {address[1] for address in connected} <= {local, net.modal.server_address[1]}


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


def test_recovery_moves_the_same_job_only_when_it_is_requested(net, plugin):
    a, b = net.vpn("vpn-a"), net.vpn("vpn-b")
    plugin.configure(a, b)

    async def scenario(http):
        await http.submit("job-1")
        await http.post("config", communication_profile="vpn-b")
        a.stop()
        for _ in range(2):
            failed = await http.get("poll", job_id="job-1")
            assert (failed.status, failed.body["recovery_profile"]) == (502, "vpn-b")
        assert b.targets == [], "the other VPN is offered, not used"
        recovered = await http.get("poll", job_id="job-1", recovery="1", recovery_profile="vpn-b")
        assert recovered.body == {"id": "job-1", "status": "running"}
        assert (await http.get("poll", job_id="job-1")).status == 200
        assert (await http.post("cancel", job_id="job-1")).body["ok"] is True
    plugin.run(scenario)
    assert net.modal.routes() == [("run", "vpn-a"), ("status", "vpn-b"), ("status", "vpn-b"), ("cancel", "vpn-b")]


def test_recovery_is_refused_when_another_mode_was_selected_after_the_agreement(net, plugin):
    a, b, c = (net.vpn(name) for name in ("vpn-a", "vpn-b", "vpn-c"))
    plugin.configure(a, b, c)

    async def scenario(http):
        await http.submit("job-1")
        await http.post("config", communication_profile="vpn-c")
        for answer in (await http.get("poll", job_id="job-1", recovery="1", recovery_profile="vpn-b"),
                       await http.post("cancel", job_id="job-1", recovery=True, recovery_profile="vpn-b")):
            assert answer.status == 409
    plugin.run(scenario)
    assert net.modal.routes() == [("run", "vpn-a")]


# ── attempts to leave the proxy ─────────────────────────────────────────────
@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    """Puts a script in the place of the `modal` command line program."""
    def install(code):
        package = tmp_path / "cli" / "modal"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "__main__.py").write_text(textwrap.dedent(code), encoding="utf-8")
        monkeypatch.setenv("PYTHONPATH", str(package.parent))
    return install


@pytest.mark.parametrize("attempt", [
    "socket.create_connection(('127.0.0.1', PORT))",
    "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', PORT))",
    "socket.getaddrinfo('api.modal.com', 443)",
    "subprocess.run([sys.executable, '-c', 'import socket; socket.create_connection((\"127.0.0.1\", PORT))'])",
], ids=["tcp", "udp", "dns", "other program"])
def test_direct_traffic_is_stopped_before_it_leaves(net, plugin, fake_cli, attempt):
    cfg = plugin.configure(net.vpn("vpn-a"))
    with socket.create_server(("127.0.0.1", 0)) as tcp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        port = tcp.getsockname()[1]
        udp.bind(("127.0.0.1", port))
        fake_cli(f"import socket, subprocess, sys\n{attempt.replace('PORT', str(port))}\nprint('got out')\n")
        output = []
        assert modal_comm.run_cli(cfg, [*MODAL_CLI, "deploy"], on_line=output.append) != 0
        assert "got out" not in "".join(output)
        for sock, receive in ((tcp, tcp.accept), (udp, lambda: udp.recvfrom(10))):
            sock.settimeout(0.3)
            with pytest.raises(socket.timeout):
                receive()


def test_inherited_proxy_bypass_settings_have_no_effect(net, plugin, monkeypatch):
    for name, value in {"NO_PROXY": "*", "no_proxy": "*", "MODAL_DISABLE_API_PROXY": "1",
                        "HTTPS_PROXY": "http://127.0.0.1:1"}.items():
        monkeypatch.setenv(name, value)
    a = net.vpn("vpn-a")
    cfg = plugin.configure(a)
    assert plugin.run(lambda http: http.submit("job-1")).status == 200
    assert net.modal.routes() == [("run", "vpn-a")]
    with pytest.raises(modal_comm.CommError):
        modal_comm.run_cli(cfg, [*MODAL_CLI, "deploy"], env={**os.environ, "NO_PROXY": "modal.com"})


# The two network stacks of the pinned SDK. Modal's own protocol is not simulated: the calls fail after the
# tunnel is open, and only the way they take matters.
SDK_RPC = """
    from modal._utils.grpc_utils import create_channel
    async def call():
        await asyncio.wait_for(create_channel("https://api.modal.com").__connect__(), 20)
"""
SDK_BLOB = """
    from modal._utils.http_utils import _http_client_with_tls
    async def call():
        async with _http_client_with_tls(20) as session:
            await session.put("https://bucket.example.com/signed", data=b"x")
"""


def _run_sdk(cfg, code, before_call=""):
    script = "\n".join(["import asyncio, os, sys", f"sys.path.insert(0, {str(ROOT / 'modal_comm')!r})",
                        "import guard", "guard.install()", textwrap.dedent(code), before_call,
                        "try:", "    asyncio.run(call())", "except Exception as e:", "    print(type(e).__name__)"])
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=50,
                          env=modal_comm.child_environment(modal_comm.resolve(cfg)))


@pytest.mark.parametrize("code, target", [(SDK_RPC, "api.modal.com:443"), (SDK_BLOB, "bucket.example.com:443")],
                         ids=["rpc", "blob"])
def test_the_pinned_sdk_connects_through_the_proxy(net, plugin, code, target):
    a = net.vpn("vpn-a")
    done = _run_sdk(plugin.configure(a), code)
    assert done.returncode == 0, done.stderr
    assert set(a.targets) == {target}


@pytest.mark.parametrize("code", [SDK_RPC, SDK_BLOB], ids=["rpc", "blob"])
def test_the_sdk_is_aborted_when_its_proxy_gets_disabled(net, plugin, code):
    a = net.vpn("vpn-a")
    done = _run_sdk(plugin.configure(a), code, "os.environ['MODAL_DISABLE_API_PROXY'] = '1'")
    assert done.returncode not in (0, 1) and "blocked" in done.stderr, done.stdout + done.stderr
    assert a.targets == []


def test_the_real_modal_cli_contacts_modal_through_the_proxy(net, plugin):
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
    prompt = {"1": {"class_type": "Note", "inputs": {"text": text}}}
    net.modal.answers["results"] = lambda r: image

    async def scenario(http):
        assert (await http.submit("job-1", prompt)).status == 200
        done = {"status": "completed", "completed_at": time.time(), "filename": "big.png",
                "image_url": "https://results.modal.run/big.png"}
        return await http.post("fetch_result", job_id="job-1", modal_state=done)
    (saved,) = plugin.run(scenario).body["outputs"]
    assert net.modal.calls("run")[0].body["workflow"]["1"]["inputs"]["text"] == text
    assert (plugin.output / saved["subfolder"] / saved["filename"]).read_bytes() == image
    assert {via for _, via in net.modal.routes()} == {"vpn-a"}


def test_cli_output_hides_proxy_credentials_and_modal_tokens(net, plugin, fake_cli):
    a = net.vpn("vpn-a")
    cfg = plugin.configure(a, modal_token_id="ak-real-id", modal_token_secret="as-real-secret", communication_profiles={
        "vpn-a": {"endpoint": a.endpoint, "username": "vpn-user", "password": "vpn-pass"}})
    fake_cli("""
        import os
        for name in ("HTTPS_PROXY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
            print("value:", os.environ[name])
    """)
    output = []
    assert modal_comm.run_cli(cfg, [*MODAL_CLI, "deploy"], on_line=output.append) == 0
    text = "".join(output)
    assert text.count("value:") == 3
    assert not [s for s in ("vpn-user", "vpn-pass", "ak-real-id", "as-real-secret") if s in text]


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

"""Local HTTP API: job outcomes, results, permissions and secrets (API.md).

Specification → behaviour
  /submit        a lost answer is `outcome: "unknown"` with the same job_id, never "not submitted"
  /cancel        `still_billing` is false only when the job is known not to run any more
  /fetch_result  results land in output/; cloud copies go only after every file is complete; a retry reuses files;
                 paths outside the job's own cloud folder or outside output/ are refused
  Permissions    remote management needs the capability; other web sites cannot use the local exemption
  Secrets        /config neither shows nor accepts credentials; config.json is private; the bridge key does not
                 follow a redirect to another host
  /health        an anonymous remote visitor learns no details and causes no cloud request
"""
import base64
import stat
import time
import types

import pytest

from conftest import ROUTES
from comfyui_modal_bridge import bridge_client, modal_comm

REMOTE = {"Host": "bridge.example"}


def test_a_lost_submit_answer_is_unknown_and_keeps_the_job_id(net, plugin):
    plugin.configure(net.vpn("vpn-a"))
    net.modal.answers["run"] = None

    async def scenario(http):
        lost = await http.submit("job-1")
        assert (lost.status, lost.body["outcome"], lost.body["job_id"]) == (502, "unknown", "job-1")
        assert lost.headers["X-Modal-Bridge-Origin"] == "plugin-submit"
        assert (await http.get("poll", job_id="job-1")).body["status"] == "running"
    plugin.run(scenario)
    assert {r.body["job_id"] for r in net.modal.calls("run")} == {"job-1"}, "every attempt is the same job"


@pytest.mark.parametrize("answer, still_billing", [
    ({"id": "job-1", "status": "cancelled"}, False),
    ({"id": "job-1", "status": "completed", "cancel_noop": True, "error": "the job's own error"}, False),
    ({"id": "job-1", "status": "running", "error": "cancel failed: refused"}, True),
    ((500, {"detail": "crashed"}), True),
], ids=["cancelled", "already finished", "refused", "no usable answer"])
def test_cancel_reports_whether_the_job_may_still_cost_money(net, plugin, answer, still_billing):
    plugin.configure(net.vpn("vpn-a"))
    net.modal.answers["cancel"] = answer
    body = plugin.run(lambda http: http.post("cancel", job_id="job-1")).body
    assert (body["ok"], body["still_billing"]) == (not still_billing, still_billing)


# ── results ─────────────────────────────────────────────────────────────────
class CloudVolume:
    """The Volume with the results. `delivers` cuts a download short."""

    def __init__(self, files):
        self.files, self.delivers, self.reads = dict(files), {}, []

    def reload(self):
        pass

    def listdir(self, path):
        return [types.SimpleNamespace(path=path, size=len(self.files[path]))]

    def read_file_into_fileobj(self, path, target):
        self.reads.append(path)
        data = self.files[path][:self.delivers.get(path)]
        target.write(data)
        return len(data)

    def remove_file(self, path, recursive=False):
        del self.files[path]


@pytest.fixture
def cloud(plugin, monkeypatch):
    plugin.configure(types.SimpleNamespace(name="vpn-a", endpoint="127.0.0.1:1"))
    volume = CloudVolume({f"_outputs/job-1/{name}": bytes([i]) * 5000 for i, name in enumerate(("a.png", "b.mp4"), 1)})
    monkeypatch.setattr(modal_comm, "sdk", lambda cfg: types.SimpleNamespace(
        Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing=False: volume)))
    volume.state = {"status": "completed", "completed_at": time.time(), "images": [
        {"filename": path.rpartition("/")[2], "volume_path": path, "size_bytes": len(data)}
        for path, data in volume.files.items()]}
    return volume


def _saved(plugin):
    return sorted(p.read_bytes() for p in plugin.output.rglob("*") if p.is_file())


def test_a_finished_job_is_saved_to_the_output_folder(cloud, plugin):
    contents = sorted(cloud.files.values())
    inline = {"filename": "c.png", "data_base64": base64.b64encode(b"small image").decode()}
    cloud.state["images"].append(inline)
    answer = plugin.run(lambda http: http.post("fetch_result", job_id="job-1", modal_state=cloud.state))
    assert answer.status == 200 and len(answer.body["outputs"]) == 3
    assert _saved(plugin) == sorted([*contents, b"small image"])
    assert cloud.files == {}, "delivered files do not stay in the cloud"


def test_an_incomplete_download_keeps_every_cloud_copy_until_a_retry_succeeds(cloud, plugin):
    before = dict(cloud.files)
    cloud.delivers["_outputs/job-1/b.mp4"] = 100

    async def scenario(http):
        assert (await http.post("fetch_result", job_id="job-1", modal_state=cloud.state)).status == 502
        assert cloud.files == before
        assert _saved(plugin) == [before["_outputs/job-1/a.png"]], "no truncated file under a final name"
        cloud.delivers.clear()
        assert (await http.post("fetch_result", job_id="job-1", modal_state=cloud.state)).status == 200
    plugin.run(scenario)
    assert _saved(plugin) == sorted(before.values())


def test_fetching_again_after_a_lost_answer_returns_the_saved_files(cloud, plugin):
    async def scenario(http):
        first = await http.post("fetch_result", job_id="job-1", modal_state=cloud.state)
        return first, await http.post("fetch_result", job_id="job-1", modal_state=cloud.state)
    first, again = plugin.run(scenario)
    assert again.status == 200 and again.body["outputs"] == first.body["outputs"]
    assert len(cloud.reads) == 2 and len(_saved(plugin)) == 2


def test_results_outside_the_job_or_the_output_folder_are_refused(cloud, plugin):
    cloud.files["models/private.safetensors"] = b"model"
    before = dict(cloud.files)

    async def scenario(http):
        for job_id, path in (("job-1", "models/private.safetensors"), ("job-1", "_outputs/job-1/../../models/x"),
                             ("job-2", "_outputs/job-1/a.png"), ("../../escape", "_outputs/job-1/a.png")):
            state = {**cloud.state, "images": [{"filename": "x.png", "volume_path": path}]}
            assert (await http.post("fetch_result", job_id=job_id, modal_state=state)).status in (400, 502)
    plugin.run(scenario)
    assert cloud.files == before and cloud.reads == [] and _saved(plugin) == []


# ── permissions and secrets ─────────────────────────────────────────────────
def test_remote_management_needs_the_capability(plugin):
    plugin.configure(local_api_capability="the-capability")
    public = {"config", "health", "platform_status", "version"}            # read-only, API.md
    managed = [(r.method, r.path.removeprefix("/modal_bridge/")) for r in ROUTES
               if r.path.startswith("/modal_bridge/")
               and not (r.method == "GET" and r.path.rpartition("/")[2] in public)]

    async def scenario(http):
        for method, path in managed:
            for given in ({}, {"X-Modal-Bridge-Capability": "wrong"}):
                refused = await http.request(method, path, headers={**REMOTE, **given}, data=b"not json")
                assert refused.status == 403, path
                assert refused.headers["X-Modal-Bridge-Auth"] == "capability-required"
        return await http.request("POST", "config", json={"gpu_tier": "cheap"},
                                  headers={**REMOTE, "X-Modal-Bridge-Capability": "the-capability"})
    assert len(managed) > 10
    assert plugin.run(scenario).status == 200


def test_another_web_site_cannot_use_the_local_exemption(plugin):
    plugin.configure()

    async def scenario(http):
        for headers in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
            assert (await http.request("POST", "config", json={"gpu_tier": "top"}, headers=headers)).status == 403
        assert (await http.get("config")).body["gpu_tier"] == "primary"
    plugin.run(scenario)


def test_config_neither_shows_nor_accepts_credentials(plugin):
    names = ("bridge_api_key", "modal_token_secret", "local_api_capability", "comfy_api_key", "hf_token",
             "civitai_token", "aigc_bypass_secret")
    plugin.configure(**{name: f"secret-{name}" for name in names})

    async def scenario(http):
        shown = await http.get("config")
        assert shown.status == 200 and "secret-" not in shown.text
        for name in names:
            assert (await http.post("config", **{name: "changed"})).status == 400, name
    plugin.run(scenario)
    assert "changed" not in plugin.config_file.read_text(encoding="utf-8")


def test_the_config_file_is_readable_by_its_owner_only(plugin):
    plugin.configure(bridge_api_key="secret")
    plugin.run(lambda http: http.post("config", gpu_tier="cheap"))
    assert stat.S_IMODE(plugin.config_file.stat().st_mode) == 0o600


def test_an_anonymous_remote_health_check_shows_nothing_and_wakes_nothing(net, plugin):
    a = net.vpn("vpn-a")
    plugin.configure(a)
    answer = plugin.run(lambda http: http.request("GET", "health", headers=REMOTE))
    assert answer.body["limited"] is True and "modal" not in answer.body
    assert a.targets == []


def test_the_bridge_key_does_not_follow_a_redirect_to_another_host(net, plugin):
    plugin.configure(net.vpn("vpn-a"))
    net.modal.answers["status"] = (302, {}, {"Location": "https://attacker.modal.run/"})
    net.modal.answers["cancel"] = (307, {}, {"Location": "https://attacker.modal.run/"})
    client = bridge_client.BridgeClient("https://ws--app", "bridge-key", timeout=20)
    with pytest.raises(bridge_client.BridgeError):
        client.status("job-1")

    async def scenario(http):
        await http.get("poll", job_id="job-1")
        await http.post("cancel", job_id="job-1")
    plugin.run(scenario)
    assert {r.label for r in net.modal.requests} == {"status", "cancel"}

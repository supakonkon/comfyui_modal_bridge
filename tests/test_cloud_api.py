"""The deployed endpoints, called as other clients call them (API.md, cloud protocol).

Specification → behaviour
  -run     the same job_id never starts a second GPU job
  -cancel  "cancelled" is reported only after Modal accepted it
  -fetch   serves and deletes only files of the given job
  all      a wrong bridge key is refused
"""
import pytest

from fake_modal import Account

KEY = "bridge-key"
WORKFLOW = {"1": {"class_type": "Note", "inputs": {}}}


@pytest.fixture
def account(tmp_path, monkeypatch):
    monkeypatch.setenv("BRIDGE_API_KEY", KEY)
    return Account(tmp_path, monkeypatch)


@pytest.fixture
def api(account):
    return account.deploy("modal_app")


def _run(api, job_id="job-1", key=KEY):
    return api.run_endpoint({"auth_key": key, "job_id": job_id, "workflow": WORKFLOW})


def test_the_same_job_id_starts_one_gpu_job(account, api):
    start, at_once = account.spawn, []

    def spawn(*args):
        account.spawn = start
        at_once.append(_run(api))                       # a second request while the first one is starting the job
        return start(*args)
    account.spawn = spawn
    assert _run(api)["status"] == "queued"
    assert at_once[0]["duplicate"] is True and _run(api)["duplicate"] is True
    assert len(account.spawned) == 1
    assert _run(api, "job-2").get("duplicate") is None and len(account.spawned) == 2


@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "refused"])
def test_cancelled_is_reported_only_when_modal_accepted_it(account, api, accepted):
    _run(api)
    account.refuse_cancel = None if accepted else RuntimeError("permission denied")
    answer = api.cancel_endpoint({"auth_key": KEY, "job_id": "job-1"})
    shown = api.status_endpoint("job-1", x_bridge_key=KEY)["status"]
    if accepted:
        assert answer["status"] == shown == "cancelled" and "error" not in answer
        assert account.cancelled == ["fc-gpu-1"]
    else:
        assert "permission denied" in answer["error"] and answer["status"] == shown == "queued"


def test_every_endpoint_refuses_a_wrong_key(account, api):
    _run(api)
    for key in ("", "wrong"):
        body = {"auth_key": key, "job_id": "job-1"}
        for answer in (_run(api, "job-2", key), api.cancel_endpoint(body), api.health_endpoint(x_bridge_key=key),
                       api.status_endpoint("job-1", x_bridge_key=key),
                       api.fetch_endpoint("job-1", "_outputs/job-1/a.png", x_bridge_key=key)):
            assert answer.status_code == 401
    assert len(account.spawned) == 1 and account.cancelled == []


def test_fetch_is_limited_to_the_files_of_the_job(api):
    for path in ("models/vae/private.safetensors", "_outputs/job-2/a.png", "_outputs/job-1/../job-2/a.png", "/etc/passwd"):
        for acknowledge in (0, 1):
            assert api.fetch_endpoint("job-1", path, ack=acknowledge, x_bridge_key=KEY).status_code == 403

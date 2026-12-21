"""Workspace previews, publication controls and safe serving teardown."""

import json

import pytest
from fastapi.testclient import TestClient

from miles_platform.api import create_app
from miles_platform.runtime import undeploy
from miles_platform.store import Store, now


@pytest.fixture
def workspace(tmp_path):
    store = Store(tmp_path / "control")
    app = create_app(store)
    client = TestClient(app)
    client.post("/api/login", json={"password": (store.root / "admin-password").read_text()})

    def rows(start, stop):
        return "\n".join(
            json.dumps({"prompt": [{"role": "user", "content": f"{n}+1?"}], "label": str(n + 1)})
            for n in range(start, stop)
        )

    dataset = client.post(
        "/api/datasets", json={"name": "Snapshot", "train_jsonl": rows(0, 25), "eval_jsonl": rows(30, 32)}
    ).json()
    store.execute("INSERT INTO models VALUES ('mdl','model','/unused',NULL,?,?,'hash',1,'{}')", (dataset["id"], now()))
    store.execute(
        "INSERT INTO evaluations VALUES ('eval','mdl',?,?,1,2,0.375,1,?)",
        (dataset["id"], now(), json.dumps([{"index": 0, "correct": True, "finish_reason": "stop"}])),
    )
    store.execute("INSERT INTO deployments VALUES ('dep','mdl','http://127.0.0.1:18081',?,'deploy')", (now(),))
    store.set("active_deployment", "dep")
    return client, store, dataset["id"]


def test_previews_are_bounded_and_workspace_scoped(workspace):
    client, store, dataset = workspace
    detail = client.get(f"/api/datasets/{dataset}").json()
    assert "path" not in detail
    assert detail["splits"]["train"]["rows"] == 25
    assert len(detail["splits"]["train"]["preview"]) == 20
    assert detail["splits"]["eval"]["label_counts"] == [["31", 1], ["32", 1]]
    assert client.get("/api/evaluations/eval").json()["results"][0]["correct"] is True
    registry = client.app.state.registry
    registry.data.execute("INSERT INTO tenants VALUES ('isolated','Isolated','active',1,?)", (now(),))
    registry.data.execute("INSERT INTO members VALUES ('isolated','operator','owner')")
    assert client.post("/api/account/switch", json={"tenant_id": "isolated"}).status_code == 200
    assert client.get(f"/api/datasets/{dataset}").status_code == 404
    assert client.get("/api/evaluations/eval").status_code == 404
    assert client.post("/api/deployments/dep/stop").status_code == 404


def test_gate_is_admin_only_and_preserves_prior_evaluation(workspace):
    client, store, _ = workspace
    assert client.patch("/api/settings", json={"quality_threshold": 0.8}).json() == {"quality_threshold": 0.8}
    assert store.one("SELECT threshold FROM evaluations WHERE id='eval'")["threshold"] == 0.375
    assert client.patch("/api/settings", json={"quality_threshold": 2}).status_code == 422
    registry = client.app.state.registry
    registry.data.execute("UPDATE members SET role='member' WHERE tenant='default'")
    assert client.patch("/api/settings", json={"quality_threshold": 0}).status_code == 403
    assert client.post("/api/deployments/dep/stop").status_code == 403
    assert client.get("/api/evaluations/eval").status_code == 200


def stop_job(client, store):
    response = client.post("/api/deployments/dep/stop", headers={"Idempotency-Key": "one-stop"})
    assert response.status_code == 202, response.text
    job = response.json()
    assert client.post("/api/deployments/dep/stop", headers={"Idempotency-Key": "one-stop"}).json()["id"] == job["id"]
    store.execute("UPDATE jobs SET status='running' WHERE id=?", (job["id"],))
    return store.one("SELECT * FROM jobs WHERE id=?", (job["id"],))


def test_stop_drains_and_releases_only_owned_engines_without_deleting_artifacts(workspace, monkeypatch):
    client, store, _ = workspace
    registry = client.app.state.registry
    registry.data.execute("UPDATE tenants SET exempt=0 WHERE id='default'")
    # No prepaid credit is needed to stop serving.
    job = stop_job(client, store)
    store.execute("INSERT INTO slots VALUES ('a','mdl',18081)")
    registry.data.execute("INSERT INTO engines VALUES ('a','default','mdl',18081)")
    registry.data.execute("INSERT INTO engines VALUES ('b','someone-else','other',18082)")
    store.execute(
        "INSERT INTO usage(id,key_id,deployment_id,created,status) VALUES ('request','console','dep',?,102)", (now(),)
    )
    calls = []

    def supervise(action, service, check=True):
        calls.append((action, service))
        assert store.active() is None
        assert store.one("SELECT ended FROM usage WHERE id='request'")["ended"] is not None
        return f"miles-platform-{service} STOPPED Not started"

    def drain(_):
        assert store.active() is None
        store.execute("UPDATE usage SET ended=? WHERE id='request'", (now(),))

    monkeypatch.setattr("miles_platform.runtime.supervise", supervise)
    monkeypatch.setattr("miles_platform.runtime.time.sleep", drain)
    undeploy(store, job)
    assert calls == [("stop", "slot-a"), ("status", "slot-a")]
    assert store.rows("SELECT * FROM slots") == []
    assert registry.data.rows("SELECT id FROM engines") == [{"id": "b"}]
    assert store.one("SELECT COUNT(*) n FROM models")["n"] == 1
    assert store.one("SELECT COUNT(*) n FROM deployments")["n"] == 1


def test_failed_stop_retains_lease_and_stale_stop_preserves_new_route(workspace, monkeypatch):
    client, store, _ = workspace
    job = stop_job(client, store)
    registry = client.app.state.registry
    registry.data.execute("INSERT INTO engines VALUES ('a','default','mdl',18081)")
    monkeypatch.setattr(
        "miles_platform.runtime.supervise", lambda *args, **kwargs: "miles-platform-slot-a RUNNING pid 123"
    )
    with pytest.raises(RuntimeError, match="ownership is retained"):
        undeploy(store, job)
    assert registry.data.one("SELECT id FROM engines WHERE id='a'")
    store.execute("INSERT INTO deployments VALUES ('replacement','mdl','http://127.0.0.1:18081',?,'deploy')", (now(),))
    store.set("active_deployment", "replacement")
    with pytest.raises(RuntimeError, match="active deployment changed"):
        undeploy(store, job)
    assert store.active()["id"] == "replacement"

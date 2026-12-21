import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from miles_platform.api import create_app
from miles_platform import billing
from miles_platform.gateway import PUMPS, Chat, proxy, record
from miles_platform.runtime import deploy, quantize, train
from miles_platform.store import Store, digest, now
from miles_platform.worker import tick
from miles_platform.telemetry import parse_metrics


@pytest.fixture
def system(tmp_path):
    store = Store(tmp_path / "control")
    calls = []

    def upstream(request):
        calls.append(request)
        body = json.loads(request.content)
        if body.get("stream"):
            chunks = [
                {"choices": [{"delta": {"content": "42"}}]},
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
            ]
            content = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=content, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "42"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        )

    def factory(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(upstream), **kwargs)

    client = TestClient(create_app(store, factory))
    store.execute("INSERT INTO datasets VALUES ('ds','test','/unused',4,1,?, 'hash')", (now(),))
    store.execute("INSERT INTO models VALUES ('mdl','model','/unused',NULL,'ds',?,'hash',1,'{}')", (now(),))
    store.execute("INSERT INTO evaluations VALUES ('eval','mdl','ds',?,1,1,0.375,1,'[]')", (now(),))
    store.execute("INSERT INTO deployments VALUES ('dep','mdl','http://127.0.0.1:18081',?,'deploy')", (now(),))
    store.set("active_deployment", "dep")
    password = (store.root / "admin-password").read_text()
    assert client.post("/api/login", json={"password": password}).status_code == 200
    return client, store, calls


def create_key(client, rpm=30):
    response = client.post("/api/keys", json={"name": "test key", "rpm": rpm})
    assert response.status_code == 200
    return response.json()


def test_auth_origin_and_revocation(system):
    client, store, _ = system
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/jobs", headers={"Origin": "https://attacker.example"}, json={}).status_code == 403
    assert client.get("/api/state", headers={"Host": "attacker.example"}).status_code == 400
    key = create_key(client)
    assert store.one("SELECT hash FROM api_keys WHERE id=?", (key["id"],))["hash"] == digest(key["secret"])
    headers = {"Authorization": "Bearer " + key["secret"]}
    assert client.get("/v1/models", headers=headers).status_code == 200
    client.delete("/api/keys/" + key["id"])
    assert client.get("/v1/models", headers=headers).status_code == 401
    client.post("/api/logout")
    assert client.get("/api/state").status_code == 401


def test_idempotency_cancel_and_restart_persistence(system):
    client, store, _ = system
    body = {"name": "run", "dataset_id": "ds", "updates": 1}
    headers = {"Idempotency-Key": "same-submission"}
    first = client.post("/api/jobs", json=body, headers=headers).json()
    second = client.post("/api/jobs", json=body, headers=headers).json()
    assert first["id"] == second["id"]
    assert client.post("/api/jobs", json={**body, "updates": 2}, headers=headers).status_code == 409
    client.post(f"/api/jobs/{first['id']}/cancel")
    reopened = Store(store.root)
    assert reopened.one("SELECT status FROM jobs WHERE id=?", (first["id"],))["status"] == "cancelled"


def test_deployment_gate_and_health_failure_preserve_route(system, monkeypatch):
    client, store, _ = system
    store.execute("UPDATE evaluations SET passed=0")
    assert client.post("/api/models/mdl/deploy").status_code == 409
    store.execute("UPDATE evaluations SET passed=1")
    job = client.post("/api/models/mdl/deploy").json()
    store.execute("UPDATE jobs SET status='running' WHERE id=?", (job["id"],))

    def fail(*args):
        raise RuntimeError("unhealthy")

    monkeypatch.setattr("miles_platform.runtime.ensure_server", fail)
    with pytest.raises(RuntimeError, match="unhealthy"):
        deploy(store, job)
    assert store.active()["id"] == "dep"
    monkeypatch.setattr("miles_platform.runtime.ensure_server", lambda *args: "http://127.0.0.1:18082")
    deploy(store, job)
    assert store.active()["endpoint"].endswith(":18082")


def test_stream_and_nonstream_usage_rate_snapshot(system):
    client, store, calls = system
    client.put("/api/rates", json={"gpu_hour": 1.5, "input_million": 2, "output_million": 4})
    key = create_key(client, rpm=2)
    headers = {"Authorization": "Bearer " + key["secret"]}
    body = {"messages": [{"role": "user", "content": "17 + 25?"}], "model": "miles-default"}
    assert client.post("/v1/chat/completions", headers=headers, json=body).json()["model"] == "miles-default"
    response = client.post("/v1/chat/completions", headers=headers, json={**body, "stream": True})
    assert "data: [DONE]" in response.text
    rows = store.rows("SELECT * FROM usage")
    assert len(rows) == 2
    assert all(r["complete"] and r["prompt_tokens"] == 10 and r["completion_tokens"] == 2 for r in rows)
    assert rows[0]["cost"] == pytest.approx(0.000028)
    assert client.post("/v1/chat/completions", headers=headers, json=body).status_code == 429
    assert len(calls) == 2
    client.put("/api/rates", json={"input_million": 20, "output_million": 40})
    assert store.rows("SELECT cost FROM usage")[0]["cost"] == pytest.approx(0.000028)
    csv = client.get("/api/usage.csv").text
    assert "estimated_usd" in csv and key["secret"] not in csv


def test_disconnected_usage_is_not_invented(system):
    client, store, _ = system
    client.post("/api/playground", json={"messages": [{"role": "user", "content": "x"}]})
    row = store.one("SELECT * FROM usage")
    record(store, row["id"], 499, None)
    row = store.one("SELECT * FROM usage")
    assert not row["complete"] and row["cost"] is None and row["status"] == 499


def test_usage_totals_include_jobs_outside_recent_page(system):
    client, store, _ = system
    with store.connect(write=True) as db:
        db.executemany(
            "INSERT INTO jobs(id,kind,name,status,params,created,gpu_seconds,cost) VALUES (?,'train','old','succeeded','{}',?,3600,2)",
            [(f"job_{index}", now() + index) for index in range(101)],
        )
    data = client.get("/api/state").json()
    assert len(data["jobs"]) == 100
    assert data["job_totals"]["jobs"] == 101
    assert data["job_totals"]["training_gpu_seconds"] == 101 * 3600
    assert data["job_totals"]["training_cost"] == 202


def test_dataset_validation_rejects_leakage_and_persists(system):
    client, store, _ = system

    def row(n):
        return json.dumps({"prompt": [{"role": "user", "content": f"{n} + 1?"}], "label": str(n + 1)})

    body = {"name": "custom", "train_jsonl": "\n".join(row(n) for n in range(4)), "eval_jsonl": row(0)}
    assert client.post("/api/datasets", json=body).status_code == 422
    body["eval_jsonl"] = row(5)
    result = client.post("/api/datasets", json=body)
    assert result.status_code == 200
    item = store.one("SELECT * FROM datasets WHERE id=?", (result.json()["id"],))
    assert item["train_rows"] == 4 and item["eval_rows"] == 1
    assert client.post("/api/jobs", json={"name": "long", "dataset_id": item["id"], "updates": 100}).status_code == 202
    assert client.post("/api/jobs", json={"name": "bad", "dataset_id": item["id"], "updates": 10000}).status_code == 422


def test_worker_adopts_live_runner_and_cleans_cancelled_training(system, monkeypatch):
    _, store, _ = system
    job = store.enqueue("train", "resume", {})
    store.execute("UPDATE jobs SET status='running',phase='训练中',started=?,rate=2 WHERE id=?", (now(), job["id"]))
    commands = []
    monkeypatch.setattr(
        "miles_platform.worker.supervise", lambda action, service, **kw: commands.append(action) or "RUNNING"
    )
    monkeypatch.setattr("miles_platform.worker.stop_training", lambda: commands.append("stop_ray"))
    tick(store)
    assert commands == ["status"]
    assert store.one("SELECT status FROM jobs WHERE id=?", (job["id"],))["status"] == "running"
    store.execute("UPDATE jobs SET status='cancel_requested' WHERE id=?", (job["id"],))
    tick(store)
    assert "stop" in commands and "stop_ray" in commands
    assert store.one("SELECT status FROM jobs WHERE id=?", (job["id"],))["status"] == "cancelled"


def metric_line(kind, step, values):
    return f"\x1b[36m(FSDPTrainRayActor pid=123)\x1b[0m [2026-11-12 06:15:30.135 actor_cell00000_rank00000] log_utils.py:580 - {kind} {step}: {values!r}\n"


def test_measured_metrics_ignore_partial_lines_deduplicate_and_keep_missing():
    rollout = metric_line("rollout", 0, {"rollout/raw_reward_filtered": 0, "rollout/rewards": 0.99})
    step = metric_line("step", 0, {"train/step": 0, "train/loss": -1e-8, "train/grad_norm": float("nan")})
    partial = metric_line("step", 1, {"train/step": 1, "train/loss": 0.5}).rstrip()
    points, invalid = parse_metrics(rollout + step + step + partial, 2)
    assert invalid
    assert points == [{"step": 1, "completed": True, "reward": 0.0, "loss": -1e-8, "grad_norm": None}]
    points, _ = parse_metrics(rollout + partial + "\n", 2)
    assert [p["completed"] for p in points] == [False, True]
    assert "learning_rate" not in points[0]
    assert parse_metrics(step.replace("rank00000", "rank00001"), 2)[0] == []
    assert parse_metrics(step.replace("step 0:", "step 5:"), 2)[0] == []
    assert parse_metrics("Customer output log_utils.py:580 - step 0: {'train/step': 0}\n", 2)[0] == []


def test_training_telemetry_updates_without_mutating_job_and_requires_auth(system):
    client, store, _ = system
    job = client.post("/api/jobs", json={"name": "observe", "dataset_id": "ds", "updates": 2}).json()
    route = f"/api/jobs/{job['id']}/telemetry"
    assert client.get(route).json()["samples"] == []
    store.execute("UPDATE jobs SET status='running',started=? WHERE id=?", (now() - 10, job["id"]))
    directory = store.root / "logs"
    directory.mkdir(exist_ok=True)
    log = directory / f"{job['id']}.log"
    log.write_text(metric_line("rollout", 0, {"rollout/raw_reward_filtered": 0.25}))
    first = client.get(route).json()
    assert first["completed_updates"] == 0 and first["samples"][0]["reward"] == 0.25
    with log.open("a") as stream:
        stream.write(metric_line("step", 0, {"train/step": 0, "train/loss": -0.01, "train/grad_norm": 1.5}))
    second = client.get(route).json()
    assert second["completed_updates"] == 1 and second["total_updates"] == 2
    assert second["elapsed_seconds"] >= 10 and "\x1b" not in second["logs"]
    assert second["samples"][0]["grad_norm"] == 1.5
    assert store.one("SELECT status FROM jobs WHERE id=?", (job["id"],))["status"] == "running"
    assert client.get("/api/jobs/missing/telemetry").status_code == 404
    client.post("/api/logout")
    assert client.get(route).status_code == 401


def test_worker_never_overwrites_a_status_the_runner_recorded(system, monkeypatch):
    _, store, _ = system
    job = store.enqueue("deploy", "finish", {}, "mdl")
    store.execute("UPDATE jobs SET status='running',started=? WHERE id=?", (now(), job["id"]))

    def finish_then_exit(action, service, **kw):
        store.execute("UPDATE jobs SET status='succeeded',ended=? WHERE id=?", (now(), job["id"]))
        return "EXITED"

    monkeypatch.setattr("miles_platform.worker.supervise", finish_then_exit)
    tick(store)
    row = store.one("SELECT status,error FROM jobs WHERE id=?", (job["id"],))
    assert row["status"] == "succeeded" and row["error"] is None


def test_stream_disconnect_is_charged_measured_usage(system):
    client, store, _ = system
    client.put("/api/rates", json={"gpu_hour": 1, "input_million": 2, "output_million": 4})

    async def scenario():
        release = asyncio.Event()

        class Generation(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices": [{"delta": {"content": "4"}}]}\n\n'
                await release.wait()
                yield b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\n\n'
                yield b"data: [DONE]\n\n"

        def factory(**kwargs):
            transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Generation()))
            return httpx.AsyncClient(transport=transport, **kwargs)

        chat = Chat(messages=[{"role": "user", "content": "x"}], stream=True)
        response = await proxy(store, chat, {"id": "console", "rpm": 30}, factory)
        body = response.body_iterator
        assert b"content" in await anext(body)
        await body.aclose()
        assert store.one("SELECT ended FROM usage")["ended"] is None
        release.set()
        await asyncio.gather(*PUMPS)

    asyncio.run(scenario())
    row = store.one("SELECT * FROM usage")
    assert row["status"] == 499 and row["complete"] and row["completion_tokens"] == 2
    assert row["cost"] == pytest.approx(0.000028)


def test_abandoned_request_cannot_hold_concurrency_forever(system):
    client, store, _ = system
    for index in range(2):
        store.execute(
            "INSERT INTO usage(id,key_id,deployment_id,created,status) VALUES (?,'console','dep',?,102)",
            (f"req_lost{index}", now() - billing.STALE_SECONDS - 1),
        )
    body = {"messages": [{"role": "user", "content": "x"}]}
    assert client.post("/api/playground", json=body).status_code == 200
    billing.reconcile(store)
    assert {r["status"] for r in store.rows("SELECT status FROM usage WHERE id LIKE 'req_lost%'")} == {599}


def test_only_failed_sign_ins_count_and_schema_requires_session(system):
    client, store, _ = system
    assert client.get("/api/openapi.json").status_code == 200
    password = (store.root / "admin-password").read_text()
    registry = client.app.state.registry
    for _ in range(2):
        assert client.post("/api/login", json={"password": password}).status_code == 200
    assert registry.data.one("SELECT COUNT(*) n FROM attempts")["n"] == 0
    client.post("/api/logout")
    assert client.get("/api/openapi.json").status_code == 401
    assert client.get("/openapi.json").status_code == 404
    assert client.post("/api/login", json={"password": "wrong"}).status_code == 401
    assert registry.data.one("SELECT COUNT(*) n FROM attempts")["n"] == 2


@pytest.mark.parametrize("profile,gpu_id", [("dedicated", "1"), ("single_gpu", "0")])
def test_quantize_request_is_validated_and_registers_a_measured_version(system, monkeypatch, profile, gpu_id):
    client, store, _ = system
    monkeypatch.setenv("MILES_PLATFORM_TRAINING_PROFILE", profile)
    stopped = []
    monkeypatch.setattr("miles_platform.runtime.supervise", lambda action, service, **kw: stopped.append(service))
    url = "/api/models/mdl/quantize"
    assert client.post(url, json={"format": "int8"}).status_code == 422
    assert client.post(url, json={"format": "fp8", "method": "local_hessian"}).status_code == 422
    assert client.post("/api/models/missing/quantize", json={"format": "fp8"}).status_code == 404
    response = client.post(url, json={"format": "nvfp4", "method": "local_hessian"})
    assert response.status_code == 202
    job = store.one("SELECT * FROM jobs WHERE id=?", (response.json()["id"],))
    assert job["kind"] == "quantize" and job["model_id"] == "mdl"
    if profile == "single_gpu":
        with pytest.raises(RuntimeError, match="no active serving deployments"):
            quantize(store, job)
        assert not stopped
        store.set("active_deployment", None)
    commands = []

    def fake_quantizer(command, **kwargs):
        commands.append((command, kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        report = command[command.index("--report") + 1]
        with open(report, "w") as stream:
            json.dump({"results": [{"recipe": "nvfp4-local_hessian-mlp-w", "mean_kl": 0.06, "top1_agreement": 0.91}]}, stream)

    evidence = {"sha256": "quantized-hash", "unique_tensors": 310, "changed_tensors": 84, "all_finite": True}
    evaluated = []
    monkeypatch.setattr("miles_platform.runtime.subprocess.run", fake_quantizer)
    monkeypatch.setattr("miles_platform.runtime.validate_artifact", lambda *paths: evidence)
    monkeypatch.setattr("miles_platform.runtime.evaluate", lambda store, job: evaluated.append(job["model_id"]))
    quantize(store, job)
    command, gpu = commands[0]
    assert command[command.index("--recipe") + 1] == "nvfp4:local_hessian:mlp:w" and gpu == gpu_id
    assert stopped == (["slot-a", "slot-b", "slot-c", "slot-d"] if profile == "single_gpu" else [])
    created = store.one("SELECT * FROM models WHERE job_id=?", (job["id"],))
    metadata = json.loads(created["metadata"])
    assert created["name"] == "model · NVFP4" and created["sha256"] == "quantized-hash" and created["validated"]
    assert metadata["quantization"]["source_model"] == "mdl" and metadata["quantization"]["mean_kl"] == 0.06
    assert evaluated == [created["id"]]
    telemetry = client.get(f"/api/jobs/{job['id']}/telemetry").json()
    assert telemetry["model_id"] == created["id"] and telemetry["evaluation"] is None
    again = client.post(f"/api/models/{created['id']}/quantize", json={"format": "fp8"})
    assert again.status_code == 409


def test_policy_staleness_and_sampler_divergence_are_read_from_their_own_log_lines():
    perf = (
        "(RolloutExecutor pid=7) [2026-11-16 04:38:05.095 rollout_executor] metrics.py:99 - perf 0: "
        "{'rollout/fully_async/avg_staleness': 2.5, 'rollout/fully_async/max_staleness': 3, "
        "'rollout/fully_async/stale_groups_filtered': 1, 'rollout/weight_version/mixed_version_ratio': 0.8125, "
        "'rollout/raw_reward': 0.9}\n"
    )
    step = metric_line("step", 0, {"train/step": 0, "train/loss": 1e-4, "train/train_rollout_kl": 0.0005})
    points, invalid = parse_metrics(perf + step, 1)
    assert not invalid
    assert points == [
        {
            "step": 1,
            "completed": True,
            "staleness": 2.5,
            "max_staleness": 3.0,
            "stale_groups_dropped": 1.0,
            "mixed_version_fraction": 0.8125,
            "loss": 1e-4,
            "sampler_kl": 0.0005,
        }
    ]
    assert parse_metrics(perf.replace("RolloutExecutor", "CustomerOutput"), 1)[0] == []


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_training_mode_selects_the_fully_async_recipe(system, monkeypatch, mode):
    client, store, _ = system
    assert client.post("/api/jobs", json={"name": "x", "dataset_id": "ds", "mode": "online"}).status_code == 422
    created = client.post("/api/jobs", json={"name": "run", "dataset_id": "ds", "updates": 3, "mode": mode})
    assert created.status_code == 202
    job = store.one("SELECT * FROM jobs WHERE id=?", (created.json()["id"],))
    commands = []
    evidence = {"sha256": "hash-" + mode, "unique_tensors": 310, "changed_tensors": 250, "all_finite": True}
    monkeypatch.setattr("miles_platform.runtime.subprocess.run", lambda command, **kw: commands.append(command))
    monkeypatch.setattr("miles_platform.runtime.stop_training", lambda: None)
    monkeypatch.setattr("miles_platform.runtime.shutil.disk_usage", lambda path: SimpleNamespace(free=64 * 1024**3))
    monkeypatch.setattr("miles_platform.runtime.validate_artifact", lambda *paths: evidence)
    monkeypatch.setattr("miles_platform.runtime.evaluate", lambda store, job: None)
    train(store, job)
    launch = commands[0]
    assert launch[launch.index("--num-rollout") + 1] == "3"
    assert ("--fully-async" in launch) == (mode == "async")
    assert ("--max-weight-staleness" in launch) == (mode == "async")
    model = store.one("SELECT metadata FROM models WHERE job_id=?", (job["id"],))
    assert json.loads(model["metadata"])["mode"] == mode

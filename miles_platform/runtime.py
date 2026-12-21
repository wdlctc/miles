"""CUDA-only, single-host integration using the existing Miles recipe and Supervisor."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

from miles_platform.store import now, uid
from miles_platform.training_config import current_profile, job_profile

REPO = Path(__file__).resolve().parents[1]
SLOTS = {letter: 18081 + index for index, letter in enumerate("abcd")}
MAX_WEIGHT_STALENESS = 4
TRAIN_TIMEOUT_SECONDS = int(os.environ.get("MILES_TRAIN_TIMEOUT_SECONDS", "28800"))


def supervise(action, service, check=True):
    if action not in {"start", "stop", "status"} or service not in {"runner", *("slot-" + s for s in SLOTS)}:
        raise ValueError("Unsupported supervisor action")
    result = subprocess.run(
        ["supervisorctl", action, "miles-platform-" + service], capture_output=True, text=True, timeout=150
    )
    if check and result.returncode:
        raise RuntimeError(result.stdout.strip() or result.stderr.strip())
    return result.stdout.strip()


def phase(store, job_id, text):
    print(text, flush=True)
    if hasattr(store, "registry"):
        store.registry.active(store.tenant_id)
    if store.one("SELECT status FROM jobs WHERE id=?", (job_id,))["status"] == "cancel_requested":
        raise RuntimeError("Cancellation requested")
    store.execute("UPDATE jobs SET phase=? WHERE id=?", (text, job_id))


def compute_env():
    # Customer-visible training logs/diagnostic reports must never inherit
    # payment, cloud or control-plane credentials from the supervisor environment.
    allowed = {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "HOSTNAME",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "HF_HOME",
        "VIRTUAL_ENV",
    }
    return {key: value for key, value in os.environ.items() if key in allowed}


def train_env():
    # The host profile owns GPU visibility for Ray and every training descendant.
    return {
        **compute_env(),
        "CUDA_VISIBLE_DEVICES": current_profile().devices,
        "OMP_NUM_THREADS": "4",
        "PYTHONPATH": str(REPO),
        "NCCL_NVLS_ENABLE": "0",
    }


def stop_training():
    subprocess.run(
        [str(Path(sys.executable).parent / "ray"), "stop", "--grace-period", "5"],
        env=train_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=True,
    )


def validate_artifact(directory, base):
    # Heavy tensor libraries are imported only in the supervised GPU runner.
    import torch
    from safetensors import safe_open

    weights = directory / "model.safetensors"
    changed = 0
    with safe_open(weights, framework="pt") as trained, safe_open(
        base / "model.safetensors", framework="pt"
    ) as original:
        expected = set(original.keys())
        if "lm_head.weight" not in trained.keys():
            config = json.loads((directory / "config.json").read_text())
            if not config.get("tie_word_embeddings"):
                raise ValueError("Missing untied output weight")
            expected.remove("lm_head.weight")
        if set(trained.keys()) != expected:
            raise ValueError("Exported tensor keys differ from the base model")
        for key in trained.keys():
            value, old = trained.get_tensor(key), original.get_tensor(key)
            if value.shape != old.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid exported tensor: {key}")
            changed += int(not torch.equal(value, old))
        count = len(trained.keys())
    if changed == 0:
        raise ValueError("No stored weights changed during training")
    with weights.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    return {"sha256": checksum, "unique_tensors": count, "changed_tensors": changed, "all_finite": True}


def train(store, job):
    profile = job_profile(job)
    if profile != current_profile():
        raise RuntimeError("The host training profile changed after submission; submit a new job")
    _prepare_compute(store)
    minimum_gib = 8 if profile.colocate else 20
    if shutil.disk_usage(store.root).free < minimum_gib * 1024**3:
        raise RuntimeError(f"Training requires at least {minimum_gib} GiB of available artifact storage")
    params = json.loads(job["params"])
    dataset = store.one("SELECT * FROM datasets WHERE id=?", (params["dataset_id"],))
    state = store.root.parent
    base_models = getattr(store, "base_models", state / "models")
    output = store.root / "runs" / job["id"]
    model_id = uid("mdl")
    exported = state / "models" / model_id
    fully_async = params.get("mode") == "async"
    phase(store, job["id"], f"训练中 · {'异步 · ' if fully_async else ''}{profile.description}")
    command = [
        sys.executable,
        "scripts/run_qwen3_0_6b_platform.py",
        "--model-dir",
        str(base_models),
        "--data-dir",
        dataset["path"],
        "--output-dir",
        str(output),
        "--num-gpus-per-node",
        str(profile.gpu_count),
        "--trainer-gpus",
        str(profile.trainers),
        "--num-rollout",
        str(params["updates"]),
        "--rollout-batch-size",
        str(params.get("rollout_batch_size", 4)),
        "--n-samples-per-prompt",
        str(params.get("n_samples_per_prompt", 4)),
        "--learning-rate",
        str(params["learning_rate"]),
        "--numeric-reward",
    ]
    if profile.colocate:
        # These bounded jobs export a final model; they do not resume optimizer state.
        command += ["--colocate", "--no-save-optim", "--attention-implementation", "kernels-community/flash-attn2@v4"]
    if fully_async:
        # Generation overlaps optimization; groups more than four policy
        # versions behind the trainer are dropped instead of trained on.
        command += ["--fully-async", "--max-weight-staleness", str(MAX_WEIGHT_STALENESS)]
    rate = job["rate"]
    started = now()
    store.execute("UPDATE jobs SET training_started=? WHERE id=?", (started, job["id"]))
    try:
        subprocess.run(command, cwd=REPO, env=train_env(), timeout=TRAIN_TIMEOUT_SECONDS, check=True)
    finally:
        stop_training()
        seconds = (now() - started) * profile.gpu_count
        store.execute(
            "UPDATE jobs SET gpu_seconds=?,cost=?,training_ended=? WHERE id=?",
            (seconds, seconds / 3600 * rate if rate is not None else None, now(), job["id"]),
        )
    phase(store, job["id"], "导出与权重完整性校验")
    checkpoint = output / "checkpoints" / f"iter_{params['updates']:07d}"
    subprocess.run(
        [
            sys.executable,
            "tools/convert_fsdp_to_hf.py",
            "--input-dir",
            str(checkpoint),
            "--output-dir",
            str(exported),
            "--origin-hf-dir",
            str(base_models / "Qwen3-0.6B"),
        ],
        cwd=REPO,
        env=train_env(),
        timeout=300,
        check=True,
    )
    evidence = validate_artifact(exported, base_models / "Qwen3-0.6B")
    store.execute(
        "INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?)",
        (
            model_id,
            job["name"],
            str(exported),
            job["id"],
            dataset["id"],
            now(),
            evidence["sha256"],
            1,
            json.dumps(
                {
                    "validation": evidence,
                    "updates": params["updates"],
                    "learning_rate": params["learning_rate"],
                    "mode": "async" if fully_async else "sync",
                    "training_profile": profile.name,
                }
            ),
        ),
    )
    store.execute("UPDATE jobs SET model_id=? WHERE id=?", (model_id, job["id"]))
    evaluate(store, {**job, "model_id": model_id})


def _prepare_compute(store):
    if current_profile().colocate:
        # Training and quantization cannot take GPU 0 from any workspace's live model.
        stores = store.registry.stores() if hasattr(store, "registry") else [store]
        if any(workspace.active() for workspace in stores):
            raise RuntimeError("Single-GPU compute requires no active serving deployments")
        for slot in SLOTS:
            supervise("stop", "slot-" + slot, check=False)


def quantize(store, job):
    """Register a weight-quantized version of a model with its measured fidelity.

    The version is stored as BF16 tensors whose values are representable in
    the chosen format, so it previews the quality of FP8 or NVFP4 weights on
    the existing serving path. It does not reduce serving memory or latency.
    """
    _prepare_compute(store)
    params = json.loads(job["params"])
    parent = store.one("SELECT * FROM models WHERE id=?", (job["model_id"],))
    dataset = store.one("SELECT * FROM datasets WHERE id=?", (parent["dataset_id"],))
    state = store.root.parent
    base_models = getattr(store, "base_models", state / "models")
    model_id = uid("mdl")
    exported = state / "models" / model_id
    report = store.root / "runs" / job["id"] / "quantization.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    # FP8 covers attention and MLP projections; NVFP4 is kept to the MLP
    # projections, where 4-bit weights cost the least fidelity.
    groups = "attention+mlp" if params["format"] == "fp8" else "mlp"
    phase(store, job["id"], "权重量化与留出集保真度测量")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "miles_platform.quantize",
            "--model-dir",
            parent["path"],
            "--calibration",
            str(Path(dataset["path"]) / "train.jsonl"),
            "--heldout",
            str(Path(dataset["path"]) / "eval.jsonl"),
            "--recipe",
            f"{params['format']}:{params['method']}:{groups}:w",
            "--report",
            str(report),
            "--save",
            str(exported),
        ],
        cwd=REPO,
        env={**train_env(), "CUDA_VISIBLE_DEVICES": current_profile().devices.split(",")[0]},
        timeout=900,
        check=True,
    )
    phase(store, job["id"], "权重完整性校验")
    evidence = validate_artifact(exported, base_models / "Qwen3-0.6B")
    measured = json.loads(report.read_text())["results"][0]
    store.execute(
        "INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?)",
        (
            model_id,
            f"{parent['name']} · {params['format'].upper()}"[:80],
            str(exported),
            job["id"],
            dataset["id"],
            now(),
            evidence["sha256"],
            1,
            json.dumps({"validation": evidence, "quantization": {**measured, "source_model": parent["id"]}}),
        ),
    )
    # Keep job.model_id on the source model so a retried request stays idempotent.
    evaluate(store, {**job, "model_id": model_id})


def healthy(endpoint, model_id):
    try:
        with httpx.Client(timeout=5, trust_env=False) as client:
            health = client.get(endpoint + "/health")
            models = client.get(endpoint + "/v1/models")
            expected = "miles-qwen3-smoke" if model_id == "mdl_smoke" and endpoint.endswith(":18080") else model_id
            return (
                health.status_code == 200
                and models.status_code == 200
                and any(m["id"] == expected for m in models.json()["data"])
            )
    except (httpx.HTTPError, ValueError, KeyError):
        return False


def ensure_server(store, model_id, job_id):
    if model_id == "mdl_smoke" and healthy("http://127.0.0.1:18080", model_id):
        return "http://127.0.0.1:18080"
    active = store.active()
    rows = store.rows("SELECT * FROM slots")
    for row in rows:
        endpoint = f"http://127.0.0.1:{row['port']}"
        if row["model_id"] == model_id and healthy(endpoint, model_id):
            return endpoint
    candidates = [
        name for name, port in SLOTS.items() if not active or active["endpoint"] != f"http://127.0.0.1:{port}"
    ]
    if hasattr(store, "registry"):
        # The global runner serializes allocation. Never evict another tenant's
        # active or standby engine, even when its local slots table is empty.
        owned = {r["id"]: r["tenant"] for r in store.registry.data.rows("SELECT * FROM engines")}
        candidates = [s for s in candidates if owned.get(s, store.tenant_id) == store.tenant_id]
        candidates.sort(key=lambda s: (s not in owned, s))
    if not candidates:
        raise RuntimeError("Serving capacity is full; the operator must add capacity before another deployment")
    slot = candidates[0]
    endpoint = f"http://127.0.0.1:{SLOTS[slot]}"
    # A retired slot may still be finishing requests from before the route switch.
    deadline = now() + 130
    while store.one(
        """SELECT COUNT(*) n FROM usage u JOIN deployments d ON d.id=u.deployment_id
                       WHERE d.endpoint=? AND u.ended IS NULL AND u.created>?""",
        (endpoint, now() - 130),
    )["n"]:
        if now() > deadline:
            raise RuntimeError("Retired deployment still has in-flight requests")
        phase(store, job_id, "等待旧版本请求完成")
        time.sleep(2)
    supervise("stop", "slot-" + slot, check=False)
    store.execute("INSERT OR REPLACE INTO slots VALUES (?,?,?)", (slot, model_id, SLOTS[slot]))
    if hasattr(store, "registry"):
        store.registry.data.execute(
            "INSERT OR REPLACE INTO engines VALUES (?,?,?,?)", (slot, store.tenant_id, model_id, SLOTS[slot])
        )
    supervise("start", "slot-" + slot)
    deadline = now() + 180
    while now() < deadline:
        phase(store, job_id, "等待候选模型通过健康检查")
        if healthy(endpoint, model_id):
            return endpoint
        time.sleep(3)
    raise RuntimeError("Candidate model did not become healthy; active deployment was preserved")


def evaluate(store, job):
    from miles_platform.rewards import grade

    model = store.one("SELECT * FROM models WHERE id=?", (job["model_id"],))
    dataset = store.one("SELECT * FROM datasets WHERE id=?", (model["dataset_id"],))
    endpoint = ensure_server(store, model["id"], job["id"])
    rows = [json.loads(line) for line in (Path(dataset["path"]) / "eval.jsonl").read_text().splitlines()]
    results = []
    with httpx.Client(timeout=120, trust_env=False) as client:
        for index, row in enumerate(rows):
            phase(store, job["id"], f"独立聊天 API 评测 · {index + 1}/{len(rows)}")
            name = "miles-qwen3-smoke" if endpoint.endswith(":18080") else model["id"]
            response = client.post(
                endpoint + "/v1/chat/completions",
                json={
                    "model": name,
                    "messages": row["prompt"],
                    "temperature": 0,
                    "top_p": 1,
                    "max_tokens": 512,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            results.append(
                {
                    "index": index,
                    "correct": grade(choice["message"]["content"], row["label"]),
                    "finish_reason": choice["finish_reason"],
                    "usage": data.get("usage"),
                }
            )
    correct = sum(row["correct"] for row in results)
    threshold = store.setting("quality_threshold")
    passed = correct / len(rows) >= threshold and all(r["finish_reason"] == "stop" for r in results)
    store.execute(
        "INSERT INTO evaluations VALUES (?,?,?,?,?,?,?,?,?)",
        (
            uid("eval"),
            model["id"],
            dataset["id"],
            now(),
            correct,
            len(rows),
            threshold,
            int(passed),
            json.dumps(results),
        ),
    )
    phase(store, job["id"], f"评测完成 · {correct}/{len(rows)} · {'达到发布门槛' if passed else '未达到发布门槛'}")


def deploy(store, job):
    model = store.one("SELECT * FROM models WHERE id=?", (job["model_id"],))
    evaluation = store.one("SELECT * FROM evaluations WHERE model_id=? ORDER BY created DESC LIMIT 1", (model["id"],))
    if not model["validated"] or not evaluation or not evaluation["passed"]:
        raise RuntimeError("Model must pass artifact validation and its latest evaluation")
    endpoint = ensure_server(store, model["id"], job["id"])
    phase(store, job["id"], "健康检查通过 · 切换服务版本")
    deployment_id = uid("dep")
    action = "rollback" if json.loads(job["params"]).get("rollback") else "deploy"
    with store.connect(write=True) as db:
        if db.execute("SELECT status FROM jobs WHERE id=?", (job["id"],)).fetchone()[0] != "running":
            raise RuntimeError("Job cancelled before activation")
        db.execute("INSERT INTO deployments VALUES (?,?,?,?,?)", (deployment_id, model["id"], endpoint, now(), action))
        db.execute("INSERT OR REPLACE INTO settings VALUES ('active_deployment',?)", (json.dumps(deployment_id),))
        db.execute("UPDATE jobs SET status='succeeded',phase='版本切换完成',ended=? WHERE id=?", (now(), job["id"]))
    store.audit(action, model["id"])


def undeploy(store, job):
    expected = json.loads(job["params"])["deployment_id"]
    active = store.active()
    if active and active["id"] != expected:
        raise RuntimeError("The active deployment changed; stop the current version explicitly")
    phase(store, job["id"], "停止接收新请求并等待已有请求完成")
    # Close the gateway route before draining, so no new request joins the old engine.
    store.set("active_deployment", None)
    deadline = now() + 130
    while store.one("SELECT COUNT(*) n FROM usage WHERE ended IS NULL AND created>?", (now() - 130,))["n"]:
        phase(store, job["id"], "等待已有推理请求完成")
        if now() > deadline:
            raise RuntimeError("Inference requests did not drain; serving route remains stopped")
        time.sleep(1)
    slots = store.rows("SELECT id FROM slots")
    if hasattr(store, "registry"):
        slots = store.registry.data.rows("SELECT id FROM engines WHERE tenant=?", (store.tenant_id,))
    for slot in slots:
        service = "slot-" + slot["id"]
        supervise("stop", service, check=False)
        status = supervise("status", service, check=False).split()
        if len(status) < 2 or status[1] not in {"STOPPED", "EXITED", "FATAL"}:
            raise RuntimeError(f"Could not stop {service}; its ownership is retained")
    # Only this workspace's leases are released; model artifacts and history stay intact.
    if hasattr(store, "registry"):
        store.registry.data.execute("DELETE FROM engines WHERE tenant=?", (store.tenant_id,))
    store.execute("DELETE FROM slots")
    store.audit("undeploy", expected)
    phase(store, job["id"], "服务已停止 · 模型和记录已保留")


def serve_slot(store, slot):
    row = store.one("SELECT * FROM slots WHERE id=?", (slot,))
    if not row:
        raise RuntimeError("No model assigned to this slot")
    model = store.one("SELECT * FROM models WHERE id=?", (row["model_id"],))
    command = [
        str(Path(sys.executable).parent / "sglang"),
        "serve",
        "--model-path",
        model["path"],
        "--served-model-name",
        model["id"],
        "--host",
        "127.0.0.1",
        "--port",
        str(row["port"]),
        "--base-gpu-id",
        "0",
        "--dtype",
        "bfloat16",
        "--context-length",
        "2048",
        "--max-running-requests",
        "8",
        "--max-total-tokens",
        "4096",
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--mem-fraction-static",
        "0.20",
        "--chunked-prefill-size",
        "1024",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--enable-metrics",
    ]
    os.execvpe(
        command[0],
        command,
        {**compute_env(), "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "4", "NCCL_NVLS_ENABLE": "0"},
    )

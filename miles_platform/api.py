"""Single-workspace administration API and static console."""

import csv
import io
import json
import os
import secrets
import subprocess
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from miles_platform import billing
from miles_platform.accounts import install_accounts
from miles_platform.bootstrap import bootstrap
from miles_platform.gateway import Chat, proxy
from miles_platform.inspection import dataset_detail, evaluation_detail
from miles_platform.payments import PaymentConfig, install_payments
from miles_platform.rewards import numeric
from miles_platform.security import WorkspaceMiddleware
from miles_platform.store import configured_store, digest, now, uid
from miles_platform.telemetry import snapshot
from miles_platform.tenancy import Registry, WorkspaceStore, resource_permission
from miles_platform.training_config import current_profile
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Input):
    password: str = Field(min_length=1, max_length=200)


MAX_UPDATES = int(os.environ.get("MILES_MAX_UPDATES", "1000"))


class Train(Input):
    name: str = Field(min_length=1, max_length=80)
    dataset_id: str
    updates: int = Field(default=2, ge=1, le=MAX_UPDATES)
    learning_rate: float = Field(default=1e-6, ge=1e-7, le=1e-4)
    mode: Literal["sync", "async"] = "sync"
    rollout_batch_size: int = Field(default=4, ge=1, le=256)
    n_samples_per_prompt: int = Field(default=4, ge=2, le=32)


class Quantize(Input):
    format: Literal["fp8", "nvfp4"]
    method: Literal["max", "four_over_six", "local_hessian"] = "max"


class Key(Input):
    name: str = Field(min_length=1, max_length=60)
    rpm: int = Field(default=30, ge=1, le=120)


class Rates(Input):
    gpu_hour: float | None = Field(default=None, ge=0, le=1000)
    input_million: float | None = Field(default=None, ge=0, le=10000)
    output_million: float | None = Field(default=None, ge=0, le=10000)


class Dataset(Input):
    name: str = Field(min_length=1, max_length=80)
    train_jsonl: str = Field(max_length=5_000_000)
    eval_jsonl: str = Field(max_length=1_000_000)


class Settings(Input):
    quality_threshold: float = Field(ge=0, le=1)


def clean_rows(text, minimum, maximum):
    rows = []
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            Chat(messages=row["prompt"])
            if not isinstance(row["label"], (str, int, float)) or not str(row["label"]).strip():
                raise ValueError("label must be nonempty")
            numeric(row["label"])
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, f"Invalid JSONL row {len(rows) + 1}: {exc}") from None
        signature = digest(json.dumps(row["prompt"], sort_keys=True, ensure_ascii=False))
        if signature in seen:
            raise HTTPException(422, "Duplicate prompts are not allowed")
        seen.add(signature)
        rows.append({"prompt": row["prompt"], "label": str(row["label"])})
    if not minimum <= len(rows) <= maximum:
        raise HTTPException(422, f"Expected {minimum}–{maximum} rows")
    return rows, seen


def create_app(
    store=None, client_factory=httpx.AsyncClient, payment_config=None, payment_client_factory=httpx.AsyncClient
):
    store = store or configured_store()
    bootstrap(store)
    # The supported deployment has one API process. Its old in-flight requests
    # cannot survive an API restart; mark them incomplete, never invent usage.
    registry = Registry(store)
    for workspace in registry.stores():
        billing.prepare(workspace)
        workspace.execute("UPDATE usage SET status=599,ended=? WHERE status=102 AND ended IS NULL", (now(),))
        billing.reconcile(workspace)
    config = payment_config or PaymentConfig()
    # Keep the schema under /api/ so it requires a signed-in session like the docs page.
    app = FastAPI(
        title="Miles Platform",
        version="0.2.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.state.store = store
    app.state.registry = registry
    app.add_middleware(WorkspaceMiddleware, registry=registry)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list({"localhost", "127.0.0.1", "testserver", urlparse(config.origin).hostname or "localhost"}),
    )
    install_accounts(app, registry, secure=urlparse(config.origin).scheme == "https")
    install_payments(app, registry, config, payment_client_factory)
    store = WorkspaceStore()

    @app.middleware("http")
    async def security(request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            if urlparse(origin).netloc != request.headers.get("host"):
                return PlainTextResponse("Cross-origin requests are not allowed", status_code=403)
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError:
            return PlainTextResponse("Invalid content length", status_code=400)
        if length > 6_100_000:
            return PlainTextResponse("Request too large", status_code=413)
        response = await call_next(request)
        principal = getattr(request.state, "principal", None)
        if principal and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            registry.store(principal["tenant"]).audit(
                "api_action",
                json.dumps(
                    {
                        "actor": principal["id"],
                        "method": request.method,
                        "path": request.url.path,
                        "status": response.status_code,
                    }
                ),
            )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        )
        if request.url.path == "/api/docs":
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data: https://fastapi.tiangolo.com; frame-ancestors 'none'"
            )
        if request.url.path.startswith(("/api/", "/v1/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    def admin(request: Request):
        principal = request.state.principal
        resource_permission(principal, request.method, request.url.path)
        return principal

    def api_key(authorization: str = Header(default="")):
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "A Bearer API key is required")
        key = store.one("SELECT * FROM api_keys WHERE hash=? AND revoked IS NULL", (digest(authorization[7:]),))
        if not key:
            raise HTTPException(401, "Invalid or revoked API key")
        return key

    def model(model_id):
        row = store.one("SELECT * FROM models WHERE id=?", (model_id,))
        if not row:
            raise HTTPException(404, "Model not found")
        return row

    def enqueue(kind, name, params, model_id=None, idem=None):
        try:
            return store.enqueue(kind, name, params, model_id, idem)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/state", dependencies=[Depends(admin)])
    def state():
        jobs = store.rows("SELECT * FROM jobs ORDER BY created DESC LIMIT 100")
        models = store.rows("SELECT * FROM models ORDER BY created DESC")
        for row in jobs:
            row["params"] = json.loads(row["params"])
        for row in models:
            row.pop("path")
            row["metadata"] = json.loads(row["metadata"])
        totals = store.one(
            """SELECT COUNT(*) requests, SUM(prompt_tokens) prompt_tokens,
                  SUM(completion_tokens) completion_tokens,SUM(cost) cost,
                  SUM(CASE WHEN status=200 THEN 1 ELSE 0 END) successful,
                  SUM(CASE WHEN complete=0 THEN 1 ELSE 0 END) unmetered FROM usage"""
        )
        return {
            "jobs": jobs,
            "job_totals": store.one(
                """SELECT COUNT(*) jobs, SUM(gpu_seconds) training_gpu_seconds,
                SUM(cost) training_cost, SUM(CASE WHEN status IN ('queued','running','cancel_requested') THEN 1 ELSE 0 END) active FROM jobs"""
            ),
            "models": models,
            "datasets": store.rows("SELECT id,name,train_rows,eval_rows,sha256 FROM datasets"),
            "evaluations": store.rows(
                "SELECT id,model_id,dataset_id,created,correct,total,threshold,passed FROM evaluations ORDER BY created DESC"
            ),
            "deployments": store.rows("SELECT * FROM deployments ORDER BY created DESC LIMIT 50"),
            "active": store.active(),
            "keys": store.rows("SELECT id,name,prefix,created,revoked,rpm FROM api_keys ORDER BY created DESC"),
            "usage": store.rows("SELECT * FROM usage ORDER BY created DESC LIMIT 50"),
            "totals": totals,
            "rates": billing.pricing(store),
            "quality_threshold": store.setting("quality_threshold"),
            "worker_heartbeat": store.setting("worker_heartbeat"),
            "training": current_profile().public(),
            "audit": store.rows("SELECT * FROM audit ORDER BY id DESC LIMIT 15"),
        }

    @app.post("/api/jobs", dependencies=[Depends(admin)], status_code=202)
    def train(body: Train, idempotency_key: str | None = Header(default=None, max_length=128)):
        profile = current_profile()
        if body.mode not in profile.modes:
            raise HTTPException(422, "Single-GPU training supports synchronous GRPO only")
        if not store.one("SELECT id FROM datasets WHERE id=?", (body.dataset_id,)):
            raise HTTPException(404, "Dataset not found")
        return enqueue(
            "train", body.name, {**body.model_dump(), "training_profile": profile.name}, idem=idempotency_key
        )

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(admin)])
    def cancel(job_id: str):
        with store.connect(write=True) as db:
            job = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not job:
                raise HTTPException(404, "Job not found")
            if job["status"] == "queued":
                db.execute("UPDATE jobs SET status='cancelled',phase='已取消',ended=? WHERE id=?", (now(), job_id))
            elif job["status"] == "running":
                db.execute("UPDATE jobs SET status='cancel_requested' WHERE id=?", (job_id,))
        store.audit("cancel", job_id)
        billing.reconcile(store)
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/telemetry", dependencies=[Depends(admin)])
    def telemetry(job_id: str):
        job = store.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not job:
            raise HTTPException(404, "Job not found")
        return snapshot(store, job)

    @app.get("/api/jobs/{job_id}/logs", dependencies=[Depends(admin)], response_class=PlainTextResponse)
    def logs(job_id: str):
        if not store.one("SELECT id FROM jobs WHERE id=?", (job_id,)):
            raise HTTPException(404, "Job not found")
        file = store.root / "logs" / f"{job_id}.log"
        if not file.exists():
            return "等待执行日志。历史导入任务的日志保留在服务器 /var/log/miles-platform-smoke.log。"
        with file.open("rb") as stream:
            stream.seek(max(0, file.stat().st_size - 64000))
            return stream.read().decode(errors="replace")

    @app.post("/api/models/{model_id}/evaluate", dependencies=[Depends(admin)], status_code=202)
    def evaluate(model_id: str, idempotency_key: str | None = Header(default=None, max_length=128)):
        item = model(model_id)
        return enqueue("evaluate", "评测 · " + item["name"], {}, model_id, idempotency_key)

    @app.post("/api/models/{model_id}/quantize", dependencies=[Depends(admin)], status_code=202)
    def quantize(model_id: str, body: Quantize, idempotency_key: str | None = Header(default=None, max_length=128)):
        item = model(model_id)
        if not item["validated"]:
            raise HTTPException(409, "Artifact validation has not passed")
        if "quantization" in json.loads(item["metadata"]):
            raise HTTPException(409, "Quantize the original model version, not an already quantized one")
        if body.format == "fp8" and body.method != "max":
            raise HTTPException(422, "FP8 uses round-to-nearest; scale searches apply to NVFP4")
        name = f"量化 {body.format.upper()} · {item['name']}"[:80]
        return enqueue("quantize", name, body.model_dump(), model_id, idempotency_key)

    @app.post("/api/models/{model_id}/deploy", dependencies=[Depends(admin)], status_code=202)
    def deploy(model_id: str, idempotency_key: str | None = Header(default=None, max_length=128)):
        item = model(model_id)
        if not item["validated"]:
            raise HTTPException(409, "Artifact validation has not passed")
        evaluation = store.one("SELECT * FROM evaluations WHERE model_id=? ORDER BY created DESC LIMIT 1", (model_id,))
        if not evaluation or not evaluation["passed"]:
            raise HTTPException(409, "Run and pass evaluation before deployment")
        return enqueue("deploy", "部署 · " + item["name"], {}, model_id, idempotency_key)

    @app.post("/api/deployments/{deployment_id}/rollback", dependencies=[Depends(admin)], status_code=202)
    def rollback(deployment_id: str, idempotency_key: str | None = Header(default=None, max_length=128)):
        target = store.one("SELECT * FROM deployments WHERE id=?", (deployment_id,))
        if not target:
            raise HTTPException(404, "Deployment not found")
        return enqueue("deploy", "回滚模型版本", {"rollback": deployment_id}, target["model_id"], idempotency_key)

    @app.post("/api/deployments/{deployment_id}/stop", dependencies=[Depends(admin)], status_code=202)
    def stop_deployment(deployment_id: str, idempotency_key: str | None = Header(default=None, max_length=128)):
        target = store.one("SELECT * FROM deployments WHERE id=?", (deployment_id,))
        if not target:
            raise HTTPException(404, "Deployment not found")
        return enqueue(
            "undeploy", "停止模型服务", {"deployment_id": deployment_id}, target["model_id"], idempotency_key
        )

    @app.get("/api/datasets/{dataset_id}", dependencies=[Depends(admin)])
    def inspect_dataset(dataset_id: str):
        return dataset_detail(store, dataset_id)

    @app.get("/api/evaluations/{evaluation_id}", dependencies=[Depends(admin)])
    def inspect_evaluation(evaluation_id: str):
        return evaluation_detail(store, evaluation_id)

    @app.patch("/api/settings", dependencies=[Depends(admin)])
    def settings(body: Settings):
        store.set("quality_threshold", body.quality_threshold)
        store.audit("quality_threshold", str(body.quality_threshold))
        return body.model_dump()

    @app.post("/api/datasets", dependencies=[Depends(admin)])
    def dataset(body: Dataset):
        if store.one("SELECT COUNT(*) n FROM datasets")["n"] >= 20:
            raise HTTPException(409, "Workspace dataset quota reached (20)")
        training, train_hashes = clean_rows(body.train_jsonl, 4, 5000)
        evaluation, eval_hashes = clean_rows(body.eval_jsonl, 1, 64)
        if train_hashes & eval_hashes:
            raise HTTPException(422, "Training and evaluation prompts must be disjoint")
        dataset_id = uid("ds")
        directory = store.root / "datasets" / dataset_id
        content = []
        for rows in (training, evaluation):
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            content.append(text)
        with store.connect(write=True) as db:
            if db.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] >= 20:
                raise HTTPException(409, "Workspace dataset quota reached (20)")
            directory.mkdir(parents=True, mode=0o700)
            for filename, text in zip(("train", "eval"), content, strict=True):
                (directory / f"{filename}.jsonl").write_text(text)
            db.execute(
                "INSERT INTO datasets VALUES (?,?,?,?,?,?,?)",
                (
                    dataset_id,
                    body.name,
                    str(directory),
                    len(training),
                    len(evaluation),
                    now(),
                    digest("".join(content)),
                ),
            )
        store.audit("dataset", dataset_id)
        return {"id": dataset_id}

    @app.post("/api/keys", dependencies=[Depends(admin)])
    def create_key(body: Key):
        if store.one("SELECT COUNT(*) n FROM api_keys WHERE revoked IS NULL")["n"] >= 20:
            raise HTTPException(409, "Workspace key quota reached (20)")
        token = "mp." + store.tenant_id + "." + secrets.token_urlsafe(32)
        key_id = uid("key")
        with store.connect(write=True) as db:
            if db.execute("SELECT COUNT(*) FROM api_keys WHERE revoked IS NULL").fetchone()[0] >= 20:
                raise HTTPException(409, "Workspace key quota reached (20)")
            db.execute(
                "INSERT INTO api_keys VALUES (?,?,?,?,?,NULL,?)",
                (key_id, body.name, digest(token), token[:10] + "…" + token[-4:], now(), body.rpm),
            )
        store.audit("key_created", key_id)
        return {"id": key_id, "secret": token}

    @app.delete("/api/keys/{key_id}", dependencies=[Depends(admin)])
    def revoke(key_id: str):
        store.execute("UPDATE api_keys SET revoked=? WHERE id=? AND revoked IS NULL", (now(), key_id))
        store.audit("key_revoked", key_id)
        return {"ok": True}

    @app.put("/api/rates", dependencies=[Depends(admin)])
    def rates(body: Rates):
        registry.default.set("rates", body.model_dump())
        store.audit("rates", json.dumps(body.model_dump()))
        return {"ok": True}

    @app.get("/api/usage.csv", dependencies=[Depends(admin)])
    def export_usage():
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "kind",
                "id",
                "created_unix",
                "status",
                "input_tokens",
                "output_tokens",
                "gpu_seconds",
                "estimated_usd",
                "metering_complete",
            ]
        )
        for row in store.rows("SELECT * FROM usage ORDER BY created"):
            writer.writerow(
                [
                    "inference",
                    row["id"],
                    row["created"],
                    row["status"],
                    row["prompt_tokens"],
                    row["completion_tokens"],
                    "",
                    row["cost"],
                    row["complete"],
                ]
            )
        for row in store.rows("SELECT * FROM jobs WHERE kind='train' AND gpu_seconds>0 ORDER BY created"):
            writer.writerow(
                ["training", row["id"], row["created"], row["status"], "", "", row["gpu_seconds"], row["cost"], 1]
            )
        return Response(
            buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="miles-usage.csv"'},
        )

    @app.post("/api/playground", dependencies=[Depends(admin)])
    async def playground(body: Chat):
        return await proxy(store, body, {"id": "console", "rpm": 30}, client_factory)

    @app.get("/api/runtime", dependencies=[Depends(admin)])
    async def runtime(request: Request):
        deployment = store.active()
        serving = False
        if deployment:
            try:
                async with client_factory(timeout=3, trust_env=False) as client:
                    serving = (await client.get(deployment["endpoint"] + "/health")).status_code == 200
            except httpx.HTTPError:
                pass
        gpus = []
        if not request.state.principal["operator"]:
            return {"serving_healthy": serving, "gpus": [], "observed": now()}
        try:
            process = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            for line in process.stdout.splitlines():
                index, name, used, total, utilization = [field.strip() for field in line.split(",")]
                gpus.append(
                    {
                        "index": int(index),
                        "name": name,
                        "used_mb": int(used),
                        "total_mb": int(total),
                        "utilization": int(utilization),
                    }
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return {"serving_healthy": serving, "gpus": gpus, "observed": now()}

    @app.post("/v1/chat/completions")
    async def chat(body: Chat, key: Annotated[dict, Depends(api_key)]):
        return await proxy(store, body, key, client_factory)

    @app.get("/v1/models")
    def models(key: Annotated[dict, Depends(api_key)]):
        return {
            "object": "list",
            "data": (
                [{"id": "miles-default", "object": "model", "owned_by": "miles-platform"}] if store.active() else []
            ),
        }

    static = Path(__file__).parent / "static"
    app.mount("/assets", StaticFiles(directory=static), name="assets")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app

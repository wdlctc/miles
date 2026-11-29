# Miles Platform customer beta

[Open the public showcase](https://wdlctc.github.io/miles/) to explore the UI
and completed training records without signing in. It is a historical,
read-only site, separate from the GPU-backed application described below.
Its source and publishing instructions are in [showcase/](showcase/README.md).

This fork combines Miles post-training with a self-hosted console and SGLang
inference gateway. Baseten is a product reference, not a connected hosting
service. The platform is independently operated.

The console's visual theme follows the public Baseten site's monochrome
typography, square controls, fine borders and pastel geometric accents, while
retaining the Miles identity. Shared design tokens and responsive layouts live
in `static/style.css`; the theme uses system fonts and CSS geometry with no
third-party font or image requests.

The customer release adds invite-only accounts, separate workspaces, roles,
prepaid USD accounting and Stripe hosted Checkout. **Live payments and public
customer launch are not activated.** The owner has not yet supplied a domain,
a Stripe merchant account or durable storage. Payment contract tests mock
Stripe HTTP responses; they are not evidence of payment on Stripe's network.

## Implemented behavior

| Area | Behavior |
| --- | --- |
| Accounts | Email/password, one-time invitations, password changes/recovery, eight-hour sessions |
| Workspaces | Separate database, datasets, models, API keys, usage, ledger and deployment route |
| Roles | Owner: billing/team; Admin: deployment/keys/invites; Member: tasks/data/playground; Viewer: read-only |
| Operator | Create/suspend workspaces, set platform prices, inspect host GPU metrics |
| Training | Bounded Qwen3-0.6B FSDP GRPO, synchronous or fully asynchronous; queue, logs, cancellation and restart adoption |
| Models | Export, tensor checks, SHA-256, numeric evaluation and a publication gate; FP8/NVFP4 weight-quantized versions with measured fidelity |
| Serving | Workspace-owned slots, health checks, stable alias, rollback, streaming and rate limits |
| Billing | Integer-microUSD credit ledger, atomic reservations/settlement, orders and usage CSV |
| Stripe | Hosted Checkout, signed webhooks, canonical payment validation, replay protection, refunds/disputes |

This is application-level isolation on **one trusted GPU host**, not a VM or
container boundary for arbitrary customer code. Customers submit text datasets
and bounded parameters only, never executable code, reward functions, model
binaries or arbitrary commands. Numeric grading does not use `eval` or symbolic
parsing. The console is primarily Chinese with bilingual account/billing labels;
a fully English UI remains future work.

## Deploy and migrate

### Swarm console and single-GPU training

[Swarm Platform](https://github.com/w31w31/swarm_platform) connects its existing
navigation to a Miles workspace through a server-side bridge. Overview, training,
models, dataset previews, evaluations, lineage, activity, API monitoring, inference
and settings read the persisted workspace records. The same interface can queue
evaluation, deployment, rollback, quantization and stopping serving. The integration
setup is documented in Swarm's `docs/MILES.md`.

`GET /api/datasets/{id}` exposes at most 20 preview rows per split plus measured
counts; `GET /api/evaluations/{id}` exposes the stored per-example results. Both
are scoped to the authenticated workspace. Admins can set the gate for future
evaluations with `PATCH /api/settings`; existing evaluations are unchanged.
`POST /api/deployments/{id}/stop` queues an idempotent stop without requiring a
positive prepaid balance. It refuses to stop a newer replacement, closes the
gateway route, waits for in-flight requests and verifies that owned engines have
stopped before releasing leases. Artifacts and deployment history are preserved.
Stopping serving permits training/quantization on a shared single GPU; inference
resumes after deploying or rolling back a version from Models.

For a single A100, set `MILES_PLATFORM_TRAINING_PROFILE=single_gpu` before
running `python -m miles_platform.provision`. Provisioning retains the profile
in every platform service wrapper. This runs the same bounded Qwen3-0.6B FSDP
GRPO recipe with `--colocate` on GPU 0, synchronously alternating training and
SGLang rollout. `/api/state` reports the selected allocation and supported
modes; submissions record the profile in job parameters. Single-GPU async
requests and jobs whose recorded profile no longer matches the host are rejected.
Single-GPU training requires at least 8 GiB of free artifact storage and refuses
to interrupt an active serving deployment in any workspace. Retired standalone
serving slots are stopped before training; export/evaluation use the usual path.
Single-GPU jobs omit optimizer checkpoints to fit the host's limited storage;
the final model remains exportable, but these checkpoints cannot resume Adam state.
Completed and cancelled jobs meter the profile's actual GPU count. The existing
prepaid reservation remains the conservative three-GPU upper bound.

Use the `sglang-miles` branch of SGLang and its `radix_transfer_plugins` package,
as installed by [the Miles Docker recipe](../docker/Dockerfile). The stock
SGLang wheel lacks Miles' weight-version options and is not a supported substitute.
The single-GPU attention backend is the FlashAttention 2 v4 Hub kernel, loaded
through Transformers. With the SGLang 0.5.23-based branch, Torch 2.14.1 and Transformers 5.19.0,
install `kernels==0.17.0` (the Transformers-compatible loader with stable-ABI
kernel support). The launcher exposes `--attention-implementation` for other
compatible installations. Its default remains the native `flash_attention_2`.

The default `dedicated` profile retains the existing allocation below. Changing
profiles is an operator action: drain the queue and restart the API and worker
together, so accepted jobs and runtime configuration agree.

The supported target is the existing Linux/Vast environment with four A100 GPUs,
Miles/SGLang, Supervisor and Vast logging helpers. Run **one API process and one
worker**. The runner owns Ray and GPUs 1–3; avoid other workloads there. GPU 0
serves models.

```bash
cd /workspace/miles-platform
source /workspace/miles-platform-venv/bin/activate
export MILES_PLATFORM_STATE=/workspace/miles-platform-state
python -m miles_platform.provision
```

Only platform services are managed: `miles-platform-console` on 127.0.0.1:18090,
`miles-platform-worker`, `miles-platform-runner`, and slots a–d on 18081–18084.
The imported server on 18080 remains owned by the default workspace. Four slots
bound resident model capacity; a full pool rejects a candidate without evicting
another tenant's model. Jupyter and provider management services stay unchanged.

Before upgrading, wait for jobs, stop the platform API/worker, back up metadata
and retain the previous Git revision. Migration is additive: the original
workspace becomes `default`; login is **owner** plus the existing password from
`control/admin-password` (0600). Existing resource IDs and API keys remain valid;
browser sessions require login again. The default workspace is explicitly
exempt from credit deductions; new customer workspaces are prepaid.

```bash
ssh -N -L 127.0.0.1:8081:127.0.0.1:18090 -p SSH_PORT SSH_USER@SSH_HOST
```

Open `http://localhost:8081/`. Retain private SSH access until public launch
requirements are met. Never expose raw Ray, SGLang or root access to customers.
The API schema is available after login at `/api/docs`. Sign-in is limited to
15 failed attempts per account and per client address in 15 minutes. Behind a
reverse proxy, run it on the same host and have it set `X-Forwarded-For`, which
Uvicorn trusts from 127.0.0.1 only; otherwise every user shares one address
bucket. Standalone dependencies
are pinned in `requirements.txt`; the GPU runner needs the existing smoke-run
environment. The frontend has no build step.

## Onboard customers

1. In Customers, create a workspace using the customer's email.
2. Deliver the one-time invitation through a trusted channel. It expires after
   24 hours and is stored only as a hash. This app does not send email.
3. A new user sets a password of at least 12 characters; an existing account must
   enter its existing password to join another workspace.
4. Set platform prices in Usage before paid compute: USD/GPU-hour and
   USD/million input/output tokens. Customers cannot edit prices. Requests/jobs
   keep the accepted price snapshot.
5. The customer uploads disjoint JSONL, buys credits once Stripe is configured,
   trains/evaluates/deploys a model, then creates an API key.

Each JSONL row has `prompt` (text chat messages) and `label` (number, decimal or
fraction). Ask for a final `\\boxed{}` answer. All other fields are discarded.
The fixed recipe accepts 1–10 updates and has a 20-minute training timeout.
The 37.5% demonstration evaluation gate is not a business-quality guarantee.

The Jobs page includes a task selector, completed training-update count, raw
reward mean, loss, gradient norm, learning rate, per-step curves/table and a
scrollable log tail. It polls the authenticated, workspace-scoped
`/api/jobs/{id}/telemetry` endpoint every five seconds. Metrics are parsed from
the fixed FSDP recipe's rank-zero Miles log events; missing/nonfinite values are
not replaced with zero. Progress counts observed optimizer steps, not elapsed
time, and reaching the configured update count does not mean export/evaluation
has finished. Historical imported runs have no reconstructed step metrics.
The endpoint scans at most 16 MiB and explicitly reports truncation; the log
panel shows the last 64 KB. Logs and model artifacts remain in workspace state
after the job ends, so a page reload does not lose the measurements.

Current workspace quotas: 3 active jobs, 10 registered trained models,
20 datasets (5 MB train + 1 MB eval each), 20 active keys, 50 members/invitations,
2 concurrent inference requests, at most 120 requests/minute/key,
2,048-token context and 512 output tokens. Retention/deletion and capacity
increases are operator-managed. The runner alternates between queued tenants.
Suspension blocks new requests and cancels queued/running jobs. Accepted
inference calls may finish; the worker then stops the workspace's serving slots,
clears its active route and returns the slots to the pool, so a reactivated
workspace must deploy again. Keys are workspace credentials shared by the team;
removing a member does not automatically revoke those shared keys.

After verifying a customer's identity, an operator can issue a recovery link:

```bash
python -m miles_platform.operations reset-link --email customer@example.com --output /private/reset-link.txt
```

The private output file is 0600; deliver it securely and remove it after use.
The link expires in one hour, works once, and revokes existing login sessions.

## Asynchronous training and quantization

Both follow the post-training chapter of the Beam technical report, scaled down
to the fixed Qwen3-0.6B recipe. Measurements and their limits are in
[experiments/async_20261115](experiments/async_20261115/README.md) and
[experiments/quantization_20261115](experiments/quantization_20261115/README.md).

**Asynchronous training.** A training job takes `mode`: `sync` (default) waits
for every response of an update before optimizing; `async` runs Miles'
fully-async rollout through `train_async.py`. A persistent worker keeps
generating while the trainer drains completed prompt groups, the rollout engine
takes new weights after every optimizer step, and running requests continue on
them with their KV cache, so one response can span several policy versions.
Each token span records the policy version that produced it. Truncated
importance sampling corrects for the lag, and groups more than four versions
behind the trainer are dropped. The Jobs page shows two extra per-update
columns: the sampler-versus-trainer KL at the sampled tokens, and the mean
policy staleness in versions. Synchronous jobs report the KL only.

The launcher also accepts `--async-max-concurrent-samples` and
`--nucleus-top-k` (top-p 0.99 sampling with training probabilities renormalised
over each token's recorded support); the platform API does not expose them.
Rollout deadlines, a judge model and expert-routing replay from the report are
not implemented: the recipe has single-turn numeric tasks and a dense model.
The launcher now writes one checkpoint, at the final update, instead of one per
update; a checkpoint with optimizer state is about 7 GiB.

**Quantization.** `POST /api/models/{id}/quantize` with `format` `fp8` or
`nvfp4` (and for NVFP4 a `method`: `max`, `four_over_six` or `local_hessian`)
queues a job that registers a new model version. FP8 rounds attention and MLP
projection weights to E4M3 with one scale per output channel. NVFP4 rounds MLP
projection weights to E2M1 in blocks of 16 with E4M3 block scales;
`local_hessian` picks each block scale to minimise output error, calibrated on
the dataset's training prompts. The job records the teacher-forced
KL(original‖quantized) and top-1 agreement on the dataset's evaluation prompts
in the version's metadata, then runs the normal evaluation, so the usual
publication gate applies before deployment.

A quantized version is stored and served as BF16 tensors whose values are
representable in the chosen format. It previews what FP8 or NVFP4 weights do to
quality on the existing serving path. **It does not reduce serving memory or
latency**, and activations are not quantized at serving time. Producing packed
FP8/NVFP4 checkpoints for a low-precision SGLang engine is future work.
Quantization jobs count toward the model quota and are not billed separately.

## Stripe setup

Keep credentials in the server environment, never in Git/chat. On Vast, the
existing Supervisor helper loads `/workspace/.env`; protect that file and
restart the platform API/worker after changes. Use
[production.env.example](production.env.example) as a configuration reference.
`python -m miles_platform.operations doctor` reports missing settings without keys.

1. Begin with a Stripe sandbox/test account, `STRIPE_MODE=test`, a `sk_test_…`
   secret and its webhook signing secret. For private testing, Stripe CLI can
   forward events to `http://127.0.0.1:18090/api/stripe/webhook` on the server.
2. Configure snapshot webhook API version **2026-10-28.endive** and subscribe to
   `checkout.session.completed`, `checkout.session.async_payment_succeeded`,
   `charge.refunded`, `charge.dispute.created`, `charge.dispute.updated`,
   `charge.dispute.closed`.
3. Exercise real sandbox Checkout, declines, duplicate/delayed events, refunds
   and recovery. **This has not yet been possible without merchant credentials.**
4. Use new workspaces for live customers: a workspace with test orders cannot
   switch to live credit. Test money must never be promoted to real balances.

Server-owned packs provide $25, $100 or $500 USD compute credit. Clients cannot
set the amount, currency, tenant or redirect destination. Checkout uses a stored
order and a Stripe idempotency key. Card details stay on Stripe; invoices are
requested from Stripe. Tax/legal setup remains the merchant's responsibility.
Automatic Tax is configurable and defaults to disabled.

Returning to the success page **never credits a wallet**. Webhooks verify raw
body signatures and a five-minute timestamp tolerance, then retrieve canonical
session/payment/charge data. Customer, tenant/order metadata, subtotal, currency,
mode and captured total must match. Event deduplication, net credited amount and
ledger entry commit atomically. Reconciliation failures return non-2xx for retry.
Monitor failed Stripe deliveries and replay them after fixing the cause.

Refunds are issued by the operator in Stripe Dashboard, then reconciled by
webhooks. Partial refunds reverse the credit component, excluding tax.
Duplicate/out-of-order events cannot double-credit. Open disputes pause paid
compute; lost disputes deduct disputed credit once, won disputes lift the hold.
Refunds after consumption can create a negative balance, which blocks new use.

Training reserves at most 3 GPUs × 22 minutes at the accepted rate, including
cleanup allowance. Inference reserves the engine context/output upper bound.
Settlement uses observed usage, rounds up to microUSD and never exceeds the
reservation; unused funds are released. Unknown usage is not invented or billed.
A streaming caller that disconnects early is still charged the measured usage:
the gateway reads the started generation to its final usage record. A request
left open for five minutes is closed as unmetered and its hold is released.
Restart reconciliation settles terminal records once. Evaluation and resident
hosting are included within beta quotas. This is prepaid compute, not recurring
subscriptions, automatic recharge or unlimited hosting.

Official references: [Checkout Sessions](https://docs.stripe.com/api/checkout/sessions/create),
[webhooks](https://docs.stripe.com/webhooks),
[fulfillment](https://docs.stripe.com/checkout/fulfillment.md?ui=full-page).

## State and recovery

The original workspace database is `control/platform.sqlite3`. Identity,
memberships, invitations, sessions and engine ownership are in
`control/identity/platform.sqlite3`. New tenant state lives under
`control/workspaces/<server-generated-id>/`; each has its own control database,
models, datasets and logs. Authenticated membership or a valid bearer key selects
the workspace before resource queries. Tenant headers never grant access.

SQLite WAL supports this single-host topology only: do not share databases over
NFS or start multiple API/worker replicas. A durable local block volume can
support the beta; PostgreSQL/object-storage/HA adapters remain future work.
**The current host has no persistent workspace volume: recycle/destroy can erase
its state.** A same-host backup is not durable protection.

After jobs finish, stop the platform API/worker for a maintenance backup:

```bash
python -m miles_platform.operations backup-metadata --destination /private/miles-metadata.tar.gz
```

This uses SQLite backup/integrity checks and includes private credentials,
identities, ledgers and datasets. It **excludes weights, checkpoints and caches**.
Copy the 0600 archive off-host and separately preserve exported model directories,
tokenizers/configs and the pinned base model. Recover to the same absolute state
path. Verify databases and artifact hashes on a fresh host before claiming a
recoverable production backup. Roll back code and its matching state snapshot
together in maintenance; old single-workspace code must not serve new customer data.

## Public launch gate

Live collection requires an HTTPS customer domain; a verified Stripe merchant;
configured tax treatment and published terms/privacy/refund policies; support
contact; durable state/model storage with off-host restore tested; actual Stripe
sandbox and controlled merchant-authorized live payment/refund acceptance;
reconciliation monitoring; and workload-specific quality/capacity validation.

`MILES_LIVE_ENABLED=true` and `MILES_DURABLE_STORAGE_ACCEPTED=true` are explicit
operator attestations, **not automated proof** of those requirements. Do not set
them just to suppress a warning. This release claims no uptime SLA, autoscaling,
arbitrary-code sandbox, recurring subscription engine or complete localization.

## Validation

```bash
python -m pytest --confcutdir=tests/fast/platform tests/fast/platform -q
python -m pytest tests/fast/launch_scripts tests/manual/launch_scripts -q
```

Application tests cover tenant/role boundaries, invitation/recovery abuse,
concurrent balances, cancellation/restart settlement, payment signatures and
mismatches, refunds/disputes, engine ownership, scheduling and metadata restoration.
They do not contact Stripe. Historical console GPU evidence is in
[acceptance.json](acceptance.json). [Customer acceptance](customer-acceptance.json)
records the new tenant's real training/export/deployment, ordinary and streaming
inference, cross-workspace denial and preservation of the default model route.
The two simple evaluation prompts establish integration only. The internal QA
workspace was suspended afterward, its key revoked and serving slot returned.

On the acceptance host, 29 platform tests passed in 10.48 seconds and the two
platform recipe snapshots passed. The full upstream launcher suite reported
661 passed, 35 failed and 4 errors, matching the failures already observed on
the preceding baseline. This release does not claim the entire upstream suite
is green. Formatting, lint and frontend syntax checks passed.

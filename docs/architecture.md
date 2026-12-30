# GPUVortex Architecture

## Design Principles

1. **Admin-only control plane**: All operators sign in as administrators (`internal/auth`). There are no non-admin consumer portals, tenant RBAC matrices, or external directory sync engines in the open-source core.
2. **NVIDIA Dynamo native**: Model workloads target `nvidia.com/v1beta1` `DynamoGraphDeployment` resources directly (`internal/deployment`), supporting aggregated (`dynamo-agg`), KV-aware routing (`dynamo-kv-router`), prefill/decode disaggregated (`dynamo-disagg`), and explicit MoE wide expert-parallel (`dynamo-wide-ep`) presets across `vllm`, `sglang`, and `trtllm`.
3. **Read-only model cache mount hardening**: When a deployment attaches a model cache volume, `RenderDynamoGraph` mounts the cache read-only (`HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and pairs it with a writable `/tmp/hf-modules` `emptyDir` scratch volume (`HF_MODULES_CACHE`) so offline workers never mutate shared weights.
4. **Honest zero-fallback estimation & scoped evaluations**:
   - External AISimulate failures return explicit `503 estimate_provider_unavailable` (MCP `unavailable`) rather than fabricated heuristics.
   - Whole-graph latency percentiles (`TTFT`, `TPOT`, `E2E` P95/P99) are strictly separated from per-role serving and hardware telemetry.
5. **Single static Go binary (`< 50 MiB`)**: Built on **Go 1.25.0** (`CGO_ENABLED=0`, `-trimpath -ldflags="-s -w"`, `~48.5 MiB` expected on `linux/amd64` with full `k8s.io/client-go`, pure-Go SQLite, deterministic forensics, and built-in MCP server).
6. **Separate namespace conventions**:
   - Dynamic workload deployments use `gpuvortex-run-<slug>` and `Lease`-pooled deployments use `gpuvortex-run-pool-*` (never `gpuvortex-` alone) so orphan namespace cleanup cannot collide with `gpuvortex-storage`.
   - Model credentials inside workload namespaces use the optional `gpuvortex-hf-token` Secret and `gpuvortex.ai/*` labels.

## Go Package Inventory (17 Packages)

| Package | Responsibility |
| --- | --- |
| `cmd/gpuvortex` | HTTP server and `gpuvortex mcp` stdio entrypoints, `slog` structured logging, graceful shutdown |
| `internal/auth` | Single-admin HMAC-SHA256 session tokens and revocable SHA-256-hashed `gv-tok-*` API tokens |
| `internal/catalog` | Custom model catalog CRUD validation and HTTP handlers (non-inheriting metadata entries) |
| `internal/cluster` | Cluster registration, stateless read-only pre-probe, PVC adoption, GPU discovery, node diagnostics, RBAC `403` degradation, placement preflight |
| `internal/config` | `GPUVORTEX_*` environment variable and CLI flag loader with validation |
| `internal/deployment` | Per-role P/D and `dynamo-wide-ep` `DynamoGraphDeployment` renderer, cache mount hardening, `EstimateCapacityWithCatalog`, 30m frozen plans with read-time projection, runtime-config diff patch, diagnostics, orphan cleanup |
| `internal/estimate` | AISimulate `0.13.0` provider contract (`stub`, `http`, `subprocess`, `unavailable`), topology-aware joint search, adaptation replay validation, concurrency/timeout admission |
| `internal/evaluation` | Whole-graph 1–20 run comparison, SLO checks, goodput, and knee boundary detection |
| `internal/httpx` | Minimal JSON decode, response, and structured error helpers |
| `internal/k8s` | `ClusterClient` interface (`StubClient` and live `client-go` `KubeClient`), `Lease` namespace pool, reusable PVC/Secret existence probe, artifact tar extraction |
| `internal/mcp` | Pure-Go stateless MCP JSON-RPC 2.0 server, **30 tools across 4 profiles**, HTTP and stdio transports, 7-layer safety guardrails |
| `internal/redact` | Idempotent secret redaction for logs, events, errors, probes, and MCP tool outputs |
| `internal/server` | Single `http.NewServeMux()` composition root (plus dedicated `planMux` for `/api/v1/deployments/plans*`), exact-origin CORS middleware, `/api/mcp`, optional SPA static hosting |
| `internal/simulation` | AIPerf `0.14.0` runner orchestration (`stub`/`incluster`), 4 built-in traces, live/post telemetry, pure-Go forensics, embedded offline HTML report |
| `internal/storage` | `gpuvortex-storage` volumes, `batch/v1` model-cache Jobs, shared-source ref counting, volume scan reconciliation |
| `internal/store` | `Store` persistence interface with `MemoryStore` and pure-Go `SQLiteStore` (`modernc.org/sqlite`, **schema v9**) |
| `internal/telemetry` | Fleet KPI counts, monitoring stack discovery (`prometheus`, `dcgm-exporter`, `grafana`), Prometheus PromQL client, DRA attribution |

## Persistence & SQLite Schema (`v9`)

`SQLiteStore` uses pure-Go `modernc.org/sqlite` (`CGO_ENABLED=0`, WAL mode, `MaxOpenConns(1)`). Schema migrations evolve sequentially from `v1` through `v9`:

- **v1**: Core tables `clusters`, `deployments`, `volumes`, `model_cache`.
- **v2**: Cluster node diagnostics columns (`node_summary_json`, `inventory_level`, `warnings_json`).
- **v3**: Per-role deployment columns (`roles_json`, `autoscaling_json`, `plan_id`, `volume_id`) and initial `deployment_plans` table.
- **v4**: Model cache Job tracking (`job_name`, `size_bytes`, `failure_detail`, `scanned_nodes_json`, `updated_at`) and volume scan fields (`last_scan_at`, `status`).
- **v5**: `estimate_runs` persisted AISimulate run history.
- **v6**: `simulation_runs` persisted AIPerf evaluation runs.
- **v7**: `api_tokens` table storing revocable SHA-256-hashed `gv-tok-*` API tokens.
- **v8**: `deployment_plans` lifecycle and planning-context extensions (`name`, `status`, `deployment_id`, `estimate_run_id`, `workload_json`, `candidates_json`, `selected_candidate_id`, `updated_at`), indexes `idx_deployments_plan_id` and `idx_deployment_plans_created`, restart recovery, and read-time terminal lifecycle projection.
- **v9**: `model_catalog_entries` table (`id`, `name`, `repo_id` UNIQUE, `publisher`, `task`, `dtype`, `weight_gib`, `context_length`, `max_output_tokens`, `parameters_b`, `input_types_json`, `output_types_json`, `default_engine`, `default_preset`, `created_at`, `updated_at`) and indexes `idx_model_catalog_entries_repo_id` and `idx_model_catalog_entries_created`, integrated with `EstimateCapacityWithCatalog` `parameters_b` lookup.

## REST API Routes (`internal/server/router.go`)

| Domain | Method & Path | Auth | Notes |
| --- | --- | --- | --- |
| **System** | `GET /api/v1/health` | Public | Liveness/readiness probe |
| **Auth** | `POST /api/v1/auth/login` | Public | Exchange admin credentials for a 24h HMAC bearer token |
| | `GET /api/v1/auth/session` | Admin Bearer | Inspect active session or API token |
| | `GET / POST /api/v1/auth/tokens`, `DELETE /api/v1/auth/tokens/{id}` | Session Only | Manage revocable `gv-tok-*` API tokens |
| **Clusters** | `GET / POST /api/v1/clusters`, `GET / DELETE /api/v1/clusters/{id}` | Admin Bearer | Register (with optional PVC adoption & auto-scan), list, inspect, or delete clusters |
| | `POST /api/v1/clusters/probe` | Admin Bearer | Stateless read-only pre-registration cluster probe (never persists kubeconfig) |
| | `GET /api/v1/clusters/{id}/dynamo`, `nodes` | Admin Bearer | Dynamo platform readiness and node diagnostics |
| | `POST /api/v1/clusters/{id}/placement-probe` | Admin Bearer | Tri-state placement preflight |
| **Deployments** | `POST /api/v1/capacity/estimate` | Admin Bearer | Per-role VRAM/KV capacity estimator (with custom catalog `parameters_b` lookup) |
| | `GET / POST /api/v1/deployments`, `DELETE /api/v1/deployments/{id}` | Admin Bearer | List, create, or async-delete deployments |
| | `POST /api/v1/deployments/preview`, `POST /api/v1/deployments/plan` | Admin Bearer | Manifest preview and 30m frozen plan persistence |
| | `GET /api/v1/deployments/plans`, `GET /api/v1/deployments/plans/{id}` | Admin Bearer | Saved deployment plans with read-time projection (routed via dedicated `planMux`) |
| | `GET /api/v1/deployments/orphans`, `POST /api/v1/deployments/orphans/clean` | Admin Bearer | Inspect and clean orphan namespaces |
| | `GET /api/v1/deployments/{id}/status` | Admin Bearer | Live `DynamoGraphDeployment` phase |
| | `GET / PATCH /api/v1/deployments/{id}/runtime-config` | Admin Bearer | Inspect or diff/patch runtime config (`dry_run` default) |
| | `GET /api/v1/deployments/{id}/diagnose`, `logs` | Admin Bearer | Categorized diagnostics and bounded redacted Pod logs |
| **Storage** | `GET / POST /api/v1/storage/volumes`, `DELETE /api/v1/storage/volumes/{id}` | Admin Bearer | Manage `gpuvortex-storage` volumes |
| | `POST /api/v1/storage/volumes/{id}/scan` | Admin Bearer | Scan volume and reconcile model cache state |
| | `GET / POST /api/v1/storage/models`, `DELETE /api/v1/storage/models/{id}` | Admin Bearer | List, launch `batch/v1` download Job, or safely delete cached models |
| **Catalog** | `GET / POST /api/v1/catalog/models` | Admin Bearer | List or create custom model catalog entries (SQLite v9) |
| | `PUT / DELETE /api/v1/catalog/models/{id}` | Admin Bearer | Update or delete custom model catalog entries |
| **Estimator** | `GET /api/v1/estimate/status` | Admin Bearer | AISimulate provider mode, availability, concurrency, and timeout |
| | `POST /api/v1/estimate/support`, `replay`, `recommend` | Admin Bearer | Support check, topology replay, and joint SLA recommendation |
| | `GET /api/v1/estimate/runs`, `GET /api/v1/estimate/runs/{id}` | Admin Bearer | Persisted estimate run history |
| **Evaluations** | `GET /api/v1/traces` | Admin Bearer | 4 built-in deterministic workload traces |
| | `POST / GET /api/v1/simulations`, `GET / DELETE /api/v1/simulations/{id}` | Admin Bearer | Start, list, inspect, or delete AIPerf simulations |
| | `POST /api/v1/simulations/{id}/stop` | Admin Bearer | Stop an active simulation run |
| | `GET /api/v1/simulations/{id}/telemetry/live`, `telemetry/post` | Admin Bearer | Live and post-run Prometheus/DCGM telemetry with clock-skew check |
| | `GET /api/v1/simulations/{id}/forensics` | Admin Bearer | Deterministic zero-LLM forensics report |
| | `GET /api/v1/simulations/{id}/report.html` | Admin Bearer | Self-contained offline HTML report (strict CSP) |
| | `POST /api/v1/evaluations/compare` | Admin Bearer | Whole-graph 1–20 run comparison and SLO knee analysis |
| **Telemetry** | `GET /api/v1/telemetry/overview` | Admin Bearer | Fleet KPIs, monitoring stack discovery, and Prometheus probe |
| **MCP** | `POST /api/mcp` | Admin Bearer / `gv-tok-*` | Stateless Streamable HTTP MCP endpoint ([`docs/mcp.md`](mcp.md)) |

## Built-In MCP Server (30 Tools / 4 Profiles)

GPUVortex exposes **30 stateless MCP tools** in-process over both Streamable HTTP (`POST /api/mcp`) and local stdio (`gpuvortex mcp`):

- `core` (default): **16 tools** (incl. `cluster_readiness_probe`, `deployment_plan_list`, `deployment_plan_get`)
- `storage` (opt-in): **6 tools** (incl. `catalog_model_list`)
- `estimate` (opt-in): **3 tools** (`estimate_support`, `estimate_replay`, `estimate_recommend` with `joint_search` and `validate_adaptations`)
- `simulation` (opt-in): **5 tools** (`trace_list`, `simulation_start`, `simulation_get`, `simulation_stop`, `evaluation_compare`)

See [`docs/mcp.md`](mcp.md) for the complete tool matrix, annotations, security guardrails, and client configurations.

## Packaging, Helm Chart & CI/CD

- **Helm v3 chart (`charts/gpuvortex/`)**: Renders `ServiceAccount`, `ClusterRole`, `ClusterRoleBinding`, `Secret` (skipped when `auth.existingSecret` is set), `PersistentVolumeClaim`, `Deployment` (`Recreate` strategy for `ReadWriteOnce`, optional `aisimulate-bridge` loopback sidecar on `127.0.0.1:8090`), and `Service`. Image tags default to `v<Chart.AppVersion>` (`v0.3.0`). See [`charts/gpuvortex/README.md`](../charts/gpuvortex/README.md).
- **Raw Kubernetes manifests (`deploy/k8s/`)**: 6 standalone manifests (`00-namespace.yaml`–`04-service.yaml` plus optional strategic-merge patch `05-aisimulate-sidecar.yaml`).
- **CI (`.github/workflows/ci.yml`)**: 7 jobs on every pull request and push to `main`:
  - `go-test` (`make vet` + `go test -race -count=1 ./...`)
  - `bridge-test` matrix (Python `3.11`, `3.12`, `3.13`)
  - `web-e2e` (typecheck, Vite build, Playwright Chromium E2E)
  - `release-size-and-hygiene` (`go mod tidy` diff check, 3-platform static binary `< 50 MiB` budget, `check-mcp-stdio`)
  - `helm-lint` (`helm lint charts/gpuvortex --strict` + default and full-feature template validation)
- **Container release workflow (`.github/workflows/release-images.yml`)**: Builds and pushes multi-arch (`linux/amd64`, `linux/arm64`) images for `ghcr.io/gpuvortex/gpuvortex` and `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge` on `v*` git tags or manual `workflow_dispatch`. The `:v0.3.0` GHCR image tags are published when the `v0.3.0` git tag is pushed (with organization owners confirming **Public** visibility in GitHub Packages).

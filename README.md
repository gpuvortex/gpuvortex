<div align="center">

<a href="https://gpuvortex.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
    <img src="docs/assets/logo-light.svg" alt="GPUVortex" width="258" />
  </picture>
</a>

**Kubernetes-Native Go Control Plane for Distributed NVIDIA Dynamo Inference**

[English](README.md) | [简体中文](README_CN.md) · [Website](https://gpuvortex.ai) · [Documentation](https://gpuvortex.ai/docs/) · [MCP Guide](docs/mcp.md) · [Enterprise](https://gpuvortex.ai/enterprise/)

[![Release v0.2.0](https://img.shields.io/badge/Release-v0.2.0-593582.svg)](https://github.com/gpuvortex/gpuvortex/releases/tag/v0.2.0)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-593582.svg)](LICENSE)
[![Go 1.23](https://img.shields.io/badge/Go-1.23-00ADD8.svg)](go.mod)
[![React 19](https://img.shields.io/badge/UI-React_19_+_Signal_UI-1E8E8E.svg)](docs/design/signal-ui.md)
[![MCP Server](https://img.shields.io/badge/MCP-26_tools_/_4_profiles-176448.svg)](docs/mcp.md)

</div>

---

**GPUVortex** is a clean-slate, admin-only Kubernetes control plane built in **Go 1.23** (`net/http`) and **React 19 + TypeScript** (`web/`) for operating **NVIDIA Dynamo** (`nvidia.com/v1beta1` `DynamoGraphDeployment`) inference workloads.

Instead of bundling heavy multi-tenant SaaS layers, Python daemons, or external wrapper CLIs, GPUVortex compiles into a **single static Go binary** (`~46–48 MiB` / `48.4–49.8 MB`, `< 50 MB` with full `k8s.io/client-go`, pure-Go SQLite schema v7, deterministic forensics, and a built-in stateless MCP server) paired with the light-first **Signal UI** operator console — covering cluster discovery and preflight, **AISimulate `0.13.0`** performance estimation, **vLLM / SGLang / TensorRT-LLM** P/D disaggregated orchestration, **AIPerf `0.14.0`** evaluations and SLO knee analysis, and real `batch/v1` model-cache Jobs.

| Signal UI — Light Mode (`#F7F7F2`) · Telemetry Overview | Signal UI — Dark Mode (`#16151A`) · Clusters & Node Diagnostics |
| :---: | :---: |
| ![GPUVortex Signal UI Light Mode — Telemetry Overview](docs/assets/console-light.png) | ![GPUVortex Signal UI Dark Mode — Clusters & Node Diagnostics](docs/assets/console-dark.png) |

| Signal UI — Estimator · AISimulate Topology Recommendations | Signal UI — Evaluations · Post-Run Forensics & Latency Breakdown |
| :---: | :---: |
| ![GPUVortex Signal UI — AISimulate Estimator Topology Recommendations](docs/assets/estimator-light.png) | ![GPUVortex Signal UI — Evaluations Post-Run Analysis Workspace](docs/assets/evaluations-light.png) |

---

## Table of Contents

- [Key Capabilities (`v0.2.0`)](#key-capabilities-v020)
- [Scope & Honest Boundaries](#scope--honest-boundaries)
- [Architecture & Domain Boundaries](#architecture--domain-boundaries)
- [Supported Topologies & Runtime Images](#supported-topologies--runtime-images)
- [Quickstart (`v0.2.0`)](#quickstart-v020)
- [Built-In MCP Server](#built-in-mcp-server)
- [Deployment Options (Dev / Docker / Compose / Kubernetes)](#deployment-options-dev--docker--compose--kubernetes)
- [Configuration Reference (`GPUVORTEX_*` & CLI Flags)](#configuration-reference-gpuvortex_-cli-flags)
- [REST API Reference](#rest-api-reference)
- [Signal UI Design System](#signal-ui-design-system)
- [Testing & Verification](#testing--verification)
- [Repository Layout](#repository-layout)
- [Roadmap, Enterprise & License](#roadmap-enterprise--license)

---

## Key Capabilities (`v0.2.0`)

- **Production Kubernetes & Per-Role Dynamo Orchestration (PR `#1`–`#5`)**
  - **Node Preflight & Safe Tolerations**: Inspects node pressure, static vs condition taints, and `RuntimeClass` availability with graceful `403` RBAC degradation; automatically injects safe static taint tolerations.
  - **Independent P/D Roles, Capacity Gate & Frozen Plans**: Configures `roles.worker` or independent `roles.prefill` / `roles.decode` (replicas, TP, PP, DP, EP, `maxModelLen`, `gpuMemoryUtilization`, `engineArgs`), validates VRAM/KV capacity server-side, enforces duplicate-name locking and an evaluation autoscaling gate (default off), and supports 30-minute frozen plans (`planId` / `planDigest`).
  - **Runtime Config Diff Patching & Redacted Diagnostics**: Previews unified JSON diffs (`dry_run: true` by default) before live patching while preserving protected `valueFrom` Secret env keys (`HF_TOKEN`); surfaces categorized Pod/Event/Log diagnostics with automatic credential redaction (`internal/redact`).
  - **Real Model-Cache `batch/v1` Jobs & Reconciliation**: Launches download/delete Jobs in `gpuvortex-storage` with shared-source reference counting, path traversal/symlink checks, and volume scan reconciliation (`nfs` self-heals `failed` → `ready`; `local-disk` enforces strict per-node consistency and never self-heals).
  - **Lease Namespace Pool, Orphan Protection & Live Monitoring**: Supports `dynamic` (`gpuvortex-run-*`) or Kubernetes `Lease`-pooled namespaces (`gpuvortex-run-pool-*`), protects active deployments and `gpuvortex-storage` during orphan inspection/cleanup, handles timeout-bounded async deletion (`202 deleting`), and probes real monitoring stack Services/Deployments (`prometheus`, `dcgm-exporter`, `grafana`) plus optional Prometheus PromQL reachability.
- **AISimulate `0.13.0` Estimator Workspace (PR `#8`, `#11`, `#13`)**
  - Decoupled Python standard-library bridge (`services/aisimulate-bridge/`, Python `>=3.10,<3.14`, `aisimulate==0.13.0`) supporting `http` sidecar (`127.0.0.1:8090`), `subprocess` (`--stdio`), and local `stub` modes.
  - Signal UI Estimator supports Support Check, Fixed Replay (strictly gating CPU KV offload to `vllm` + prefix caching), Topology Recommend, persisted SQLite run history, and one-click **Apply to Dynamo Deploy** handoff.
  - **Zero Heuristic Fallback**: When an external AISimulate transport is unconfigured or unreachable, returns explicit `503 estimate_provider_unavailable` (MCP `unavailable`) rather than fabricated numbers.
- **AIPerf `0.14.0` Evaluations & Deterministic Forensics (PR `#7`, `#10`, `#12`, `#14`)**
  - Launches ephemeral in-cluster AIPerf `0.14.0` runner Pods (`incluster` mode) or deterministic `stub` runs across 4 built-in traces (`chat-short-1k`, `rag-shared-prefix-4k`, `code-gen-8k`, `long-context-16k`), rejecting autoscaling-enabled deployments (`422 autoscaling_disabled_for_evaluation`).
  - Collects live and post-run Prometheus/DCGM telemetry with clock-skew guards, per-role hardware attribution, and DRA `ResourceClaim`/`ResourceSlice` status.
  - Pure-Go zero-LLM forensics engine computes a 4-phase latency breakdown (queue, prefill, KV transfer, decode) and ranks 8 deterministic bottleneck categories while enforcing strict whole-graph non-additive latency percentiles.
  - Compares 1–20 runs for SLO knee boundaries and goodput, and exports self-contained offline HTML reports locked down with a strict Content Security Policy (`default-src 'none'; style-src 'unsafe-inline'; img-src data:;`).
- **Built-In Pure-Go Stateless MCP Server (PR `#6`, `#9`, `#15`)**
  - Exposes **26 tools across 4 profiles** over both Streamable HTTP (`POST /api/mcp`) and local stdio (`gpuvortex mcp`), authenticated via admin session tokens or revocable SHA-256-hashed `gv-tok-*` API tokens.
  - Enforces 7 layers of security guardrails (profile gating, local-disk path allowlist, exact CORS origin allowlist, plaintext secret rejection, output redaction, `untrustedText` fencing, and domain safety gates). See [`docs/mcp.md`](docs/mcp.md).
- **Zero-GPU Local Development & Full-Stack E2E**
  - Ships with deterministic `StubClient`, stub AISimulate, and stub AIPerf runners plus 235 Go unit/integration tests, 6 Python bridge tests, and 7 Playwright Chromium E2E tests (`make test-e2e`).

---

## Scope & Honest Boundaries

| Area | `v0.2.0` Reality |
| --- | --- |
| **Auth model** | Single-admin control plane (24h HMAC-SHA256 session tokens + revocable SHA-256-hashed `gv-tok-*` API tokens managed by interactive sessions only). No multi-tenant RBAC, OIDC, or SSO. |
| **Persistence & HA** | `MemoryStore` (default) or pure-Go `SQLiteStore` (`modernc.org/sqlite`, WAL mode, `MaxOpenConns(1)`, **schema v7**). Single-node control plane only (`replicas: 1`, `Recreate`, `ReadWriteOnce` PVC). No PostgreSQL (`pgx`) or multi-replica HA yet. |
| **Cross-namespace storage** | `gpuvortex-storage` hosts volumes and `batch/v1` model-cache Jobs. When `modelCacheVolumeId` is set, `RenderDynamoGraph` sets `HF_HOME`, records `gpuvortex.ai/model-cache-volume` / `gpuvortex.ai/model-cache-namespace: gpuvortex-storage`, mounts `hostPath` (`DirectoryOrCreate`) for `local-disk`, and renders `persistentVolumeClaim: { claimName: <vol.Name>, readOnly: true }` in the worker PodSpec inside `gpuvortex-run-*` for `pvc`/`nfs`. `KubeClient.ApplyManifest` does **not** automatically mirror/create PVCs in `gpuvortex-run-*`; because Kubernetes PVCs are namespace-scoped, operators using `pvc`/`nfs` mounts must ensure a matching PVC exists in the workload namespace (or use `local-disk`). |
| **AISimulate (`0.13.0`)** | Requires Python `>=3.10,<3.14` and `aisimulate==0.13.0` via `services/aisimulate-bridge/` (`http` or `subprocess` mode). Returns `unavailable` (zero heuristic fallback) if unconfigured/unreachable; defaults to `stub` mode for local evaluation. |
| **AIPerf (`0.14.0`)** | `incluster` mode runs `nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0` Pods against a live cluster deployment; per-role hardware/DCGM telemetry and clock-skew detection require `GPUVORTEX_PROMETHEUS_URL` pointing to Prometheus + DCGM. Defaults to `stub` mode locally. |
| **Packaging** | Ships 6 raw Kubernetes manifests under `deploy/k8s/` (including optional `05-aisimulate-sidecar.yaml`) plus the multi-arch (`linux/amd64`, `linux/arm64`) GHCR release workflow (`.github/workflows/release-images.yml`) for `ghcr.io/gpuvortex/gpuvortex` and `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge`. Images are published from `v*` tags or manual `workflow_dispatch` runs (first publish occurs on the next tagged release or manual dispatch, with GHCR package visibility set to **Public**). **No Helm chart** is published yet. |
| **UI embedding** | The standalone Go binary does **not** embed `web/dist` (only the offline report HTML template uses `//go:embed`). Pair release binaries with `gpuvortex-v0.2.0-web-dist.tar.gz` + `GPUVORTEX_STATIC_DIR=web/dist`, or use the multi-stage `Dockerfile` (pre-bundled at `/srv/web`). |

---

## Architecture & Domain Boundaries

```mermaid
flowchart LR
    UI["Signal UI Console\n(React 19 + Tailwind v4)"] -->|REST JSON + Bearer Token| API["Go Control Plane (:8080)\ncmd/gpuvortex + internal/server"]
    AGENT["MCP Clients\n(Claude Code / Codex / Cursor / opencode)"] -->|POST /api/mcp\n(gv-tok-* / Session)| MCP["internal/mcp\n26 tools · 4 profiles"]
    AGENT -->|stdio: gpuvortex mcp| MCP
    API --> MCP
    API --> AUTH["internal/auth\nHMAC Sessions + gv-tok-*"]
    API --> CLS["internal/cluster\nInventory, Nodes & Preflight"]
    API --> DEP["internal/deployment\nP/D Roles, Plans, Diff & Diagnose"]
    API --> STG["internal/storage\nbatch/v1 Cache Jobs & Scan"]
    API --> EST["internal/estimate\nAISimulate 0.13.0 Contract"]
    API --> SIM["internal/simulation & evaluation\nAIPerf 0.14.0, Forensics & SLO"]
    API --> TEL["internal/telemetry\nFleet, Monitoring & Prometheus/DCGM"]
    EST -->|HTTP sidecar / stdio| BRIDGE["services/aisimulate-bridge\nPython stdlib + aisimulate==0.13.0"]
    CLS & DEP & STG & EST & SIM & AUTH --> STORE["internal/store\nMemoryStore / SQLiteStore v7"]
    CLS & DEP & STG & SIM & TEL --> K8S["internal/k8s\nStubClient / KubeClient + Lease Pool"]
    K8S -->|gpuvortex-run-* & gpuvortex-storage| CLUSTER["Kubernetes + NVIDIA Dynamo"]
```

### Go Package Map

| Package | Responsibility |
| --- | --- |
| `cmd/gpuvortex` | HTTP server and `gpuvortex mcp` stdio entrypoints, structured `slog` logging, graceful shutdown |
| `internal/config` | Loads `GPUVORTEX_*` environment variables and CLI flags with validation |
| `internal/auth` | Single-admin HMAC-SHA256 session tokens and revocable SHA-256-hashed `gv-tok-*` API tokens |
| `internal/cluster` | Cluster registration, GPU discovery, node diagnostics, RBAC `403` degradation, placement probe |
| `internal/deployment` | Per-role P/D `DynamoGraphDeployment` renderer, capacity estimator, 30m frozen plans, runtime-config diff patch, diagnostics, orphan cleanup |
| `internal/storage` | `gpuvortex-storage` volumes, `batch/v1` model-cache Jobs, shared-source ref counting, volume scan reconciliation |
| `internal/estimate` | AISimulate `0.13.0` provider contract (`stub`, `http`, `subprocess`, `unavailable`), concurrency/timeout admission |
| `internal/simulation` | AIPerf `0.14.0` runner orchestration (`stub`/`incluster`), 4 built-in traces, live/post telemetry, pure-Go forensics, offline HTML reports |
| `internal/evaluation` | Whole-graph 1–20 run comparison, SLO checks, goodput, and knee boundary detection |
| `internal/telemetry` | Fleet KPI counts, monitoring stack discovery, Prometheus PromQL client, DRA attribution |
| `internal/mcp` | Stateless MCP JSON-RPC 2.0 server, 26 tools across 4 profiles, HTTP/stdio transports, safety guardrails |
| `internal/redact` | Idempotent secret redaction for logs, events, errors, and MCP tool outputs |
| `internal/k8s` | `ClusterClient` interface (`StubClient` & live `client-go` `KubeClient`), Lease namespace pool, artifact tar extraction |
| `internal/store` | `Store` persistence interface with `MemoryStore` and pure-Go `SQLiteStore` (`modernc.org/sqlite`, schema v7) |
| `internal/httpx` | Minimal JSON decode/response and error-envelope helpers |
| `internal/server` | `http.NewServeMux()` composition root, exact-origin CORS middleware, `/api/mcp`, optional SPA static hosting |

### Namespace & Secret Conventions

| Resource | Convention | Purpose |
| --- | --- | --- |
| Dynamic workload namespaces | `gpuvortex-run-<slug>` | Isolated per-deployment namespace (max 63 DNS chars); reclaimed on delete |
| Pooled workload namespaces | `gpuvortex-run-pool-*` | Reusable namespaces claimed via Kubernetes `coordination.k8s.io/v1` `Lease` |
| Storage & weight cache | `gpuvortex-storage` | Dedicated domain for storage volume records, PVCs, and `batch/v1` download/delete Jobs |
| Model pull credentials | `gpuvortex-hf-token` | Optional Kubernetes Secret (`key: HF_TOKEN`) referenced via `valueFrom` in worker pods and cache Jobs |
| Managed labels | `app.kubernetes.io/managed-by: gpuvortex` | Paired with `gpuvortex.ai/preset`, `gpuvortex.ai/engine`, and optional `gpuvortex.ai/autoscaling` |
| Service endpoint | `http://dynamo-frontend.<ns>.svc.cluster.local:8000` | In-cluster HTTP endpoint exposed by the Dynamo Frontend component |

---

## Supported Topologies & Runtime Images

### Serving Presets (`internal/deployment/render.go`)

| Preset | Components Rendered | Router Behavior | Ideal For |
| --- | --- | --- | --- |
| `dynamo-agg` | `Frontend` + `worker` (replicas × TP×PP×DP) | Standard frontend | 8B–32B models, simple single/few-node deployments |
| `dynamo-kv-router` | `Frontend` + `worker` (replicas × TP×PP×DP) | Sets `DYN_ROUTER_MODE=kv` | Multi-turn agents, RAG, shared system prefixes |
| `dynamo-disagg` | `Frontend` + `prefill` + `decode` (independent roles) | Disaggregated prefill/decode | Long-context 70B+ serving requiring strict TTFT & ITL SLOs |

### Container Runtime Images

| Component / Engine | Default Image |
| --- | --- |
| Frontend (`frontend`) | `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:0.3.2` |
| `vllm` | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2` |
| `sglang` | `nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2` |
| `trtllm` | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2` |
| AIPerf Runner (`--aiperf-image`) | `nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0` |

---

## Quickstart (`v0.2.0`)

### Option A: One-Line Docker Run (GHCR Multi-Arch — Signal UI Included)

```bash
docker run -d --name gpuvortex -p 8080:8080 -v gpuvortex-data:/var/lib/gpuvortex -e GPUVORTEX_ADMIN_PASSWORD='<strong-password>' -e GPUVORTEX_SQLITE_PATH=/var/lib/gpuvortex/gpuvortex.db ghcr.io/gpuvortex/gpuvortex:latest
```

This image pre-bundles `web/dist` at `/srv/web` (`ENV GPUVORTEX_STATIC_DIR=/srv/web`), persists pure-Go SQLite state in the `gpuvortex-data` volume (setting `GPUVORTEX_SQLITE_PATH` auto-enables `sqlite` mode per [`internal/config/config.go`](internal/config/config.go)), and defaults to local `--k8s-mode=stub`. Optionally add `-e GPUVORTEX_SESSION_SECRET="$(openssl rand -hex 32)"` to keep login tokens valid across container restarts.

- **Pinned tags & optional sidecar**: Pin production deployments with `:vX.Y.Z` (e.g. `ghcr.io/gpuvortex/gpuvortex:v0.2.0`). The optional AISimulate `0.13.0` sidecar image is `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:latest` (or `:vX.Y.Z`), serving `127.0.0.1:8090` when enabled with `GPUVORTEX_AISIMULATE_MODE=http` and `GPUVORTEX_AISIMULATE_URL=http://127.0.0.1:8090`.
- **Release status**: Multi-arch (`linux/amd64`, `linux/arm64`) images are built and published by [`.github/workflows/release-images.yml`](.github/workflows/release-images.yml) on `v*` git tags or manual `workflow_dispatch` runs — the first public publish occurs on the next tagged release or manual dispatch (and GHCR package visibility must be set to **Public** in GitHub Packages settings). You can always build locally from [`Dockerfile`](Dockerfile): `docker build -t gpuvortex:v0.2.0 .`.
- **Restricted networks / mainland China**: If `ghcr.io` is slow or unreachable, configure your own Docker daemon proxy (`HTTP_PROXY`/`HTTPS_PROXY`) or `registry-mirrors`, pull once on a connected host and re-tag/push into your internal Harbor/private registry, or use the prebuilt GitHub Releases static binary + `web-dist` bundle below (Option B).

### Option B: Download Prebuilt `v0.2.0` Static Binary + Signal UI Bundle (`< 50 MB`)

Prebuilt `CGO_ENABLED=0` static binaries (`~46–48 MiB` / `48.4–49.8 MB`, `< 50 MB`) for `linux/amd64`, `linux/arm64`, and `darwin/arm64`, plus `gpuvortex-v0.2.0-web-dist.tar.gz` (`~129 KB`) and `SHA256SUMS`, are published on the [`v0.2.0` Release](https://github.com/gpuvortex/gpuvortex/releases/tag/v0.2.0):

```bash
# Example for linux/amd64 (replace with linux-arm64 or darwin-arm64 as needed)
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.2.0/gpuvortex-v0.2.0-linux-amd64
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.2.0/gpuvortex-v0.2.0-web-dist.tar.gz
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.2.0/SHA256SUMS

# Verify checksums (use shasum -a 256 -c SHA256SUMS on macOS)
grep -E 'linux-amd64|web-dist' SHA256SUMS | sha256sum -c -

chmod +x gpuvortex-v0.2.0-linux-amd64
tar -xzf gpuvortex-v0.2.0-web-dist.tar.gz

# Start with Signal UI + default local stub backends (no GPU, Go, or Node required)
GPUVORTEX_ADMIN_PASSWORD=admin GPUVORTEX_STATIC_DIR=web/dist \
  ./gpuvortex-v0.2.0-linux-amd64 --k8s-mode=stub
```

> **Note:** Running the binary without `GPUVORTEX_STATIC_DIR` (or `--static-dir`) exposes the headless REST API (`/api/v1/*`) and MCP endpoint (`POST /api/mcp`) only.

### Option C: Build from Source (`Go 1.23+` & `Node.js 20+`)

```bash
git clone https://github.com/gpuvortex/gpuvortex.git
cd gpuvortex

npm --prefix web ci
make build

GPUVORTEX_ADMIN_PASSWORD=admin GPUVORTEX_STATIC_DIR=web/dist ./bin/gpuvortex --k8s-mode=stub
```

Open **`http://localhost:8080/`** and sign in with `admin` / your `GPUVORTEX_ADMIN_PASSWORD` (defaults to `admin` if unset). Verify health:

```bash
curl -s http://localhost:8080/api/v1/health
# {"product":"gpuvortex","status":"ok"}
```

---

## Built-In MCP Server

GPUVortex embeds a stateless, in-process **Model Context Protocol (MCP)** server with **26 tools across 4 profiles** (`core` default: 13 tools, `storage`: 5, `estimate`: 3, `simulation`: 5) and protocol negotiation for `2025-06-18`, `2025-03-26` (default), and `2024-11-05`.

**Local stdio quickstart** (logs strictly on `stderr`; clean JSON-RPC 2.0 on `stdout`):

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation \
  ./gpuvortex-v0.2.0-linux-amd64 mcp --k8s-mode=stub --store-mode=sqlite --sqlite-path=./gpuvortex.db
```

**Streamable HTTP quickstart** (`POST /api/mcp`):

```bash
# 1. Mint a revocable gv-tok-* token using an interactive admin session token
SESSION_TOKEN=$(curl -fsS -X POST http://127.0.0.1:8080/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"admin"}' | jq -r '.token')
API_TOKEN=$(curl -fsS -X POST http://127.0.0.1:8080/api/v1/auth/tokens \
  -H "Authorization: Bearer ${SESSION_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"name":"mcp-operator","expiresInDays":30}' | jq -r '.token')

# 2. Call server_info over Streamable HTTP
curl -fsS -X POST http://127.0.0.1:8080/api/mcp \
  -H "Authorization: Bearer ${API_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"server_info","arguments":{}}}'
```

Full tool matrix, 7-layer security controls, and ready-to-copy client configs for **Claude Code**, **Codex CLI**, **Cursor**, **opencode**, and **MCP Inspector** are documented in [`docs/mcp.md`](docs/mcp.md).

---

## Deployment Options (Dev / Docker / Compose / Kubernetes)

### 1. Local Hot-Reload Development

`web/vite.config.ts` proxies `/api` to `http://localhost:8080`:

```bash
# Terminal 1: Go control plane (:8080)
GPUVORTEX_ADMIN_PASSWORD=admin make dev-api

# Terminal 2: Vite React console (:5173)
make dev-web
```

### 2. Multi-Stage Docker Image (`Dockerfile` & GHCR)

Use the published multi-arch GHCR image (`ghcr.io/gpuvortex/gpuvortex:latest` or pinned `:vX.Y.Z`, plus optional `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:vX.Y.Z` once released via `.github/workflows/release-images.yml`), or build locally from [`Dockerfile`](Dockerfile):

```bash
# Option 1: Run from GHCR (available after the next v* tag or manual release dispatch)
docker run --rm -p 8080:8080 \
  -e GPUVORTEX_ADMIN_PASSWORD="change-me" \
  -e GPUVORTEX_SESSION_SECRET="$(openssl rand -hex 32)" \
  -e GPUVORTEX_STORE_MODE=sqlite \
  -e GPUVORTEX_SQLITE_PATH=/var/lib/gpuvortex/gpuvortex.db \
  -v gpuvortex-data:/var/lib/gpuvortex \
  ghcr.io/gpuvortex/gpuvortex:latest

# Option 2: Build locally from source
docker build -t gpuvortex:v0.2.0 .
```

### 3. Docker Compose (`docker-compose.yaml`)

Runs GPUVortex (`:8080`) with durable **SQLite** state persisted in the `gpuvortex-data` volume (`/var/lib/gpuvortex/gpuvortex.db`):

```bash
export GPUVORTEX_ADMIN_PASSWORD="strong-operator-password"
docker compose up -d --build
```

### 4. Kubernetes (`deploy/k8s/`)

Applies raw manifests into `gpuvortex-system` and `gpuvortex-storage` with scoped RBAC (`ServiceAccount`, `ClusterRole`, `ClusterRoleBinding`), a `1Gi` `ReadWriteOnce` PVC (`gpuvortex-state`) for SQLite, `GPUVORTEX_K8S_MODE=kube`, and `/api/v1/health` probes. No Helm chart exists yet. `03-deployment.yaml` and `05-aisimulate-sidecar.yaml` reference `ghcr.io/gpuvortex/gpuvortex:v0.2.0` and `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:v0.2.0`; once published via `.github/workflows/release-images.yml` (next `v*` tag or manual dispatch with Public GHCR visibility), clusters can pull directly, or you can mirror/build into your internal registry and adjust `image:`:

```bash
kubectl apply -f deploy/k8s/00-namespace.yaml
kubectl -n gpuvortex-system create secret generic gpuvortex-admin \
  --from-literal=password='replace-with-strong-password' \
  --from-literal=session-secret="$(openssl rand -hex 32)"
kubectl apply -f deploy/k8s/01-rbac.yaml -f deploy/k8s/02-pvc.yaml -f deploy/k8s/03-deployment.yaml -f deploy/k8s/04-service.yaml

# Optional: attach the AISimulate 0.13.0 loopback sidecar (127.0.0.1:8090)
kubectl patch deployment gpuvortex -n gpuvortex-system \
  --patch-file deploy/k8s/05-aisimulate-sidecar.yaml
```

> **Cross-namespace PVC note:** `deploy/k8s/` manages PVCs and model-cache Jobs in `gpuvortex-storage`. `RenderDynamoGraph` renders a `persistentVolumeClaim` reference in `gpuvortex-run-*` worker specs for `pvc`/`nfs` volumes, but does not automatically mirror PVCs across namespaces. Provision a matching PVC in the workload namespace or use `local-disk` when running live inference workloads against cached weights.

---

## Configuration Reference (`GPUVORTEX_*` & CLI Flags)

Defined in [`internal/config/config.go`](internal/config/config.go). CLI flags override environment variables:

| Environment Variable | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `GPUVORTEX_ADDR` | `--addr` | `:8080` | HTTP listen address and port |
| `GPUVORTEX_ADMIN_USERNAME` | `--admin-username` | `admin` | Administrator username for `POST /api/v1/auth/login` |
| `GPUVORTEX_ADMIN_PASSWORD` | `--admin-password` | `admin` | Administrator password (warns if default is used) |
| `GPUVORTEX_SESSION_SECRET` | *(env only)* | Random 32-byte hex | HMAC key for 24h bearer session tokens |
| `GPUVORTEX_K8S_MODE` | `--k8s-mode` | `stub` | Kubernetes client mode: `stub` or `kube` (`client-go`) |
| `GPUVORTEX_KUBECONFIG` / `KUBECONFIG` | `--kubeconfig` | *(empty)* | Default kubeconfig path for `kube` mode |
| `GPUVORTEX_STORE_MODE` | `--store-mode` | `memory` | Persistence backend: `memory` or `sqlite` (auto-enabled if `GPUVORTEX_SQLITE_PATH` is set) |
| `GPUVORTEX_SQLITE_PATH` | `--sqlite-path` | `gpuvortex.db` *(sqlite)* | Pure-Go SQLite database file path (`CGO_ENABLED=0`, schema v7) |
| `GPUVORTEX_NAMESPACE_PREFIX` | `--namespace-prefix` | `gpuvortex-run-` | Prefix for dynamic workload namespaces |
| `GPUVORTEX_NAMESPACE_POOL_MODE` | `--namespace-pool-mode` | `dynamic` | Namespace allocation mode: `dynamic` or `pool` (`Lease`-backed) |
| `GPUVORTEX_NAMESPACE_POOL_PREFIX` | `--namespace-pool-prefix` | `gpuvortex-run-pool-` | Prefix for pre-provisioned pooled namespaces |
| `GPUVORTEX_INSTANCE_ID` | `--instance-id` | Hostname / `gpuvortex-local` | Control-plane instance identifier for namespace `Lease` ownership |
| `GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS` | `--delete-sync-timeout-seconds` | `45` | Synchronous wait window before `DELETE` returns `202 deleting` |
| `GPUVORTEX_STORAGE_NAMESPACE` | `--storage-namespace` | `gpuvortex-storage` | Namespace for storage volumes, PVCs, and model-cache Jobs |
| `GPUVORTEX_PROMETHEUS_URL` | `--prometheus-url` | *(empty)* | Optional Prometheus base URL for live telemetry, DCGM & clock-skew checks |
| `GPUVORTEX_STATIC_DIR` | `--static-dir` | *(empty)* | Directory containing built Signal UI assets (e.g. `web/dist` or `/srv/web`) |
| `GPUVORTEX_AISIMULATE_MODE` | `--aisimulate-mode` | `stub` | AISimulate provider mode: `stub`, `http`, or `subprocess` |
| `GPUVORTEX_AISIMULATE_URL` | `--aisimulate-url` | *(empty)* | AISimulate HTTP bridge base URL (e.g. `http://127.0.0.1:8090`) |
| `GPUVORTEX_AISIMULATE_TOKEN` | `--aisimulate-token` | *(empty)* | Optional Bearer token for AISimulate HTTP bridge auth |
| `GPUVORTEX_AISIMULATE_BIN` | `--aisimulate-bin` | *(empty)* | AISimulate subprocess executable path |
| `GPUVORTEX_AISIMULATE_MAX_CONCURRENCY` | `--aisimulate-max-concurrency` | `2` | Maximum concurrent AISimulate executions |
| `GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS` | `--aisimulate-timeout-seconds` | `120` | Hard deadline in seconds for AISimulate calls (min `5`) |
| `GPUVORTEX_SIMULATION_MODE` | `--simulation-mode` | `stub` | Evaluation runner mode: `stub` or `incluster` |
| `GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS` | `--simulation-startup-timeout-seconds` | `600` | Wait timeout for AIPerf runner container to enter `Running` (min `5`) |
| `GPUVORTEX_AIPERF_IMAGE` | `--aiperf-image` | `nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0` | AIPerf container image for `incluster` runs |
| `GPUVORTEX_SIMULATION_DATA_DIR` | `--simulation-data-dir` | `./data/simulations` | Restricted local directory for copied AIPerf artifacts |
| `GPUVORTEX_MCP_PROFILES` | `--mcp-profiles` | `core` | Comma-separated MCP profiles: `core`, `storage`, `estimate`, `simulation` |
| `GPUVORTEX_MCP_STORAGE_PATH_PREFIXES` | `--mcp-storage-path-prefixes` | *(empty)* | Comma-separated absolute path prefixes allowed for `local-disk` creation via MCP |
| `GPUVORTEX_CORS_ORIGINS` | `--cors-origins` | *(empty)* | Comma-separated exact `http://`/`https://` origins (wildcard `*` rejected) |

---

## REST API Reference

Routes registered in [`internal/server/router.go`](internal/server/router.go):

| Domain | Method & Path | Auth | Description |
| --- | --- | --- | --- |
| **System** | `GET /api/v1/health` | Public | Liveness/readiness check (`{"status":"ok","product":"gpuvortex"}`) |
| **Auth** | `POST /api/v1/auth/login` | Public | Exchange admin credentials for a 24h HMAC bearer token |
| | `GET /api/v1/auth/session` | Admin Bearer | Inspect current authenticated session or API token |
| | `GET / POST /api/v1/auth/tokens`, `DELETE /api/v1/auth/tokens/{id}` | Session Only | List, mint, or revoke `gv-tok-*` admin API tokens |
| **Clusters** | `GET / POST /api/v1/clusters`, `GET / DELETE /api/v1/clusters/{id}` | Admin Bearer | Register, list, inspect, or delete Kubernetes clusters |
| | `GET /api/v1/clusters/{id}/dynamo` | Admin Bearer | Probe NVIDIA Dynamo platform readiness (`dynamo-system`, Grove, Kai) |
| | `GET /api/v1/clusters/{id}/nodes` | Admin Bearer | Node diagnostics, pressure, static vs condition taints, `RuntimeClass`, RBAC degradation |
| | `POST /api/v1/clusters/{id}/placement-probe` | Admin Bearer | Tri-state placement preflight (`fits_now`, `auto_tolerations`) |
| **Deployments** | `POST /api/v1/capacity/estimate` | Admin Bearer | Server-side per-role VRAM/KV capacity estimator |
| | `GET / POST /api/v1/deployments`, `DELETE /api/v1/deployments/{id}` | Admin Bearer | List, create (with capacity/preflight/plan gates), or async-delete deployments |
| | `POST /api/v1/deployments/preview`, `POST /api/v1/deployments/plan` | Admin Bearer | Preview rendered manifest or persist a 30m frozen plan (`planId`/`planDigest`) |
| | `GET /api/v1/deployments/orphans`, `POST /api/v1/deployments/orphans/clean` | Admin Bearer | Inspect and safely clean orphan namespaces |
| | `GET /api/v1/deployments/{id}/status` | Admin Bearer | Read live `DynamoGraphDeployment` phase and readiness |
| | `GET / PATCH /api/v1/deployments/{id}/runtime-config` | Admin Bearer | Inspect or diff/patch runtime config (`dry_run` default, Secret env protection) |
| | `GET /api/v1/deployments/{id}/diagnose`, `GET /api/v1/deployments/{id}/logs` | Admin Bearer | Categorized Pod/Event diagnostics and bounded redacted Pod logs |
| **Storage** | `GET / POST /api/v1/storage/volumes`, `DELETE /api/v1/storage/volumes/{id}` | Admin Bearer | Manage storage volumes in `gpuvortex-storage` |
| | `POST /api/v1/storage/volumes/{id}/scan` | Admin Bearer | Scan volume and reconcile model cache state |
| | `GET / POST /api/v1/storage/models`, `DELETE /api/v1/storage/models/{id}` | Admin Bearer | List, launch `batch/v1` download Job, or safely delete cached models |
| **Estimator** | `GET /api/v1/estimate/status` | Admin Bearer | AISimulate provider mode, availability, concurrency, and timeout |
| | `POST /api/v1/estimate/support`, `replay`, `recommend` | Admin Bearer | Check support, replay concrete topology, or search SLA-meeting topologies |
| | `GET /api/v1/estimate/runs`, `GET /api/v1/estimate/runs/{id}` | Admin Bearer | List and inspect persisted estimate runs |
| **Evaluations** | `GET /api/v1/traces` | Admin Bearer | List 4 built-in workload trace datasets |
| | `POST / GET /api/v1/simulations`, `GET / DELETE /api/v1/simulations/{id}` | Admin Bearer | Start, list, inspect, or delete AIPerf simulation runs |
| | `POST /api/v1/simulations/{id}/stop` | Admin Bearer | Stop an active simulation run |
| | `GET /api/v1/simulations/{id}/telemetry/live`, `telemetry/post` | Admin Bearer | Live and post-run Prometheus/DCGM telemetry with clock-skew check |
| | `GET /api/v1/simulations/{id}/forensics` | Admin Bearer | Pure-Go deterministic latency breakdown & ranked bottleneck findings |
| | `GET /api/v1/simulations/{id}/report.html` | Admin Bearer | Self-contained offline HTML report (strict CSP) |
| | `POST /api/v1/evaluations/compare` | Admin Bearer | Compare 1–20 simulation runs at whole-graph scope with SLO knee analysis |
| **Telemetry** | `GET /api/v1/telemetry/overview` | Admin Bearer | Aggregate fleet KPIs, monitoring stack discovery & Prometheus probe |
| **MCP** | `POST /api/mcp` | Admin Bearer / `gv-tok-*` | Stateless Streamable HTTP MCP JSON-RPC 2.0 endpoint ([`docs/mcp.md`](docs/mcp.md)) |

---

## Signal UI Design System

GPUVortex ships with the **Signal UI** design system ([`docs/design/signal-ui.md`](docs/design/signal-ui.md)):

| Role | Light (Default) | Dark (`html.dark`) |
| --- | --- | --- |
| Canvas / Card Surface | `#F7F7F2` / `#FFFFFF` | `#16151A` / `#201F25` |
| Primary / Muted Text | `#202022` / `#5E5F64` | `#F5F2F7` / `#B2AFBA` |
| Brand Accent / Tint | `#593582` / `#EDE4F8` | `#C8A8F1` / `#392A48` |
| Ready / Progress | `#176448` / `#245A85` | `#92D8B7` / `#A3CCF1` |
| Warning / Danger | `#855100` / `#A12F3F` | `#E8C17F` / `#FFABAE` |

- Light canvas on first visit (`localStorage['gpuvortex-theme']`), instant pre-paint theme restoration without flash.
- Every `StatusBadge` combines semantic color, icon, and explicit capitalized label.
- `tabular-nums` typography for KPIs and system monospace for namespaces, endpoints, and IDs.

---

## Testing & Verification

| Command | What It Verifies |
| --- | --- |
| `make vet` | Runs `go vet ./...` across all Go packages |
| `make test` | Runs Go unit & HTTP integration tests (235 tests across 16 packages) + frontend `tsc --noEmit` |
| `make test-e2e` | Builds `web/dist` and `bin/gpuvortex`, launches an isolated instance on `127.0.0.1:18099`, and runs all 7 Playwright Chromium E2E tests (`web/e2e/control-plane.spec.ts`) covering auth, theme persistence, clusters/node diagnostics, P/D capacity & frozen plans, runtime-config diff & diagnostics drawers, storage jobs & scan, AISimulate estimator & deploy handoff, and AIPerf evaluations, forensics, compare & offline HTML reports |
| `pytest services/aisimulate-bridge/tests/test_bridge.py` | Verifies Python stdlib AISimulate bridge HTTP/stdio contracts, validation, and secret redaction (6 tests) |
| `make build` | Compiles `web/dist` and static `bin/gpuvortex` (`CGO_ENABLED=0`, `< 50 MB`) |
| `make release` | Runs `vet`, `test`, `build`, cross-compiles `linux/amd64`, `linux/arm64`, `darwin/arm64`, writes `dist/SHA256SUMS`, and enforces `MAX_BINARY_MB` (`50`) |

---

## Repository Layout

```text
gpuvortex/
├── .github/workflows/           # ci.yml & multi-arch GHCR release-images.yml
├── cmd/gpuvortex/               # HTTP server + `gpuvortex mcp` stdio entrypoint & tests
├── internal/
│   ├── auth/                    # Single-admin HMAC sessions & revocable gv-tok-* API tokens
│   ├── cluster/                 # Cluster registration, node diagnostics & placement probe
│   ├── config/                  # GPUVORTEX_* env & CLI flag loader
│   ├── deployment/              # P/D DynamoGraphDeployment render, capacity, plans, diff & orphans
│   ├── estimate/                # AISimulate 0.13.0 provider contract & stub/http/subprocess
│   ├── evaluation/              # 1–20 run SLO knee comparison & goodput calculator
│   ├── httpx/                   # HTTP JSON & structured error helpers
│   ├── k8s/                     # ClusterClient, StubClient, client-go KubeClient, Lease pool
│   ├── mcp/                     # Pure-Go stateless MCP server (26 tools, 4 profiles, guardrails)
│   ├── redact/                  # Idempotent secret/credential redaction
│   ├── server/                  # HTTP ServeMux router, CORS, /api/mcp & SPA static handler
│   ├── simulation/              # AIPerf 0.14.0 runner, traces, forensics & embedded HTML report
│   ├── storage/                 # gpuvortex-storage volumes, batch/v1 cache Jobs & scan
│   ├── store/                   # Store interface, MemoryStore & pure-Go SQLiteStore (schema v7)
│   └── telemetry/               # Fleet KPIs, monitoring discovery, Prometheus & DRA
├── services/aisimulate-bridge/  # Isolated Python stdlib bridge (aisimulate==0.13.0) + tests
├── web/
│   ├── public/favicon.svg       # Canonical gpuvortex.ai SVG favicon
│   ├── src/
│   │   ├── api/client.ts        # Typed browser API client
│   │   ├── components/          # Collapsible AdminShell & top app bar
│   │   ├── features/            # Auth, Telemetry, Clusters, Estimator, Deployments, Evaluations, Storage
│   │   ├── styles/index.css     # Tailwind CSS v4 + Signal UI tokens
│   │   └── ui/                  # Signal UI primitives (Button, Badge, Panel, StatCard, VortexMark, ...)
│   └── e2e/control-plane.spec.ts# Full-stack Playwright Chromium E2E suite (7 specs)
├── deploy/k8s/                  # Raw K8s manifests (00-namespace..04-service + 05-aisimulate-sidecar)
├── docs/
│   ├── assets/                  # Logos + console/estimator/evaluations PNG screenshots
│   ├── architecture.md          # Core architecture principles
│   ├── design/signal-ui.md      # Signal UI color, typography & motion specification
│   └── mcp.md                   # Complete MCP server guide, 26 tools & multi-client configs
├── Dockerfile                   # Multi-stage Alpine container image (bundles /srv/web)
├── docker-compose.yaml          # GPUVortex + persistent SQLite local stack
├── Makefile                     # dev-api, dev-web, build, test, test-e2e, vet, release, clean
└── LICENSE                      # Apache License 2.0
```

---

## Roadmap, Enterprise & License

### Roadmap
- ~~Live `client-go` implementation of `k8s.ClusterClient` & pure-Go SQLite persistence~~ (shipped in `v0.1.0`)
- ~~Per-role P/D orchestration, capacity/plan gates, runtime-config diff, redacted diagnostics, real `batch/v1` cache Jobs, Lease namespace pool, AISimulate `0.13.0` Estimator, AIPerf `0.14.0` Evaluations & zero-LLM forensics, and built-in 26-tool MCP server~~ (shipped in `v0.2.0`)
- Helm chart packaging (multi-arch GHCR image release workflow shipped in `.github/workflows/release-images.yml`; published on next `v*` tag or manual dispatch)
- Automatic cross-namespace PVC mirroring / CSI volume cloning for `gpuvortex-storage` → `gpuvortex-run-*`
- Optional PostgreSQL persistence driver (`pgx`) and multi-replica control-plane HA

### Website, Docs & Enterprise Support
- **Official Website**: [https://gpuvortex.ai](https://gpuvortex.ai) ([中文官网](https://gpuvortex.ai/zh/))
- **Documentation Portal**: [https://gpuvortex.ai/docs/](https://gpuvortex.ai/docs/) ([中文文档](https://gpuvortex.ai/zh/docs/))
- **MCP Guide**: [`docs/mcp.md`](docs/mcp.md)
- **Enterprise Edition & Workshops**: [https://gpuvortex.ai/enterprise/](https://gpuvortex.ai/enterprise/) or contact **support@gpuvortex.ai**

### License
GPUVortex is open-source software licensed under the [Apache License, Version 2.0](LICENSE).  
Copyright 2026 GPUVortex Authors.

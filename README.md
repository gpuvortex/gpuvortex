<div align="center">

<a href="https://gpuvortex.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
    <img src="docs/assets/logo-light.svg" alt="GPUVortex" width="258" />
  </picture>
</a>

**Kubernetes-Native Go Control Plane for Distributed NVIDIA Dynamo Inference**

[English](README.md) | [简体中文](README_CN.md) · [Website](https://gpuvortex.ai) · [Documentation](https://gpuvortex.ai/docs/) · [Enterprise](https://gpuvortex.ai/enterprise/)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-593582.svg)](LICENSE)
[![Go 1.23](https://img.shields.io/badge/Go-1.23-00ADD8.svg)](go.mod)
[![React 19](https://img.shields.io/badge/UI-React_19_+_Signal_UI-1E8E8E.svg)](docs/design/signal-ui.md)
[![Website](https://img.shields.io/badge/Web-gpuvortex.ai-176448.svg)](https://gpuvortex.ai)
[![Docs](https://img.shields.io/badge/Docs-gpuvortex.ai%2Fdocs-245A85.svg)](https://gpuvortex.ai/docs/)

</div>

---

**GPUVortex** is a clean-slate, admin-only Kubernetes control plane built in **Go 1.23** (`net/http`) and **React 19 + TypeScript** (`web/`) for operating **NVIDIA Dynamo** (`nvidia.com/v1beta1` `DynamoGraphDeployment`) inference workloads.

Instead of bundling heavy multi-tenant SaaS layers, Python daemons, or external wrapper CLIs, GPUVortex compiles into a **single static Go binary** (`< 50 MB`, `~45 MB` with full `k8s.io/client-go` and pure-Go SQLite) paired with the light-first **Signal UI** operator console — allowing infrastructure teams to register clusters, preview and apply distributed inference topologies across **vLLM**, **SGLang**, and **TensorRT-LLM**, manage model storage caches, and monitor fleet health from one control plane.

| Signal UI — Light Mode (`#F7F7F2`) · Dynamo Deployments | Signal UI — Dark Mode (`#16151A`) · Cluster & GPU Inventory |
| :---: | :---: |
| ![GPUVortex Signal UI Light Mode — NVIDIA Dynamo Deployments](docs/assets/console-light.png) | ![GPUVortex Signal UI Dark Mode — Kubernetes Cluster & GPU Inventory](docs/assets/console-dark.png) |

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Architecture & Domain Boundaries](#architecture--domain-boundaries)
- [Supported Topologies & Runtime Images](#supported-topologies--runtime-images)
- [Quickstart](#quickstart)
- [Deployment Options (Dev / Docker / Kubernetes)](#deployment-options-dev--docker--kubernetes)
- [Configuration Reference (`GPUVORTEX_*`)](#configuration-reference-gpuvortex_)
- [REST API Reference](#rest-api-reference)
- [Signal UI Design System](#signal-ui-design-system)
- [Testing & Verification (`make test` / `make test-e2e`)](#testing--verification-make-test--make-test-e2e)
- [Repository Layout](#repository-layout)
- [Roadmap, Enterprise & License](#roadmap-enterprise--license)

---

## Key Capabilities

- **Admin-Only Control Plane**: All operators authenticate as administrators via HMAC-SHA256 bearer tokens (`internal/auth`). Zero non-admin consumer portals or RBAC sprawl.
- **Native NVIDIA Dynamo Topologies**: Server-side deterministic renderer (`internal/deployment/render.go`) outputs `nvidia.com/v1beta1` `DynamoGraphDeployment` manifests across `dynamo-agg`, `dynamo-kv-router`, and `dynamo-disagg`.
- **Multi-Engine Parity**: Target **vLLM**, **SGLang**, or **TensorRT-LLM** through a unified API schema and live manifest preview before applying.
- **Strict Namespace & Storage Separation**: Inference graphs run in isolated `gpuvortex-run-*` namespaces while backing storage volumes (`local-disk`, `nfs`, `pvc`) and HuggingFace caches live in `gpuvortex-storage`. Deleting a deployment never removes cached model weights.
- **Zero-GPU Local Development & Full-Stack E2E**: Ships with a deterministic `StubClient` (`internal/k8s/client.go`) and a Playwright headless Chromium E2E suite (`make test-e2e`) so contributors can develop and test on macOS or Linux without GPU hardware.
- **Signal UI Operator Console**: High-contrast warm-paper Light mode (`#F7F7F2`) by default with one-click Obsidian Dark (`#16151A`), tabular-numeric KPIs, collapsible navigation rail, and icon + text status badges.

---

## Architecture & Domain Boundaries

```mermaid
flowchart LR
    UI["Signal UI Console\n(React 19 + Tailwind v4)"] -->|REST JSON + Bearer Token| API["Go Control Plane (:8080)\ncmd/gpuvortex + internal/server"]
    API --> AUTH["internal/auth\nHMAC Admin Sessions"]
    API --> CLS["internal/cluster\nInventory & Dynamo Readiness"]
    API --> DEP["internal/deployment\nDynamoGraphDeployment Renderer"]
    API --> STG["internal/storage\ngpuvortex-storage & HF Cache"]
    API --> TEL["internal/telemetry\nFleet Overview & Stack Health"]
    CLS --> STORE["internal/store\nStore Interface\n(MemoryStore / SQLiteStore)"]
    DEP --> STORE
    STG --> STORE
    TEL --> STORE
    CLS --> K8S["internal/k8s\nClusterClient Interface\n(StubClient / KubeClient)"]
    DEP --> K8S
    STG --> K8S
    K8S -->|gpuvortex-run-* & gpuvortex-storage| CLUSTER["Kubernetes + NVIDIA Dynamo"]
```

### Go Package Map

| Package | Responsibility |
| --- | --- |
| `cmd/gpuvortex` | Server entrypoint, structured logging (`slog`), graceful `SIGINT`/`SIGTERM` shutdown |
| `internal/config` | Loads `GPUVORTEX_*` environment variables and CLI flags with safe development defaults |
| `internal/auth` | Admin credential verification and HMAC bearer token issuance/middleware |
| `internal/cluster` | Cluster registration, accelerator group discovery, and Dynamo platform status checks |
| `internal/deployment` | `DynamoGraphDeployment` manifest validation, preview, status read, and namespace lifecycle |
| `internal/storage` | Storage volume/PVC registration (`gpuvortex-storage`) and HuggingFace weight caching |
| `internal/telemetry` | Fleet-wide KPI counts and monitoring stack readiness (`dcgm-exporter`, etc.) |
| `internal/k8s` | `ClusterClient` interface isolating Kubernetes API operations (`StubClient` & live `client-go` `KubeClient`) |
| `internal/store` | `Store` persistence interface with `MemoryStore` (default) and pure-Go `SQLiteStore` (`modernc.org/sqlite`) |
| `internal/httpx` | Minimal JSON response and error-envelope helpers |
| `internal/server` | `http.NewServeMux()` composition root, CORS middleware, and optional SPA static hosting |

### Namespace & Secret Conventions

| Resource | Convention | Purpose |
| --- | --- | --- |
| Inference workloads | `gpuvortex-run-<slug>` | Isolated per-deployment namespace (max 63 DNS chars); safely reclaimed on delete |
| Storage & weight cache | `gpuvortex-storage` | Dedicated persistent domain for PVCs, NFS mounts, and cached weights |
| Model pull credentials | `gpuvortex-hf-token` | Optional Kubernetes Secret (`key: HF_TOKEN`) mounted into worker pods |
| Managed labels | `app.kubernetes.io/managed-by: gpuvortex` | Paired with `gpuvortex.ai/preset` and `gpuvortex.ai/engine` |
| Service endpoint | `http://dynamo-frontend.<ns>.svc.cluster.local:8000` | In-cluster HTTP endpoint exposed by the Dynamo Frontend component |

---

## Supported Topologies & Runtime Images

### Serving Presets (`internal/deployment/render.go`)

| Preset | Components Rendered | Router Behavior | Ideal For |
| --- | --- | --- | --- |
| `dynamo-agg` | `Frontend` + `worker` (replicas × TP) | Standard frontend | 8B–32B models, simple single/few-node deployments |
| `dynamo-kv-router` | `Frontend` + `worker` (replicas × TP) | Sets `DYN_ROUTER_MODE=kv` | Multi-turn agents, RAG, shared system prefixes |
| `dynamo-disagg` | `Frontend` + `prefill` (TP) + `decode` (replicas × TP) | Disaggregated prefill/decode | Long-context 70B+ serving requiring strict TTFT & ITL SLOs |

### Container Runtime Images (`v0.3.2`)

| Component / Engine | Default Image |
| --- | --- |
| Frontend (`frontend`) | `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:0.3.2` |
| `vllm` | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2` |
| `sglang` | `nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2` |
| `trtllm` | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2` |

---

## Quickstart

### Option A: Download Prebuilt `v0.1.0` Static Binary (`< 50 MB`)

Prebuilt `CGO_ENABLED=0` static binaries (`~44–45 MiB`, `< 50 MB`) for `linux/amd64`, `linux/arm64`, and `darwin/arm64` (with `SHA256SUMS`) are published on the [`v0.1.0` Release](https://github.com/gpuvortex/gpuvortex/releases/tag/v0.1.0):

```bash
# Example for linux/amd64 (replace with linux-arm64 or darwin-arm64 as needed)
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.1.0/gpuvortex-v0.1.0-linux-amd64
chmod +x gpuvortex-v0.1.0-linux-amd64

# Start in default StubClient mode (--k8s-mode=stub)
GPUVORTEX_ADMIN_PASSWORD=admin ./gpuvortex-v0.1.0-linux-amd64 --k8s-mode=stub
```

> **Note on `GPUVORTEX_STATIC_DIR` for standalone binaries:** The standalone Go binary does **not** embed frontend assets. Running it without `GPUVORTEX_STATIC_DIR` (or `--static-dir`) exposes the headless REST API (`/api/v1/*`) only. To serve the Signal UI console from a standalone binary, build `web/dist` (Option C) and pass `GPUVORTEX_STATIC_DIR=web/dist`, or run the multi-stage Docker image (Option B) which pre-bundles `/srv/web`.

### Option B: Run with Multi-Stage Docker (`Dockerfile`) — Signal UI Included

The multi-stage [`Dockerfile`](Dockerfile) builds `web/dist` into `/srv/web` and pre-sets `ENV GPUVORTEX_STATIC_DIR=/srv/web`, so the Signal UI console is served out of the box at `http://localhost:8080/`:

```bash
docker build -t gpuvortex:v0.1.0 .
docker run --rm -p 8080:8080 \
  -e GPUVORTEX_ADMIN_PASSWORD=admin \
  gpuvortex:v0.1.0
```

### Option C: Build from Source (`Go 1.23+` & `Node.js 20+`)

```bash
# 1. Clone the repository
git clone https://github.com/gpuvortex/gpuvortex.git
cd gpuvortex

# 2. Install frontend dependencies and build both web/dist and bin/gpuvortex (< 50 MB)
npm --prefix web ci
make build

# 3. Start the static Go binary serving the Signal UI console on :8080 (StubClient default)
GPUVORTEX_ADMIN_PASSWORD=admin GPUVORTEX_STATIC_DIR=web/dist ./bin/gpuvortex --k8s-mode=stub
```

Open **`http://localhost:8080/`** in your browser and sign in with:
- **Username**: `admin`
- **Password**: `admin` (or the `GPUVORTEX_ADMIN_PASSWORD` you set)

Verify the health endpoint:

```bash
curl -s http://localhost:8080/api/v1/health
# {"product":"gpuvortex","status":"ok"}
```

---

## Deployment Options (Dev / Docker / Kubernetes)

### 1. Local Hot-Reload Development

Run the Go API and Vite dev server in two terminals (`web/vite.config.ts` proxies `/api` to `http://localhost:8080`):

```bash
# Terminal 1: Go backend (:8080)
GPUVORTEX_ADMIN_PASSWORD=admin make dev-api

# Terminal 2: Vite React frontend (:5173)
make dev-web
```

### 2. Multi-Stage Docker Image (`Dockerfile`)

```bash
docker build -t gpuvortex:dev .
docker run --rm -p 8080:8080 \
  -e GPUVORTEX_ADMIN_PASSWORD="change-me" \
  -e GPUVORTEX_SESSION_SECRET="$(openssl rand -hex 32)" \
  gpuvortex:dev
```

The final `alpine:3.21` image packages the `CGO_ENABLED=0` static binary at `/usr/local/bin/gpuvortex` and pre-built UI assets at `/srv/web`.

### 3. Docker Compose (`docker-compose.yaml`)

Pairs GPUVortex (`:8080`) with PostgreSQL 16 (`:5432`):

```bash
export GPUVORTEX_ADMIN_PASSWORD="strong-operator-password"
docker compose up -d --build
```

### 4. Kubernetes (`deploy/k8s/`)

Deploys GPUVortex into `gpuvortex-system` with scoped RBAC (`ServiceAccount`, `ClusterRole`, `ClusterRoleBinding`), persistent SQLite state (`gpuvortex-state` PVC), `GPUVORTEX_K8S_MODE=kube`, and readiness/liveness probes on `/api/v1/health`:

```bash
kubectl apply -f deploy/k8s/00-namespace.yaml
kubectl -n gpuvortex-system create secret generic gpuvortex-admin \
  --from-literal=password='replace-with-strong-password' \
  --from-literal=session-secret="$(openssl rand -hex 32)"
kubectl apply -f deploy/k8s/
```

---

## Configuration Reference (`GPUVORTEX_*` & CLI Flags)

Defined in [`internal/config/config.go`](internal/config/config.go). CLI flags override environment variables:

| Environment Variable | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `GPUVORTEX_ADDR` | `--addr` | `:8080` | HTTP listen address and port |
| `GPUVORTEX_ADMIN_USERNAME` | `--admin-username` | `admin` | Administrator username for `POST /api/v1/auth/login` |
| `GPUVORTEX_ADMIN_PASSWORD` | `--admin-password` | `admin` | Administrator password (logs a warning if using the dev default) |
| `GPUVORTEX_SESSION_SECRET` | *(env only)* | Random 32-byte hex | HMAC key for bearer tokens (set a fixed secret in production so sessions survive restarts) |
| `GPUVORTEX_K8S_MODE` | `--k8s-mode` | `stub` | Kubernetes backend mode: `stub` (local demo) or `kube` (live `client-go` typed + dynamic client) |
| `GPUVORTEX_KUBECONFIG` / `KUBECONFIG` | `--kubeconfig` | *(empty)* | Default kubeconfig path for `kube` mode (falls back to `~/.kube/config` or in-cluster config) |
| `GPUVORTEX_STORE_MODE` | `--store-mode` | `memory` | Persistence backend: `memory` or `sqlite` (auto-enabled if `GPUVORTEX_SQLITE_PATH` is set) |
| `GPUVORTEX_SQLITE_PATH` | `--sqlite-path` | `gpuvortex.db` *(when sqlite)* | Pure-Go SQLite database file path (`CGO_ENABLED=0`) |
| `GPUVORTEX_NAMESPACE_PREFIX` | `--namespace-prefix` | `gpuvortex-run-` | Prefix for isolated workload namespaces |
| `GPUVORTEX_STORAGE_NAMESPACE` | `--storage-namespace` | `gpuvortex-storage` | Namespace used for persistent storage volumes, PVCs, and cached model artifacts |
| `GPUVORTEX_STATIC_DIR` | `--static-dir` | *(empty)* | Optional directory containing built Signal UI assets (e.g., `web/dist` or `/srv/web`) |

---

## REST API Reference

Routes registered in [`internal/server/router.go`](internal/server/router.go):

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Public | Liveness/readiness check (`{"status":"ok","product":"gpuvortex"}`) |
| `POST` | `/api/v1/auth/login` | Public | Exchange admin credentials for an HMAC bearer token |
| `GET` | `/api/v1/auth/session` | Admin Bearer | Inspect current authenticated admin session |
| `GET` | `/api/v1/clusters` | Admin Bearer | List registered Kubernetes clusters and discovered GPU groups |
| `POST` | `/api/v1/clusters` | Admin Bearer | Register a cluster, verify connectivity, and discover GPUs |
| `GET` | `/api/v1/clusters/{id}` | Admin Bearer | Retrieve a single cluster record |
| `DELETE` | `/api/v1/clusters/{id}` | Admin Bearer | Remove a cluster registration |
| `GET` | `/api/v1/clusters/{id}/dynamo` | Admin Bearer | Probe NVIDIA Dynamo platform status (`dynamo-system`, Grove, Kai) |
| `GET` | `/api/v1/deployments` | Admin Bearer | List active `DynamoGraphDeployment` records |
| `POST` | `/api/v1/deployments/preview` | Admin Bearer | Render `DynamoGraphDeployment` JSON manifest without applying |
| `POST` | `/api/v1/deployments` | Admin Bearer | Render and deploy a `DynamoGraphDeployment` into `gpuvortex-run-*` |
| `GET` | `/api/v1/deployments/{id}/status` | Admin Bearer | Read live `DynamoGraphDeployment` CR phase and readiness status |
| `DELETE` | `/api/v1/deployments/{id}` | Admin Bearer | Delete deployment record and reclaim `gpuvortex-run-*` namespace |
| `GET` | `/api/v1/storage/volumes` | Admin Bearer | List registered storage volumes |
| `POST` | `/api/v1/storage/volumes` | Admin Bearer | Create a `local-disk`, `nfs`, or `pvc` volume in `gpuvortex-storage` |
| `DELETE` | `/api/v1/storage/volumes/{id}` | Admin Bearer | Delete a storage volume registration |
| `GET` | `/api/v1/storage/models` | Admin Bearer | List cached HuggingFace model artifacts |
| `POST` | `/api/v1/storage/models` | Admin Bearer | Queue pre-warming for a `repoId@revision` onto a storage volume |
| `GET` | `/api/v1/telemetry/overview` | Admin Bearer | Aggregate cluster, GPU, deployment, volume, cache, and monitoring counts |

### Quick `curl` Walkthrough

```bash
# 1. Authenticate
TOKEN=$(curl -fsS -X POST http://localhost:8080/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin"}' | node -e "const d=JSON.parse(require('fs').readFileSync(0,'utf8')); console.log(d.token)")

# 2. Register a cluster (StubClient)
curl -fsS -X POST http://localhost:8080/api/v1/clusters \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name":"prod-h100","description":"NVIDIA Dynamo cluster"}'

# 3. Preview a disaggregated DynamoGraphDeployment
curl -fsS -X POST http://localhost:8080/api/v1/deployments/preview \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name":"qwen3-32b","model":"Qwen/Qwen3-32B","preset":"dynamo-disagg","engine":"vllm","replicas":2,"tensorParallelSize":4}'
```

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

## Testing & Verification (`make test` / `make test-e2e`)

| Command | What It Verifies |
| --- | --- |
| `make vet` | Runs `go vet ./...` across all Go packages |
| `make test` | Runs Go unit & HTTP integration tests (`internal/auth`, `internal/config`, `internal/deployment`, `internal/k8s`, `internal/server`, `internal/store`) + frontend `tsc --noEmit` |
| `make test-e2e` | Builds `web/dist` and `bin/gpuvortex`, launches an isolated instance on `127.0.0.1:18099`, and runs Playwright Chromium E2E tests (`web/e2e/control-plane.spec.ts`) covering auth, theme persistence, cluster registration, manifest preview, deployment, storage, model cache, telemetry KPIs, and cleanup |
| `make build` | Compiles `web/dist` and static `bin/gpuvortex` (`CGO_ENABLED=0`, `< 50 MB` / `~45 MB`) |
| `make release` | Runs `vet`, `test`, `build`, cross-compiles `linux/amd64`, `linux/arm64`, `darwin/arm64` static binaries, writes `dist/SHA256SUMS`, and enforces the `< 50 MB` binary size budget |

---

## Repository Layout

```text
gpuvortex/
├── cmd/gpuvortex/
│   └── main.go                  # Entrypoint: config load, router, HTTP server & graceful shutdown
├── internal/
│   ├── auth/                    # Admin-only auth & HMAC bearer token tests + middleware
│   ├── cluster/                 # Cluster registration, GPU discovery & Dynamo readiness API
│   ├── config/                  # GPUVORTEX_* environment configuration loader
│   ├── deployment/              # DynamoGraphDeployment renderer, validation & lifecycle API
│   ├── httpx/                   # HTTP JSON & structured error helpers
│   ├── k8s/                     # ClusterClient abstraction, StubClient, and live client-go KubeClient
│   ├── server/                  # HTTP ServeMux router, CORS, SPA static handler & integration tests
│   ├── storage/                 # gpuvortex-storage PVCs, volumes & HuggingFace cache API
│   ├── store/                   # Store interface, MemoryStore & pure-Go SQLiteStore
│   └── telemetry/               # Telemetry overview KPI & monitoring stack API
├── web/
│   ├── public/
│   │   └── favicon.svg          # Canonical gpuvortex.ai SVG favicon
│   ├── src/
│   │   ├── api/client.ts        # Typed browser API client
│   │   ├── components/          # Collapsible AdminShell & top app bar
│   │   ├── features/            # Auth, Telemetry, Clusters, Deployments, Storage views
│   │   ├── styles/index.css     # Tailwind CSS v4 + Signal UI design tokens
│   │   └── ui/                  # Signal UI primitives (Button, Badge, Panel, StatCard, VortexMark, ...)
│   ├── e2e/control-plane.spec.ts# Full-stack Playwright Chromium E2E suite
│   ├── playwright.config.ts     # Isolated E2E server & browser configuration
│   └── package.json             # React 19, Vite 6, Tailwind v4, TypeScript
├── deploy/k8s/                  # Kubernetes Namespace, RBAC, PVC, Deployment & Service manifests
├── docs/
│   ├── assets/
│   │   ├── logo-light.svg       # Canonical brand lockup (light mode)
│   │   ├── logo-dark.svg        # Canonical brand lockup (dark mode)
│   │   ├── logo-mark.svg        # Canonical vortex spiral mark
│   │   ├── console-light.png    # Signal UI Light mode screenshot
│   │   └── console-dark.png     # Signal UI Dark mode screenshot
│   ├── architecture.md          # Core architecture principles
│   └── design/signal-ui.md      # Signal UI color, typography & motion specification
├── Dockerfile                   # Multi-stage Alpine container image
├── docker-compose.yaml          # GPUVortex + PostgreSQL 16 local stack
├── Makefile                     # dev-api, dev-web, build, test, test-e2e, vet, clean
└── LICENSE                      # Apache License 2.0
```

---

## Roadmap, Enterprise & License

### Roadmap
- ~~Live `client-go` implementation of `k8s.ClusterClient` alongside `StubClient`~~ (shipped in `v0.1.0`)
- ~~Zero-dependency durable SQLite persistence (`modernc.org/sqlite`)~~ (shipped in `v0.1.0`)
- Optional PostgreSQL persistence driver (`pgx`) alongside SQLite
- Real-time Prometheus / DCGM time-series charts and log streaming in Telemetry & Deployments

### Website, Docs & Enterprise Support
- **Official Website**: [https://gpuvortex.ai](https://gpuvortex.ai) ([中文官网](https://gpuvortex.ai/zh/))
- **Documentation Portal**: [https://gpuvortex.ai/docs/](https://gpuvortex.ai/docs/) ([中文文档](https://gpuvortex.ai/zh/docs/))
- **Enterprise Edition & Workshops**: [https://gpuvortex.ai/enterprise/](https://gpuvortex.ai/enterprise/) or contact **support@gpuvortex.ai**

### License
GPUVortex is open-source software licensed under the [Apache License, Version 2.0](LICENSE).  
Copyright 2026 GPUVortex Authors.

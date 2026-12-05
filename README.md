# GPUVortex

Clean-slate, admin-only Kubernetes control plane for **NVIDIA Dynamo** (`DynamoGraphDeployment`).

Built with **Go 1.23** (`net/http`, modular `internal/` domain packages) and **React + TypeScript** (`web/`). No legacy non-admin portals, no RBAC bloat, and no external wrapper CLI.

## Repository Layout

```text
gpuvortex/
├── cmd/gpuvortex/       # Go server entrypoint
├── internal/
│   ├── auth/            # Admin-only authentication & HMAC bearer token guard
│   ├── cluster/         # Cluster registration, GPU inventory & Dynamo platform status
│   ├── config/          # GPUVORTEX_* environment configuration
│   ├── deployment/      # DynamoGraphDeployment renderer & lifecycle API
│   ├── k8s/             # Kubernetes ClusterClient interface & stub/SDK adapter
│   ├── server/          # HTTP router, JSON helpers, SPA static serving
│   ├── storage/         # Storage volumes (gpuvortex-storage) & model cache API
│   ├── store/           # Thread-safe repository layer
│   └── telemetry/       # Monitoring stack & GPU/Dynamo overview API
├── web/                 # React 19 + TypeScript + Vite + Tailwind admin console
├── deploy/k8s/          # Kubernetes deployment manifests for GPUVortex itself
└── docs/                # Architecture & design notes
```

## Quickstart

### Run locally

```bash
# Terminal 1: Go API server (:8080)
GPUVORTEX_ADMIN_PASSWORD=admin make dev-api

# Terminal 2: Vite TypeScript dev server (:5173, proxies /api -> :8080)
cd web && npm install && npm run dev
```

### Run tests & build

```bash
make vet
make test
make build
```

### Build container image

```bash
docker build -t gpuvortex:dev .
```

## License

GPUVortex is licensed under the [Apache License, Version 2.0](LICENSE).
Copyright 2026 GPUVortex Authors.

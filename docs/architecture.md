# GPUVortex Architecture

## Design Principles

1. **Admin-only control plane**: All operators sign in as administrators (`internal/auth`). There are no non-admin consumer portals, tenant RBAC matrices, or external directory sync engines in the open-source core.
2. **NVIDIA Dynamo native**: Model workloads target `nvidia.com/v1beta1` `DynamoGraphDeployment` resources directly (`internal/deployment`), supporting aggregated (`dynamo-agg`), KV-aware routing (`dynamo-kv-router`), and prefill/decode disaggregated (`dynamo-disagg`) modes across `vllm`, `sglang`, and `trtllm`.
3. **Clean Go domain boundaries** (`CGO_ENABLED=0` static binary `< 50 MB`, `~45 MB` with full `client-go` + pure-Go SQLite):
   - `internal/config`: `GPUVORTEX_*` environment settings and CLI flag overrides (`--k8s-mode`, `--store-mode`).
   - `internal/k8s`: `ClusterClient` interface isolating Kubernetes API operations (`StubClient` for local dev and `KubeClient` backed by `k8s.io/client-go` typed + dynamic clients).
   - `internal/store`: `Store` persistence interface backed by `MemoryStore` (default) and pure-Go `SQLiteStore` (`modernc.org/sqlite`).
   - `internal/cluster`, `internal/deployment`, `internal/storage`, `internal/telemetry`: Cohesive HTTP handlers and domain models per capability.
   - `internal/server`: Single `http.NewServeMux()` composition root with middleware and optional SPA static hosting.
4. **Separate namespace conventions**:
   - Workload deployments use `gpuvortex-run-*` (never `gpuvortex-` alone) so orphan namespace cleanup cannot collide with `gpuvortex-storage`.
   - Model credentials inside workload namespaces use the `gpuvortex-hf-token` Secret and `gpuvortex.ai/*` labels.

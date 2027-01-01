# GPUVortex MCP Server Guide

GPUVortex ships a built-in, stateless **Model Context Protocol (MCP)** server inside the single `gpuvortex` Go binary. All MCP tools are thin in-process adapters over the same domain services used by the REST API — there are no loopback HTTP calls, no separate sidecar queues, and no extra databases.

## Transports

GPUVortex exposes MCP over two equivalent transports sharing the exact same tool registry, profile gating, safety checks, and in-process domain services:

| Transport | Endpoint / Command | Protocol Framing | Auth |
| --- | --- | --- | --- |
| **Streamable HTTP** | `POST /api/mcp` | Stateless single JSON-RPC 2.0 request per POST (`1 MiB` max body; batch arrays rejected). `GET` and `DELETE` return `405 Method Not Allowed` with `Allow: POST`. Notifications return `204 No Content`. | Admin session token or revocable `gv-tok-*` API token via `Authorization: Bearer <token>` |
| **Local stdio** | `gpuvortex mcp [flags]` | Newline-delimited JSON-RPC 2.0 on `stdin`/`stdout` (`1 MiB` max line). Structured logs go strictly to `stderr`; `stdout` never carries log noise. | Local process / OS trust boundary |

Negotiated MCP protocol versions: `2025-06-18`, `2025-03-26` (default fallback), and `2024-11-05`.

### Starting the Server

HTTP transport starts automatically with the control plane:

```bash
export GPUVORTEX_ADMIN_PASSWORD='change-me-in-production'
export GPUVORTEX_STORE_MODE=sqlite
export GPUVORTEX_SQLITE_PATH=./data/gpuvortex.db
# Optional: opt into additional MCP profiles beyond the default "core"
export GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation
# Optional: restrict local-disk volume creation via MCP
export GPUVORTEX_MCP_STORAGE_PATH_PREFIXES=/mnt/models
# Optional: exact CORS origin allowlist for browser-based MCP clients (no "*")
export GPUVORTEX_CORS_ORIGINS=http://localhost:6274

./bin/gpuvortex
```

Stdio transport runs directly against the same flags and `GPUVORTEX_*` environment variables:

```bash
GPUVORTEX_STORE_MODE=sqlite \
GPUVORTEX_SQLITE_PATH=./data/gpuvortex.db \
GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation \
./bin/gpuvortex mcp
```

---

## Admin API Token (`gv-tok-*`) Lifecycle

Remote MCP clients authenticating to `POST /api/mcp` should use dedicated, revocable **admin API tokens** (`gv-tok-<id>.<secret>`) instead of short-lived browser session tokens.

Only an authenticated **admin session token** (from `POST /api/v1/auth/login`) can manage API tokens; an existing `gv-tok-*` token cannot mint or revoke other tokens.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/v1/auth/tokens` | `POST` | Mint a new token. Body: `{"name": "claude-code", "expiresInDays": 30}` or `{"name": "ci", "expiresAt": "2027-01-01T00:00:00Z"}` (mutually exclusive; omit both for non-expiring). Plaintext `token` is returned **once**; only the SHA-256 hash of the secret segment is stored in SQLite (`api_tokens`, introduced in schema v7; current schema **v9**). |
| `/api/v1/auth/tokens` | `GET` | List token metadata (`id`, `name`, `prefix`, `expiresAt`, `lastUsedAt`, `revokedAt`, `createdAt`). Secret hashes and plaintext values are never returned. |
| `/api/v1/auth/tokens/{id}` | `DELETE` | Immediately revoke a token by ID. Subsequent `POST /api/mcp` requests presenting that token fail authentication. |

```bash
# 1. Obtain a short-lived admin session token
SESSION_TOKEN=$(curl -sS -X POST http://127.0.0.1:8080/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"change-me-in-production"}' | jq -r '.token')

# 2. Mint a revocable gv-tok-* token for MCP (save the output securely)
curl -sS -X POST http://127.0.0.1:8080/api/v1/auth/tokens \
  -H "Authorization: Bearer ${SESSION_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"name":"mcp-operator","expiresInDays":30}'

# 3. List active and revoked tokens
curl -sS http://127.0.0.1:8080/api/v1/auth/tokens \
  -H "Authorization: Bearer ${SESSION_TOKEN}"

# 4. Revoke a token immediately
curl -sS -X DELETE http://127.0.0.1:8080/api/v1/auth/tokens/<TOKEN_ID> \
  -H "Authorization: Bearer ${SESSION_TOKEN}"
```

---

## Security Controls

1. **Profile Gating (`GPUVORTEX_MCP_PROFILES` / `--mcp-profiles`)**
   - Default is strictly `core` (minimum exposure: 16 tools).
   - Valid opt-in profiles: `core`, `storage`, `estimate`, `simulation` (comma-separated).
   - `tools/list` advertises **only** tools belonging to enabled profiles.
   - Calling a tool from a disabled profile via `tools/call` returns `isError: true` with structured payload `{ "code": "scope_required", "field": "profile", "hint": "Enable profile \"<profile>\" via GPUVORTEX_MCP_PROFILES" }`.
2. **Local-Disk Path Allowlist (`GPUVORTEX_MCP_STORAGE_PATH_PREFIXES` / `--mcp-storage-path-prefixes`)**
   - When unset (default), `local-disk` volume creation via MCP is disabled (`storage_path_not_allowed`).
   - When configured with comma-separated absolute prefixes (for example `/mnt/models,/data/cache`), `local-disk` paths must resolve cleanly under an allowed prefix without `..` traversal or shell characters.
3. **CORS Origin Allowlist (`GPUVORTEX_CORS_ORIGINS` / `--cors-origins`)**
   - Accepts comma-separated exact `http://` or `https://` origins without paths, queries, or fragments. Wildcard `*` is rejected at startup.
   - Allowed headers include `Authorization, Content-Type, Accept, MCP-Protocol-Version`.
4. **Plaintext Secret Rejection (`secret_in_argument`)**
   - Every `tools/call` payload is scanned recursively before execution. Passing plaintext credentials (`hf_*`, `gv-tok-*`, `sk-*`, `Bearer ...`, private keys, URL userinfo, or values for sensitive env keys such as `HF_TOKEN`/`API_KEY`/`PASSWORD`) fails with `code: "secret_in_argument"` without echoing the secret. Pass Kubernetes Secret name references instead.
5. **Defense-in-Depth Output Redaction**
   - All tool results and error payloads pass through `internal/redact` to scrub HuggingFace tokens, `gv-tok-*` tokens, bearer headers, URL credentials, private keys, and sensitive key/value pairs. Raw kubeconfigs are never returned.
6. **Untrusted Text Fencing (`untrustedText: true`)**
   - Externally sourced diagnostics — pod descriptions, Kubernetes events, pod logs, `cluster_readiness_probe` warnings (`cluster:readiness-warning`, `cluster:storage-warning`, `cluster:monitoring-warning`), simulation failure details, and external telemetry/forensics warnings — are returned inside `{ "untrustedText": true, "source": "...", "content": "..." }` envelopes so MCP clients treat them as data rather than instructions.
7. **Domain Safety Gates**
   - `dynamo-disagg` and `dynamo-wide-ep` creation via `deployment_create` require a frozen `plan_id` and matching `expected_digest` from `deployment_plan` (30-minute TTL).
   - `cluster_readiness_probe` operates strictly on a registered `cluster_id` (raw kubeconfig is never accepted) and reports `gpuvortex-hf-token` Secret existence only (never Secret values).
   - `deployment_plan_list` and `deployment_plan_get` project read-time terminal lifecycle status and omit bulky manifests unless `include: ["manifest"]` is passed.
   - `deployment_runtime_config_patch` defaults to `dry_run: true` and refuses to remove protected Secret-backed env keys.
   - `simulation_start` rejects autoscaling-enabled deployments with `autoscaling_disabled_for_evaluation` (HTTP `422` equivalent).
   - `estimate_*` tools never fall back to heuristic formulas when AISimulate is unconfigured or unreachable; they return `code: "unavailable"` (`isError: true`) with remediation guidance.
   - Whole-graph latency percentiles (`TTFT`, `TPOT`, `E2E` P95/P99) are strictly separated from per-role serving/hardware metrics and are never summed or averaged across Dynamo roles.

---

## Tool Reference (30 Tools Across 4 Profiles)

Every tool serializes all four MCP boolean annotations explicitly: `R` = `readOnlyHint`, `D` = `destructiveHint`, `I` = `idempotentHint`, `O` = `openWorldHint`.

### Profile: `core` (default — 16 tools)

| Tool | R | D | I | O | Description |
| --- | :-: | :-: | :-: | :-: | --- |
| `server_info` | true | false | true | false | Return GPUVortex server version, commit, and enabled MCP profiles. |
| `cluster_list` | true | false | true | false | List registered Kubernetes clusters (kubeconfigs omitted) with server metadata. |
| `cluster_get` | true | false | true | false | Get cluster summary, `inventoryLevel`, `nodeSummary`, discovered GPUs, and warnings. |
| `cluster_nodes_get` | true | false | true | false | Inspect node health, pressure conditions, static vs condition taints, RuntimeClasses, and RBAC degradation. |
| `cluster_readiness_probe` | true | false | true | false | Run a read-only readiness probe for a registered cluster (`cluster_id`, optional `storage_namespace`; raw kubeconfig never accepted). Returns Dynamo platform status, reusable storage PVCs, `gpuvortex-hf-token` Secret existence only, monitoring stack, `setupHints`, and redacted warnings wrapped as `untrustedText`. |
| `placement_probe` | true | false | true | false | Run placement preflight returning tri-state `fits_now`, `aggregate_capacity_fits`, `auto_tolerations`, `resolved_runtime_class`, `inventory_level`, and warnings. |
| `deployment_list` | true | false | true | false | List Dynamo deployments as concise summaries (omitting bulky manifests). |
| `deployment_plan` | false | false | true | false | Validate roles (incl. `dynamo-wide-ep` fields `dp_attention`, `wide_ep_backend` `deepep`/`nccl`, `wide_ep_num_slots`, and EP divisibility), VRAM/KV capacity, evaluation autoscaling gate, and placement; persist a 30m frozen plan in SQLite v8 (`deployment_plans`) with optional `estimate_run_id`, `workload`, `candidates`, and `selected_candidate_id`, returning `plan_id` and `plan_digest`. |
| `deployment_plan_list` | true | false | true | false | List saved deployment plans (`cluster_id`, `limit` default 50 / max 200) with read-time projected lifecycle status (omitting bulky manifest payloads). |
| `deployment_plan_get` | true | false | true | false | Get a saved deployment plan (`plan_id`) with read-time projected lifecycle status (`status`, `storedStatus`, `isTerminal`, `deploymentId`, `deploymentStatus`, `workload`, `candidates`, `selectedCandidateId`). Omits manifest by default; pass `include: ["manifest"]` to opt in. |
| `deployment_create` | false | false | false | false | Create a `DynamoGraphDeployment` (`dynamo-agg`, `dynamo-kv-router`, `dynamo-disagg`, `dynamo-wide-ep`). Requires frozen `plan_id` and `expected_digest` for `dynamo-disagg` and `dynamo-wide-ep`; enforces duplicate-name locking with `conflict_state`, capacity, evaluation autoscaling, and placement preflight gates. |
| `deployment_get` | true | false | true | false | Get a compact deployment summary; opt into `include: ["configuration", "pods", "events"]` (`pods`/`events` wrapped as `untrustedText`). |
| `deployment_diagnose` | true | false | true | false | Return categorized scheduling, mount, DRA, crash/backoff, image pull, and Warning events (`<= 64 KiB`, redacted, `untrustedText: true`). |
| `deployment_logs` | true | false | true | false | Return bounded (`<= 64 KiB`), redacted pod logs wrapped with `untrustedText: true`. |
| `deployment_runtime_config_patch` | false | false | false | false | Diff or apply live runtime config patches; defaults to `dry_run: true`, preserves `valueFrom` Secret env vars. |
| `deployment_delete` | false | true | false | false | Delete a deployment with timeout-bounded async teardown (returns `deleted` or `deleting`). |

### Profile: `storage` (opt-in — 6 tools)

| Tool | R | D | I | O | Description |
| --- | :-: | :-: | :-: | :-: | --- |
| `storage_volume_list` | true | false | true | false | List registered storage volumes in `gpuvortex-storage`. |
| `storage_volume_create` | false | false | false | false | Create a storage volume (`local-disk`, `nfs`, or `pvc`). `local-disk` paths must match `GPUVORTEX_MCP_STORAGE_PATH_PREFIXES`. |
| `storage_volume_scan` | false | false | true | false | Scan a volume and reconcile cached model entries (`nfs` heals `failed` to `ready`; `local-disk` never self-heals). |
| `model_cache_create` | false | false | false | true | Create a model cache entry and launch a download Job in `gpuvortex-storage`. |
| `model_cache_delete` | false | true | false | false | Delete a model cache entry with shared-source preservation (never deletes the backing storage volume). |
| `catalog_model_list` | true | false | true | false | List user-defined custom model catalog entries stored in SQLite v9 (`model_catalog_entries`), with optional case-insensitive filters `publisher`, `task`, and `query`. |

### Profile: `estimate` (opt-in — 3 tools)

All `estimate_*` results include a `disclaimer` marking outputs as simulated AISimulate estimates, not live cluster observations. When AISimulate is unavailable, all three return structured `code: "unavailable"` (`isError: true`) with zero heuristic fallback.

| Tool | R | D | I | O | Description |
| --- | :-: | :-: | :-: | :-: | --- |
| `estimate_support` | true | false | true | false | Check whether AISimulate supports a model, GPU SKU, engine (`vllm`, `sglang`, `trtllm`), quantization, and Dynamo preset (`dynamo-agg`, `dynamo-kv-router`, `dynamo-disagg`, `dynamo-wide-ep`) tuple. |
| `estimate_replay` | false | false | false | false | Replay a concrete Dynamo topology (all 4 presets incl. `dynamo-wide-ep`) in AISimulate and persist the run record in SQLite. Applies synthetic workload defaults (`input_tokens=1024`, `output_tokens=128`, `cached_prefix_tokens=0`, `target_concurrency=10` when omitted); enforces mutually exclusive `target_concurrency` vs `target_request_rate` and `vllm`+`prefix_caching_enabled=true`+`cpu_kv_cache_gib > 0` for `offload.enabled`. |
| `estimate_recommend` | false | false | false | false | Search Dynamo-ready configurations meeting workload and SLA targets in AISimulate and persist the run record. Supports `joint_search` (`jointSearch`) across `dynamo-agg`, `dynamo-kv-router`, and `dynamo-disagg` plus optional `vllm` CPU KV offload (explicit `dynamo-wide-ep` opt-in supported), `validate_adaptations` (`validateAdaptations`) replay re-verification, `objective` (`find_configuration`, `find_capacity`), expanded `strategy` (`pareto`, `min_gpus`, `throughput_per_gpu`, `e2e_latency`, `throughput`), and synthetic defaults (`inputTokens=1024`, `outputTokens=128`, `cachedPrefixTokens=0`, `targetConcurrency=10`, `maxTotalGpus=32` capped to cluster healthy GPUs when `cluster_id` is set). Returns `score`, `scoreSource`, `establishedOptimizations`, `selectionReason`, `alternativeReason`, `excludedCandidates` (`preset`, `engine`, `totalGpus`, `reason`), and `defaultsApplied`. |

### Profile: `simulation` (opt-in — 5 tools)

| Tool | R | D | I | O | Description |
| --- | :-: | :-: | :-: | :-: | --- |
| `trace_list` | true | false | true | false | List built-in deterministic workload trace datasets. |
| `simulation_start` | false | false | false | false | Start an evaluation simulation against a fixed-replica deployment; surfaces `autoscaling_disabled_for_evaluation` (422) with `field` and `hint` if autoscaling is enabled. |
| `simulation_get` | true | false | true | false | Get compact simulation metadata, status, and whole-graph `clientMetrics`; opt into `include: ["telemetry_live", "telemetry_post", "forensics"]` while keeping whole-graph metrics separated from per-role data and fencing warnings as `untrustedText`. |
| `simulation_stop` | false | true | true | false | Stop an active simulation run (idempotent when already terminal). |
| `evaluation_compare` | true | false | true | false | Compare 1 to 20 simulation runs at whole-graph scope with optional `baseline_id` and `slo_targets` knee analysis. |

---

## Structured Tool Error Format

Domain and safety failures return JSON-RPC success with `result.isError: true` and a single sanitized JSON text content block:

```json
{
  "code": "scope_required",
  "message": "tool \"estimate_support\" requires MCP profile \"estimate\" which is not enabled",
  "field": "profile",
  "hint": "Enable profile \"estimate\" via GPUVORTEX_MCP_PROFILES"
}
```

Common error codes: `scope_required`, `secret_in_argument`, `unavailable`, `estimate_busy`, `invalid_workload`, `invalid_offload_config`, `invalid_objective`, `invalid_strategy`, `invalid_ep_divisibility`, `invalid_wide_ep_backend`, `invalid_wide_ep_num_slots`, `autoscaling_disabled_for_evaluation`, `plan_required`, `plan_stale`, `duplicate_deployment_name`, `protected_env_immutable`, `storage_path_not_allowed`, `invalid_compare_request`, `invalid_baseline`, `invalid_slo_targets`.

---

## Client Configuration Examples

Replace `http://127.0.0.1:8080`, `gv-tok-REPLACE_ME`, and `/path/to/gpuvortex` with values for your environment.

### 1. Claude Code

**Streamable HTTP (recommended for remote control planes):**

```bash
claude mcp add --transport http gpuvortex http://127.0.0.1:8080/api/mcp \
  --header "Authorization: Bearer gv-tok-REPLACE_ME"
```

**Local stdio:**

```bash
claude mcp add --transport stdio gpuvortex \
  -e GPUVORTEX_STORE_MODE=sqlite \
  -e GPUVORTEX_SQLITE_PATH=./data/gpuvortex.db \
  -e GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation \
  -- /path/to/gpuvortex mcp
```

### 2. Codex CLI

Add either block to `~/.codex/config.toml`:

**Streamable HTTP:**

```toml
[mcp_servers.gpuvortex]
url = "http://127.0.0.1:8080/api/mcp"
bearer_token_env_var = "GPUVORTEX_API_TOKEN"
```

Export `GPUVORTEX_API_TOKEN=gv-tok-REPLACE_ME` in your shell before running `codex`.

**Local stdio:**

```toml
[mcp_servers.gpuvortex]
command = "/path/to/gpuvortex"
args = ["mcp"]

[mcp_servers.gpuvortex.env]
GPUVORTEX_STORE_MODE = "sqlite"
GPUVORTEX_SQLITE_PATH = "./data/gpuvortex.db"
GPUVORTEX_MCP_PROFILES = "core,storage,estimate,simulation"
```

### 3. Cursor

Add either server entry to `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global):

**Streamable HTTP:**

```json
{
  "mcpServers": {
    "gpuvortex": {
      "url": "http://127.0.0.1:8080/api/mcp",
      "headers": {
        "Authorization": "Bearer gv-tok-REPLACE_ME"
      }
    }
  }
}
```

**Local stdio:**

```json
{
  "mcpServers": {
    "gpuvortex": {
      "command": "/path/to/gpuvortex",
      "args": ["mcp"],
      "env": {
        "GPUVORTEX_STORE_MODE": "sqlite",
        "GPUVORTEX_SQLITE_PATH": "./data/gpuvortex.db",
        "GPUVORTEX_MCP_PROFILES": "core,storage,estimate,simulation"
      }
    }
  }
}
```

### 4. opencode

Add either server entry to `opencode.json`:

**Streamable HTTP:**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "gpuvortex": {
      "type": "remote",
      "url": "http://127.0.0.1:8080/api/mcp",
      "enabled": true,
      "headers": {
        "Authorization": "Bearer {env:GPUVORTEX_API_TOKEN}"
      }
    }
  }
}
```

**Local stdio:**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "gpuvortex": {
      "type": "local",
      "command": ["/path/to/gpuvortex", "mcp"],
      "enabled": true,
      "environment": {
        "GPUVORTEX_STORE_MODE": "sqlite",
        "GPUVORTEX_SQLITE_PATH": "./data/gpuvortex.db",
        "GPUVORTEX_MCP_PROFILES": "core,storage,estimate,simulation"
      }
    }
  }
}
```

### 5. MCP Inspector

**Streamable HTTP:**

Start GPUVortex with `GPUVORTEX_CORS_ORIGINS=http://localhost:6274`, launch the inspector, choose **Streamable HTTP**, set URL to `http://127.0.0.1:8080/api/mcp`, and add header `Authorization: Bearer gv-tok-REPLACE_ME`:

```bash
npx @modelcontextprotocol/inspector
```

**Local stdio:**

```bash
GPUVORTEX_STORE_MODE=sqlite \
GPUVORTEX_SQLITE_PATH=./data/gpuvortex.db \
GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation \
npx @modelcontextprotocol/inspector /path/to/gpuvortex mcp
```

---

## Quick Smoke Tests

### Piped stdio Check

Confirm `initialize` + `tools/list` emit exactly 2 clean JSON-RPC 2.0 lines on `stdout`:

```bash
# Default core profile (16 tools)
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| ./bin/gpuvortex mcp

# All 4 profiles enabled (30 tools)
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation ./bin/gpuvortex mcp
```

### Streamable HTTP Check

```bash
curl -sS -X POST http://127.0.0.1:8080/api/mcp \
  -H "Authorization: Bearer ${GPUVORTEX_API_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"server_info","arguments":{}}}'
```

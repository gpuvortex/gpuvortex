BINARY := bin/gpuvortex
DIST_DIR := dist
VERSION ?= v0.2.0
LDFLAGS := -s -w
MAX_BINARY_MB ?= 50
WARN_LINUX_AMD64_BYTES ?= 51170508
PLATFORMS := linux/amd64 linux/arm64 darwin/arm64

.PHONY: help dev-api dev-web build-api build-web build test test-api test-web test-e2e vet clean release-build release-checksums check-size check-mcp-stdio release

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z0-9_-]+:.*?##/ {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

dev-api: ## Run the Go control plane API server
	go run ./cmd/gpuvortex

dev-web: ## Run the Vite TypeScript dev server
	npm --prefix web run dev

build-api: ## Build static Go binary
	mkdir -p bin
	CGO_ENABLED=0 go build -trimpath -ldflags="$(LDFLAGS)" -o $(BINARY) ./cmd/gpuvortex

build-web: ## Build production frontend bundle
	npm --prefix web run build

build: build-web build-api ## Build frontend and backend binary

test-api: ## Run Go unit and HTTP integration tests
	go test -v ./...

test-web: ## Type-check frontend TypeScript
	npm --prefix web run typecheck

test: test-api test-web ## Run backend tests and frontend typecheck

test-e2e: build ## Run Playwright browser E2E tests against Go binary + built UI
	npm --prefix web run test:e2e

vet: ## Run go vet
	go vet ./...

release-build: ## Cross-compile static release binaries for linux/amd64, linux/arm64, darwin/arm64
	mkdir -p $(DIST_DIR)
	@for plat in $(PLATFORMS); do \
		os=$${plat%/*}; \
		arch=$${plat#*/}; \
		out="$(DIST_DIR)/gpuvortex-$(VERSION)-$$os-$$arch"; \
		echo "Building $$out (CGO_ENABLED=0)..."; \
		GOOS=$$os GOARCH=$$arch CGO_ENABLED=0 go build -trimpath -ldflags="$(LDFLAGS)" -o "$$out" ./cmd/gpuvortex || exit 1; \
	done

release-checksums: ## Generate SHA256SUMS for release artifacts
	@cd $(DIST_DIR) && { \
		if command -v sha256sum >/dev/null 2>&1; then \
			sha256sum gpuvortex-$(VERSION)-* > SHA256SUMS; \
		else \
			shasum -a 256 gpuvortex-$(VERSION)-* > SHA256SUMS; \
		fi; \
	}
	@cat $(DIST_DIR)/SHA256SUMS

check-size: ## Report release binary sizes and enforce < 50 MiB (MAX_BINARY_MB) budget across all platforms
	@max_bytes=$$(( $(MAX_BINARY_MB) * 1024 * 1024 )); \
	warn_bytes=$(WARN_LINUX_AMD64_BYTES); \
	warn_mib=$$(awk -v b="$$warn_bytes" 'BEGIN {printf "%.2f", b / (1024*1024)}'); \
	for plat in $(PLATFORMS); do \
		os=$${plat%/*}; \
		arch=$${plat#*/}; \
		bin="$(DIST_DIR)/gpuvortex-$(VERSION)-$$os-$$arch"; \
		if [ ! -f "$$bin" ]; then \
			echo "ERROR: missing release binary $$bin (run 'make release-build' first)" >&2; \
			exit 1; \
		fi; \
		bytes=$$(wc -c < "$$bin" | tr -d '[:space:]'); \
		headroom_bytes=$$(( max_bytes - bytes )); \
		mib=$$(awk -v b="$$bytes" 'BEGIN {printf "%.2f", b / (1024*1024)}'); \
		headroom_mib=$$(awk -v h="$$headroom_bytes" 'BEGIN {printf "%.2f", h / (1024*1024)}'); \
		if [ "$$bytes" -ge "$$max_bytes" ]; then \
			echo "ERROR: $$bin is $$mib MiB ($$bytes bytes), must be strictly < $(MAX_BINARY_MB) MiB ($$max_bytes bytes)" >&2; \
			exit 1; \
		fi; \
		printf "  %-42s %6s MiB (%s bytes) | headroom %6s MiB (%s bytes) [< %d MiB OK]\n" "$$bin" "$$mib" "$$bytes" "$$headroom_mib" "$$headroom_bytes" "$(MAX_BINARY_MB)"; \
		if [ "$$plat" = "linux/amd64" ] && [ "$$bytes" -gt "$$warn_bytes" ]; then \
			msg="$$bin is $$mib MiB ($$bytes bytes), exceeding soft warning threshold $$warn_mib MiB ($$warn_bytes bytes); $$headroom_mib MiB ($$headroom_bytes bytes) remaining before $(MAX_BINARY_MB) MiB limit"; \
			if [ "$${GITHUB_ACTIONS:-}" = "true" ]; then \
				echo "::warning::$$msg"; \
			else \
				echo "WARNING: $$msg" >&2; \
			fi; \
		fi; \
	done

check-mcp-stdio: build-api ## Verify MCP stdio JSON-RPC 2.0 handshake and profile tool gating
	@tmpdir=$$(mktemp -d); \
	trap 'rm -rf "$$tmpdir"' EXIT INT TERM; \
	printf '%s\n' \
		'import json, os, subprocess, sys' \
		'bin_path, tmpdir = sys.argv[1], sys.argv[2]' \
		'core_required = {"server_info", "cluster_list", "cluster_readiness_probe", "deployment_list", "deployment_plan_list", "deployment_plan_get"}' \
		'non_core = {' \
		'    "storage_volume_list", "storage_volume_create", "storage_volume_scan",' \
		'    "model_cache_create", "model_cache_delete", "catalog_model_list",' \
		'    "estimate_support", "estimate_replay", "estimate_recommend",' \
		'    "trace_list", "simulation_start", "simulation_get", "simulation_stop",' \
		'    "evaluation_compare",' \
		'}' \
		'requests = (' \
		'    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "gpuvortex-smoke", "version": "1.0"}}}) + "\n"' \
		'    + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"' \
		')' \
		'def run_case(label, profiles, expected_count):' \
		'    env = os.environ.copy()' \
		'    env["GPUVORTEX_STORE_MODE"] = "sqlite"' \
		'    env["GPUVORTEX_SQLITE_PATH"] = os.path.join(tmpdir, "db.sqlite")' \
		'    if profiles is None:' \
		'        env.pop("GPUVORTEX_MCP_PROFILES", None)' \
		'    else:' \
		'        env["GPUVORTEX_MCP_PROFILES"] = profiles' \
		'    proc = subprocess.run([bin_path, "mcp"], input=requests, text=True, capture_output=True, env=env, timeout=30)' \
		'    if proc.returncode != 0:' \
		'        raise SystemExit(f"{label}: exit {proc.returncode}: {proc.stderr}")' \
		'    raw_lines = proc.stdout.splitlines()' \
		'    non_empty = [line for line in raw_lines if line.strip()]' \
		'    if len(raw_lines) != 2 or len(non_empty) != 2:' \
		'        raise SystemExit(f"{label}: expected exactly 2 stdout lines, got {len(raw_lines)} raw / {len(non_empty)} non-empty: {proc.stdout!r}")' \
		'    responses = [json.loads(line) for line in non_empty]' \
		'    for idx, resp in enumerate(responses, start=1):' \
		'        if not isinstance(resp, dict) or resp.get("jsonrpc") != "2.0" or "error" in resp or resp.get("error") is not None:' \
		'            raise SystemExit(f"{label}: invalid JSON-RPC 2.0 response {idx}: {resp!r}")' \
		'    init_resp, list_resp = responses' \
		'    if init_resp.get("id") != 1 or init_resp.get("result", {}).get("serverInfo", {}).get("name") != "gpuvortex":' \
		'        raise SystemExit(f"{label}: unexpected initialize response: {init_resp!r}")' \
		'    tools = list_resp.get("result", {}).get("tools")' \
		'    if list_resp.get("id") != 2 or not isinstance(tools, list) or len(tools) != expected_count:' \
		'        count = len(tools) if isinstance(tools, list) else None' \
		'        raise SystemExit(f"{label}: expected {expected_count} tools, got {count}: {list_resp!r}")' \
		'    names = {tool["name"] for tool in tools}' \
		'    return names' \
		'core_names = run_case("default core", None, 16)' \
		'if not core_required.issubset(core_names):' \
		'    raise SystemExit(f"default core: missing required core tools: {sorted(core_required - core_names)}")' \
		'if not core_names.isdisjoint(non_core):' \
		'    raise SystemExit(f"default core: unexpected non-core tools: {sorted(core_names & non_core)}")' \
		'print("  MCP stdio smoke OK: default core (16 tools)")' \
		'all_names = run_case("all 4 profiles", "core,storage,estimate,simulation", 30)' \
		'expected_subset = core_required | non_core' \
		'if not expected_subset.issubset(all_names):' \
		'    raise SystemExit(f"all 4 profiles: missing expected tools: {sorted(expected_subset - all_names)}")' \
		'if not (core_names < all_names):' \
		'    raise SystemExit("all 4 profiles: expected strict superset of default core tools")' \
		'print("  MCP stdio smoke OK: all 4 profiles (30 tools)")' \
		| python3 - "./$(BINARY)" "$$tmpdir"

release: vet test build release-build release-checksums check-size ## Run full checks and build v0.2.0 release artifacts

clean: ## Remove build artifacts
	rm -rf bin $(DIST_DIR) web/dist

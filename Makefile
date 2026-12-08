BINARY := bin/gpuvortex
DIST_DIR := dist
VERSION ?= v0.1.0
LDFLAGS := -s -w
MAX_BINARY_MB ?= 50
PLATFORMS := linux/amd64 linux/arm64 darwin/arm64

.PHONY: help dev-api dev-web build-api build-web build test test-api test-web test-e2e vet clean release-build release-checksums check-size release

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

check-size: ## Report release binary sizes and enforce < 50 MB (MAX_BINARY_MB) budget
	@max_bytes=$$(( $(MAX_BINARY_MB) * 1024 * 1024 )); \
	for bin in $(DIST_DIR)/gpuvortex-$(VERSION)-*; do \
		[ -f "$$bin" ] || continue; \
		case "$$bin" in *SHA256SUMS*) continue ;; esac; \
		bytes=$$(wc -c < "$$bin" | tr -d ' '); \
		mb=$$(awk "BEGIN {printf \"%.2f\", $$bytes / (1024*1024)}"); \
		printf "  %-42s %6s MB (%s bytes) [< %d MB OK]\n" "$$bin" "$$mb" "$$bytes" "$(MAX_BINARY_MB)"; \
		if [ "$$bytes" -gt "$$max_bytes" ]; then \
			echo "ERROR: $$bin exceeds MAX_BINARY_MB=$(MAX_BINARY_MB)"; \
			exit 1; \
		fi; \
	done

release: vet test build release-build release-checksums check-size ## Run full checks and build v0.1.0 release artifacts

clean: ## Remove build artifacts
	rm -rf bin $(DIST_DIR) web/dist

BINARY := bin/gpuvortex

.PHONY: help dev-api dev-web build-api build-web build test test-api test-web test-e2e vet clean

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z0-9_-]+:.*?##/ {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

dev-api: ## Run the Go control plane API server
	go run ./cmd/gpuvortex

dev-web: ## Run the Vite TypeScript dev server
	npm --prefix web run dev

build-api: ## Build static Go binary
	mkdir -p bin
	CGO_ENABLED=0 go build -o $(BINARY) ./cmd/gpuvortex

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

clean: ## Remove build artifacts
	rm -rf bin web/dist

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package config

import "testing"

func TestLoadDefaultsAndFlags(t *testing.T) {
	t.Setenv("GPUVORTEX_K8S_MODE", "")
	t.Setenv("GPUVORTEX_STORE_MODE", "")
	t.Setenv("GPUVORTEX_SQLITE_PATH", "")
	t.Setenv("GPUVORTEX_KUBECONFIG", "")
	t.Setenv("KUBECONFIG", "")
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_MODE", "")
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_PREFIX", "")
	t.Setenv("GPUVORTEX_INSTANCE_ID", "")
	t.Setenv("GPUVORTEX_PROMETHEUS_URL", "")
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "")
	t.Setenv("GPUVORTEX_AISIMULATE_MODE", "")
	t.Setenv("GPUVORTEX_AISIMULATE_URL", "")
	t.Setenv("GPUVORTEX_AISIMULATE_TOKEN", "")
	t.Setenv("GPUVORTEX_AISIMULATE_BIN", "")
	t.Setenv("GPUVORTEX_AISIMULATE_MAX_CONCURRENCY", "")
	t.Setenv("GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS", "")
	t.Setenv("GPUVORTEX_SIMULATION_MODE", "")
	t.Setenv("GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS", "")
	t.Setenv("GPUVORTEX_AIPERF_IMAGE", "")
	t.Setenv("GPUVORTEX_SIMULATION_DATA_DIR", "")
	t.Setenv("GPUVORTEX_MCP_PROFILES", "")
	t.Setenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES", "")
	t.Setenv("GPUVORTEX_CORS_ORIGINS", "")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs defaults: %v", err)
	}
	if cfg.K8sMode != K8sModeStub || cfg.StoreMode != StoreModeMemory {
		t.Fatalf("unexpected default modes: k8s=%q store=%q", cfg.K8sMode, cfg.StoreMode)
	}
	if cfg.NamespacePoolMode != NamespacePoolModeDynamic || cfg.NamespacePoolPrefix != DefaultNamespacePoolPrefix {
		t.Fatalf("unexpected default pool settings: mode=%q prefix=%q", cfg.NamespacePoolMode, cfg.NamespacePoolPrefix)
	}
	if cfg.InstanceID == "" {
		t.Fatal("expected non-empty default InstanceID")
	}
	if cfg.PrometheusURL != "" || cfg.DeleteSyncTimeoutSeconds != DefaultDeleteSyncTimeoutSeconds {
		t.Fatalf("unexpected default telemetry/delete settings: prom=%q timeout=%d", cfg.PrometheusURL, cfg.DeleteSyncTimeoutSeconds)
	}
	if cfg.AISimulateMode != AISimulateModeStub || cfg.AISimulateURL != "" || cfg.AISimulateToken != "" || cfg.AISimulateBin != "" || cfg.AISimulateMaxConcurrency != DefaultAISimulateMaxConcurrency || cfg.AISimulateTimeoutSeconds != DefaultAISimulateTimeoutSeconds {
		t.Fatalf("unexpected default aisimulate settings: %+v", cfg)
	}
	if cfg.SimulationMode != SimulationModeStub ||
		cfg.SimulationStartupTimeoutSeconds != DefaultSimulationStartupTimeoutSeconds ||
		cfg.AIPerfImage != DefaultAIPerfImage ||
		cfg.SimulationDataDir != DefaultSimulationDataDir {
		t.Fatalf("unexpected default simulation settings: %+v", cfg)
	}
	if len(cfg.MCPProfiles) != 1 || cfg.MCPProfiles[0] != MCPProfileCore {
		t.Fatalf("unexpected default MCPProfiles: %+v", cfg.MCPProfiles)
	}
	if len(cfg.MCPStoragePathPrefixes) != 0 {
		t.Fatalf("expected empty default MCPStoragePathPrefixes, got %+v", cfg.MCPStoragePathPrefixes)
	}
	if len(cfg.CORSOrigins) != 0 {
		t.Fatalf("expected empty default CORSOrigins, got %+v", cfg.CORSOrigins)
	}

	cfg, err = LoadFromArgs([]string{
		"--k8s-mode=kube",
		"--kubeconfig=/tmp/kube.yaml",
		"--store-mode=sqlite",
		"--sqlite-path=/var/lib/gpuvortex/state.db",
		"--namespace-pool-mode=pool",
		"--namespace-pool-prefix=custom-pool-",
		"--instance-id=ctrl-a",
		"--prometheus-url=http://prom.monitoring.svc:9090/",
		"--delete-sync-timeout-seconds=60",
		"--aisimulate-mode=http",
		"--aisimulate-url=http://aisim.internal:9001/",
		"--aisimulate-token=sidecar-flag-token",
		"--aisimulate-bin=/usr/local/bin/aisimulate",
		"--aisimulate-max-concurrency=4",
		"--aisimulate-timeout-seconds=90",
		"--simulation-mode=incluster",
		"--simulation-startup-timeout-seconds=120",
		"--aiperf-image=registry.local/aiperf:0.14.0",
		"--simulation-data-dir=/var/lib/gpuvortex/sims",
	})
	if err != nil {
		t.Fatalf("LoadFromArgs flags: %v", err)
	}
	if cfg.K8sMode != K8sModeKube || cfg.Kubeconfig != "/tmp/kube.yaml" {
		t.Fatalf("unexpected k8s flag override: %+v", cfg)
	}
	if cfg.StoreMode != StoreModeSQLite || cfg.SQLitePath != "/var/lib/gpuvortex/state.db" {
		t.Fatalf("unexpected store flag override: %+v", cfg)
	}
	if cfg.NamespacePoolMode != NamespacePoolModePool || cfg.NamespacePoolPrefix != "custom-pool-" || cfg.InstanceID != "ctrl-a" {
		t.Fatalf("unexpected pool flag override: %+v", cfg)
	}
	if cfg.PrometheusURL != "http://prom.monitoring.svc:9090" || cfg.DeleteSyncTimeoutSeconds != 60 {
		t.Fatalf("unexpected prom/delete flag override: %+v", cfg)
	}
	if cfg.AISimulateMode != AISimulateModeHTTP || cfg.AISimulateURL != "http://aisim.internal:9001" || cfg.AISimulateToken != "sidecar-flag-token" || cfg.AISimulateBin != "/usr/local/bin/aisimulate" || cfg.AISimulateMaxConcurrency != 4 || cfg.AISimulateTimeoutSeconds != 90 {
		t.Fatalf("unexpected aisimulate flag override: %+v", cfg)
	}
	if cfg.SimulationMode != SimulationModeInCluster ||
		cfg.SimulationStartupTimeoutSeconds != 120 ||
		cfg.AIPerfImage != "registry.local/aiperf:0.14.0" ||
		cfg.SimulationDataDir != "/var/lib/gpuvortex/sims" {
		t.Fatalf("unexpected simulation flag override: %+v", cfg)
	}
}

func TestLoadPoolAndTelemetryEnvValidation(t *testing.T) {
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_MODE", "POOL")
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_PREFIX", "gv-slot-")
	t.Setenv("GPUVORTEX_INSTANCE_ID", "instance-01")
	t.Setenv("GPUVORTEX_PROMETHEUS_URL", "https://prom.example.com/")
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "30")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs env: %v", err)
	}
	if cfg.NamespacePoolMode != NamespacePoolModePool || cfg.NamespacePoolPrefix != "gv-slot-" || cfg.InstanceID != "instance-01" {
		t.Fatalf("unexpected env pool config: %+v", cfg)
	}
	if cfg.PrometheusURL != "https://prom.example.com" || cfg.DeleteSyncTimeoutSeconds != 30 {
		t.Fatalf("unexpected env prom/delete config: %+v", cfg)
	}

	// Non-numeric timeout env fails validation unless overridden by a valid CLI flag.
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "abc")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for non-integer GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS")
	}
	overridden, err := LoadFromArgs([]string{"--delete-sync-timeout-seconds=15"})
	if err != nil || overridden.DeleteSyncTimeoutSeconds != 15 {
		t.Fatalf("expected flag override to recover from invalid env timeout, got cfg=%+v err=%v", overridden, err)
	}

	// Invalid values are rejected cleanly.
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "")
	if _, err := LoadFromArgs([]string{"--namespace-pool-mode=static"}); err == nil {
		t.Fatal("expected error for invalid namespace pool mode")
	}
	if _, err := LoadFromArgs([]string{"--delete-sync-timeout-seconds=0"}); err == nil {
		t.Fatal("expected error for delete sync timeout < 1")
	}
	if _, err := LoadFromArgs([]string{"--prometheus-url=ftp://prom.local"}); err == nil {
		t.Fatal("expected error for invalid prometheus URL scheme")
	}
	if _, err := LoadFromArgs([]string{"--prometheus-url=http://"}); err == nil {
		t.Fatal("expected error for prometheus URL without host")
	}
}

func TestLoadAutoEnablesSQLiteWhenPathSet(t *testing.T) {
	t.Setenv("GPUVORTEX_STORE_MODE", "")
	t.Setenv("GPUVORTEX_SQLITE_PATH", "/tmp/gv.db")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs: %v", err)
	}
	if cfg.StoreMode != StoreModeSQLite || cfg.SQLitePath != "/tmp/gv.db" {
		t.Fatalf("expected sqlite mode when path is set, got %+v", cfg)
	}
}

func TestLoadRejectsInvalidModes(t *testing.T) {
	if _, err := LoadFromArgs([]string{"--k8s-mode=invalid"}); err == nil {
		t.Fatal("expected error for invalid k8s mode")
	}
	if _, err := LoadFromArgs([]string{"--store-mode=invalid"}); err == nil {
		t.Fatal("expected error for invalid store mode")
	}
}

func TestLoadAISimulateEnvAndValidation(t *testing.T) {
	t.Setenv("GPUVORTEX_AISIMULATE_MODE", "SUBPROCESS")
	t.Setenv("GPUVORTEX_AISIMULATE_URL", "https://sim.example.com/")
	t.Setenv("GPUVORTEX_AISIMULATE_TOKEN", " sidecar-env-token ")
	t.Setenv("GPUVORTEX_AISIMULATE_BIN", " /opt/sim/aisim ")
	t.Setenv("GPUVORTEX_AISIMULATE_MAX_CONCURRENCY", "6")
	t.Setenv("GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS", "45")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs aisimulate env: %v", err)
	}
	if cfg.AISimulateMode != AISimulateModeSubprocess || cfg.AISimulateURL != "https://sim.example.com" || cfg.AISimulateToken != "sidecar-env-token" || cfg.AISimulateBin != "/opt/sim/aisim" || cfg.AISimulateMaxConcurrency != 6 || cfg.AISimulateTimeoutSeconds != 45 {
		t.Fatalf("unexpected aisimulate env config: %+v", cfg)
	}

	// Non-integer env values fail validation unless overridden by valid CLI flags.
	t.Setenv("GPUVORTEX_AISIMULATE_MAX_CONCURRENCY", "bad")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for non-integer GPUVORTEX_AISIMULATE_MAX_CONCURRENCY")
	}
	recovered, err := LoadFromArgs([]string{"--aisimulate-max-concurrency=3"})
	if err != nil || recovered.AISimulateMaxConcurrency != 3 {
		t.Fatalf("expected flag override to recover max concurrency, got cfg=%+v err=%v", recovered, err)
	}
	t.Setenv("GPUVORTEX_AISIMULATE_MAX_CONCURRENCY", "")

	t.Setenv("GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS", "bad")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for non-integer GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS")
	}
	recovered, err = LoadFromArgs([]string{"--aisimulate-timeout-seconds=15"})
	if err != nil || recovered.AISimulateTimeoutSeconds != 15 {
		t.Fatalf("expected flag override to recover timeout seconds, got cfg=%+v err=%v", recovered, err)
	}
	t.Setenv("GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS", "")

	// Empty URL in http mode is permitted so UnavailableProvider can start and report available=false.
	t.Setenv("GPUVORTEX_AISIMULATE_URL", "")
	httpEmpty, err := LoadFromArgs([]string{"--aisimulate-mode=http"})
	if err != nil || httpEmpty.AISimulateMode != AISimulateModeHTTP || httpEmpty.AISimulateURL != "" {
		t.Fatalf("expected empty URL in http mode to succeed, got cfg=%+v err=%v", httpEmpty, err)
	}

	// Reject unknown modes, invalid bounds, and malformed URLs.
	for _, args := range [][]string{
		{"--aisimulate-mode=unknown"},
		{"--aisimulate-max-concurrency=0"},
		{"--aisimulate-max-concurrency=-1"},
		{"--aisimulate-timeout-seconds=0"},
		{"--aisimulate-timeout-seconds=4"},
		{"--aisimulate-url=ftp://sim.local"},
		{"--aisimulate-url=http://"},
	} {
		if _, err := LoadFromArgs(args); err == nil {
			t.Fatalf("expected error for args %v", args)
		}
	}
}

func TestLoadSimulationEnvValidation(t *testing.T) {
	t.Setenv("GPUVORTEX_SIMULATION_MODE", "INCLUSTER")
	t.Setenv("GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS", "300")
	t.Setenv("GPUVORTEX_AIPERF_IMAGE", "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0")
	t.Setenv("GPUVORTEX_SIMULATION_DATA_DIR", "./tmp/sims")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs simulation env: %v", err)
	}
	if cfg.SimulationMode != SimulationModeInCluster ||
		cfg.SimulationStartupTimeoutSeconds != 300 ||
		cfg.AIPerfImage != "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0" ||
		cfg.SimulationDataDir != "./tmp/sims" {
		t.Fatalf("unexpected simulation env config: %+v", cfg)
	}

	// Non-numeric timeout env fails validation unless overridden by a valid CLI flag.
	t.Setenv("GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS", "not-a-number")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for non-integer GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS")
	}
	recovered, err := LoadFromArgs([]string{"--simulation-startup-timeout-seconds=15"})
	if err != nil || recovered.SimulationStartupTimeoutSeconds != 15 {
		t.Fatalf("expected flag override recovery, got cfg=%+v err=%v", recovered, err)
	}

	t.Setenv("GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS", "")
	t.Setenv("GPUVORTEX_SIMULATION_MODE", "")
	t.Setenv("GPUVORTEX_AIPERF_IMAGE", "")
	t.Setenv("GPUVORTEX_SIMULATION_DATA_DIR", "")

	for _, args := range [][]string{
		{"--simulation-mode=remote"},
		{"--simulation-startup-timeout-seconds=4"},
		{"--simulation-startup-timeout-seconds=0"},
		{"--aiperf-image=nvcr.io/bad image:0.14.0"},
		{"--simulation-data-dir=../escape"},
		{"--simulation-data-dir=/var/../etc"},
		{"--simulation-data-dir=/"},
	} {
		if _, err := LoadFromArgs(args); err == nil {
			t.Fatalf("expected validation error for args %v", args)
		}
	}
}

func TestLoadMCPProfilesAndCORSOrigins(t *testing.T) {
	t.Setenv("GPUVORTEX_MCP_PROFILES", "core, STORAGE, estimate, core, simulation")
	t.Setenv("GPUVORTEX_CORS_ORIGINS", "https://console.example.com/, http://localhost:5173, https://console.example.com")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs mcp/cors env: %v", err)
	}
	wantProfiles := []string{MCPProfileCore, MCPProfileStorage, MCPProfileEstimate, MCPProfileSimulation}
	if len(cfg.MCPProfiles) != len(wantProfiles) {
		t.Fatalf("expected profiles %v, got %v", wantProfiles, cfg.MCPProfiles)
	}
	for i := range wantProfiles {
		if cfg.MCPProfiles[i] != wantProfiles[i] {
			t.Fatalf("expected profiles %v, got %v", wantProfiles, cfg.MCPProfiles)
		}
	}
	if len(cfg.CORSOrigins) != 2 || cfg.CORSOrigins[0] != "https://console.example.com" || cfg.CORSOrigins[1] != "http://localhost:5173" {
		t.Fatalf("unexpected CORSOrigins: %+v", cfg.CORSOrigins)
	}

	// Flag override recovers from invalid env values.
	t.Setenv("GPUVORTEX_MCP_PROFILES", "core,bogus")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for unknown MCP profile")
	}
	recovered, err := LoadFromArgs([]string{"--mcp-profiles=core,storage"})
	if err != nil || len(recovered.MCPProfiles) != 2 || recovered.MCPProfiles[1] != MCPProfileStorage {
		t.Fatalf("expected flag override to recover MCP profiles, got cfg=%+v err=%v", recovered.MCPProfiles, err)
	}

	// Reject malformed profiles and unsafe/malformed CORS origins.
	t.Setenv("GPUVORTEX_MCP_PROFILES", "")
	t.Setenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES", "")
	t.Setenv("GPUVORTEX_CORS_ORIGINS", "")
	if _, err := LoadFromArgs([]string{"--mcp-profiles=,"}); err == nil {
		t.Fatal("expected error for empty comma-only MCP profiles")
	}
	for _, badOrigin := range []string{"*", "https://a.example.com,*", "ftp://a.example.com", "https://a.example.com/path", "https://a.example.com?x=1", "not-a-url"} {
		if _, err := LoadFromArgs([]string{"--cors-origins=" + badOrigin}); err == nil {
			t.Fatalf("expected error for invalid CORS origin %q", badOrigin)
		}
	}
}

func TestLoadMCPStoragePathPrefixes(t *testing.T) {
	t.Setenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES", " /mnt/models/, /data/cache, /mnt/models ")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs storage prefixes env: %v", err)
	}
	want := []string{"/mnt/models", "/data/cache"}
	if len(cfg.MCPStoragePathPrefixes) != len(want) || cfg.MCPStoragePathPrefixes[0] != want[0] || cfg.MCPStoragePathPrefixes[1] != want[1] {
		t.Fatalf("expected prefixes %v, got %v", want, cfg.MCPStoragePathPrefixes)
	}

	// Flag override recovers from invalid env value.
	t.Setenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES", "relative/path")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for relative path prefix")
	}
	recovered, err := LoadFromArgs([]string{"--mcp-storage-path-prefixes=/var/gpuvortex/models/"})
	if err != nil || len(recovered.MCPStoragePathPrefixes) != 1 || recovered.MCPStoragePathPrefixes[0] != "/var/gpuvortex/models" {
		t.Fatalf("expected flag override to recover prefixes, got %v err=%v", recovered.MCPStoragePathPrefixes, err)
	}

	t.Setenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES", "")
	for _, bad := range []string{",", "models", "/", "/mnt/../etc", "/mnt/a;rm", "/mnt/with space", "/mnt/$HOME"} {
		if _, err := LoadFromArgs([]string{"--mcp-storage-path-prefixes=" + bad}); err == nil {
			t.Fatalf("expected error for invalid storage path prefix %q", bad)
		}
	}
}

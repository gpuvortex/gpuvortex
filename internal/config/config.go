// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package config

import (
	"crypto/rand"
	"encoding/hex"
	"flag"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	K8sModeStub = "stub"
	K8sModeKube = "kube"

	StoreModeMemory = "memory"
	StoreModeSQLite = "sqlite"

	SimulationModeStub                     = "stub"
	SimulationModeInCluster                = "incluster"
	DefaultSimulationStartupTimeoutSeconds = 600
	MinSimulationStartupTimeoutSeconds     = 5
	DefaultAIPerfImage                     = "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0"
	DefaultSimulationDataDir               = "./data/simulations"

	NamespacePoolModeDynamic        = "dynamic"
	NamespacePoolModePool           = "pool"
	DefaultNamespacePoolPrefix      = "gpuvortex-run-pool-"
	DefaultDeleteSyncTimeoutSeconds = 45

	AISimulateModeStub       = "stub"
	AISimulateModeHTTP       = "http"
	AISimulateModeSubprocess = "subprocess"

	DefaultAISimulateMaxConcurrency = 2
	DefaultAISimulateTimeoutSeconds = 120
	MinAISimulateTimeoutSeconds     = 5

	MCPProfileCore       = "core"
	MCPProfileStorage    = "storage"
	MCPProfileEstimate   = "estimate"
	MCPProfileSimulation = "simulation"
)

// Config holds runtime settings loaded from GPUVORTEX_* environment variables and CLI flags.
type Config struct {
	Addr                            string
	AdminUsername                   string
	AdminPassword                   string
	UsingDefaultPass                bool
	SessionSecret                   []byte
	NamespacePrefix                 string
	NamespacePoolMode               string
	NamespacePoolPrefix             string
	InstanceID                      string
	PrometheusURL                   string
	DeleteSyncTimeoutSeconds        int
	StorageNamespace                string
	StaticDir                       string
	K8sMode                         string
	Kubeconfig                      string
	StoreMode                       string
	SQLitePath                      string
	AISimulateMode                  string
	AISimulateURL                   string
	AISimulateToken                 string
	AISimulateBin                   string
	AISimulateMaxConcurrency        int
	AISimulateTimeoutSeconds        int
	SimulationMode                  string
	SimulationStartupTimeoutSeconds int
	AIPerfImage                     string
	SimulationDataDir               string
	MCPProfiles                     []string
	MCPStoragePathPrefixes          []string
	CORSOrigins                     []string
}

// Load reads Config from the process environment with safe development defaults.
func Load() Config {
	adminPass := os.Getenv("GPUVORTEX_ADMIN_PASSWORD")
	usingDefault := false
	if adminPass == "" {
		adminPass = "admin"
		usingDefault = true
	}

	secretRaw := os.Getenv("GPUVORTEX_SESSION_SECRET")
	var secret []byte
	if secretRaw != "" {
		secret = []byte(secretRaw)
	} else {
		buf := make([]byte, 32)
		_, _ = rand.Read(buf)
		secret = []byte(hex.EncodeToString(buf))
	}

	sqlitePath := strings.TrimSpace(os.Getenv("GPUVORTEX_SQLITE_PATH"))
	storeMode := strings.ToLower(strings.TrimSpace(os.Getenv("GPUVORTEX_STORE_MODE")))
	if storeMode == "" {
		if sqlitePath != "" {
			storeMode = StoreModeSQLite
		} else {
			storeMode = StoreModeMemory
		}
	}
	if storeMode == StoreModeSQLite && sqlitePath == "" {
		sqlitePath = "gpuvortex.db"
	}

	k8sMode := strings.ToLower(strings.TrimSpace(envOr("GPUVORTEX_K8S_MODE", K8sModeStub)))
	kubeconfig := strings.TrimSpace(os.Getenv("GPUVORTEX_KUBECONFIG"))
	if kubeconfig == "" {
		kubeconfig = strings.TrimSpace(os.Getenv("KUBECONFIG"))
	}

	poolMode := strings.ToLower(strings.TrimSpace(envOr("GPUVORTEX_NAMESPACE_POOL_MODE", NamespacePoolModeDynamic)))
	poolPrefix := strings.TrimSpace(envOr("GPUVORTEX_NAMESPACE_POOL_PREFIX", DefaultNamespacePoolPrefix))
	instanceID := strings.TrimSpace(os.Getenv("GPUVORTEX_INSTANCE_ID"))
	if instanceID == "" {
		instanceID = defaultInstanceID()
	}
	prometheusURL := strings.TrimRight(strings.TrimSpace(os.Getenv("GPUVORTEX_PROMETHEUS_URL")), "/")

	deleteSyncTimeout := DefaultDeleteSyncTimeoutSeconds
	if raw := strings.TrimSpace(os.Getenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			deleteSyncTimeout = -1
		} else {
			deleteSyncTimeout = parsed
		}
	}

	aiSimMode := strings.ToLower(strings.TrimSpace(envOr("GPUVORTEX_AISIMULATE_MODE", AISimulateModeStub)))
	aiSimURL := strings.TrimRight(strings.TrimSpace(os.Getenv("GPUVORTEX_AISIMULATE_URL")), "/")
	aiSimToken := strings.TrimSpace(os.Getenv("GPUVORTEX_AISIMULATE_TOKEN"))
	aiSimBin := strings.TrimSpace(os.Getenv("GPUVORTEX_AISIMULATE_BIN"))

	aiSimMaxConcurrency := DefaultAISimulateMaxConcurrency
	if raw := strings.TrimSpace(os.Getenv("GPUVORTEX_AISIMULATE_MAX_CONCURRENCY")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			aiSimMaxConcurrency = -1
		} else {
			aiSimMaxConcurrency = parsed
		}
	}

	aiSimTimeout := DefaultAISimulateTimeoutSeconds
	if raw := strings.TrimSpace(os.Getenv("GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			aiSimTimeout = -1
		} else {
			aiSimTimeout = parsed
		}
	}

	simMode := strings.ToLower(strings.TrimSpace(envOr("GPUVORTEX_SIMULATION_MODE", SimulationModeStub)))
	simStartupTimeout := DefaultSimulationStartupTimeoutSeconds
	if raw := strings.TrimSpace(os.Getenv("GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			simStartupTimeout = -1
		} else {
			simStartupTimeout = parsed
		}
	}
	aiperfImage := strings.TrimSpace(envOr("GPUVORTEX_AIPERF_IMAGE", DefaultAIPerfImage))
	simDataDir := strings.TrimSpace(envOr("GPUVORTEX_SIMULATION_DATA_DIR", DefaultSimulationDataDir))

	mcpProfiles, err := parseMCPProfiles(envOr("GPUVORTEX_MCP_PROFILES", MCPProfileCore))
	if err != nil {
		mcpProfiles = []string{MCPProfileCore}
	}
	mcpStoragePathPrefixes, err := parseMCPStoragePathPrefixes(os.Getenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES"))
	if err != nil {
		mcpStoragePathPrefixes = nil
	}
	corsOrigins, err := parseCORSOrigins(os.Getenv("GPUVORTEX_CORS_ORIGINS"))
	if err != nil {
		corsOrigins = nil
	}

	return Config{
		Addr:                            envOr("GPUVORTEX_ADDR", ":8080"),
		AdminUsername:                   envOr("GPUVORTEX_ADMIN_USERNAME", "admin"),
		AdminPassword:                   adminPass,
		UsingDefaultPass:                usingDefault,
		SessionSecret:                   secret,
		NamespacePrefix:                 envOr("GPUVORTEX_NAMESPACE_PREFIX", "gpuvortex-run-"),
		NamespacePoolMode:               poolMode,
		NamespacePoolPrefix:             poolPrefix,
		InstanceID:                      instanceID,
		PrometheusURL:                   prometheusURL,
		DeleteSyncTimeoutSeconds:        deleteSyncTimeout,
		StorageNamespace:                envOr("GPUVORTEX_STORAGE_NAMESPACE", "gpuvortex-storage"),
		StaticDir:                       os.Getenv("GPUVORTEX_STATIC_DIR"),
		K8sMode:                         k8sMode,
		Kubeconfig:                      kubeconfig,
		StoreMode:                       storeMode,
		SQLitePath:                      sqlitePath,
		AISimulateMode:                  aiSimMode,
		AISimulateURL:                   aiSimURL,
		AISimulateToken:                 aiSimToken,
		AISimulateBin:                   aiSimBin,
		AISimulateMaxConcurrency:        aiSimMaxConcurrency,
		AISimulateTimeoutSeconds:        aiSimTimeout,
		SimulationMode:                  simMode,
		SimulationStartupTimeoutSeconds: simStartupTimeout,
		AIPerfImage:                     aiperfImage,
		SimulationDataDir:               simDataDir,
		MCPProfiles:                     mcpProfiles,
		MCPStoragePathPrefixes:          mcpStoragePathPrefixes,
		CORSOrigins:                     corsOrigins,
	}
}

// LoadFromArgs loads environment configuration and applies CLI flag overrides.
func LoadFromArgs(args []string) (Config, error) {
	cfg := Load()
	fs := flag.NewFlagSet("gpuvortex", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	fs.StringVar(&cfg.Addr, "addr", cfg.Addr, "HTTP listen address")
	fs.StringVar(&cfg.AdminUsername, "admin-username", cfg.AdminUsername, "Administrator username")
	fs.StringVar(&cfg.AdminPassword, "admin-password", cfg.AdminPassword, "Administrator password")
	fs.StringVar(&cfg.NamespacePrefix, "namespace-prefix", cfg.NamespacePrefix, "Workload namespace prefix")
	fs.StringVar(&cfg.NamespacePoolMode, "namespace-pool-mode", cfg.NamespacePoolMode, "Namespace allocation mode: dynamic or pool")
	fs.StringVar(&cfg.NamespacePoolPrefix, "namespace-pool-prefix", cfg.NamespacePoolPrefix, "Pooled namespace prefix")
	fs.StringVar(&cfg.InstanceID, "instance-id", cfg.InstanceID, "Control-plane instance identifier for namespace Lease ownership")
	fs.StringVar(&cfg.PrometheusURL, "prometheus-url", cfg.PrometheusURL, "Optional Prometheus base URL for live telemetry probing")
	fs.IntVar(&cfg.DeleteSyncTimeoutSeconds, "delete-sync-timeout-seconds", cfg.DeleteSyncTimeoutSeconds, "Seconds to wait synchronously for deployment deletion before returning 202")
	fs.StringVar(&cfg.StorageNamespace, "storage-namespace", cfg.StorageNamespace, "Storage namespace")
	fs.StringVar(&cfg.StaticDir, "static-dir", cfg.StaticDir, "Built frontend static directory")
	fs.StringVar(&cfg.K8sMode, "k8s-mode", cfg.K8sMode, "Kubernetes client mode: stub or kube")
	fs.StringVar(&cfg.Kubeconfig, "kubeconfig", cfg.Kubeconfig, "Path to kubeconfig file")
	fs.StringVar(&cfg.StoreMode, "store-mode", cfg.StoreMode, "Persistence backend: memory or sqlite")
	fs.StringVar(&cfg.SQLitePath, "sqlite-path", cfg.SQLitePath, "SQLite database file path")
	fs.StringVar(&cfg.AISimulateMode, "aisimulate-mode", cfg.AISimulateMode, "AISimulate provider mode: stub, http, or subprocess")
	fs.StringVar(&cfg.AISimulateURL, "aisimulate-url", cfg.AISimulateURL, "AISimulate HTTP sidecar base URL")
	fs.StringVar(&cfg.AISimulateToken, "aisimulate-token", cfg.AISimulateToken, "Optional Bearer token for AISimulate HTTP sidecar authentication")
	fs.StringVar(&cfg.AISimulateBin, "aisimulate-bin", cfg.AISimulateBin, "AISimulate subprocess binary path")
	fs.IntVar(&cfg.AISimulateMaxConcurrency, "aisimulate-max-concurrency", cfg.AISimulateMaxConcurrency, "Maximum concurrent AISimulate estimate executions")
	fs.IntVar(&cfg.AISimulateTimeoutSeconds, "aisimulate-timeout-seconds", cfg.AISimulateTimeoutSeconds, "Hard deadline in seconds for AISimulate estimate executions")
	fs.StringVar(&cfg.SimulationMode, "simulation-mode", cfg.SimulationMode, "Simulation runner mode: stub or incluster")
	fs.IntVar(&cfg.SimulationStartupTimeoutSeconds, "simulation-startup-timeout-seconds", cfg.SimulationStartupTimeoutSeconds, "Seconds to wait for the simulation runner container to enter Running state")
	fs.StringVar(&cfg.AIPerfImage, "aiperf-image", cfg.AIPerfImage, "AIPerf container image for in-cluster simulations")
	fs.StringVar(&cfg.SimulationDataDir, "simulation-data-dir", cfg.SimulationDataDir, "Restricted directory for copied simulation artifacts")
	rawMCPProfiles := envOr("GPUVORTEX_MCP_PROFILES", MCPProfileCore)
	rawMCPStoragePathPrefixes := os.Getenv("GPUVORTEX_MCP_STORAGE_PATH_PREFIXES")
	rawCORSOrigins := os.Getenv("GPUVORTEX_CORS_ORIGINS")
	fs.StringVar(&rawMCPProfiles, "mcp-profiles", rawMCPProfiles, "Comma-separated enabled MCP profiles: core,storage,estimate,simulation")
	fs.StringVar(&rawMCPStoragePathPrefixes, "mcp-storage-path-prefixes", rawMCPStoragePathPrefixes, "Optional comma-separated absolute path prefixes allowed for local-disk volume creation via MCP")
	fs.StringVar(&rawCORSOrigins, "cors-origins", rawCORSOrigins, "Optional comma-separated exact CORS origin allowlist")

	if err := fs.Parse(args); err != nil {
		return Config{}, err
	}

	// Re-evaluate default password warning if password was overridden via flag.
	if os.Getenv("GPUVORTEX_ADMIN_PASSWORD") == "" && cfg.AdminPassword != "admin" {
		cfg.UsingDefaultPass = false
	}

	cfg.K8sMode = strings.ToLower(strings.TrimSpace(cfg.K8sMode))
	switch cfg.K8sMode {
	case K8sModeStub, K8sModeKube:
	default:
		return Config{}, fmt.Errorf("unsupported k8s mode %q (expected %q or %q)", cfg.K8sMode, K8sModeStub, K8sModeKube)
	}

	cfg.StoreMode = strings.ToLower(strings.TrimSpace(cfg.StoreMode))
	switch cfg.StoreMode {
	case StoreModeMemory:
	case StoreModeSQLite:
		if strings.TrimSpace(cfg.SQLitePath) == "" {
			cfg.SQLitePath = "gpuvortex.db"
		}
	default:
		return Config{}, fmt.Errorf("unsupported store mode %q (expected %q or %q)", cfg.StoreMode, StoreModeMemory, StoreModeSQLite)
	}

	cfg.NamespacePoolMode = strings.ToLower(strings.TrimSpace(cfg.NamespacePoolMode))
	switch cfg.NamespacePoolMode {
	case NamespacePoolModeDynamic, NamespacePoolModePool:
	default:
		return Config{}, fmt.Errorf("unsupported namespace pool mode %q (expected %q or %q)", cfg.NamespacePoolMode, NamespacePoolModeDynamic, NamespacePoolModePool)
	}

	cfg.NamespacePoolPrefix = strings.TrimSpace(cfg.NamespacePoolPrefix)
	if cfg.NamespacePoolPrefix == "" {
		cfg.NamespacePoolPrefix = DefaultNamespacePoolPrefix
	}

	cfg.InstanceID = strings.TrimSpace(cfg.InstanceID)
	if cfg.InstanceID == "" {
		cfg.InstanceID = defaultInstanceID()
	}

	if cfg.DeleteSyncTimeoutSeconds < 1 {
		return Config{}, fmt.Errorf("delete sync timeout seconds must be >= 1, got %d", cfg.DeleteSyncTimeoutSeconds)
	}

	cfg.PrometheusURL = strings.TrimRight(strings.TrimSpace(cfg.PrometheusURL), "/")
	if cfg.PrometheusURL != "" {
		u, err := url.Parse(cfg.PrometheusURL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return Config{}, fmt.Errorf("invalid prometheus URL: must be an absolute http:// or https:// URL with host")
		}
	}

	cfg.AISimulateMode = strings.ToLower(strings.TrimSpace(cfg.AISimulateMode))
	switch cfg.AISimulateMode {
	case AISimulateModeStub, AISimulateModeHTTP, AISimulateModeSubprocess:
	default:
		return Config{}, fmt.Errorf("unsupported aisimulate mode %q (expected %q, %q, or %q)", cfg.AISimulateMode, AISimulateModeStub, AISimulateModeHTTP, AISimulateModeSubprocess)
	}

	cfg.AISimulateURL = strings.TrimRight(strings.TrimSpace(cfg.AISimulateURL), "/")
	if cfg.AISimulateURL != "" {
		u, err := url.Parse(cfg.AISimulateURL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return Config{}, fmt.Errorf("invalid aisimulate URL: must be an absolute http:// or https:// URL with host")
		}
	}

	cfg.AISimulateToken = strings.TrimSpace(cfg.AISimulateToken)
	cfg.AISimulateBin = strings.TrimSpace(cfg.AISimulateBin)

	if cfg.AISimulateMaxConcurrency < 1 {
		return Config{}, fmt.Errorf("aisimulate max concurrency must be >= 1, got %d", cfg.AISimulateMaxConcurrency)
	}

	if cfg.AISimulateTimeoutSeconds < MinAISimulateTimeoutSeconds {
		return Config{}, fmt.Errorf("aisimulate timeout seconds must be >= %d, got %d", MinAISimulateTimeoutSeconds, cfg.AISimulateTimeoutSeconds)
	}

	cfg.SimulationMode = strings.ToLower(strings.TrimSpace(cfg.SimulationMode))
	switch cfg.SimulationMode {
	case SimulationModeStub, SimulationModeInCluster:
	default:
		return Config{}, fmt.Errorf("unsupported simulation mode %q (expected %q or %q)", cfg.SimulationMode, SimulationModeStub, SimulationModeInCluster)
	}

	if cfg.SimulationStartupTimeoutSeconds < MinSimulationStartupTimeoutSeconds {
		return Config{}, fmt.Errorf("simulation startup timeout seconds must be >= %d, got %d", MinSimulationStartupTimeoutSeconds, cfg.SimulationStartupTimeoutSeconds)
	}

	cfg.AIPerfImage = strings.TrimSpace(cfg.AIPerfImage)
	if cfg.AIPerfImage == "" {
		cfg.AIPerfImage = DefaultAIPerfImage
	}
	if strings.ContainsAny(cfg.AIPerfImage, " \t\r\n") || strings.ContainsRune(cfg.AIPerfImage, '\x00') {
		return Config{}, fmt.Errorf("invalid aiperf image %q: must not contain whitespace or control characters", cfg.AIPerfImage)
	}

	validatedDataDir, err := validateSimulationDataDir(cfg.SimulationDataDir)
	if err != nil {
		return Config{}, err
	}
	cfg.SimulationDataDir = validatedDataDir

	mcpProfiles, err := parseMCPProfiles(rawMCPProfiles)
	if err != nil {
		return Config{}, err
	}
	cfg.MCPProfiles = mcpProfiles

	mcpStoragePathPrefixes, err := parseMCPStoragePathPrefixes(rawMCPStoragePathPrefixes)
	if err != nil {
		return Config{}, err
	}
	cfg.MCPStoragePathPrefixes = mcpStoragePathPrefixes

	corsOrigins, err := parseCORSOrigins(rawCORSOrigins)
	if err != nil {
		return Config{}, err
	}
	cfg.CORSOrigins = corsOrigins

	return cfg, nil
}

func validateSimulationDataDir(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return DefaultSimulationDataDir, nil
	}
	if strings.ContainsAny(trimmed, "\r\n") || strings.ContainsRune(trimmed, '\x00') {
		return "", fmt.Errorf("invalid simulation data dir %q: contains control character", trimmed)
	}
	for _, seg := range strings.FieldsFunc(trimmed, func(r rune) bool { return r == '/' || r == '\\' }) {
		if seg == ".." {
			return "", fmt.Errorf("invalid simulation data dir %q: must not contain parent traversal segment", trimmed)
		}
	}
	if filepath.Clean(trimmed) == "/" {
		return "", fmt.Errorf("invalid simulation data dir %q: must not be filesystem root", trimmed)
	}
	return trimmed, nil
}

func parseMCPProfiles(raw string) ([]string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return []string{MCPProfileCore}, nil
	}
	parts := strings.Split(trimmed, ",")
	seen := make(map[string]struct{}, len(parts))
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		p := strings.ToLower(strings.TrimSpace(part))
		if p == "" {
			continue
		}
		switch p {
		case MCPProfileCore, MCPProfileStorage, MCPProfileEstimate, MCPProfileSimulation:
		default:
			return nil, fmt.Errorf("unsupported MCP profile %q (expected core, storage, estimate, or simulation)", p)
		}
		if _, exists := seen[p]; !exists {
			seen[p] = struct{}{}
			out = append(out, p)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("invalid MCP profiles %q: at least one profile name is required", raw)
	}
	return out, nil
}

func parseMCPStoragePathPrefixes(raw string) ([]string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	parts := strings.Split(trimmed, ",")
	seen := make(map[string]struct{}, len(parts))
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		if !strings.HasPrefix(p, "/") {
			return nil, fmt.Errorf("invalid MCP storage path prefix %q: must be an absolute path", p)
		}
		if strings.ContainsAny(p, "\\ \t\r\n;$`|&()<>'\"") || strings.ContainsRune(p, '\x00') || strings.Contains(p, "..") {
			return nil, fmt.Errorf("invalid MCP storage path prefix %q: contains forbidden characters or sequence", p)
		}
		for i := 0; i < len(p); i++ {
			ch := p[i]
			ok := (ch >= 'a' && ch <= 'z') ||
				(ch >= 'A' && ch <= 'Z') ||
				(ch >= '0' && ch <= '9') ||
				ch == '/' || ch == '.' || ch == '_' || ch == '-'
			if !ok {
				return nil, fmt.Errorf("invalid MCP storage path prefix %q: contains disallowed character", p)
			}
		}
		cleaned := filepath.Clean(p)
		if cleaned == "/" || cleaned == "." {
			return nil, fmt.Errorf("invalid MCP storage path prefix %q: root path is not allowed", p)
		}
		if _, exists := seen[cleaned]; !exists {
			seen[cleaned] = struct{}{}
			out = append(out, cleaned)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("invalid MCP storage path prefixes %q: at least one path prefix is required", raw)
	}
	return out, nil
}

func parseCORSOrigins(raw string) ([]string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	parts := strings.Split(trimmed, ",")
	seen := make(map[string]struct{}, len(parts))
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		origin := strings.TrimRight(strings.TrimSpace(part), "/")
		if origin == "" {
			continue
		}
		if origin == "*" {
			return nil, fmt.Errorf("wildcard '*' is not allowed in GPUVORTEX_CORS_ORIGINS")
		}
		u, err := url.Parse(origin)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.Path != "" || u.RawQuery != "" || u.Fragment != "" {
			return nil, fmt.Errorf("invalid CORS origin %q: must be an exact http:// or https:// origin without path or query", origin)
		}
		if _, exists := seen[origin]; !exists {
			seen[origin] = struct{}{}
			out = append(out, origin)
		}
	}
	return out, nil
}

func defaultInstanceID() string {
	host, err := os.Hostname()
	if err == nil {
		if trimmed := strings.TrimSpace(host); trimmed != "" {
			return trimmed
		}
	}
	return "gpuvortex-local"
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

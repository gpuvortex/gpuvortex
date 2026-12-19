// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	defaultPromTimeout = 5 * time.Second
	maxPromTimeout     = 15 * time.Second
	maxPromBodyBytes   = 4 << 20 // 4 MiB
)

var promNodeLabelKeys = []string{
	"Hostname",
	"hostname",
	"node",
	"kubernetes_node",
	"exported_node",
	"instance",
}

// ClusterNodeRef identifies a Kubernetes node for matching Prometheus metric labels.
type ClusterNodeRef struct {
	ClusterID   string
	ClusterName string
	NodeName    string
}

// PrometheusSample holds one parsed instant vector/scalar result from Prometheus /api/v1/query.
type PrometheusSample struct {
	Metric    map[string]string
	Value     float64
	Timestamp float64
}

// PrometheusProbeResult captures Prometheus reachability and matched per-node DCGM GPU metrics.
type PrometheusProbeResult struct {
	Reachable bool
	Metrics   []NodeGPUMetrics
	Warnings  []string
}

// PrometheusClient queries Prometheus /api/v1/query using pure standard library net/http.
type PrometheusClient struct {
	baseURL    string
	httpClient *http.Client
}

// NewPrometheusClient constructs a bounded-timeout Prometheus HTTP client.
func NewPrometheusClient(baseURL string, timeout time.Duration) *PrometheusClient {
	if timeout <= 0 {
		timeout = defaultPromTimeout
	}
	if timeout > maxPromTimeout {
		timeout = maxPromTimeout
	}
	return &PrometheusClient{
		baseURL: strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		httpClient: &http.Client{
			Timeout: timeout,
		},
	}
}

// BaseURL returns the configured Prometheus endpoint with credentials redacted.
func (c *PrometheusClient) BaseURL() string {
	if c == nil {
		return ""
	}
	return redact.Sanitize(c.baseURL)
}

// NormalizeNodeName strips optional :port suffixes, lowercases, and trims whitespace and trailing dots.
func NormalizeNodeName(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	if strings.HasPrefix(s, "[") {
		if host, _, err := net.SplitHostPort(s); err == nil {
			s = host
		} else {
			s = strings.Trim(s, "[]")
		}
	} else if idx := strings.LastIndex(s, ":"); idx != -1 && strings.Count(s, ":") == 1 {
		portPart := s[idx+1:]
		if isDigits(portPart) {
			s = s[:idx]
		}
	}
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.TrimRight(s, ".")
	return s
}

// MatchPrometheusNode matches a Kubernetes node name against a Prometheus label value
// case-insensitively, stripping optional :port suffixes and matching short-name vs FQDN.
// Distinct FQDNs and distinct IP addresses never falsely match.
func MatchPrometheusNode(clusterNode, promLabel string) bool {
	a := NormalizeNodeName(clusterNode)
	b := NormalizeNodeName(promLabel)
	if a == "" || b == "" {
		return false
	}
	if a == b {
		return true
	}
	// Never split IPv4 or IPv6 literals on dots when comparing short names.
	if net.ParseIP(a) != nil || net.ParseIP(b) != nil {
		return false
	}
	aHasDot := strings.Contains(a, ".")
	bHasDot := strings.Contains(b, ".")
	if aHasDot == bHasDot {
		return false
	}
	return shortHostname(a) == shortHostname(b)
}

// MatchPrometheusSampleToNode checks common node-identifying Prometheus labels in priority order.
func MatchPrometheusSampleToNode(clusterNode string, labels map[string]string) (string, bool) {
	for _, key := range promNodeLabelKeys {
		if val := strings.TrimSpace(labels[key]); val != "" {
			if MatchPrometheusNode(clusterNode, val) {
				return val, true
			}
		}
	}
	return "", false
}

func shortHostname(normalized string) string {
	if idx := strings.IndexByte(normalized, '.'); idx != -1 {
		return normalized[:idx]
	}
	return normalized
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

type promAPIEnvelope struct {
	Status string `json:"status"`
	Error  string `json:"error"`
	Data   struct {
		ResultType string          `json:"resultType"`
		Result     json.RawMessage `json:"result"`
	} `json:"data"`
}

type promVectorItem struct {
	Metric map[string]string `json:"metric"`
	Value  []json.RawMessage `json:"value"`
}

// Query executes an instant PromQL query against /api/v1/query.
func (c *PrometheusClient) Query(ctx context.Context, promQL string) ([]PrometheusSample, error) {
	if c == nil || c.baseURL == "" {
		return nil, fmt.Errorf("prometheus URL is not configured")
	}
	endpoint := c.baseURL + "/api/v1/query?query=" + url.QueryEscape(promQL)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("build prometheus request: %s", redact.Sanitize(err.Error()))
	}
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("query prometheus: %s", redact.Sanitize(err.Error()))
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxPromBodyBytes))
	if err != nil {
		return nil, fmt.Errorf("read prometheus response: %s", redact.Sanitize(err.Error()))
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(body))
		if len(msg) > 256 {
			msg = msg[:256]
		}
		if msg == "" {
			return nil, fmt.Errorf("prometheus returned HTTP %d", resp.StatusCode)
		}
		return nil, fmt.Errorf("prometheus returned HTTP %d: %s", resp.StatusCode, redact.Sanitize(msg))
	}

	var env promAPIEnvelope
	if err := json.Unmarshal(body, &env); err != nil {
		return nil, fmt.Errorf("decode prometheus response: %s", redact.Sanitize(err.Error()))
	}
	if env.Status != "success" {
		errMsg := env.Error
		if errMsg == "" {
			errMsg = "unknown query error"
		}
		return nil, fmt.Errorf("prometheus query failed: %s", redact.Sanitize(errMsg))
	}

	switch env.Data.ResultType {
	case "vector":
		var rawItems []promVectorItem
		if err := json.Unmarshal(env.Data.Result, &rawItems); err != nil {
			return nil, fmt.Errorf("decode prometheus vector result: %s", redact.Sanitize(err.Error()))
		}
		samples := make([]PrometheusSample, 0, len(rawItems))
		for _, item := range rawItems {
			ts, val, ok := parsePromPair(item.Value)
			if !ok {
				continue
			}
			samples = append(samples, PrometheusSample{
				Metric:    item.Metric,
				Value:     val,
				Timestamp: ts,
			})
		}
		return samples, nil
	case "scalar":
		var rawPair []json.RawMessage
		if err := json.Unmarshal(env.Data.Result, &rawPair); err != nil {
			return nil, fmt.Errorf("decode prometheus scalar result: %s", redact.Sanitize(err.Error()))
		}
		ts, val, ok := parsePromPair(rawPair)
		if !ok {
			return []PrometheusSample{}, nil
		}
		return []PrometheusSample{{Metric: map[string]string{}, Value: val, Timestamp: ts}}, nil
	default:
		return []PrometheusSample{}, nil
	}
}

func parsePromPair(pair []json.RawMessage) (float64, float64, bool) {
	if len(pair) < 2 {
		return 0, 0, false
	}
	var ts float64
	_ = json.Unmarshal(pair[0], &ts)

	var valStr string
	if err := json.Unmarshal(pair[1], &valStr); err != nil {
		var num float64
		if err2 := json.Unmarshal(pair[1], &num); err2 != nil {
			return 0, 0, false
		}
		if math.IsNaN(num) || math.IsInf(num, 0) {
			return 0, 0, false
		}
		return ts, num, true
	}
	val, err := strconv.ParseFloat(valStr, 64)
	if err != nil || math.IsNaN(val) || math.IsInf(val, 0) {
		return 0, 0, false
	}
	return ts, val, true
}

// QueryNodeGPUMetrics checks Prometheus reachability and collects DCGM GPU utilization and memory metrics matched to cluster nodes.
func (c *PrometheusClient) QueryNodeGPUMetrics(ctx context.Context, nodes []ClusterNodeRef) (PrometheusProbeResult, error) {
	res := PrometheusProbeResult{
		Metrics: []NodeGPUMetrics{},
	}
	if _, err := c.Query(ctx, "1"); err != nil {
		return res, err
	}
	res.Reachable = true

	if len(nodes) == 0 {
		return res, nil
	}

	utilSamples, utilErr := c.Query(ctx, "avg by (Hostname, node, instance) (DCGM_FI_DEV_GPU_UTIL)")
	if utilErr != nil {
		res.Warnings = append(res.Warnings, "Prometheus GPU utilization query failed: "+redact.Sanitize(utilErr.Error()))
	}
	memUsedSamples, memUsedErr := c.Query(ctx, "sum by (Hostname, node, instance) (DCGM_FI_DEV_FB_USED)")
	if memUsedErr != nil {
		res.Warnings = append(res.Warnings, "Prometheus GPU memory used query failed: "+redact.Sanitize(memUsedErr.Error()))
	}
	memFreeSamples, memFreeErr := c.Query(ctx, "sum by (Hostname, node, instance) (DCGM_FI_DEV_FB_FREE)")
	if memFreeErr != nil {
		res.Warnings = append(res.Warnings, "Prometheus GPU memory free query failed: "+redact.Sanitize(memFreeErr.Error()))
	}

	for _, ref := range nodes {
		entry := NodeGPUMetrics{
			ClusterID:   ref.ClusterID,
			ClusterName: ref.ClusterName,
			NodeName:    ref.NodeName,
		}
		matched := false
		if label, val, ok := findNodeSample(ref.NodeName, utilSamples); ok {
			v := math.Round(val*10) / 10
			entry.GPUUtilizationPct = &v
			entry.MatchedLabel = label
			matched = true
		}
		if label, val, ok := findNodeSample(ref.NodeName, memUsedSamples); ok {
			v := math.Round(val*10) / 10
			entry.MemoryUsedMiB = &v
			if entry.MatchedLabel == "" {
				entry.MatchedLabel = label
			}
			matched = true
		}
		if label, val, ok := findNodeSample(ref.NodeName, memFreeSamples); ok {
			v := math.Round(val*10) / 10
			entry.MemoryFreeMiB = &v
			if entry.MatchedLabel == "" {
				entry.MatchedLabel = label
			}
			matched = true
		}
		if matched {
			res.Metrics = append(res.Metrics, entry)
		}
	}

	sort.Slice(res.Metrics, func(i, j int) bool {
		if res.Metrics[i].ClusterID != res.Metrics[j].ClusterID {
			return res.Metrics[i].ClusterID < res.Metrics[j].ClusterID
		}
		return res.Metrics[i].NodeName < res.Metrics[j].NodeName
	})
	return res, nil
}

func findNodeSample(clusterNode string, samples []PrometheusSample) (string, float64, bool) {
	for _, s := range samples {
		if label, ok := MatchPrometheusSampleToNode(clusterNode, s.Metric); ok {
			return label, s.Value, true
		}
	}
	return "", 0, false
}

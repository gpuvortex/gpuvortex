// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

var stackComponentOrder = []string{"prometheus", "dcgm-exporter", "grafana"}

// Handler serves telemetry overview endpoints backed by live cluster probes and optional Prometheus queries.
type Handler struct {
	store      store.Store
	k8s        k8s.ClusterClient
	promClient *PrometheusClient
}

// NewHandler creates a telemetry Handler.
func NewHandler(st store.Store, k8sClient k8s.ClusterClient, prometheusURL string) *Handler {
	var prom *PrometheusClient
	if trimmed := strings.TrimSpace(prometheusURL); trimmed != "" {
		prom = NewPrometheusClient(trimmed, defaultPromTimeout)
	}
	return &Handler{
		store:      st,
		k8s:        k8sClient,
		promClient: prom,
	}
}

// ProbeClusterMonitoring executes a read-only single-cluster probe of in-cluster monitoring
// components and an optional Prometheus endpoint without writing to Kubernetes or SQLite.
func ProbeClusterMonitoring(ctx context.Context, client k8s.ClusterClient, kubeconfig, prometheusURL string) MonitoringProbeStatus {
	warnings := make([]string, 0)
	aggregated := make(map[string]StackComponent, len(stackComponentOrder))
	for _, name := range stackComponentOrder {
		aggregated[name] = StackComponent{
			Name:     name,
			Status:   "not_found",
			Source:   "cluster",
			Detected: false,
			Detail:   fmt.Sprintf("no %s Service or Deployment detected in cluster", name),
		}
	}

	if client != nil {
		probed, probeWarnings, probeErr := client.ProbeMonitoringStack(ctx, kubeconfig)
		for _, pw := range probeWarnings {
			warnings = append(warnings, redact.Sanitize(pw))
		}
		if probeErr != nil {
			redactedErr := redact.Sanitize(probeErr.Error())
			warnings = append(warnings, "monitoring probe failed: "+redactedErr)
			for _, name := range stackComponentOrder {
				cur := aggregated[name]
				cur.Status = "unverified"
				cur.Detail = "monitoring probe failed: " + redactedErr
				aggregated[name] = cur
			}
		} else {
			for _, comp := range probed {
				cur, ok := aggregated[comp.Name]
				if !ok {
					continue
				}
				candidate := StackComponent{
					Name:        comp.Name,
					Status:      comp.Status,
					Source:      inferComponentSource(comp),
					Detected:    comp.Detected,
					Namespace:   comp.Namespace,
					ServiceName: comp.ServiceName,
					Endpoint:    comp.Endpoint,
					Detail:      redact.Sanitize(comp.Detail),
				}
				if componentPriority(candidate.Status) > componentPriority(cur.Status) ||
					(candidate.Status == cur.Status && !cur.Detected && candidate.Detected) {
					aggregated[comp.Name] = candidate
				}
			}
		}
	}

	var promStatus *PrometheusStatus
	if trimmed := strings.TrimSpace(prometheusURL); trimmed != "" {
		prom := NewPrometheusClient(trimmed, defaultPromTimeout)
		if _, err := prom.Query(ctx, "1"); err != nil {
			redactedErr := redact.Sanitize(err.Error())
			warnings = append(warnings, "Prometheus unreachable: "+redactedErr)
			promStatus = &PrometheusStatus{
				Configured: true,
				Reachable:  false,
				Status:     "degraded",
				Endpoint:   prom.BaseURL(),
				Detail:     redactedErr,
			}
		} else {
			promStatus = &PrometheusStatus{
				Configured: true,
				Reachable:  true,
				Status:     "ready",
				Endpoint:   prom.BaseURL(),
				Detail:     "reachable",
			}
		}
	} else {
		promStatus = &PrometheusStatus{
			Configured: false,
			Reachable:  false,
			Status:     "not_configured",
			Detail:     "Prometheus URL not configured",
		}
	}

	components := make([]StackComponent, 0, len(stackComponentOrder))
	for _, name := range stackComponentOrder {
		components = append(components, aggregated[name])
	}
	res := MonitoringProbeStatus{
		StackComponents: components,
		Prometheus:      promStatus,
		Warnings:        dedupeWarnings(warnings),
	}
	if res.Warnings == nil {
		res.Warnings = []string{}
	}
	return res
}

func (h *Handler) Overview(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	clusters, err := h.store.ListClusters(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	deployments, err := h.store.ListDeployments(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	volumes, err := h.store.ListVolumes(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	models, err := h.store.ListModelCache(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	sort.Slice(clusters, func(i, j int) bool {
		return clusters[i].ID < clusters[j].ID
	})

	totalGPUs := 0
	for _, c := range clusters {
		for _, g := range c.GPUs {
			totalGPUs += g.TotalGPUs
		}
	}

	warnings := make([]string, 0)
	aggregated := make(map[string]StackComponent, len(stackComponentOrder))
	for _, name := range stackComponentOrder {
		detail := "no clusters registered"
		if len(clusters) > 0 {
			detail = fmt.Sprintf("no %s Service or Deployment detected across registered clusters", name)
		}
		aggregated[name] = StackComponent{
			Name:     name,
			Status:   "not_found",
			Source:   "cluster",
			Detected: false,
			Detail:   detail,
		}
	}

	nodeRefs := make([]ClusterNodeRef, 0)
	if h.k8s != nil {
		for _, cls := range clusters {
			probed, probeWarnings, probeErr := h.k8s.ProbeMonitoringStack(ctx, cls.Kubeconfig)
			for _, pw := range probeWarnings {
				warnings = append(warnings, fmt.Sprintf("cluster %s: %s", cls.Name, redact.Sanitize(pw)))
			}
			if probeErr != nil {
				redactedErr := redact.Sanitize(probeErr.Error())
				warnings = append(warnings, fmt.Sprintf("cluster %s: monitoring probe failed: %s", cls.Name, redactedErr))
				for _, name := range stackComponentOrder {
					cur := aggregated[name]
					if componentPriority("unverified") > componentPriority(cur.Status) {
						cur.Status = "unverified"
						cur.Detail = "monitoring probe failed: " + redactedErr
						aggregated[name] = cur
					}
				}
			} else {
				for _, comp := range probed {
					cur, ok := aggregated[comp.Name]
					if !ok {
						continue
					}
					candidate := StackComponent{
						Name:        comp.Name,
						Status:      comp.Status,
						Source:      inferComponentSource(comp),
						Detected:    comp.Detected,
						Namespace:   comp.Namespace,
						ServiceName: comp.ServiceName,
						Endpoint:    comp.Endpoint,
						Detail:      redact.Sanitize(comp.Detail),
					}
					if componentPriority(candidate.Status) > componentPriority(cur.Status) ||
						(candidate.Status == cur.Status && !cur.Detected && candidate.Detected) {
						aggregated[comp.Name] = candidate
					}
				}
			}

			if h.promClient != nil {
				nodes, _, nodeErr := h.k8s.InspectNodes(ctx, cls.Kubeconfig)
				if nodeErr != nil {
					if !k8s.IsForbiddenError(nodeErr) {
						warnings = append(warnings, fmt.Sprintf("cluster %s: node inspection for Prometheus matching failed: %s", cls.Name, redact.Sanitize(nodeErr.Error())))
					}
				} else {
					for _, n := range nodes {
						nodeRefs = append(nodeRefs, ClusterNodeRef{
							ClusterID:   cls.ID,
							ClusterName: cls.Name,
							NodeName:    n.Name,
						})
					}
				}
			}
		}
	}

	var promStatus *PrometheusStatus
	if h.promClient != nil {
		probeRes, promErr := h.promClient.QueryNodeGPUMetrics(ctx, nodeRefs)
		if promErr != nil {
			redactedErr := redact.Sanitize(promErr.Error())
			warnings = append(warnings, "Prometheus unreachable: "+redactedErr)
			promStatus = &PrometheusStatus{
				Configured: true,
				Reachable:  false,
				Status:     "degraded",
				Endpoint:   h.promClient.BaseURL(),
				Detail:     redactedErr,
			}
		} else {
			warnings = append(warnings, probeRes.Warnings...)
			detail := fmt.Sprintf("reachable (%d node metric series matched)", len(probeRes.Metrics))
			promStatus = &PrometheusStatus{
				Configured:  true,
				Reachable:   true,
				Status:      "ready",
				Endpoint:    h.promClient.BaseURL(),
				Detail:      detail,
				NodeMetrics: probeRes.Metrics,
			}
		}
	} else {
		promStatus = &PrometheusStatus{
			Configured: false,
			Reachable:  false,
			Status:     "not_configured",
			Detail:     "GPUVORTEX_PROMETHEUS_URL not configured",
		}
	}

	components := make([]StackComponent, 0, len(stackComponentOrder))
	for _, name := range stackComponentOrder {
		components = append(components, aggregated[name])
	}

	resp := OverviewResponse{
		Clusters:        len(clusters),
		TotalGPUs:       totalGPUs,
		Deployments:     len(deployments),
		StorageVolumes:  len(volumes),
		CachedModels:    len(models),
		StackComponents: components,
		Prometheus:      promStatus,
	}
	if len(warnings) > 0 {
		resp.Warnings = dedupeWarnings(warnings)
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func inferComponentSource(comp k8s.MonitoringComponentStatus) string {
	ns := strings.ToLower(strings.TrimSpace(comp.Namespace))
	if strings.HasPrefix(ns, "gpuvortex") {
		return "gpuvortex"
	}
	return "cluster"
}

func componentPriority(status string) int {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "ready":
		return 4
	case "degraded":
		return 3
	case "unverified":
		return 2
	case "not_found":
		return 1
	default:
		return 0
	}
}

func dedupeWarnings(in []string) []string {
	seen := make(map[string]struct{}, len(in))
	out := make([]string, 0, len(in))
	for _, w := range in {
		trimmed := strings.TrimSpace(w)
		if trimmed == "" {
			continue
		}
		if _, ok := seen[trimmed]; ok {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
}

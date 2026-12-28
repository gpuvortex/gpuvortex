// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

const defaultClusterProbeTimeout = 15 * time.Second

// ProbeCluster performs a stateless read-only readiness probe against a Kubernetes cluster.
// It performs zero writes to Kubernetes and zero writes to the control-plane store.
func (h *Handler) ProbeCluster(ctx context.Context, req ClusterProbeRequest) (ClusterProbeResponse, error) {
	probeCtx, cancel := context.WithTimeout(ctx, defaultClusterProbeTimeout)
	defer cancel()

	health, err := h.k8s.CheckConnectivity(probeCtx, req.Kubeconfig)
	if err != nil {
		return ClusterProbeResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "cluster_unreachable",
			Message: redact.Sanitize(err.Error()),
		}
	}

	storageNS := strings.TrimSpace(req.StorageNamespace)
	if storageNS == "" {
		storageNS = strings.TrimSpace(h.storageNamespace)
	}
	if storageNS == "" {
		storageNS = defaultStorageNamespace
	}

	promURL := strings.TrimSpace(req.PrometheusURL)
	if promURL == "" {
		promURL = strings.TrimSpace(h.prometheusURL)
	}

	target := k8s.ClusterTarget{Kubeconfig: req.Kubeconfig}

	var (
		wg sync.WaitGroup

		gpus          []k8s.GPUGroup
		gpuUnverified bool
		gpuWarnings   []string

		nodeSummary    k8s.ClusterNodeSummary
		nodeUnverified bool
		nodeWarnings   []string

		dynamo         k8s.DynamoPlatformStatus
		dynamoWarnings []string

		storageReuse    k8s.StorageReuseProbe
		storageWarnings []string

		monitoring telemetry.MonitoringProbeStatus
	)

	wg.Add(5)
	go func() {
		defer wg.Done()
		discovered, gpuErr := h.k8s.DiscoverGPUs(probeCtx, target)
		if gpuErr != nil {
			gpuUnverified = true
			gpus = []k8s.GPUGroup{}
			if k8s.IsForbiddenError(gpuErr) {
				gpuWarnings = append(gpuWarnings, "GPU node discovery restricted by Kubernetes RBAC (403 Forbidden)")
			} else {
				gpuWarnings = append(gpuWarnings, "GPU node discovery failed: "+redact.Sanitize(gpuErr.Error()))
			}
			return
		}
		if discovered == nil {
			gpus = []k8s.GPUGroup{}
			return
		}
		gpus = discovered
	}()

	go func() {
		defer wg.Done()
		_, summary, nodeErr := h.k8s.InspectNodes(probeCtx, req.Kubeconfig)
		if nodeErr != nil {
			nodeUnverified = true
			var baseWarnings []string
			if k8s.IsForbiddenError(nodeErr) {
				baseWarnings = []string{"node health and taint discovery restricted by Kubernetes RBAC (403 Forbidden)"}
			} else {
				baseWarnings = []string{"node health and taint discovery failed: " + redact.Sanitize(nodeErr.Error())}
			}
			nodeSummary = h.unverifiedNodeSummary(probeCtx, req.Kubeconfig, baseWarnings)
			nodeWarnings = append(nodeWarnings, nodeSummary.Warnings...)
			return
		}
		if summary.CommonStaticTaints == nil {
			summary.CommonStaticTaints = []k8s.NodeTaint{}
		}
		if summary.RuntimeClasses == nil {
			summary.RuntimeClasses = []string{}
		}
		if summary.Warnings == nil {
			summary.Warnings = []string{}
		}
		nodeSummary = summary
		nodeWarnings = append(nodeWarnings, summary.Warnings...)
	}()

	go func() {
		defer wg.Done()
		st, dynErr := h.k8s.GetDynamoPlatformStatus(probeCtx, target)
		if dynErr != nil {
			redacted := redact.Sanitize(dynErr.Error())
			dynamo = k8s.DynamoPlatformStatus{
				Installed: false,
				Namespace: "dynamo-system",
				Version:   "unknown",
				Message:   "dynamo platform check failed: " + redacted,
			}
			if k8s.IsForbiddenError(dynErr) {
				dynamoWarnings = append(dynamoWarnings, "Dynamo platform discovery restricted by Kubernetes RBAC (403 Forbidden)")
			} else {
				dynamoWarnings = append(dynamoWarnings, "Dynamo platform discovery failed: "+redacted)
			}
			return
		}
		st.Message = redact.Sanitize(st.Message)
		dynamo = st
	}()

	go func() {
		defer wg.Done()
		reuse, reuseErr := h.k8s.ProbeStorageReuse(probeCtx, req.Kubeconfig, storageNS)
		if reuseErr != nil {
			redacted := redact.Sanitize(reuseErr.Error())
			storageReuse = k8s.StorageReuseProbe{
				Namespace:         storageNS,
				AccessLevel:       k8s.InventoryUnverified,
				HFTokenSecretName: "gpuvortex-hf-token",
				PVCs:              []k8s.ReusablePVCInfo{},
				Warnings:          []string{"storage reuse probe failed: " + redacted},
			}
			storageWarnings = append(storageWarnings, storageReuse.Warnings...)
			return
		}
		if reuse.PVCs == nil {
			reuse.PVCs = []k8s.ReusablePVCInfo{}
		}
		reuse.Warnings = sanitizeAndDedupe(reuse.Warnings)
		storageReuse = reuse
		storageWarnings = append(storageWarnings, reuse.Warnings...)
	}()

	go func() {
		defer wg.Done()
		monitoring = telemetry.ProbeClusterMonitoring(probeCtx, h.k8s, req.Kubeconfig, promURL)
	}()

	wg.Wait()

	inventoryLevel := k8s.InventoryVerified
	if gpuUnverified || nodeUnverified {
		inventoryLevel = k8s.InventoryUnverified
	}

	nodeSummary.Warnings = sanitizeAndDedupe(nodeSummary.Warnings)
	monitoring.Warnings = sanitizeAndDedupe(monitoring.Warnings)
	if monitoring.StackComponents == nil {
		monitoring.StackComponents = []telemetry.StackComponent{}
	}

	warnings := make([]string, 0, len(gpuWarnings)+len(nodeWarnings)+len(dynamoWarnings)+len(storageWarnings)+len(monitoring.Warnings))
	warnings = append(warnings, gpuWarnings...)
	warnings = append(warnings, nodeWarnings...)
	warnings = append(warnings, dynamoWarnings...)
	warnings = append(warnings, storageWarnings...)
	warnings = append(warnings, monitoring.Warnings...)
	warnings = sanitizeAndDedupe(warnings)

	hints := buildSetupHints(dynamo, storageReuse, monitoring)

	return ClusterProbeResponse{
		Ready:          health.Healthy,
		K8sVersion:     health.Version,
		GPUs:           gpus,
		NodeSummary:    nodeSummary,
		InventoryLevel: inventoryLevel,
		Dynamo:         dynamo,
		StorageReuse:   storageReuse,
		Monitoring:     monitoring,
		SetupHints:     hints,
		Warnings:       warnings,
	}, nil
}

// ProbeRegisteredCluster runs the read-only readiness probe against a registered cluster without accepting raw kubeconfig.
func (h *Handler) ProbeRegisteredCluster(ctx context.Context, clusterID, storageNamespace string) (ClusterProbeResponse, store.ClusterRecord, error) {
	cls, err := h.GetCluster(ctx, clusterID)
	if err != nil {
		return ClusterProbeResponse{}, store.ClusterRecord{}, err
	}
	res, err := h.ProbeCluster(ctx, ClusterProbeRequest{
		Kubeconfig:       cls.Kubeconfig,
		StorageNamespace: storageNamespace,
	})
	if err != nil {
		return ClusterProbeResponse{}, store.ClusterRecord{}, err
	}
	return res, cls, nil
}

// Probe handles POST /api/v1/clusters/probe as a stateless read-only pre-registration endpoint.
func (h *Handler) Probe(w http.ResponseWriter, r *http.Request) {
	var req ClusterProbeRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.ProbeCluster(r.Context(), req)
	if err != nil {
		writeClusterError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func buildSetupHints(dynamo k8s.DynamoPlatformStatus, reuse k8s.StorageReuseProbe, monitoring telemetry.MonitoringProbeStatus) []SetupHint {
	hints := make([]SetupHint, 0, 4)

	if !dynamo.Installed {
		hints = append(hints, SetupHint{
			Component: "dynamo",
			Severity:  "required",
			Title:     "Install NVIDIA Dynamo Platform",
			Summary:   "Dynamo operator or DynamoGraphDeployment CRD was not detected in this cluster.",
			Command:   "helm upgrade --install dynamo-platform oci://nvcr.io/nvidia/ai-dynamo/dynamo-platform --namespace dynamo-system --create-namespace",
			DocsURL:   "https://docs.nvidia.com/dynamo",
		})
	} else if strings.Contains(strings.ToLower(dynamo.Message), "not ready") {
		hints = append(hints, SetupHint{
			Component: "dynamo",
			Severity:  "recommended",
			Title:     "Inspect Dynamo Operator Readiness",
			Summary:   "Dynamo platform is installed, but operator replicas are not ready yet.",
			Command:   "kubectl -n dynamo-system get deploy,pods",
		})
	}

	compByName := make(map[string]telemetry.StackComponent, len(monitoring.StackComponents))
	for _, c := range monitoring.StackComponents {
		compByName[c.Name] = c
	}

	extPromReady := monitoring.Prometheus != nil && monitoring.Prometheus.Reachable
	if prom, ok := compByName["prometheus"]; ok && prom.Status == "not_found" && !extPromReady {
		hints = append(hints, SetupHint{
			Component: "prometheus",
			Severity:  "recommended",
			Title:     "Install Prometheus Monitoring",
			Summary:   "No in-cluster Prometheus service was detected and no reachable external Prometheus endpoint is configured.",
			Command:   "helm repo add prometheus-community https://prometheus-community.github.io/helm-charts && helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack --namespace monitoring --create-namespace",
		})
	}

	if dcgm, ok := compByName["dcgm-exporter"]; ok && dcgm.Status == "not_found" {
		hints = append(hints, SetupHint{
			Component: "dcgm-exporter",
			Severity:  "recommended",
			Title:     "Install NVIDIA DCGM Exporter",
			Summary:   "No DCGM Exporter service or deployment was detected for GPU telemetry collection.",
			Command:   "helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts && helm upgrade --install dcgm-exporter gpu-helm-charts/dcgm-exporter --namespace monitoring --create-namespace",
		})
	}

	if reuse.HFTokenSecretPresent != nil && !*reuse.HFTokenSecretPresent {
		ns := strings.TrimSpace(reuse.Namespace)
		if ns == "" {
			ns = defaultStorageNamespace
		}
		secretName := strings.TrimSpace(reuse.HFTokenSecretName)
		if secretName == "" {
			secretName = "gpuvortex-hf-token"
		}
		hints = append(hints, SetupHint{
			Component: "hf-token",
			Severity:  "info",
			Title:     "Create Optional HuggingFace Token Secret",
			Summary:   fmt.Sprintf("Secret %s/%s was not found; gated HuggingFace models require it.", ns, secretName),
			Command:   fmt.Sprintf("kubectl -n %s create secret generic %s --from-env-file=hf-token.env", ns, secretName),
		})
	}

	return hints
}

func sanitizeAndDedupe(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	sanitized := make([]string, 0, len(items))
	for _, item := range items {
		sanitized = append(sanitized, redact.Sanitize(item))
	}
	return dedupeStrings(sanitized)
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// OrphanNamespace describes a managed workload namespace with no active deployment record, live Lease, or active CR.
type OrphanNamespace struct {
	ClusterID   string              `json:"clusterId"`
	ClusterName string              `json:"clusterName"`
	Namespace   string              `json:"namespace"`
	PoolManaged bool                `json:"poolManaged"`
	Phase       string              `json:"phase"`
	Reason      string              `json:"reason"`
	ActiveLease *k8s.NamespaceClaim `json:"activeLease,omitempty"`
	Protected   bool                `json:"protected"`
}

// OrphanListResponse returns discovered orphan namespaces and any non-fatal RBAC/scan warnings.
type OrphanListResponse struct {
	Items    []OrphanNamespace `json:"items"`
	Warnings []string          `json:"warnings,omitempty"`
}

// CleanOrphansRequest requests safe live-verified orphan namespace cleanup on a target cluster.
type CleanOrphansRequest struct {
	ClusterID  string   `json:"clusterId"`
	Namespaces []string `json:"namespaces,omitempty"`
	DryRun     bool     `json:"dryRun"`
}

// OrphanCleanResult reports the outcome for a single evaluated candidate namespace.
type OrphanCleanResult struct {
	Namespace string `json:"namespace"`
	Action    string `json:"action"`
	Reason    string `json:"reason"`
}

// CleanOrphansResponse summarizes deleted, skipped, and evaluated namespaces.
type CleanOrphansResponse struct {
	ClusterID string              `json:"clusterId"`
	DryRun    bool                `json:"dryRun"`
	Deleted   []string            `json:"deleted"`
	Skipped   []string            `json:"skipped"`
	Results   []OrphanCleanResult `json:"results"`
}

func (h *Handler) ListOrphans(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	filterClusterID := strings.TrimSpace(r.URL.Query().Get("clusterId"))

	var clusters []store.ClusterRecord
	if filterClusterID != "" {
		cls, ok, err := h.store.GetCluster(ctx, filterClusterID)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if !ok {
			httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
			return
		}
		clusters = []store.ClusterRecord{cls}
	} else {
		var err error
		clusters, err = h.store.ListClusters(ctx)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		sort.Slice(clusters, func(i, j int) bool {
			return clusters[i].ID < clusters[j].ID
		})
	}

	deployments, err := h.store.ListDeployments(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	activeByCluster := make(map[string]map[string]bool)
	for _, d := range deployments {
		if activeByCluster[d.ClusterID] == nil {
			activeByCluster[d.ClusterID] = make(map[string]bool)
		}
		activeByCluster[d.ClusterID][strings.TrimSpace(d.Namespace)] = true
	}

	items := make([]OrphanNamespace, 0)
	warnings := make([]string, 0)

	for _, cls := range clusters {
		managed, listErr := h.k8s.ListManagedNamespaces(ctx, cls.Kubeconfig, h.namespacePrefix, h.poolPrefix)
		if listErr != nil {
			if k8s.IsForbiddenError(listErr) {
				warnings = append(warnings, fmt.Sprintf("cluster %s: namespace listing restricted by Kubernetes RBAC (403 Forbidden)", cls.Name))
				continue
			}
			redactedMsg := redact.Sanitize(listErr.Error())
			if filterClusterID != "" {
				httpx.WriteError(w, http.StatusBadGateway, "orphan_scan_failed", redactedMsg)
				return
			}
			warnings = append(warnings, fmt.Sprintf("cluster %s: orphan scan failed: %s", cls.Name, redactedMsg))
			continue
		}

		activeNS := activeByCluster[cls.ID]
		for _, ns := range managed {
			orphan, reason := classifyOrphanCandidate(ns, activeNS[ns.Name], h.storageNamespace)
			if !orphan {
				continue
			}
			var leaseCopy *k8s.NamespaceClaim
			if ns.ActiveLease != nil {
				cp := *ns.ActiveLease
				leaseCopy = &cp
			}
			items = append(items, OrphanNamespace{
				ClusterID:   cls.ID,
				ClusterName: cls.Name,
				Namespace:   ns.Name,
				PoolManaged: ns.PoolManaged,
				Phase:       ns.Phase,
				Reason:      reason,
				ActiveLease: leaseCopy,
				Protected:   false,
			})
		}
	}

	sort.Slice(items, func(i, j int) bool {
		if items[i].ClusterID != items[j].ClusterID {
			return items[i].ClusterID < items[j].ClusterID
		}
		return items[i].Namespace < items[j].Namespace
	})

	resp := OrphanListResponse{Items: items}
	if len(warnings) > 0 {
		resp.Warnings = warnings
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) CleanOrphans(w http.ResponseWriter, r *http.Request) {
	var req CleanOrphansRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	clusterID := strings.TrimSpace(req.ClusterID)
	if clusterID == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_request", "clusterId is required")
		return
	}

	ctx := r.Context()
	cls, ok, err := h.store.GetCluster(ctx, clusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
		return
	}

	unlock := h.lockCluster(cls.ID)
	defer unlock()

	deployments, err := h.store.ListDeployments(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	activeNS := make(map[string]bool)
	for _, d := range deployments {
		if d.ClusterID == cls.ID {
			activeNS[strings.TrimSpace(d.Namespace)] = true
		}
	}

	managedList, err := h.k8s.ListManagedNamespaces(ctx, cls.Kubeconfig, h.namespacePrefix, h.poolPrefix)
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "orphan_scan_failed", redact.Sanitize(err.Error()))
		return
	}
	managedByName := make(map[string]k8s.ManagedNamespace, len(managedList))
	for _, m := range managedList {
		managedByName[m.Name] = m
	}

	candidates := make([]string, 0)
	if len(req.Namespaces) > 0 {
		seen := make(map[string]struct{}, len(req.Namespaces))
		for _, raw := range req.Namespaces {
			name := strings.TrimSpace(raw)
			if name == "" {
				continue
			}
			if _, exists := seen[name]; exists {
				continue
			}
			seen[name] = struct{}{}
			candidates = append(candidates, name)
		}
		sort.Strings(candidates)
	} else {
		for _, m := range managedList {
			if orphan, _ := classifyOrphanCandidate(m, activeNS[m.Name], h.storageNamespace); orphan {
				candidates = append(candidates, m.Name)
			}
		}
	}

	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	resp := CleanOrphansResponse{
		ClusterID: cls.ID,
		DryRun:    req.DryRun,
		Deleted:   []string{},
		Skipped:   []string{},
		Results:   make([]OrphanCleanResult, 0, len(candidates)),
	}

	for _, name := range candidates {
		if k8s.IsProtectedNamespace(name, h.storageNamespace) {
			resp.Skipped = append(resp.Skipped, name)
			resp.Results = append(resp.Results, OrphanCleanResult{
				Namespace: name,
				Action:    "skipped",
				Reason:    "protected namespace",
			})
			continue
		}
		managed, exists := managedByName[name]
		if !exists {
			resp.Skipped = append(resp.Skipped, name)
			resp.Results = append(resp.Results, OrphanCleanResult{
				Namespace: name,
				Action:    "skipped",
				Reason:    "not a managed workload namespace",
			})
			continue
		}
		if skipReason := orphanSkipReason(managed, activeNS[name], h.storageNamespace); skipReason != "" {
			resp.Skipped = append(resp.Skipped, name)
			resp.Results = append(resp.Results, OrphanCleanResult{
				Namespace: name,
				Action:    "skipped",
				Reason:    skipReason,
			})
			continue
		}

		if req.DryRun {
			resp.Results = append(resp.Results, OrphanCleanResult{
				Namespace: name,
				Action:    "would_delete",
				Reason:    "verified orphan candidate",
			})
			continue
		}

		if delErr := h.k8s.DeleteNamespace(ctx, target, name); delErr != nil {
			resp.Skipped = append(resp.Skipped, name)
			resp.Results = append(resp.Results, OrphanCleanResult{
				Namespace: name,
				Action:    "skipped",
				Reason:    "delete failed: " + redact.Sanitize(delErr.Error()),
			})
			continue
		}
		resp.Deleted = append(resp.Deleted, name)
		resp.Results = append(resp.Results, OrphanCleanResult{
			Namespace: name,
			Action:    "deleted",
			Reason:    "verified orphan deleted",
		})
	}

	httpx.WriteJSON(w, http.StatusOK, resp)
}

func classifyOrphanCandidate(ns k8s.ManagedNamespace, hasStoreRecord bool, storageNamespace string) (bool, string) {
	if orphanSkipReason(ns, hasStoreRecord, storageNamespace) != "" {
		return false, ""
	}
	if ns.ActiveLease != nil && ns.LeaseExpired {
		return true, "expired lease with no active deployment"
	}
	if ns.PoolManaged {
		return true, "unreferenced pool namespace"
	}
	return true, "unreferenced workload namespace"
}

func orphanSkipReason(ns k8s.ManagedNamespace, hasStoreRecord bool, storageNamespace string) string {
	if ns.Protected || k8s.IsProtectedNamespace(ns.Name, storageNamespace) {
		return "protected namespace"
	}
	if hasStoreRecord {
		return "active deployment record exists"
	}
	if ns.ActiveLease != nil && !ns.LeaseExpired {
		return "active unexpired lease"
	}
	if len(ns.ActiveDeployments) > 0 {
		return "active DynamoGraphDeployment CR exists"
	}
	if strings.EqualFold(ns.Phase, "Terminating") {
		return "namespace already terminating"
	}
	return ""
}

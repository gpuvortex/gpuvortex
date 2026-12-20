// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	// DRAStatusVerified indicates all referenced DRA ResourceClaims were resolved and allocated.
	DRAStatusVerified = "verified"
	// DRAStatusUnverified indicates one or more referenced DRA ResourceClaims could not be verified.
	DRAStatusUnverified = "unverified"
	// DRAStatusNone indicates no pods in the role reference a DRA ResourceClaim.
	DRAStatusNone = "none"
)

var canonicalRoleOrder = []string{"frontend", "prefill", "decode", "worker"}

// NodeGPUAllocation captures accelerator allocation for one role on a single node.
type NodeGPUAllocation struct {
	NodeName           string   `json:"nodeName"`
	GPUSku             string   `json:"gpuSku,omitempty"`
	ExactAccelerators  *int     `json:"exactAccelerators"`
	AcceleratorDisplay string   `json:"acceleratorDisplay"`
	DRAClaims          []string `json:"draClaims,omitempty"`
	PodNames           []string `json:"podNames"`
}

// RoleHardwareAllocation isolates accelerator counts, nodes, and DRA verification state per component role.
type RoleHardwareAllocation struct {
	Role               string              `json:"role"`
	PodCount           int                 `json:"podCount"`
	ExactAccelerators  *int                `json:"exactAccelerators"`
	AcceleratorDisplay string              `json:"acceleratorDisplay"`
	DRAStatus          string              `json:"draStatus"`
	Nodes              []NodeGPUAllocation `json:"nodes"`
	Warnings           []string            `json:"warnings,omitempty"`
}

// NormalizeComponentRole maps Kubernetes pod role labels to canonical Dynamo component roles.
func NormalizeComponentRole(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch {
	case s == "frontend" || strings.Contains(s, "frontend"):
		return "frontend"
	case s == "prefill" || strings.Contains(s, "prefill"):
		return "prefill"
	case s == "decode" || strings.Contains(s, "decode"):
		return "decode"
	case s == "worker" || strings.Contains(s, "worker"):
		return "worker"
	default:
		return "worker"
	}
}

// BuildRoleHardwareAllocations computes per-role GPU allocations combining extended nvidia.com/gpu requests
// with DRA ResourceClaim device counts. Pods are partitioned strictly by role before node aggregation so
// co-located roles sharing a node produce distinct hardware allocations.
func BuildRoleHardwareAllocations(
	pods []k8s.PodDiagnostic,
	nodes []k8s.NodeInfo,
	draClaims []k8s.DRAClaimAllocation,
	draErr error,
) ([]RoleHardwareAllocation, []string) {
	skuByNode := make(map[string]string, len(nodes)*2)
	for _, n := range nodes {
		sku := strings.TrimSpace(n.GPUSku)
		if sku == "" {
			continue
		}
		skuByNode[n.Name] = sku
		skuByNode[strings.ToLower(n.Name)] = sku
	}

	claimByName := make(map[string]k8s.DRAClaimAllocation, len(draClaims))
	for _, c := range draClaims {
		name := strings.TrimSpace(c.Name)
		if name != "" {
			claimByName[name] = c
		}
	}

	type nodeBucket struct {
		nodeName     string
		podNames     []string
		claimSet     map[string]struct{}
		extendedGPUs int
	}
	type roleBucket struct {
		podCount int
		nodes    map[string]*nodeBucket
	}

	buckets := make(map[string]*roleBucket)
	for _, pod := range pods {
		if strings.EqualFold(strings.TrimSpace(pod.Role), "simulation-runner") || strings.HasPrefix(strings.ToLower(strings.TrimSpace(pod.Name)), "gv-sim-") {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(pod.Phase), "Succeeded") {
			continue
		}

		role := NormalizeComponentRole(pod.Role)
		rb, ok := buckets[role]
		if !ok {
			rb = &roleBucket{nodes: make(map[string]*nodeBucket)}
			buckets[role] = rb
		}
		rb.podCount++

		nodeName := strings.TrimSpace(pod.NodeName)
		if nodeName == "" {
			nodeName = "unscheduled"
		}
		nb, ok := rb.nodes[nodeName]
		if !ok {
			nb = &nodeBucket{
				nodeName: nodeName,
				claimSet: make(map[string]struct{}),
			}
			rb.nodes[nodeName] = nb
		}
		nb.podNames = append(nb.podNames, pod.Name)
		if pod.RequestedGPUs > 0 {
			nb.extendedGPUs += pod.RequestedGPUs
		}
		for _, claim := range pod.DRAClaims {
			trimmed := strings.TrimSpace(claim)
			if trimmed != "" {
				nb.claimSet[trimmed] = struct{}{}
			}
		}
	}

	out := make([]RoleHardwareAllocation, 0, len(buckets))
	allWarnings := make([]string, 0)

	for _, role := range canonicalRoleOrder {
		rb, ok := buckets[role]
		if !ok {
			continue
		}

		roleWarnings := make([]string, 0)
		roleExtended := 0
		roleClaimSet := make(map[string]struct{})
		roleHasDRARef := false
		roleHasUnverified := false

		nodeNames := make([]string, 0, len(rb.nodes))
		for name := range rb.nodes {
			nodeNames = append(nodeNames, name)
		}
		sort.Strings(nodeNames)

		nodeAllocs := make([]NodeGPUAllocation, 0, len(nodeNames))
		for _, nodeName := range nodeNames {
			nb := rb.nodes[nodeName]
			sort.Strings(nb.podNames)

			claims := make([]string, 0, len(nb.claimSet))
			for c := range nb.claimSet {
				claims = append(claims, c)
				roleClaimSet[c] = struct{}{}
			}
			sort.Strings(claims)

			nodeExtended := nb.extendedGPUs
			nodeDRA := 0
			nodeUnverified := false

			for _, claimName := range claims {
				roleHasDRARef = true
				switch {
				case draErr != nil:
					nodeUnverified = true
					roleHasUnverified = true
					roleWarnings = append(roleWarnings, formatDRAErrorWarning(role, claimName, draErr))
				default:
					claim, found := claimByName[claimName]
					if !found {
						nodeUnverified = true
						roleHasUnverified = true
						roleWarnings = append(roleWarnings, fmt.Sprintf("role %s: DRA ResourceClaim %q could not be resolved or listing is unavailable", role, claimName))
					} else if !claim.Allocated {
						nodeUnverified = true
						roleHasUnverified = true
						roleWarnings = append(roleWarnings, fmt.Sprintf("role %s: DRA ResourceClaim %q is not yet allocated", role, claimName))
					} else {
						nodeDRA += claim.DeviceCount
					}
				}
			}

			roleExtended += nodeExtended
			knownFloor := nodeExtended + nodeDRA
			var exact *int
			var display string
			if nodeUnverified {
				display = formatUnknownAcceleratorCount(knownFloor)
			} else {
				total := knownFloor
				exact = &total
				display = strconv.Itoa(total)
			}

			sku := skuByNode[nodeName]
			if sku == "" {
				sku = skuByNode[strings.ToLower(nodeName)]
			}
			na := NodeGPUAllocation{
				NodeName:           nodeName,
				GPUSku:             sku,
				ExactAccelerators:  exact,
				AcceleratorDisplay: display,
				PodNames:           nb.podNames,
			}
			if len(claims) > 0 {
				na.DRAClaims = claims
			}
			nodeAllocs = append(nodeAllocs, na)
		}

		roleDRA := 0
		if draErr == nil {
			for claimName := range roleClaimSet {
				if claim, found := claimByName[claimName]; found && claim.Allocated {
					roleDRA += claim.DeviceCount
				}
			}
		}

		roleKnownFloor := roleExtended + roleDRA
		var roleExact *int
		var roleDisplay string
		var draStatus string
		switch {
		case !roleHasDRARef:
			draStatus = DRAStatusNone
			total := roleKnownFloor
			roleExact = &total
			roleDisplay = strconv.Itoa(total)
		case roleHasUnverified:
			draStatus = DRAStatusUnverified
			roleDisplay = formatUnknownAcceleratorCount(roleKnownFloor)
		default:
			draStatus = DRAStatusVerified
			total := roleKnownFloor
			roleExact = &total
			roleDisplay = strconv.Itoa(total)
		}

		dedupRoleWarnings := dedupeWarnings(roleWarnings)
		alloc := RoleHardwareAllocation{
			Role:               role,
			PodCount:           rb.podCount,
			ExactAccelerators:  roleExact,
			AcceleratorDisplay: roleDisplay,
			DRAStatus:          draStatus,
			Nodes:              nodeAllocs,
		}
		if len(dedupRoleWarnings) > 0 {
			alloc.Warnings = dedupRoleWarnings
			allWarnings = append(allWarnings, dedupRoleWarnings...)
		}
		out = append(out, alloc)
	}

	return out, dedupeWarnings(allWarnings)
}

func formatDRAErrorWarning(role, claimName string, draErr error) string {
	if k8s.IsForbiddenError(draErr) {
		return fmt.Sprintf("role %s: DRA ResourceClaim %q count unverified due to Kubernetes RBAC 403 Forbidden on resource.k8s.io/resourceclaims", role, claimName)
	}
	return fmt.Sprintf("role %s: DRA ResourceClaim %q count unverified: %s", role, claimName, redact.Sanitize(draErr.Error()))
}

func formatUnknownAcceleratorCount(knownFloor int) string {
	if knownFloor > 0 {
		return fmt.Sprintf(">=%d", knownFloor)
	}
	return "-"
}

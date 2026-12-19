// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

func TestBuildRoleHardwareAllocationsExactAndSharedNodeIsolation(t *testing.T) {
	nodes := []k8s.NodeInfo{
		{Name: "h100-node-0", GPUSku: "NVIDIA-H100-80GB-HBM3"},
	}
	pods := []k8s.PodDiagnostic{
		{
			Name:          "dynamo-frontend-0",
			Role:          "frontend",
			Phase:         "Running",
			NodeName:      "h100-node-0",
			RequestedGPUs: 0,
		},
		{
			Name:          "dynamo-prefill-0",
			Role:          "prefill",
			Phase:         "Running",
			NodeName:      "h100-node-0",
			RequestedGPUs: 0,
			DRAClaims:     []string{"prefill-claim-0"},
		},
		{
			Name:          "dynamo-decode-0",
			Role:          "decode",
			Phase:         "Running",
			NodeName:      "h100-node-0",
			RequestedGPUs: 2,
			DRAClaims:     []string{"decode-claim-0"},
		},
		// Runner pod must be excluded from workload hardware allocations.
		{
			Name:          "gv-sim-1234",
			Role:          "simulation-runner",
			Phase:         "Running",
			NodeName:      "h100-node-0",
			RequestedGPUs: 1,
		},
	}
	draClaims := []k8s.DRAClaimAllocation{
		{Name: "prefill-claim-0", Allocated: true, DeviceCount: 2},
		{Name: "decode-claim-0", Allocated: true, DeviceCount: 2},
	}

	allocs, warnings := BuildRoleHardwareAllocations(pods, nodes, draClaims, nil)
	if len(warnings) != 0 {
		t.Fatalf("expected no warnings, got %v", warnings)
	}
	if len(allocs) != 3 {
		t.Fatalf("expected 3 role allocations (frontend, prefill, decode), got %+v", allocs)
	}

	byRole := make(map[string]RoleHardwareAllocation, len(allocs))
	for _, a := range allocs {
		byRole[a.Role] = a
	}

	fe := byRole["frontend"]
	if fe.DRAStatus != DRAStatusNone || fe.ExactAccelerators == nil || *fe.ExactAccelerators != 0 || fe.AcceleratorDisplay != "0" {
		t.Fatalf("unexpected frontend allocation: %+v", fe)
	}
	pf := byRole["prefill"]
	if pf.DRAStatus != DRAStatusVerified || pf.ExactAccelerators == nil || *pf.ExactAccelerators != 2 || pf.AcceleratorDisplay != "2" {
		t.Fatalf("unexpected prefill allocation: %+v", pf)
	}
	if len(pf.Nodes) != 1 || pf.Nodes[0].GPUSku != "NVIDIA-H100-80GB-HBM3" || strings.Join(pf.Nodes[0].DRAClaims, ",") != "prefill-claim-0" || strings.Join(pf.Nodes[0].PodNames, ",") != "dynamo-prefill-0" {
		t.Fatalf("unexpected prefill node isolation: %+v", pf.Nodes)
	}
	dc := byRole["decode"]
	if dc.DRAStatus != DRAStatusVerified || dc.ExactAccelerators == nil || *dc.ExactAccelerators != 4 || dc.AcceleratorDisplay != "4" {
		t.Fatalf("unexpected decode allocation (2 extended + 2 DRA = 4): %+v", dc)
	}
	if len(dc.Nodes) != 1 || strings.Join(dc.Nodes[0].DRAClaims, ",") != "decode-claim-0" || strings.Join(dc.Nodes[0].PodNames, ",") != "dynamo-decode-0" {
		t.Fatalf("unexpected decode node isolation: %+v", dc.Nodes)
	}
}

func TestBuildRoleHardwareAllocationsDRA403Degradation(t *testing.T) {
	forbiddenErr := fmt.Errorf("list resourceclaims: %w", k8s.ErrForbidden)
	pods := []k8s.PodDiagnostic{
		{
			Name:          "dynamo-prefill-0",
			Role:          "prefill",
			Phase:         "Running",
			NodeName:      "h100-node-0",
			RequestedGPUs: 2,
			DRAClaims:     []string{"prefill-claim-0"},
		},
		{
			Name:          "dynamo-decode-0",
			Role:          "decode",
			Phase:         "Running",
			NodeName:      "h100-node-1",
			RequestedGPUs: 0,
			DRAClaims:     []string{"decode-claim-0"},
		},
		{
			Name:          "dynamo-worker-0",
			Role:          "worker",
			Phase:         "Running",
			NodeName:      "h100-node-2",
			RequestedGPUs: 4,
		},
	}

	allocs, warnings := BuildRoleHardwareAllocations(pods, nil, nil, forbiddenErr)
	if len(warnings) < 2 {
		t.Fatalf("expected warnings for unverified DRA claims, got %v", warnings)
	}
	byRole := make(map[string]RoleHardwareAllocation, len(allocs))
	for _, a := range allocs {
		byRole[a.Role] = a
	}

	pf := byRole["prefill"]
	if pf.DRAStatus != DRAStatusUnverified || pf.ExactAccelerators != nil || pf.AcceleratorDisplay != ">=2" || len(pf.Warnings) == 0 {
		t.Fatalf("expected prefill degraded to >=2 with warning, got %+v", pf)
	}
	dc := byRole["decode"]
	if dc.DRAStatus != DRAStatusUnverified || dc.ExactAccelerators != nil || dc.AcceleratorDisplay != "-" || len(dc.Warnings) == 0 {
		t.Fatalf("expected decode degraded to '-' with warning, got %+v", dc)
	}
	wk := byRole["worker"]
	if wk.DRAStatus != DRAStatusNone || wk.ExactAccelerators == nil || *wk.ExactAccelerators != 4 || wk.AcceleratorDisplay != "4" {
		t.Fatalf("expected non-DRA worker count preserved exactly at 4, got %+v", wk)
	}
}

func TestPrometheusRangeQueryAndClockSkewGuard(t *testing.T) {
	baseLocal := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	skewedRemote := baseLocal.Add(32 * time.Second)
	var seenStart, seenEnd, seenStep string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/v1/query":
			q := r.URL.Query().Get("query")
			if q == "time()" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"scalar","result":[%d,"%d.500"]}}`, skewedRemote.Unix(), skewedRemote.Unix())))
				return
			}
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"status":"error","error":"unexpected query Bearer hidden-tok"}`))
		case "/api/v1/query_range":
			seenStart = r.URL.Query().Get("start")
			seenEnd = r.URL.Query().Get("end")
			seenStep = r.URL.Query().Get("step")
			t1 := baseLocal.Add(-30 * time.Second).Unix()
			t2 := baseLocal.Unix()
			_, _ = w.Write([]byte(fmt.Sprintf(`{
				"status": "success",
				"data": {
					"resultType": "matrix",
					"result": [
						{
							"metric": {"instance": "H100-NODE-0:9400"},
							"values": [[%d, "70.5"], [%d, "NaN"], [%d, "88.0"]]
						}
					]
				}
			}`, t2, t1, t1)))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client := NewPrometheusClient(srv.URL, 2*time.Second)
	remoteNow, err := client.ServerTime(context.Background())
	if err != nil {
		t.Fatalf("ServerTime: %v", err)
	}
	if math.Abs(remoteNow.Sub(skewedRemote).Seconds()) > 0.6 {
		t.Fatalf("unexpected remoteNow: got %s want ~%s", remoteNow, skewedRemote)
	}

	// Within threshold (<= 5s): no warning, no shift.
	start := baseLocal.Add(-2 * time.Minute)
	end := baseLocal
	aStart, aEnd, skew, warn := AlignWindowForClockSkew(start, end, baseLocal, baseLocal.Add(3*time.Second), DefaultClockSkewThresholdSeconds)
	if warn != "" || skew != 3 || !aStart.Equal(start) || !aEnd.Equal(end) {
		t.Fatalf("expected no shift within threshold, got skew=%v warn=%q start=%s end=%s", skew, warn, aStart, aEnd)
	}

	// Exceeds threshold (+32s ahead): warning + forward shift.
	aStart, aEnd, skew, warn = AlignWindowForClockSkew(start, end, baseLocal, skewedRemote, DefaultClockSkewThresholdSeconds)
	if warn == "" || skew != 32 || !strings.Contains(warn, "ahead of") || !aStart.Equal(start.Add(32*time.Second)) || !aEnd.Equal(end.Add(32*time.Second)) {
		t.Fatalf("expected +32s shift and warning, got skew=%v warn=%q start=%s end=%s", skew, warn, aStart, aEnd)
	}

	// Negative skew (-18s behind): warning + backward shift.
	negStart, negEnd, negSkew, negWarn := AlignWindowForClockSkew(start, end, baseLocal, baseLocal.Add(-18*time.Second), DefaultClockSkewThresholdSeconds)
	if negWarn == "" || negSkew != -18 || !strings.Contains(negWarn, "behind") || !negStart.Equal(start.Add(-18*time.Second)) || !negEnd.Equal(end.Add(-18*time.Second)) {
		t.Fatalf("expected -18s shift and warning, got skew=%v warn=%q start=%s end=%s", negSkew, negWarn, negStart, negEnd)
	}

	series, err := client.QueryRange(context.Background(), "DCGM_FI_DEV_GPU_UTIL", aStart, aEnd, 15*time.Second)
	if err != nil {
		t.Fatalf("QueryRange: %v", err)
	}
	if seenStart != formatUnixFloat(aStart) || seenEnd != formatUnixFloat(aEnd) || seenStep != "15" {
		t.Fatalf("unexpected query_range params: start=%s end=%s step=%s", seenStart, seenEnd, seenStep)
	}
	if len(series) != 1 || len(series[0].Points) != 2 {
		t.Fatalf("expected 1 series with 2 valid sorted points (NaN dropped), got %+v", series)
	}
	if series[0].Points[0].Value != 88.0 || series[0].Points[1].Value != 70.5 {
		t.Fatalf("expected points sorted ascending by timestamp, got %+v", series[0].Points)
	}
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestSimulationReportHTMLHeadersOfflineXSSAndDownload(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	xss := `<script>alert("xss")</script><img src=x onerror=alert(1)>`

	_ = st.SaveCluster(ctx, store.ClusterRecord{
		ID:   "cls-xss",
		Name: "prod-" + xss,
	})
	_ = st.SaveDeployment(ctx, store.DeploymentRecord{
		ID:        "dep-xss",
		Name:      "dep-" + xss,
		ClusterID: "cls-xss",
		Namespace: "gpuvortex-run-xss",
		Model:     "Qwen/Qwen3-8B-" + xss,
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  1,
		TensorPar: 2,
	})
	_ = st.CreateSimulationRun(ctx, store.SimulationRun{
		ID:            "sim-report-1",
		DeploymentID:  "dep-xss",
		ClusterID:     "cls-xss",
		Namespace:     "gpuvortex-run-xss",
		Status:        StatusSucceeded,
		FailureDetail: "warning-" + xss,
		Config: SimulationConfig{
			TraceID:      "rag-shared-prefix-4k",
			Concurrency:  8,
			RequestCount: 64,
			InputTokens:  4096,
			OutputTokens: 256,
			TargetURL:    "http://dynamo-frontend.gpuvortex-run-xss.svc.cluster.local:8000",
		},
		ClientMetrics: &ClientMetrics{
			TTFTAvgMs:              42,
			TTFTP95Ms:              68,
			TTFTP99Ms:              84,
			TPOTAvgMs:              11.5,
			TPOTP95Ms:              15.2,
			TPOTP99Ms:              18.9,
			E2EAvgMs:               790,
			E2EP95Ms:               1020,
			E2EP99Ms:               1210,
			OutputThroughputTokSec: 810.5,
			RequestRateRps:         3.8,
			ErrorRate:              0.02,
		},
		StartedAt:  time.Now().UTC().Add(-2 * time.Minute).Format(time.RFC3339),
		FinishedAt: time.Now().UTC().Format(time.RFC3339),
		CreatedAt:  time.Now().UTC().Add(-2 * time.Minute),
	})

	stub := k8s.NewStubClient()
	stub.SetStubPods("gpuvortex-run-xss", []k8s.PodDiagnostic{
		{Name: "dynamo-prefill-" + xss, Namespace: "gpuvortex-run-xss", Role: "prefill", Phase: "Running", NodeName: "h100-node-0", RequestedGPUs: 2},
		{Name: "dynamo-decode-0", Namespace: "gpuvortex-run-xss", Role: "decode", Phase: "Running", NodeName: "h100-node-1", RequestedGPUs: 2},
	})

	h := NewHandler(st, stub, nil, HandlerOptions{SimulationMode: "stub"})
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/v1/simulations/{id}/report.html", h.ReportHTML)

	// 404 on unknown simulation ID.
	rec404 := httptest.NewRecorder()
	mux.ServeHTTP(rec404, httptest.NewRequest(http.MethodGet, "/api/v1/simulations/unknown/report.html", nil))
	if rec404.Code != http.StatusNotFound {
		t.Fatalf("expected 404, got %d", rec404.Code)
	}

	// 400 on invalid SLO query parameter.
	rec400 := httptest.NewRecorder()
	mux.ServeHTTP(rec400, httptest.NewRequest(http.MethodGet, "/api/v1/simulations/sim-report-1/report.html?p95TtftMs=-5", nil))
	if rec400.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on invalid SLO query param, got %d: %s", rec400.Code, rec400.Body.String())
	}

	// 200 inline with optional SLO query params.
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/simulations/sim-report-1/report.html?p95TtftMs=100&p95TpotMs=12", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	if ct := rec.Header().Get("Content-Type"); ct != "text/html; charset=utf-8" {
		t.Fatalf("unexpected Content-Type: %q", ct)
	}
	if csp := rec.Header().Get("Content-Security-Policy"); csp != "default-src 'none'; style-src 'unsafe-inline'; img-src data:;" {
		t.Fatalf("unexpected CSP: %q", csp)
	}
	if nosniff := rec.Header().Get("X-Content-Type-Options"); nosniff != "nosniff" {
		t.Fatalf("unexpected X-Content-Type-Options: %q", nosniff)
	}
	if cd := rec.Header().Get("Content-Disposition"); !strings.HasPrefix(cd, "inline;") {
		t.Fatalf("expected inline Content-Disposition, got %q", cd)
	}

	body := rec.Body.String()
	lowerBody := strings.ToLower(body)

	// Zero scripts, zero template errors, zero external resource references.
	for _, forbidden := range []string{"<script", "zgotmplz", "http://", "https://", "@import", "url("} {
		if strings.Contains(lowerBody, forbidden) {
			t.Fatalf("report HTML must not contain %q", forbidden)
		}
	}
	extRef := regexp.MustCompile(`(?i)(href|src)\s*=\s*["']\s*(//|http:|https:)`)
	if extRef.MatchString(body) {
		t.Fatalf("report HTML contains external href/src reference")
	}

	// XSS payloads must be HTML-escaped.
	if strings.Contains(body, "<img src=x onerror=alert(1)>") {
		t.Fatalf("XSS payload was not HTML-escaped in report output")
	}
	if !strings.Contains(body, "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;") {
		t.Fatalf("expected escaped script payload in report output")
	}

	// Explicit whole-graph overview scope, inline SVGs, SLO section, and role breakdown section.
	for _, want := range []string{
		"Overview (Whole-Graph Scope)",
		"DynamoGraphDeployment",
		NonAdditivePercentilesNote,
		"<svg",
		"Deterministic Bottleneck Forensics",
		"SLO Evaluation (Whole-Graph Scope)",
		"SLO Violated",
		"Per-Role Telemetry &amp; Hardware / DRA Breakdown",
		"#F7F7F2",
		`href="data:image/svg+xml;base64,`,
		`stroke-opacity="0.25"`,
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("expected report HTML to contain %q", want)
		}
	}

	// ?download=1 sets attachment Content-Disposition.
	recDL := httptest.NewRecorder()
	mux.ServeHTTP(recDL, httptest.NewRequest(http.MethodGet, "/api/v1/simulations/sim-report-1/report.html?download=1", nil))
	if recDL.Code != http.StatusOK {
		t.Fatalf("expected 200 on download=1, got %d", recDL.Code)
	}
	wantCD := `attachment; filename="gpuvortex-simulation-sim-report-1.html"`
	if cd := recDL.Header().Get("Content-Disposition"); cd != wantCD {
		t.Fatalf("Content-Disposition=%q, want %q", cd, wantCD)
	}
}

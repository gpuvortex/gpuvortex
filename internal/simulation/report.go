// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"bytes"
	_ "embed"
	"fmt"
	"html/template"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

//go:embed templates/report.html
var reportTemplateSource string

var reportTemplate = template.Must(template.New("report.html").Parse(reportTemplateSource))

// ReportContentSecurityPolicy strictly blocks scripts and remote network resources inside offline HTML reports.
const ReportContentSecurityPolicy = "default-src 'none'; style-src 'unsafe-inline'; img-src data:;"

// ReportInput aggregates all data required to render a self-contained offline simulation report.
type ReportInput struct {
	Run         SimulationRunRecord
	Deployment  store.DeploymentRecord
	Cluster     store.ClusterRecord
	Telemetry   SimulationTelemetryResponse
	Forensics   ForensicsReport
	SLO         *evaluation.RunSLOEvaluation
	GeneratedAt time.Time
}

type reportViewModel struct {
	SimulationID        string
	DeploymentID        string
	DeploymentName      string
	ClusterName         string
	Namespace           string
	Model               string
	Engine              string
	Preset              string
	TraceID             string
	Concurrency         int
	RequestCount        int
	InputTokens         int
	OutputTokens        int
	FailureDetail       string
	StatusBadgeClass    string
	StatusSymbol        string
	StatusLabel         string
	GeneratedAtUTC      string
	WindowSummary       string
	ClockSkewLabel      string
	Warnings            []string
	NonAdditiveNote     string
	TTFTAvg             string
	TTFTP95             string
	TTFTP99             string
	TPOTAvg             string
	TPOTP95             string
	TPOTP99             string
	E2EAvg              string
	E2EP95              string
	E2EP99              string
	ThroughputTokSec    string
	RequestRateRps      string
	GoodputRps          string
	ErrorRatePct        string
	TotalGPUs           string
	HasBreakdown        bool
	BreakdownMidLabel   string
	BreakdownTotalLabel string
	BreakdownNote       string
	LatencySegments     []reportLatencySegment
	RoleChartRows       []reportRoleChartRow
	RoleChartHeight     int
	RoleChartGridBottom int
	RoleChartAxisY      int
	KVTransferSaturated bool
	PodSkewLabel        string
	Findings            []reportFindingView
	HasSLO              bool
	SLOBadgeClass       string
	SLOSymbol           string
	SLOLabel            string
	SLOChecks           []reportSLOCheckView
	RoleRows            []reportRoleRowView
	HardwareRows        []reportHardwareRowView
}

type reportLatencySegment struct {
	Label         string
	DurationLabel string
	ShareLabel    string
	CSSClass      string
	SwatchClass   string
	X             float64
	Width         float64
}

type reportRoleChartRow struct {
	Role     string
	LabelY   int
	GPUY     int
	GPUTextY int
	GPUWidth float64
	GPULabel string
	KVY      int
	KVTextY  int
	KVWidth  float64
	KVLabel  string
}

type reportFindingView struct {
	Rank               int
	Summary            string
	Category           string
	Scope              string
	SeverityBadgeClass string
	SeveritySymbol     string
	SeverityLabel      string
	Evidence           []string
	Recommendation     string
}

type reportSLOCheckView struct {
	Metric           string
	ThresholdLabel   string
	ActualLabel      string
	UtilizationLabel string
	MarginLabel      string
	BadgeClass       string
	Symbol           string
	StatusLabel      string
}

type reportRoleRowView struct {
	Role         string
	Running      string
	Waiting      string
	KVCachePct   string
	PrefixHitPct string
	Throughput   string
	GPUUtilPct   string
	HBM          string
	PowerTemp    string
}

type reportHardwareRowView struct {
	Role               string
	PodCount           int
	AcceleratorDisplay string
	DRABadgeClass      string
	DRASymbol          string
	DRALabel           string
	NodesSummary       string
	DRAClaims          string
	PodNames           string
}

// ReportHTML handles GET /api/v1/simulations/{id}/report.html.
func (h *Handler) ReportHTML(w http.ResponseWriter, r *http.Request) {
	run, dep, cls, initWarnings, ok := h.loadTelemetryContext(w, r)
	if !ok {
		return
	}

	sloTargets, err := parseSLOQueryTargets(r)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_slo_targets", err.Error())
		return
	}

	telResp, forensics := h.collectTelemetryAndForensics(r.Context(), run, dep, cls, initWarnings, 0)

	var sloEval *evaluation.RunSLOEvaluation
	if sloTargets.HasValidTargets() {
		ev := evaluation.EvaluateRunSLO(run.ID, run.ClientMetrics, sloTargets)
		sloEval = &ev
	}

	htmlBytes, err := RenderSimulationReportHTML(ReportInput{
		Run:         run,
		Deployment:  dep,
		Cluster:     cls,
		Telemetry:   telResp,
		Forensics:   forensics,
		SLO:         sloEval,
		GeneratedAt: resolveNow(h.nowFn),
	})
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "report_render_error", err.Error())
		return
	}

	disposition := "inline"
	dl := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("download")))
	if dl == "1" || dl == "true" {
		disposition = "attachment"
	}
	filename := fmt.Sprintf("gpuvortex-simulation-%s.html", sanitizeFilenameToken(run.ID))

	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Content-Security-Policy", ReportContentSecurityPolicy)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`%s; filename="%s"`, disposition, filename))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(htmlBytes)
}

// RenderSimulationReportHTML renders a self-contained, XSS-safe offline HTML report with inline SVG charts.
func RenderSimulationReportHTML(input ReportInput) ([]byte, error) {
	vm := buildReportViewModel(input)
	var buf bytes.Buffer
	if err := reportTemplate.Execute(&buf, vm); err != nil {
		return nil, fmt.Errorf("render simulation report template: %w", err)
	}
	return buf.Bytes(), nil
}

func buildReportViewModel(input ReportInput) reportViewModel {
	run := input.Run
	dep := input.Deployment
	cls := input.Cluster
	tel := input.Telemetry
	fr := input.Forensics

	genAt := input.GeneratedAt.UTC()
	if genAt.IsZero() {
		genAt = time.Now().UTC()
	}

	depName := strings.TrimSpace(dep.Name)
	if depName == "" {
		depName = run.DeploymentID
	}
	clusterName := strings.TrimSpace(cls.Name)
	if clusterName == "" {
		clusterName = run.ClusterID
	}
	namespace := strings.TrimSpace(run.Namespace)
	if namespace == "" {
		namespace = dep.Namespace
	}
	model := fallbackDash(dep.Model)
	engine := fallbackDash(dep.Engine)
	preset := fallbackDash(dep.Preset)
	traceID := fallbackDash(run.Config.TraceID)

	statusClass, statusSymbol, statusLabel := statusBadgeParts(run.Status)
	warnings := dedupeTelemetryWarnings(append(append([]string{}, tel.Warnings...), fr.Warnings...))

	note := strings.TrimSpace(tel.GraphScope.NonAdditiveNote)
	if note == "" {
		note = NonAdditivePercentilesNote
	}

	cm := run.ClientMetrics
	if cm == nil {
		cm = tel.GraphScope.ClientMetrics
	}

	vm := reportViewModel{
		SimulationID:        run.ID,
		DeploymentID:        run.DeploymentID,
		DeploymentName:      depName,
		ClusterName:         clusterName,
		Namespace:           fallbackDash(namespace),
		Model:               model,
		Engine:              engine,
		Preset:              preset,
		TraceID:             traceID,
		Concurrency:         run.Config.Concurrency,
		RequestCount:        run.Config.RequestCount,
		InputTokens:         run.Config.InputTokens,
		OutputTokens:        run.Config.OutputTokens,
		FailureDetail:       strings.TrimSpace(run.FailureDetail),
		StatusBadgeClass:    statusClass,
		StatusSymbol:        statusSymbol,
		StatusLabel:         statusLabel,
		GeneratedAtUTC:      genAt.Format("2006-01-02 15:04:05 UTC"),
		WindowSummary:       formatWindowSpan(tel.WindowStart, tel.WindowEnd),
		ClockSkewLabel:      fmt.Sprintf("%+.2fs", tel.ClockSkewSeconds),
		Warnings:            warnings,
		NonAdditiveNote:     note,
		TTFTAvg:             "-",
		TTFTP95:             "-",
		TTFTP99:             "-",
		TPOTAvg:             "-",
		TPOTP95:             "-",
		TPOTP99:             "-",
		E2EAvg:              "-",
		E2EP95:              "-",
		E2EP99:              "-",
		ThroughputTokSec:    "-",
		RequestRateRps:      "-",
		GoodputRps:          "-",
		ErrorRatePct:        "-",
		TotalGPUs:           strconv.Itoa(tel.GraphScope.TotalGPUs),
		KVTransferSaturated: fr.KVTransferSaturated,
		PodSkewLabel:        "-",
	}

	if cm != nil {
		vm.TTFTAvg = fmt.Sprintf("%.2f ms", cm.TTFTAvgMs)
		vm.TTFTP95 = fmt.Sprintf("%.2f ms", cm.TTFTP95Ms)
		vm.TTFTP99 = fmt.Sprintf("%.2f ms", cm.TTFTP99Ms)
		vm.TPOTAvg = fmt.Sprintf("%.2f ms", cm.TPOTAvgMs)
		vm.TPOTP95 = fmt.Sprintf("%.2f ms", cm.TPOTP95Ms)
		vm.TPOTP99 = fmt.Sprintf("%.2f ms", cm.TPOTP99Ms)
		vm.E2EAvg = fmt.Sprintf("%.2f ms", cm.E2EAvgMs)
		vm.E2EP95 = fmt.Sprintf("%.2f ms", cm.E2EP95Ms)
		vm.E2EP99 = fmt.Sprintf("%.2f ms", cm.E2EP99Ms)
		vm.ThroughputTokSec = fmt.Sprintf("%.1f", cm.OutputThroughputTokSec)
		vm.RequestRateRps = fmt.Sprintf("%.2f rps", cm.RequestRateRps)
		if gp := evaluation.GoodputRps(cm); gp != nil {
			vm.GoodputRps = fmt.Sprintf("%.2f rps", *gp)
		}
		vm.ErrorRatePct = fmt.Sprintf("%.2f%%", cm.ErrorRate*100)
	} else if tel.GraphScope.AggregateThroughputTokSec > 0 {
		vm.ThroughputTokSec = fmt.Sprintf("%.1f", tel.GraphScope.AggregateThroughputTokSec)
	}

	if fr.PodSkewRatio != nil {
		vm.PodSkewLabel = fmt.Sprintf("%.2fx", *fr.PodSkewRatio)
	}

	// Build inline SVG latency breakdown stacked bar segments.
	if fr.LatencyBreakdown.TotalMs != nil && *fr.LatencyBreakdown.TotalMs > 0 {
		vm.HasBreakdown = true
		totalMs := *fr.LatencyBreakdown.TotalMs
		vm.BreakdownMidLabel = fmt.Sprintf("%.1f ms", totalMs/2.0)
		vm.BreakdownTotalLabel = fmt.Sprintf("%.1f ms", totalMs)
		vm.BreakdownNote = fr.LatencyBreakdown.Note
		vm.LatencySegments = buildLatencySegments(fr.LatencyBreakdown)
	}

	// Build role table + inline SVG horizontal bar chart rows in canonical order.
	roleOrder := sortedCanonicalRoles(tel.Roles)
	vm.RoleRows = make([]reportRoleRowView, 0, len(roleOrder))
	vm.RoleChartRows = make([]reportRoleChartRow, 0, len(roleOrder))
	for i, role := range roleOrder {
		rt := tel.Roles[role]
		hbm := "-"
		if rt.Hardware.GPUMemoryTotalMiB > 0 {
			hbm = fmt.Sprintf("%.0f / %.0f", rt.Hardware.GPUMemoryUsedMiB, rt.Hardware.GPUMemoryTotalMiB)
		}
		powerTemp := "-"
		if rt.Hardware.GPUPowerWatts > 0 || rt.Hardware.GPUTemperatureC > 0 {
			powerTemp = fmt.Sprintf("%.0fW / %.1fC", rt.Hardware.GPUPowerWatts, rt.Hardware.GPUTemperatureC)
		}
		vm.RoleRows = append(vm.RoleRows, reportRoleRowView{
			Role:         role,
			Running:      fmt.Sprintf("%.2f", rt.Serving.RunningRequests),
			Waiting:      fmt.Sprintf("%.2f / %.2f", rt.Serving.WaitingRequests, rt.Serving.QueueDepth),
			KVCachePct:   fmt.Sprintf("%.1f%%", rt.Serving.KVCacheUsageRatio*100),
			PrefixHitPct: fmt.Sprintf("%.1f%%", rt.Serving.PrefixCacheHitRatio*100),
			Throughput:   fmt.Sprintf("%.1f", rt.Serving.ThroughputTokSec),
			GPUUtilPct:   fmt.Sprintf("%.1f%%", rt.Hardware.GPUUtilizationPct),
			HBM:          hbm,
			PowerTemp:    powerTemp,
		})

		baseY := 14 + i*44
		gpuPct := clampPercent(rt.Hardware.GPUUtilizationPct)
		kvPct := clampPercent(rt.Serving.KVCacheUsageRatio * 100)
		vm.RoleChartRows = append(vm.RoleChartRows, reportRoleChartRow{
			Role:     role,
			LabelY:   baseY + 18,
			GPUY:     baseY,
			GPUTextY: baseY + 10,
			GPUWidth: round2(gpuPct * 5.3),
			GPULabel: fmt.Sprintf("%.1f%%", gpuPct),
			KVY:      baseY + 18,
			KVTextY:  baseY + 28,
			KVWidth:  round2(kvPct * 5.3),
			KVLabel:  fmt.Sprintf("%.1f%%", kvPct),
		})
	}
	if len(vm.RoleChartRows) > 0 {
		vm.RoleChartGridBottom = 14 + len(vm.RoleChartRows)*44 - 8
		vm.RoleChartAxisY = vm.RoleChartGridBottom + 16
		vm.RoleChartHeight = vm.RoleChartAxisY + 10
	}

	// Build findings view models.
	vm.Findings = make([]reportFindingView, 0, len(fr.Findings))
	for _, f := range fr.Findings {
		bClass, sym, lbl := severityBadgeParts(f.Severity)
		vm.Findings = append(vm.Findings, reportFindingView{
			Rank:               f.Rank,
			Summary:            f.Summary,
			Category:           f.Category,
			Scope:              f.Scope,
			SeverityBadgeClass: bClass,
			SeveritySymbol:     sym,
			SeverityLabel:      lbl,
			Evidence:           f.Evidence,
			Recommendation:     f.Recommendation,
		})
	}

	// Build optional SLO table.
	if input.SLO != nil && input.SLO.SLOConfigured {
		vm.HasSLO = true
		switch {
		case input.SLO.AllMet == nil:
			vm.SLOBadgeClass, vm.SLOSymbol, vm.SLOLabel = "badge-warning", "▲", "Incomplete"
		case *input.SLO.AllMet:
			vm.SLOBadgeClass, vm.SLOSymbol, vm.SLOLabel = "badge-ready", "✓", "SLO Met"
		default:
			vm.SLOBadgeClass, vm.SLOSymbol, vm.SLOLabel = "badge-danger", "✕", "SLO Violated"
		}
		vm.SLOChecks = make([]reportSLOCheckView, 0, len(input.SLO.Checks))
		for _, chk := range input.SLO.Checks {
			actualLbl := "-"
			utilLbl := "-"
			marginLbl := "-"
			bClass, sym, sLabel := "badge-warning", "▲", "Missing"
			if chk.ActualMs != nil {
				actualLbl = fmt.Sprintf("%.2f", *chk.ActualMs)
			}
			if chk.Utilization != nil {
				utilLbl = fmt.Sprintf("%.1f%%", *chk.Utilization*100)
			}
			if chk.MarginMs != nil {
				marginLbl = fmt.Sprintf("%+.2f", *chk.MarginMs)
			}
			if chk.Met != nil {
				if *chk.Met {
					bClass, sym, sLabel = "badge-ready", "✓", "Met"
				} else {
					bClass, sym, sLabel = "badge-danger", "✕", "Violated"
				}
			}
			vm.SLOChecks = append(vm.SLOChecks, reportSLOCheckView{
				Metric:           chk.Metric,
				ThresholdLabel:   fmt.Sprintf("%.2f", chk.ThresholdMs),
				ActualLabel:      actualLbl,
				UtilizationLabel: utilLbl,
				MarginLabel:      marginLbl,
				BadgeClass:       bClass,
				Symbol:           sym,
				StatusLabel:      sLabel,
			})
		}
	}

	// Build hardware & DRA allocation breakdown rows.
	vm.HardwareRows = make([]reportHardwareRowView, 0, len(tel.HardwareAllocation))
	for _, alloc := range tel.HardwareAllocation {
		draClass, draSym, draLbl := draBadgeParts(alloc.DRAStatus)
		nodeParts := make([]string, 0, len(alloc.Nodes))
		claimSet := make(map[string]struct{})
		podSet := make(map[string]struct{})
		for _, n := range alloc.Nodes {
			part := n.NodeName
			if n.GPUSku != "" {
				part += " (" + n.GPUSku + ")"
			}
			if n.AcceleratorDisplay != "" {
				part += " [" + n.AcceleratorDisplay + "]"
			}
			nodeParts = append(nodeParts, part)
			for _, c := range n.DRAClaims {
				claimSet[c] = struct{}{}
			}
			for _, p := range n.PodNames {
				podSet[p] = struct{}{}
			}
		}
		claims := sortedKeys(claimSet)
		pods := sortedKeys(podSet)
		claimsStr := "-"
		if len(claims) > 0 {
			claimsStr = strings.Join(claims, ", ")
		}
		podsStr := "-"
		if len(pods) > 0 {
			podsStr = strings.Join(pods, ", ")
		}
		nodesStr := "-"
		if len(nodeParts) > 0 {
			nodesStr = strings.Join(nodeParts, "; ")
		}
		vm.HardwareRows = append(vm.HardwareRows, reportHardwareRowView{
			Role:               alloc.Role,
			PodCount:           alloc.PodCount,
			AcceleratorDisplay: alloc.AcceleratorDisplay,
			DRABadgeClass:      draClass,
			DRASymbol:          draSym,
			DRALabel:           draLbl,
			NodesSummary:       nodesStr,
			DRAClaims:          claimsStr,
			PodNames:           podsStr,
		})
	}

	return vm
}

func buildLatencySegments(bd LatencyBreakdown) []reportLatencySegment {
	type rawSeg struct {
		label       string
		ms          *float64
		share       float64
		cssClass    string
		swatchClass string
	}
	items := []rawSeg{
		{label: "Queue", ms: bd.QueueMs, share: bd.QueueShare, cssClass: "seg-queue", swatchClass: "swatch-queue"},
		{label: "Prefill", ms: bd.PrefillMs, share: bd.PrefillShare, cssClass: "seg-prefill", swatchClass: "swatch-prefill"},
		{label: "KV Transfer", ms: bd.KVTransferMs, share: bd.KVTransferShare, cssClass: "seg-kv", swatchClass: "swatch-kv"},
		{label: "Decode", ms: bd.DecodeMs, share: bd.DecodeShare, cssClass: "seg-decode", swatchClass: "swatch-decode"},
	}

	const barStartX = 16.0
	const barTotalWidth = 728.0
	curX := barStartX
	out := make([]reportLatencySegment, 0, len(items))
	for _, it := range items {
		share := math.Max(0, math.Min(1, it.share))
		w := round2(share * barTotalWidth)
		if curX+w > barStartX+barTotalWidth {
			w = round2((barStartX + barTotalWidth) - curX)
		}
		msVal := 0.0
		if it.ms != nil {
			msVal = *it.ms
		}
		out = append(out, reportLatencySegment{
			Label:         it.label,
			DurationLabel: fmt.Sprintf("%.2f ms", msVal),
			ShareLabel:    fmt.Sprintf("%.1f%%", share*100),
			CSSClass:      it.cssClass,
			SwatchClass:   it.swatchClass,
			X:             round2(curX),
			Width:         w,
		})
		curX += w
	}
	return out
}

func parseSLOQueryTargets(r *http.Request) (evaluation.SLOTargets, error) {
	q := r.URL.Query()
	parseOpt := func(name string) (*float64, error) {
		raw := strings.TrimSpace(q.Get(name))
		if raw == "" {
			return nil, nil
		}
		val, err := strconv.ParseFloat(raw, 64)
		if err != nil || math.IsNaN(val) || math.IsInf(val, 0) || val <= 0 {
			return nil, fmt.Errorf("query parameter %s must be a finite number > 0", name)
		}
		return &val, nil
	}
	var t evaluation.SLOTargets
	var err error
	if t.AvgTTFTMs, err = parseOpt("avgTtftMs"); err != nil {
		return t, err
	}
	if t.P95TTFTMs, err = parseOpt("p95TtftMs"); err != nil {
		return t, err
	}
	if t.P99TTFTMs, err = parseOpt("p99TtftMs"); err != nil {
		return t, err
	}
	if t.AvgTPOTMs, err = parseOpt("avgTpotMs"); err != nil {
		return t, err
	}
	if t.P95TPOTMs, err = parseOpt("p95TpotMs"); err != nil {
		return t, err
	}
	if t.P99TPOTMs, err = parseOpt("p99TpotMs"); err != nil {
		return t, err
	}
	if t.AvgE2EMs, err = parseOpt("avgE2eMs"); err != nil {
		return t, err
	}
	if t.P95E2EMs, err = parseOpt("p95E2eMs"); err != nil {
		return t, err
	}
	if t.P99E2EMs, err = parseOpt("p99E2eMs"); err != nil {
		return t, err
	}
	if err := t.Validate(); err != nil {
		return t, err
	}
	return t, nil
}

func statusBadgeParts(status string) (className, symbol, label string) {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case StatusSucceeded:
		return "badge-ready", "✓", "Succeeded"
	case StatusRunning, StatusStarting, StatusPending:
		return "badge-progress", "●", strings.ToUpper(status[:1]) + strings.ToLower(status[1:])
	case StatusStopped:
		return "badge-warning", "▲", "Stopped"
	case StatusFailed:
		return "badge-danger", "✕", "Failed"
	default:
		if status == "" {
			return "badge-neutral", "•", "Unknown"
		}
		return "badge-neutral", "•", status
	}
}

func severityBadgeParts(sev string) (className, symbol, label string) {
	switch sev {
	case SeverityCritical:
		return "badge-danger", "✕", "Critical"
	case SeverityWarning:
		return "badge-warning", "▲", "Warning"
	default:
		return "badge-progress", "ℹ", "Info"
	}
}

func draBadgeParts(status string) (className, symbol, label string) {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "verified":
		return "badge-ready", "✓", "Verified"
	case "unverified":
		return "badge-warning", "▲", "Unverified"
	default:
		return "badge-neutral", "—", "None"
	}
}

func sortedCanonicalRoles(roles map[string]RoleTelemetry) []string {
	ordered := []string{"frontend", "prefill", "decode", "worker"}
	seen := make(map[string]struct{}, len(roles))
	out := make([]string, 0, len(roles))
	for _, r := range ordered {
		if _, ok := roles[r]; ok {
			out = append(out, r)
			seen[r] = struct{}{}
		}
	}
	extras := make([]string, 0)
	for r := range roles {
		if _, ok := seen[r]; !ok {
			extras = append(extras, r)
		}
	}
	sort.Strings(extras)
	return append(out, extras...)
}

func sortedKeys(set map[string]struct{}) []string {
	if len(set) == 0 {
		return nil
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func clampPercent(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return v
}

func formatWindowSpan(startRaw, endRaw string) string {
	s, okS := parseSimTime(startRaw)
	e, okE := parseSimTime(endRaw)
	if !okS || !okE {
		return "-"
	}
	d := e.Sub(s).Round(time.Second)
	if d < 0 {
		return "-"
	}
	return d.String()
}

func sanitizeFilenameToken(id string) string {
	var b strings.Builder
	for i := 0; i < len(id); i++ {
		ch := id[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' || ch == '.' {
			b.WriteByte(ch)
		}
	}
	if b.Len() == 0 {
		return "report"
	}
	return b.String()
}

func fallbackDash(v string) string {
	t := strings.TrimSpace(v)
	if t == "" {
		return "-"
	}
	return t
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	// DiagCategoryScheduling identifies Pending PodScheduled or FailedScheduling issues.
	DiagCategoryScheduling = "scheduling"
	// DiagCategoryVolumeMount identifies FailedMount and volume attachment issues.
	DiagCategoryVolumeMount = "volume_mount"
	// DiagCategoryResourceClaim identifies DRA ResourceClaim and accelerator allocation failures.
	DiagCategoryResourceClaim = "resource_claim"
	// DiagCategoryCrashBackOff identifies BackOff, CrashLoopBackOff, OOMKilled, and non-zero exits.
	DiagCategoryCrashBackOff = "crash_backoff"
	// DiagCategoryImagePull identifies ErrImagePull and ImagePullBackOff failures.
	DiagCategoryImagePull = "image_pull"
	// DiagCategoryWarning captures all remaining Kubernetes Warning events.
	DiagCategoryWarning = "warning"

	// MaxDiagnosticBudgetBytes enforces a 64 KiB cap across returned diagnostic text fields.
	MaxDiagnosticBudgetBytes = 65536
)

// DiagnosticHighlight summarizes a classified scheduling, mount, DRA, crash, image, or warning signal.
type DiagnosticHighlight struct {
	Category      string `json:"category"`
	Severity      string `json:"severity"`
	Source        string `json:"source"`
	Reason        string `json:"reason"`
	Subject       string `json:"subject"`
	Message       string `json:"message"`
	Count         int32  `json:"count"`
	UntrustedText bool   `json:"untrustedText"`
}

// DeploymentDiagnoseResponse returns pod health, events, and categorized highlights flagged as untrusted cluster text.
type DeploymentDiagnoseResponse struct {
	DeploymentID  string                     `json:"deploymentId"`
	Name          string                     `json:"name"`
	Namespace     string                     `json:"namespace"`
	Status        k8s.DynamoDeploymentStatus `json:"status"`
	HealthyPods   int                        `json:"healthyPods"`
	TotalPods     int                        `json:"totalPods"`
	WarningEvents int                        `json:"warningEvents"`
	Pods          []k8s.PodDiagnostic        `json:"pods"`
	Events        []k8s.ClusterEvent         `json:"events"`
	Highlights    []DiagnosticHighlight      `json:"highlights"`
	Warnings      []string                   `json:"warnings,omitempty"`
	UntrustedText bool                       `json:"untrustedText"`
	Truncated     bool                       `json:"truncated"`
}

// DiagnoseDeployment inspects live pod states and cluster events for a deployment with RBAC degradation and redaction.
func (h *Handler) DiagnoseDeployment(ctx context.Context, id string) (DeploymentDiagnoseResponse, error) {
	rec, err := h.GetDeployment(ctx, id)
	if err != nil {
		return DeploymentDiagnoseResponse{}, err
	}
	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		return DeploymentDiagnoseResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	warnings := []string{}
	target := k8s.ClusterTarget{ID: rec.ClusterID, Kubeconfig: cls.Kubeconfig}
	crStatus, err := h.k8s.GetDynamoDeployment(ctx, target, rec.Namespace, "dynamo")
	if err != nil {
		crStatus = k8s.DynamoDeploymentStatus{
			Name:      "dynamo",
			Namespace: rec.Namespace,
			Phase:     rec.Status,
			Ready:     strings.EqualFold(rec.Status, "ready") || strings.EqualFold(rec.Status, "running"),
			Message:   redact.Sanitize(fmt.Sprintf("live CR status unavailable: %v", err)),
		}
		if k8s.IsForbiddenError(err) {
			warnings = append(warnings, "DynamoGraphDeployment status restricted by Kubernetes RBAC (403 Forbidden)")
		} else {
			warnings = append(warnings, redact.Sanitize(fmt.Sprintf("live DynamoGraphDeployment status unavailable: %v", err)))
		}
	} else {
		crStatus.Message = redact.Sanitize(crStatus.Message)
	}

	pods, err := h.k8s.ListPods(ctx, cls.Kubeconfig, rec.Namespace)
	if err != nil {
		if k8s.IsForbiddenError(err) {
			pods = []k8s.PodDiagnostic{}
			warnings = append(warnings, "pod listing restricted by Kubernetes RBAC (403 Forbidden)")
		} else {
			return DeploymentDiagnoseResponse{}, &APIError{
				Status:  http.StatusBadGateway,
				Code:    "diagnose_pods_failed",
				Message: err.Error(),
			}
		}
	}

	events, err := h.k8s.ListEvents(ctx, cls.Kubeconfig, rec.Namespace)
	if err != nil {
		if k8s.IsForbiddenError(err) {
			events = []k8s.ClusterEvent{}
			warnings = append(warnings, "event listing restricted by Kubernetes RBAC (403 Forbidden)")
		} else {
			return DeploymentDiagnoseResponse{}, &APIError{
				Status:  http.StatusBadGateway,
				Code:    "diagnose_events_failed",
				Message: err.Error(),
			}
		}
	}

	return buildDiagnosticsResponse(rec.ID, rec.Name, rec.Namespace, crStatus, pods, events, warnings), nil
}

// InspectDeploymentPodsAndEvents fetches, redacts, and budgets optional live pods/events for deployment_get.
func (h *Handler) InspectDeploymentPodsAndEvents(ctx context.Context, id string, includePods, includeEvents bool) ([]k8s.PodDiagnostic, []k8s.ClusterEvent, []string, bool, error) {
	if !includePods && !includeEvents {
		return nil, nil, nil, false, nil
	}
	rec, err := h.GetDeployment(ctx, id)
	if err != nil {
		return nil, nil, nil, false, err
	}
	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		return nil, nil, nil, false, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	var (
		rawPods   []k8s.PodDiagnostic
		rawEvents []k8s.ClusterEvent
		warnings  []string
	)
	if includePods {
		pods, err := h.k8s.ListPods(ctx, cls.Kubeconfig, rec.Namespace)
		if err != nil {
			if k8s.IsForbiddenError(err) {
				rawPods = []k8s.PodDiagnostic{}
				warnings = append(warnings, "pod listing restricted by Kubernetes RBAC (403 Forbidden)")
			} else {
				return nil, nil, nil, false, &APIError{
					Status:  http.StatusBadGateway,
					Code:    "list_pods_failed",
					Message: err.Error(),
				}
			}
		} else {
			rawPods = pods
		}
	}
	if includeEvents {
		events, err := h.k8s.ListEvents(ctx, cls.Kubeconfig, rec.Namespace)
		if err != nil {
			if k8s.IsForbiddenError(err) {
				rawEvents = []k8s.ClusterEvent{}
				warnings = append(warnings, "event listing restricted by Kubernetes RBAC (403 Forbidden)")
			} else {
				return nil, nil, nil, false, &APIError{
					Status:  http.StatusBadGateway,
					Code:    "list_events_failed",
					Message: err.Error(),
				}
			}
		} else {
			rawEvents = events
		}
	}

	pods := make([]k8s.PodDiagnostic, len(rawPods))
	for i, p := range rawPods {
		pod := p
		pod.Containers = make([]k8s.ContainerDiagnostic, len(p.Containers))
		for j, c := range p.Containers {
			c.Message = redact.Sanitize(c.Message)
			pod.Containers[j] = c
		}
		pod.Conditions = make([]k8s.PodCondition, len(p.Conditions))
		for j, cond := range p.Conditions {
			cond.Message = redact.Sanitize(cond.Message)
			pod.Conditions[j] = cond
		}
		pods[i] = pod
	}
	events := make([]k8s.ClusterEvent, len(rawEvents))
	for i, e := range rawEvents {
		ev := e
		ev.Message = redact.Sanitize(ev.Message)
		events[i] = ev
	}
	var highlights []DiagnosticHighlight
	truncated := enforceDiagnosticBudget(&highlights, &pods, &events, MaxDiagnosticBudgetBytes)
	if !includePods {
		pods = nil
	}
	if !includeEvents {
		events = nil
	}
	return pods, events, warnings, truncated, nil
}

// GetDeploymentLogs fetches bounded, redacted pod logs for a deployment.
func (h *Handler) GetDeploymentLogs(ctx context.Context, id string, req LogsRequest) (k8s.PodLogResponse, error) {
	rec, err := h.GetDeployment(ctx, id)
	if err != nil {
		return k8s.PodLogResponse{}, err
	}
	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		return k8s.PodLogResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	podName := strings.TrimSpace(req.Pod)
	container := strings.TrimSpace(req.Container)

	tailLines := k8s.DefaultPodLogTailLines
	if req.TailLines < 0 {
		return k8s.PodLogResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_query",
			Field:   "tail_lines",
			Message: "tailLines must be a positive integer",
			Hint:    "Omit tail_lines for default (200) or provide a positive integer up to 2000.",
		}
	}
	if req.TailLines > 0 {
		tailLines = req.TailLines
		if tailLines > k8s.MaxPodLogTailLines {
			tailLines = k8s.MaxPodLogTailLines
		}
	}

	limitBytes := k8s.MaxPodLogBytes
	if req.LimitBytes < 0 {
		return k8s.PodLogResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_query",
			Field:   "limit_bytes",
			Message: "limitBytes must be a positive integer",
			Hint:    "Omit limit_bytes for default (65536) or provide a positive integer up to 65536.",
		}
	}
	if req.LimitBytes > 0 {
		limitBytes = req.LimitBytes
		if limitBytes > k8s.MaxPodLogBytes {
			limitBytes = k8s.MaxPodLogBytes
		}
	}

	if podName == "" {
		pods, err := h.k8s.ListPods(ctx, cls.Kubeconfig, rec.Namespace)
		if err != nil {
			if k8s.IsForbiddenError(err) {
				return k8s.PodLogResponse{}, &APIError{
					Status:  http.StatusForbidden,
					Code:    "rbac_forbidden",
					Message: "insufficient Kubernetes RBAC permission to list pods",
					Hint:    "Grant pod list permission or specify pod explicitly.",
				}
			}
			return k8s.PodLogResponse{}, &APIError{
				Status:  http.StatusBadGateway,
				Code:    "list_pods_failed",
				Message: err.Error(),
			}
		}
		if len(pods) == 0 {
			return k8s.PodLogResponse{}, &APIError{
				Status:  http.StatusNotFound,
				Code:    "pod_not_found",
				Field:   "pod",
				Message: "no pods found in deployment namespace",
				Hint:    "Check deployment_diagnose to verify pod scheduling status.",
			}
		}
		selected := selectPreferredLogPod(pods)
		podName = selected.Name
		if container == "" && len(selected.Containers) > 0 {
			container = selectPreferredContainer(selected.Containers)
		}
	}

	logRes, err := h.k8s.GetPodLogs(ctx, cls.Kubeconfig, rec.Namespace, podName, container, tailLines, limitBytes)
	if err != nil {
		if k8s.IsForbiddenError(err) {
			return k8s.PodLogResponse{}, &APIError{
				Status:  http.StatusForbidden,
				Code:    "rbac_forbidden",
				Message: "insufficient Kubernetes RBAC permission to read pod logs",
			}
		}
		return k8s.PodLogResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "pod_logs_failed",
			Message: err.Error(),
		}
	}
	logRes.Content = redact.Sanitize(logRes.Content)
	logRes.Bytes = len(logRes.Content)
	logRes.UntrustedText = true
	return logRes, nil
}

// Diagnose inspects live pod states and cluster events for a deployment with RBAC degradation and redaction.
func (h *Handler) Diagnose(w http.ResponseWriter, r *http.Request) {
	resp, err := h.DiagnoseDeployment(r.Context(), r.PathValue("id"))
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

// Logs streams bounded, redacted logs for a specified or automatically selected unhealthy pod.
func (h *Handler) Logs(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	req := LogsRequest{
		Pod:       strings.TrimSpace(q.Get("pod")),
		Container: strings.TrimSpace(q.Get("container")),
	}
	if rawTail := strings.TrimSpace(q.Get("tailLines")); rawTail != "" {
		v, err := strconv.ParseInt(rawTail, 10, 64)
		if err != nil || v <= 0 {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_query", "tailLines must be a positive integer")
			return
		}
		req.TailLines = v
	}
	if rawLimit := strings.TrimSpace(q.Get("limitBytes")); rawLimit != "" {
		v, err := strconv.ParseInt(rawLimit, 10, 64)
		if err != nil || v <= 0 {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_query", "limitBytes must be a positive integer")
			return
		}
		req.LimitBytes = v
	}
	logRes, err := h.GetDeploymentLogs(r.Context(), r.PathValue("id"), req)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, logRes)
}

func buildDiagnosticsResponse(
	deploymentID, name, namespace string,
	status k8s.DynamoDeploymentStatus,
	rawPods []k8s.PodDiagnostic,
	rawEvents []k8s.ClusterEvent,
	warnings []string,
) DeploymentDiagnoseResponse {
	pods := make([]k8s.PodDiagnostic, len(rawPods))
	healthyPods := 0
	highlights := make([]DiagnosticHighlight, 0)

	for i, p := range rawPods {
		pod := p
		if p.Ready {
			healthyPods++
		}
		pod.Containers = make([]k8s.ContainerDiagnostic, len(p.Containers))
		for j, c := range p.Containers {
			c.Message = redact.Sanitize(c.Message)
			pod.Containers[j] = c
			if h, ok := classifyContainerState(pod.Name, c); ok {
				highlights = append(highlights, h)
			}
		}
		pod.Conditions = make([]k8s.PodCondition, len(p.Conditions))
		for j, cond := range p.Conditions {
			cond.Message = redact.Sanitize(cond.Message)
			pod.Conditions[j] = cond
			if h, ok := classifyPodCondition(pod.Name, cond); ok {
				highlights = append(highlights, h)
			}
		}
		pods[i] = pod
	}

	events := make([]k8s.ClusterEvent, len(rawEvents))
	warningEvents := 0
	for i, e := range rawEvents {
		ev := e
		ev.Message = redact.Sanitize(ev.Message)
		events[i] = ev
		if strings.EqualFold(ev.Type, "Warning") {
			warningEvents++
			highlights = append(highlights, classifyWarningEvent(ev))
		}
	}

	truncated := enforceDiagnosticBudget(&highlights, &pods, &events, MaxDiagnosticBudgetBytes)

	return DeploymentDiagnoseResponse{
		DeploymentID:  deploymentID,
		Name:          name,
		Namespace:     namespace,
		Status:        status,
		HealthyPods:   healthyPods,
		TotalPods:     len(pods),
		WarningEvents: warningEvents,
		Pods:          pods,
		Events:        events,
		Highlights:    highlights,
		Warnings:      warnings,
		UntrustedText: true,
		Truncated:     truncated,
	}
}

func classifyPodCondition(podName string, cond k8s.PodCondition) (DiagnosticHighlight, bool) {
	if !strings.EqualFold(cond.Type, "PodScheduled") || !strings.EqualFold(cond.Status, "False") {
		return DiagnosticHighlight{}, false
	}
	cat := DiagCategoryScheduling
	if isResourceClaimText(cond.Reason, "", cond.Message) {
		cat = DiagCategoryResourceClaim
	}
	reason := cond.Reason
	if reason == "" {
		reason = "Unschedulable"
	}
	return DiagnosticHighlight{
		Category:      cat,
		Severity:      "error",
		Source:        "pod_condition",
		Reason:        reason,
		Subject:       podName,
		Message:       cond.Message,
		Count:         1,
		UntrustedText: true,
	}, true
}

func classifyContainerState(podName string, ctr k8s.ContainerDiagnostic) (DiagnosticHighlight, bool) {
	subject := podName
	if ctr.Name != "" {
		subject = podName + "/" + ctr.Name
	}
	reason := strings.TrimSpace(ctr.Reason)
	lowerReason := strings.ToLower(reason)

	switch {
	case isImagePullReason(lowerReason):
		return DiagnosticHighlight{
			Category:      DiagCategoryImagePull,
			Severity:      "error",
			Source:        "container_state",
			Reason:        reason,
			Subject:       subject,
			Message:       ctr.Message,
			Count:         maxInt32One(ctr.RestartCount),
			UntrustedText: true,
		}, true
	case isCrashReason(lowerReason) || (strings.EqualFold(ctr.State, "terminated") && ctr.ExitCode != 0):
		if reason == "" {
			reason = fmt.Sprintf("ExitCode%d", ctr.ExitCode)
		}
		return DiagnosticHighlight{
			Category:      DiagCategoryCrashBackOff,
			Severity:      "error",
			Source:        "container_state",
			Reason:        reason,
			Subject:       subject,
			Message:       ctr.Message,
			Count:         maxInt32One(ctr.RestartCount),
			UntrustedText: true,
		}, true
	default:
		return DiagnosticHighlight{}, false
	}
}

func classifyWarningEvent(ev k8s.ClusterEvent) DiagnosticHighlight {
	reason := strings.TrimSpace(ev.Reason)
	lowerReason := strings.ToLower(reason)
	lowerMsg := strings.ToLower(ev.Message)
	subject := strings.TrimSpace(ev.InvolvedName)
	if ev.InvolvedKind != "" && subject != "" {
		subject = ev.InvolvedKind + "/" + subject
	} else if subject == "" {
		subject = ev.InvolvedKind
	}

	cat := DiagCategoryWarning
	severity := "warning"
	switch {
	case isVolumeMountEvent(lowerReason, lowerMsg):
		cat = DiagCategoryVolumeMount
		severity = "error"
	case isResourceClaimText(ev.Reason, ev.InvolvedKind, ev.Message):
		cat = DiagCategoryResourceClaim
		severity = "error"
	case isImagePullReason(lowerReason) || strings.Contains(lowerMsg, "failed to pull image"):
		cat = DiagCategoryImagePull
		severity = "error"
	case isCrashReason(lowerReason) || lowerReason == "oomkilling" || lowerReason == "unhealthy" || strings.Contains(lowerMsg, "back-off restarting") || strings.Contains(lowerMsg, "crashloopbackoff") || strings.Contains(lowerMsg, "oomkilled"):
		cat = DiagCategoryCrashBackOff
		severity = "error"
	case lowerReason == "failedscheduling":
		cat = DiagCategoryScheduling
		severity = "error"
	}

	return DiagnosticHighlight{
		Category:      cat,
		Severity:      severity,
		Source:        "event",
		Reason:        reason,
		Subject:       subject,
		Message:       ev.Message,
		Count:         maxInt32One(ev.Count),
		UntrustedText: true,
	}
}

func isVolumeMountEvent(lowerReason, lowerMsg string) bool {
	return lowerReason == "failedmount" ||
		lowerReason == "failedattachvolume" ||
		lowerReason == "failedmapvolume" ||
		strings.Contains(lowerMsg, "mountvolume") ||
		strings.Contains(lowerMsg, "unable to attach or mount volumes")
}

func isResourceClaimText(reason, kind, message string) bool {
	combined := strings.ToLower(reason + " " + kind + " " + message)
	return strings.Contains(combined, "resourceclaim") ||
		strings.Contains(combined, "resource claim") ||
		strings.Contains(combined, "claimallocationfailed") ||
		strings.Contains(combined, "dynamic resource allocation") ||
		containsWord(combined, "dra")
}

func isImagePullReason(lowerReason string) bool {
	return lowerReason == "errimagepull" ||
		lowerReason == "imagepullbackoff" ||
		lowerReason == "invalidimagename" ||
		lowerReason == "registryunavailable"
}

func isCrashReason(lowerReason string) bool {
	return lowerReason == "backoff" ||
		lowerReason == "crashloopbackoff" ||
		lowerReason == "oomkilled" ||
		lowerReason == "createcontainerconfigerror" ||
		lowerReason == "createcontainererror" ||
		lowerReason == "runcontainererror"
}

func containsWord(s, word string) bool {
	idx := 0
	for {
		pos := strings.Index(s[idx:], word)
		if pos == -1 {
			return false
		}
		start := idx + pos
		end := start + len(word)
		leftOK := start == 0 || !isASCIIAlphaNum(s[start-1])
		rightOK := end == len(s) || !isASCIIAlphaNum(s[end])
		if leftOK && rightOK {
			return true
		}
		idx = start + len(word)
	}
}

func isASCIIAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func maxInt32One(n int32) int32 {
	if n <= 0 {
		return 1
	}
	return n
}

func selectPreferredLogPod(pods []k8s.PodDiagnostic) k8s.PodDiagnostic {
	for _, p := range pods {
		if !p.Ready || !strings.EqualFold(p.Phase, "Running") {
			return p
		}
		for _, c := range p.Containers {
			if !c.Ready || !strings.EqualFold(c.State, "running") {
				return p
			}
		}
	}
	return pods[0]
}

func selectPreferredContainer(ctrs []k8s.ContainerDiagnostic) string {
	for _, c := range ctrs {
		if !c.Ready || !strings.EqualFold(c.State, "running") {
			return c.Name
		}
	}
	return ctrs[0].Name
}

func enforceDiagnosticBudget(highlights *[]DiagnosticHighlight, pods *[]k8s.PodDiagnostic, events *[]k8s.ClusterEvent, budget int) bool {
	remaining := budget
	truncated := false
	consume := func(s *string) {
		if len(*s) <= remaining {
			remaining -= len(*s)
			return
		}
		truncated = true
		if remaining <= 0 {
			*s = ""
			return
		}
		cut := remaining
		for cut > 0 && !utf8.RuneStart((*s)[cut]) {
			cut--
		}
		*s = (*s)[:cut]
		remaining -= len(*s)
	}

	for i := range *highlights {
		consume(&(*highlights)[i].Message)
	}
	for i := range *events {
		consume(&(*events)[i].Message)
	}
	for i := range *pods {
		for j := range (*pods)[i].Conditions {
			consume(&(*pods)[i].Conditions[j].Message)
		}
		for j := range (*pods)[i].Containers {
			consume(&(*pods)[i].Containers[j].Message)
		}
	}
	return truncated
}

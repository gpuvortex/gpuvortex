// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/gpuvortex/gpuvortex/internal/redact"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
)

const (
	// InventoryVerified indicates node inventory was read directly from the Kubernetes API.
	InventoryVerified = "verified"
	// InventoryUnverified indicates node or resource discovery was restricted by Kubernetes RBAC (403 Forbidden).
	InventoryUnverified = "unverified"

	// DefaultPodLogTailLines is the default number of log lines fetched per pod log request.
	DefaultPodLogTailLines int64 = 200
	// MaxPodLogTailLines caps the number of log lines requested from Kubernetes.
	MaxPodLogTailLines int64 = 2000
	// MaxPodLogBytes enforces a hard 64 KiB cap on returned pod log bytes.
	MaxPodLogBytes int64 = 65536
)

// ErrForbidden marks Kubernetes API 403 Forbidden errors distinct from 401 Unauthorized and connectivity failures.
var ErrForbidden = errors.New("kubernetes rbac forbidden")

// ErrRunnerStartupTimeout marks WaitRunnerStarted timing out before the runner container entered Running state.
var ErrRunnerStartupTimeout = errors.New("runner pod startup timed out")

// IsForbiddenError reports whether err represents a Kubernetes RBAC 403 Forbidden response.
// It returns false for nil, 401 Unauthorized, and network/connectivity errors.
func IsForbiddenError(err error) bool {
	if err == nil {
		return false
	}
	return errors.Is(err, ErrForbidden) || apierrors.IsForbidden(err)
}

// ClusterTarget identifies a target Kubernetes cluster and optional inline kubeconfig YAML.
type ClusterTarget struct {
	ID         string
	Kubeconfig string
}

// GPUGroup summarizes discovered accelerators of a single vendor/resource type.
type GPUGroup struct {
	Vendor          string `json:"vendor"`
	ResourceName    string `json:"resourceName"`
	NodeCount       int    `json:"nodeCount"`
	TotalGPUs       int    `json:"totalGpus"`
	AllocatableGPUs int    `json:"allocatableGpus"`
}

// NodeTaint represents a Kubernetes node taint or derived pod toleration target.
type NodeTaint struct {
	Key    string `json:"key"`
	Value  string `json:"value,omitempty"`
	Effect string `json:"effect"`
}

// NodeInfo describes health, accelerator capacity, pressure conditions, and taint classification for one node.
type NodeInfo struct {
	Name               string      `json:"name"`
	Ready              bool        `json:"ready"`
	Schedulable        bool        `json:"schedulable"`
	GPUSku             string      `json:"gpuSku,omitempty"`
	GPUCount           int         `json:"gpuCount"`
	AllocatableGPUs    int         `json:"allocatableGpus"`
	PressureConditions []string    `json:"pressureConditions"`
	Taints             []NodeTaint `json:"taints"`
	StaticTaints       []NodeTaint `json:"staticTaints"`
	ConditionTaints    []NodeTaint `json:"conditionTaints"`
	BlockingTaints     []NodeTaint `json:"blockingTaints"`
}

// ClusterNodeSummary aggregates node readiness, pressure, taint, and RuntimeClass discovery across a cluster.
type ClusterNodeSummary struct {
	TotalNodes         int         `json:"totalNodes"`
	ReadyNodes         int         `json:"readyNodes"`
	SchedulableNodes   int         `json:"schedulableNodes"`
	PressuredNodes     int         `json:"pressuredNodes"`
	TaintedNodes       int         `json:"taintedNodes"`
	GPUNodes           int         `json:"gpuNodes"`
	CommonStaticTaints []NodeTaint `json:"commonStaticTaints"`
	RuntimeClasses     []string    `json:"runtimeClasses"`
	RuntimeClassStatus string      `json:"runtimeClassStatus,omitempty"`
	Warnings           []string    `json:"warnings"`
}

// RolePlacementDemand specifies per-role replica and per-replica GPU placement requirements.
type RolePlacementDemand struct {
	Role           string `json:"role"`
	Replicas       int    `json:"replicas"`
	GPUsPerReplica int    `json:"gpusPerReplica"`
}

// PlacementPreflightRequest describes the workload placement requirements to verify before deployment.
type PlacementPreflightRequest struct {
	Replicas           int                   `json:"replicas"`
	TensorParallelSize int                   `json:"tensorParallelSize"`
	RequireGPU         bool                  `json:"requireGpu"`
	RuntimeClassName   string                `json:"runtimeClassName,omitempty"`
	RoleDemands        []RolePlacementDemand `json:"roleDemands,omitempty"`
}

// PlacementPreflightResult reports whether a workload can be placed on healthy schedulable nodes.
// FitsNow and AggregateCapacityFits are nil when node inventory is unverified (403 Forbidden).
type PlacementPreflightResult struct {
	TotalNodes            int         `json:"totalNodes"`
	HealthyNodes          int         `json:"healthyNodes"`
	SchedulableGPUNodes   int         `json:"schedulableGpuNodes"`
	FitsNow               *bool       `json:"fitsNow"`
	FitReason             string      `json:"fitReason"`
	AggregateCapacityFits *bool       `json:"aggregateCapacityFits"`
	InventoryLevel        string      `json:"inventoryLevel"`
	AutoTolerations       []NodeTaint `json:"autoTolerations"`
	ResolvedRuntimeClass  string      `json:"resolvedRuntimeClass,omitempty"`
	NodeDiagnostics       []NodeInfo  `json:"nodeDiagnostics"`
	Warnings              []string    `json:"warnings"`
}

// ClusterHealth summarizes live API server connectivity, version, and node readiness.
type ClusterHealth struct {
	Healthy    bool   `json:"healthy"`
	Version    string `json:"version"`
	NodeCount  int    `json:"nodeCount"`
	ReadyNodes int    `json:"readyNodes"`
	Message    string `json:"message"`
}

// DynamoPlatformStatus describes the installed NVIDIA Dynamo operator & chart state.
type DynamoPlatformStatus struct {
	Installed  bool   `json:"installed"`
	Namespace  string `json:"namespace"`
	Version    string `json:"version"`
	GroveReady bool   `json:"groveReady"`
	KaiEnabled bool   `json:"kaiEnabled"`
	Message    string `json:"message"`
}

// DynamoDeploymentStatus summarizes the observed state of a DynamoGraphDeployment CR.
type DynamoDeploymentStatus struct {
	Name      string `json:"name"`
	Namespace string `json:"namespace"`
	Phase     string `json:"phase"`
	Ready     bool   `json:"ready"`
	Message   string `json:"message"`
	Manifest  string `json:"-"`
}

// ContainerDiagnostic captures runtime state and restart metrics for a single pod container.
type ContainerDiagnostic struct {
	Name         string `json:"name"`
	Ready        bool   `json:"ready"`
	State        string `json:"state"`
	Reason       string `json:"reason,omitempty"`
	Message      string `json:"message,omitempty"`
	ExitCode     int32  `json:"exitCode,omitempty"`
	RestartCount int32  `json:"restartCount"`
}

// PodCondition represents a Kubernetes pod status condition with sanitized message text.
type PodCondition struct {
	Type    string `json:"type"`
	Status  string `json:"status"`
	Reason  string `json:"reason,omitempty"`
	Message string `json:"message,omitempty"`
}

// PodDiagnostic captures observed health, role, container states, and conditions for one workload pod.
type PodDiagnostic struct {
	Name          string                `json:"name"`
	Namespace     string                `json:"namespace"`
	Role          string                `json:"role"`
	Phase         string                `json:"phase"`
	Ready         bool                  `json:"ready"`
	RestartCount  int32                 `json:"restartCount"`
	NodeName      string                `json:"nodeName,omitempty"`
	RequestedGPUs int                   `json:"requestedGpus,omitempty"`
	DRAClaims     []string              `json:"draClaims,omitempty"`
	Containers    []ContainerDiagnostic `json:"containers"`
	Conditions    []PodCondition        `json:"conditions"`
	CreatedAt     time.Time             `json:"createdAt"`
}

// DRAClaimDevice describes a single allocated device entry from ResourceClaim.status.allocation.devices.results.
type DRAClaimDevice struct {
	Request string `json:"request,omitempty"`
	Driver  string `json:"driver,omitempty"`
	Pool    string `json:"pool,omitempty"`
	Device  string `json:"device,omitempty"`
}

// DRAClaimAllocation captures allocated accelerator device counts from a Kubernetes DRA ResourceClaim.
type DRAClaimAllocation struct {
	Name        string           `json:"name"`
	Namespace   string           `json:"namespace"`
	APIVersion  string           `json:"apiVersion,omitempty"`
	Allocated   bool             `json:"allocated"`
	DeviceCount int              `json:"deviceCount"`
	NodeName    string           `json:"nodeName,omitempty"`
	Devices     []DRAClaimDevice `json:"devices,omitempty"`
}

// ClusterEvent represents a Kubernetes event with redacted message text.
type ClusterEvent struct {
	Type         string    `json:"type"`
	Reason       string    `json:"reason"`
	Message      string    `json:"message"`
	InvolvedKind string    `json:"involvedKind"`
	InvolvedName string    `json:"involvedName"`
	Count        int32     `json:"count"`
	FirstSeen    time.Time `json:"firstSeen"`
	LastSeen     time.Time `json:"lastSeen"`
}

// PodLogResponse carries bounded, credential-redacted container logs explicitly flagged as untrusted text.
type PodLogResponse struct {
	PodName       string `json:"podName"`
	Container     string `json:"container"`
	Content       string `json:"content"`
	Bytes         int    `json:"bytes"`
	Truncated     bool   `json:"truncated"`
	UntrustedText bool   `json:"untrustedText"`
}

// PVCRequest describes a PersistentVolumeClaim managed in the storage namespace.
type PVCRequest struct {
	Name      string
	Namespace string
	Capacity  string
	Kind      string
	Labels    map[string]string
}

// ReusablePVCInfo summarizes an existing PersistentVolumeClaim discovered during read-only storage probing.
type ReusablePVCInfo struct {
	Name         string   `json:"name"`
	Capacity     string   `json:"capacity"`
	StorageClass string   `json:"storageClass,omitempty"`
	Phase        string   `json:"phase"`
	AccessModes  []string `json:"accessModes"`
}

// StorageReuseProbe reports existing storage namespace, PVC, and HF token Secret existence without exposing Secret values.
type StorageReuseProbe struct {
	Namespace            string            `json:"namespace"`
	NamespaceExists      bool              `json:"namespaceExists"`
	AccessLevel          string            `json:"accessLevel"`
	HFTokenSecretPresent *bool             `json:"hfTokenSecretPresent"`
	HFTokenSecretName    string            `json:"hfTokenSecretName"`
	PVCs                 []ReusablePVCInfo `json:"pvcs"`
	Warnings             []string          `json:"warnings"`
}

// ModelCacheJobRequest describes a batch/v1 Job for downloading or deleting cached model artifacts.
type ModelCacheJobRequest struct {
	JobName           string      `json:"jobName"`
	Namespace         string      `json:"namespace"`
	Operation         string      `json:"operation"`
	VolumeName        string      `json:"volumeName"`
	VolumeKind        string      `json:"volumeKind"`
	VolumePath        string      `json:"volumePath,omitempty"`
	RepoID            string      `json:"repoId"`
	Revision          string      `json:"revision"`
	TargetSubpath     string      `json:"targetSubpath"`
	StaticTolerations []NodeTaint `json:"staticTolerations,omitempty"`
	HFSecretName      string      `json:"hfSecretName,omitempty"`
}

// JobStatus summarizes the observed state of a model cache batch/v1 Job.
type JobStatus struct {
	Name          string `json:"name"`
	Namespace     string `json:"namespace"`
	Phase         string `json:"phase"`
	Active        int32  `json:"active"`
	Succeeded     int32  `json:"succeeded"`
	Failed        int32  `json:"failed"`
	SizeBytes     int64  `json:"sizeBytes,omitempty"`
	FailureDetail string `json:"failureDetail,omitempty"`
	NodeName      string `json:"nodeName,omitempty"`
	Message       string `json:"message,omitempty"`
}

// VolumeScanArtifact describes a cached model artifact observed on a storage volume.
type VolumeScanArtifact struct {
	RepoID        string   `json:"repoId"`
	Revision      string   `json:"revision"`
	TargetSubpath string   `json:"targetSubpath"`
	SizeBytes     int64    `json:"sizeBytes"`
	Present       bool     `json:"present"`
	Nodes         []string `json:"nodes"`
}

// RunnerPodRequest describes an ephemeral simulation runner Pod created inside a workload namespace.
type RunnerPodRequest struct {
	Name              string            `json:"name"`
	Namespace         string            `json:"namespace"`
	Image             string            `json:"image"`
	Command           []string          `json:"command,omitempty"`
	Args              []string          `json:"args,omitempty"`
	Env               map[string]string `json:"env,omitempty"`
	StaticTolerations []NodeTaint       `json:"staticTolerations,omitempty"`
	Labels            map[string]string `json:"labels,omitempty"`
}

// RunnerPodStatus summarizes the observed startup/runtime state and sanitized diagnostics of a runner Pod.
type RunnerPodStatus struct {
	Name                      string         `json:"name"`
	Namespace                 string         `json:"namespace"`
	Phase                     string         `json:"phase"`
	RunnerContainerRunning    bool           `json:"runnerContainerRunning"`
	RunnerContainerTerminated bool           `json:"runnerContainerTerminated"`
	ExitCode                  int32          `json:"exitCode,omitempty"`
	WaitingReason             string         `json:"waitingReason,omitempty"`
	WaitingMessage            string         `json:"waitingMessage,omitempty"`
	Conditions                []PodCondition `json:"conditions"`
	RecentEvents              []ClusterEvent `json:"recentEvents"`
	FailureDetail             string         `json:"failureDetail,omitempty"`
}

// ClusterClient abstracts Kubernetes API operations per cluster.
type ClusterClient interface {
	CheckConnectivity(ctx context.Context, kubeconfig string) (ClusterHealth, error)
	DiscoverGPUs(ctx context.Context, target ClusterTarget) ([]GPUGroup, error)
	InspectNodes(ctx context.Context, kubeconfig string) ([]NodeInfo, ClusterNodeSummary, error)
	ListRuntimeClasses(ctx context.Context, kubeconfig string) ([]string, error)
	CheckPlacementPreflight(ctx context.Context, kubeconfig string, req PlacementPreflightRequest) (PlacementPreflightResult, error)
	GetDynamoPlatformStatus(ctx context.Context, target ClusterTarget) (DynamoPlatformStatus, error)
	ApplyManifest(ctx context.Context, target ClusterTarget, namespace, manifest string) error
	GetDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (DynamoDeploymentStatus, error)
	PatchDynamoDeployment(ctx context.Context, kubeconfig, namespace, name string, manifestJSON []byte) (string, error)
	WatchDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (<-chan DynamoDeploymentStatus, error)
	DeleteDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) error
	ListPods(ctx context.Context, kubeconfig, namespace string) ([]PodDiagnostic, error)
	ListDRAAllocations(ctx context.Context, kubeconfig, namespace string) ([]DRAClaimAllocation, string, error)
	ListEvents(ctx context.Context, kubeconfig, namespace string) ([]ClusterEvent, error)
	GetPodLogs(ctx context.Context, kubeconfig, namespace, podName, container string, tailLines, limitBytes int64) (PodLogResponse, error)
	EnsureNamespace(ctx context.Context, target ClusterTarget, namespace string, labels map[string]string) error
	DeleteNamespace(ctx context.Context, target ClusterTarget, namespace string) error
	EnsurePVC(ctx context.Context, target ClusterTarget, req PVCRequest) error
	DeletePVC(ctx context.Context, target ClusterTarget, namespace, name string) error
	RunModelCacheJob(ctx context.Context, kubeconfig string, req ModelCacheJobRequest) (JobStatus, error)
	GetJobStatus(ctx context.Context, kubeconfig, namespace, jobName string) (JobStatus, error)
	DeleteJob(ctx context.Context, kubeconfig, namespace, jobName string) error
	ScanStorageVolume(ctx context.Context, kubeconfig, namespace, volumeName, volumeKind, volumePath string) ([]VolumeScanArtifact, []string, error)
	AcquirePoolNamespace(ctx context.Context, kubeconfig, poolPrefix, clusterID, deploymentID, instanceID string) (NamespaceClaim, error)
	ReleasePoolNamespace(ctx context.Context, kubeconfig string, claim NamespaceClaim) error
	ListManagedNamespaces(ctx context.Context, kubeconfig, dynamicPrefix, poolPrefix string) ([]ManagedNamespace, error)
	ProbeMonitoringStack(ctx context.Context, kubeconfig string) ([]MonitoringComponentStatus, []string, error)
	ProbeStorageReuse(ctx context.Context, kubeconfig, storageNamespace string) (StorageReuseProbe, error)
	CreateRunnerPod(ctx context.Context, kubeconfig string, req RunnerPodRequest) (RunnerPodStatus, error)
	WaitRunnerStarted(ctx context.Context, kubeconfig, namespace, podName string, timeout time.Duration) (RunnerPodStatus, error)
	CopyPodArtifacts(ctx context.Context, kubeconfig, namespace, podName, destDir string) ([]string, error)
	DeletePod(ctx context.Context, kubeconfig, namespace, podName string) error
}

type stubRunnerFailure struct {
	status RunnerPodStatus
	err    error
}

// StubClient provides a deterministic in-memory ClusterClient for local dev and tests.
type StubClient struct {
	mu                   sync.RWMutex
	manifests            map[string]string
	jobs                 map[string]JobStatus
	jobRequests          []ModelCacheJobRequest
	volumeArtifacts      map[string]map[string]VolumeScanArtifact
	scanNodes            []string
	jobHandler           func(req ModelCacheJobRequest) (JobStatus, bool)
	namespaces           map[string]ManagedNamespace
	leases               map[string]NamespaceClaim
	poolConflictOnce     map[string]bool
	poolLocksMu          sync.Mutex
	poolLocks            map[string]*sync.Mutex
	deleteDelay          time.Duration
	deleteDeploymentHook func(ctx context.Context, target ClusterTarget, namespace, name string) error
	deleteNamespaceHook  func(ctx context.Context, target ClusterTarget, namespace string) error
	monitoringComponents []MonitoringComponentStatus
	monitoringWarnings   []string
	monitoringErr        error
	monitoringSet        bool
	storageReuseProbe    StorageReuseProbe
	storageReuseErr      error
	storageReuseSet      bool
	dynamoStatus         DynamoPlatformStatus
	dynamoErr            error
	dynamoSet            bool

	runnerPods            map[string]RunnerPodStatus
	runnerPodRequests     []RunnerPodRequest
	deletedPods           []string
	copiedArtifactPods    []string
	runnerArtifacts       map[string]map[string][]byte
	runnerHoldRunning     bool
	runnerInjectedFailure map[string]stubRunnerFailure
	createRunnerPodHook   func(ctx context.Context, kubeconfig string, req RunnerPodRequest) (RunnerPodStatus, error)
	waitRunnerStartedHook func(ctx context.Context, kubeconfig, namespace, podName string, timeout time.Duration) (RunnerPodStatus, error)
	copyPodArtifactsHook  func(ctx context.Context, kubeconfig, namespace, podName, destDir string) ([]string, error)
	deletePodHook         func(ctx context.Context, kubeconfig, namespace, podName string) error

	draAllocations map[string][]DRAClaimAllocation
	draAPIVersions map[string]string
	draErrors      map[string]error
	stubPods       map[string][]PodDiagnostic
}

// NewStubClient returns a StubClient ready for local development and tests.
func NewStubClient() *StubClient {
	return &StubClient{
		manifests:             make(map[string]string),
		jobs:                  make(map[string]JobStatus),
		volumeArtifacts:       make(map[string]map[string]VolumeScanArtifact),
		namespaces:            make(map[string]ManagedNamespace),
		leases:                make(map[string]NamespaceClaim),
		poolConflictOnce:      make(map[string]bool),
		poolLocks:             make(map[string]*sync.Mutex),
		runnerPods:            make(map[string]RunnerPodStatus),
		runnerArtifacts:       make(map[string]map[string][]byte),
		runnerInjectedFailure: make(map[string]stubRunnerFailure),
		draAllocations:        make(map[string][]DRAClaimAllocation),
		draAPIVersions:        make(map[string]string),
		draErrors:             make(map[string]error),
		stubPods:              make(map[string][]PodDiagnostic),
	}
}

// InjectPoolConflictSlot causes the next AcquirePoolNamespace attempt on namespace to simulate a 409 Conflict.
func (c *StubClient) InjectPoolConflictSlot(namespace string) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return
	}
	c.mu.Lock()
	if c.poolConflictOnce == nil {
		c.poolConflictOnce = make(map[string]bool)
	}
	c.poolConflictOnce[ns] = true
	c.mu.Unlock()
}

// SeedManagedNamespace registers a managed namespace (and optional Lease) inside StubClient for tests.
func (c *StubClient) SeedManagedNamespace(ns ManagedNamespace) {
	name := strings.TrimSpace(ns.Name)
	if name == "" {
		return
	}
	cp := cloneManagedNamespace(ns)
	if cp.Phase == "" {
		cp.Phase = "Active"
	}
	c.mu.Lock()
	if c.namespaces == nil {
		c.namespaces = make(map[string]ManagedNamespace)
	}
	if c.leases == nil {
		c.leases = make(map[string]NamespaceClaim)
	}
	c.namespaces[name] = cp
	if cp.ActiveLease != nil {
		c.leases[name] = *cp.ActiveLease
	}
	c.mu.Unlock()
}

// SetDeleteDelay configures an artificial teardown delay for testing async 202 Accepted deletion.
func (c *StubClient) SetDeleteDelay(d time.Duration) {
	c.mu.Lock()
	c.deleteDelay = d
	c.mu.Unlock()
}

// SetDeleteDeploymentHook overrides DeleteDynamoDeployment behavior in StubClient tests.
func (c *StubClient) SetDeleteDeploymentHook(fn func(ctx context.Context, target ClusterTarget, namespace, name string) error) {
	c.mu.Lock()
	c.deleteDeploymentHook = fn
	c.mu.Unlock()
}

// SetDeleteNamespaceHook overrides DeleteNamespace behavior in StubClient tests.
func (c *StubClient) SetDeleteNamespaceHook(fn func(ctx context.Context, target ClusterTarget, namespace string) error) {
	c.mu.Lock()
	c.deleteNamespaceHook = fn
	c.mu.Unlock()
}

// SetMonitoringProbeResult overrides ProbeMonitoringStack output in StubClient tests.
func (c *StubClient) SetMonitoringProbeResult(components []MonitoringComponentStatus, warnings []string, err error) {
	c.mu.Lock()
	c.monitoringComponents = cloneMonitoringComponents(components)
	c.monitoringWarnings = cloneStrings(warnings)
	c.monitoringErr = err
	c.monitoringSet = true
	c.mu.Unlock()
}

// SetStorageReuseProbeResult overrides ProbeStorageReuse output in StubClient tests.
func (c *StubClient) SetStorageReuseProbeResult(probe StorageReuseProbe, err error) {
	c.mu.Lock()
	c.storageReuseProbe = cloneStorageReuseProbe(probe)
	c.storageReuseErr = err
	c.storageReuseSet = true
	c.mu.Unlock()
}

// SetDynamoPlatformStatus overrides GetDynamoPlatformStatus output in StubClient tests.
func (c *StubClient) SetDynamoPlatformStatus(st DynamoPlatformStatus, err error) {
	c.mu.Lock()
	c.dynamoStatus = st
	c.dynamoErr = err
	c.dynamoSet = true
	c.mu.Unlock()
}

// SetModelCacheJobHandler configures an optional hook to control StubClient.RunModelCacheJob outcomes in tests.
func (c *StubClient) SetModelCacheJobHandler(fn func(req ModelCacheJobRequest) (JobStatus, bool)) {
	c.mu.Lock()
	c.jobHandler = fn
	c.mu.Unlock()
}

// SetJobStatus overrides the observed status for a job in StubClient.
func (c *StubClient) SetJobStatus(namespace, jobName string, st JobStatus) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	st.Name = jobName
	st.Namespace = ns
	c.mu.Lock()
	if c.jobs == nil {
		c.jobs = make(map[string]JobStatus)
	}
	c.jobs[ns+"/"+jobName] = st
	c.mu.Unlock()
}

// SetVolumeScanArtifacts configures discovered artifacts and scanned node names for a volume in StubClient.
func (c *StubClient) SetVolumeScanArtifacts(namespace, volumeName string, artifacts []VolumeScanArtifact, nodes []string) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	volKey := ns + "/" + strings.TrimSpace(volumeName)
	bySubpath := make(map[string]VolumeScanArtifact, len(artifacts))
	for _, a := range artifacts {
		bySubpath[a.TargetSubpath] = cloneVolumeScanArtifact(a)
	}
	c.mu.Lock()
	if c.volumeArtifacts == nil {
		c.volumeArtifacts = make(map[string]map[string]VolumeScanArtifact)
	}
	c.volumeArtifacts[volKey] = bySubpath
	if nodes != nil {
		c.scanNodes = uniqueSortedStrings(nodes)
	} else {
		c.scanNodes = nil
	}
	c.mu.Unlock()
}

// RecordedJobRequests returns a deep-copied snapshot of RunModelCacheJob requests seen by StubClient.
func (c *StubClient) RecordedJobRequests() []ModelCacheJobRequest {
	c.mu.RLock()
	defer c.mu.RUnlock()
	out := make([]ModelCacheJobRequest, len(c.jobRequests))
	for i, req := range c.jobRequests {
		req.StaticTolerations = cloneTaints(req.StaticTolerations)
		out[i] = req
	}
	return out
}

func (c *StubClient) CheckConnectivity(_ context.Context, kubeconfig string) (ClusterHealth, error) {
	_ = strings.TrimSpace(kubeconfig)
	return ClusterHealth{
		Healthy:    true,
		Version:    "v1.31.0-stub",
		NodeCount:  2,
		ReadyNodes: 2,
		Message:    "connected (stub)",
	}, nil
}

func (c *StubClient) DiscoverGPUs(_ context.Context, _ ClusterTarget) ([]GPUGroup, error) {
	return []GPUGroup{
		{
			Vendor:          "nvidia",
			ResourceName:    "nvidia.com/gpu",
			NodeCount:       2,
			TotalGPUs:       8,
			AllocatableGPUs: 8,
		},
	}, nil
}

func (c *StubClient) ListRuntimeClasses(_ context.Context, _ string) ([]string, error) {
	return []string{"nvidia"}, nil
}

func (c *StubClient) InspectNodes(_ context.Context, _ string) ([]NodeInfo, ClusterNodeSummary, error) {
	nodes := stubNodes()
	summary := summarizeNodes(nodes, []string{"nvidia"}, InventoryVerified, nil)
	return nodes, summary, nil
}

func (c *StubClient) CheckPlacementPreflight(ctx context.Context, kubeconfig string, req PlacementPreflightRequest) (PlacementPreflightResult, error) {
	nodes, summary, err := c.InspectNodes(ctx, kubeconfig)
	if err != nil {
		return PlacementPreflightResult{}, err
	}
	return evaluatePlacementPreflight(nodes, summary, req), nil
}

func stubNodes() []NodeInfo {
	gpuTaint := NodeTaint{
		Key:    "nvidia.com/gpu",
		Value:  "present",
		Effect: "NoSchedule",
	}
	return []NodeInfo{
		{
			Name:               "stub-gpu-node-0",
			Ready:              true,
			Schedulable:        true,
			GPUSku:             "NVIDIA-H100-80GB-HBM3",
			GPUCount:           4,
			AllocatableGPUs:    4,
			PressureConditions: []string{},
			Taints:             []NodeTaint{gpuTaint},
			StaticTaints:       []NodeTaint{gpuTaint},
			ConditionTaints:    []NodeTaint{},
			BlockingTaints:     []NodeTaint{},
		},
		{
			Name:               "stub-gpu-node-1",
			Ready:              true,
			Schedulable:        true,
			GPUSku:             "NVIDIA-H100-80GB-HBM3",
			GPUCount:           4,
			AllocatableGPUs:    4,
			PressureConditions: []string{},
			Taints:             []NodeTaint{gpuTaint},
			StaticTaints:       []NodeTaint{gpuTaint},
			ConditionTaints:    []NodeTaint{},
			BlockingTaints:     []NodeTaint{},
		},
	}
}

// IsKubeletConditionTaintKey reports whether key is a kubelet-managed condition or lifecycle taint key
// that must never be auto-tolerated.
func IsKubeletConditionTaintKey(key string) bool {
	k := strings.TrimSpace(key)
	return strings.HasPrefix(k, "node.kubernetes.io/") || k == "node.cloudprovider.kubernetes.io/uninitialized"
}

// IsSafeAutoTolerableTaint reports whether t is safe to auto-tolerate on workload pods.
// Only non-empty static NoSchedule/PreferNoSchedule taints outside kubelet condition prefixes are allowed.
// NoExecute taints and all node.kubernetes.io/* condition taints are always rejected.
func IsSafeAutoTolerableTaint(t NodeTaint) bool {
	key := strings.TrimSpace(t.Key)
	if key == "" {
		return false
	}
	if IsKubeletConditionTaintKey(key) {
		return false
	}
	return t.Effect == "NoSchedule" || t.Effect == "PreferNoSchedule"
}

// FilterSafeStaticTolerations returns a deduplicated, deterministically sorted slice of safe static taints.
func FilterSafeStaticTolerations(taints []NodeTaint) []NodeTaint {
	if len(taints) == 0 {
		return []NodeTaint{}
	}
	seen := make(map[string]struct{}, len(taints))
	out := make([]NodeTaint, 0, len(taints))
	for _, t := range taints {
		if !IsSafeAutoTolerableTaint(t) {
			continue
		}
		clean := NodeTaint{
			Key:    strings.TrimSpace(t.Key),
			Value:  strings.TrimSpace(t.Value),
			Effect: strings.TrimSpace(t.Effect),
		}
		id := taintID(clean)
		if _, exists := seen[id]; exists {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, clean)
	}
	sortTaints(out)
	return out
}

func summarizeNodes(nodes []NodeInfo, runtimeClasses []string, rcStatus string, extraWarnings []string) ClusterNodeSummary {
	summary := ClusterNodeSummary{
		TotalNodes:         len(nodes),
		CommonStaticTaints: []NodeTaint{},
		RuntimeClasses:     uniqueSortedStrings(runtimeClasses),
		RuntimeClassStatus: rcStatus,
		Warnings:           []string{},
	}
	if summary.RuntimeClassStatus == "" {
		summary.RuntimeClassStatus = InventoryVerified
	}

	healthyGPUNodes := make([]NodeInfo, 0, len(nodes))
	for _, n := range nodes {
		if n.Ready {
			summary.ReadyNodes++
		}
		if n.Schedulable {
			summary.SchedulableNodes++
		}
		if len(n.PressureConditions) > 0 {
			summary.PressuredNodes++
		}
		if len(n.Taints) > 0 {
			summary.TaintedNodes++
		}
		if n.GPUCount > 0 || n.AllocatableGPUs > 0 {
			summary.GPUNodes++
			if n.Schedulable && n.AllocatableGPUs > 0 {
				healthyGPUNodes = append(healthyGPUNodes, n)
			}
		}
	}

	summary.CommonStaticTaints = commonSafeStaticTaints(healthyGPUNodes)

	warnings := make([]string, 0, len(extraWarnings)+2)
	if summary.PressuredNodes > 0 {
		warnings = append(warnings, fmt.Sprintf("%d node(s) report active pressure conditions", summary.PressuredNodes))
	}
	if summary.GPUNodes > 0 && len(healthyGPUNodes) == 0 {
		warnings = append(warnings, fmt.Sprintf("all %d GPU node(s) are currently unhealthy, pressured, or unschedulable", summary.GPUNodes))
	}
	warnings = append(warnings, extraWarnings...)
	summary.Warnings = uniqueStrings(warnings)
	return summary
}

func resolveRuntimeClass(requested string, classes []string, rcStatus string) (string, []string) {
	req := strings.TrimSpace(requested)
	if req == "" {
		return "", nil
	}
	classSet := make(map[string]struct{}, len(classes))
	for _, rc := range classes {
		classSet[strings.TrimSpace(rc)] = struct{}{}
	}
	if strings.EqualFold(req, "auto") {
		if rcStatus == InventoryUnverified {
			return "nvidia", []string{`RuntimeClass discovery is unverified due to RBAC; resolving runtimeClassName="auto" to "nvidia"`}
		}
		if _, ok := classSet["nvidia"]; ok {
			return "nvidia", nil
		}
		return "", []string{`RuntimeClass "nvidia" was not found in cluster; omitting runtimeClassName`}
	}
	if rcStatus == InventoryVerified {
		if _, ok := classSet[req]; !ok {
			return req, []string{fmt.Sprintf("requested RuntimeClass %q was not found in cluster", req)}
		}
	}
	return req, nil
}

func evaluatePlacementPreflight(nodes []NodeInfo, summary ClusterNodeSummary, req PlacementPreflightRequest) PlacementPreflightResult {
	replicas := req.Replicas
	if replicas <= 0 {
		replicas = 1
	}
	tp := req.TensorParallelSize
	if tp <= 0 {
		tp = 1
	}

	resolvedRC, rcWarnings := resolveRuntimeClass(req.RuntimeClassName, summary.RuntimeClasses, summary.RuntimeClassStatus)

	healthyNodes := 0
	schedulableNodes := make([]NodeInfo, 0, len(nodes))
	for _, n := range nodes {
		if n.Ready && len(n.PressureConditions) == 0 {
			healthyNodes++
		}
		if n.Schedulable {
			schedulableNodes = append(schedulableNodes, n)
		}
	}

	var autoTolerations []NodeTaint
	if req.RequireGPU {
		autoTolerations = FilterSafeStaticTolerations(summary.CommonStaticTaints)
	} else {
		autoTolerations = commonSafeStaticTaints(schedulableNodes)
	}
	tolerated := make(map[string]struct{}, len(autoTolerations))
	for _, t := range autoTolerations {
		tolerated[taintID(t)] = struct{}{}
	}

	eligibleNodes := make([]NodeInfo, 0, len(schedulableNodes))
	for _, n := range schedulableNodes {
		if req.RequireGPU && n.AllocatableGPUs <= 0 {
			continue
		}
		if !allNoScheduleStaticTolerated(n, tolerated) {
			continue
		}
		eligibleNodes = append(eligibleNodes, n)
	}

	warnings := make([]string, 0, len(summary.Warnings)+len(rcWarnings))
	warnings = append(warnings, summary.Warnings...)
	warnings = append(warnings, rcWarnings...)

	diagnostics := cloneNodeInfos(nodes)
	res := PlacementPreflightResult{
		TotalNodes:           len(nodes),
		HealthyNodes:         healthyNodes,
		AutoTolerations:      autoTolerations,
		ResolvedRuntimeClass: resolvedRC,
		InventoryLevel:       InventoryVerified,
		NodeDiagnostics:      diagnostics,
		Warnings:             uniqueStrings(warnings),
	}

	if req.RequireGPU {
		res.SchedulableGPUNodes = len(eligibleNodes)
		if healthyNodes == 0 || len(eligibleNodes) == 0 {
			res.FitsNow = boolPtr(false)
			res.AggregateCapacityFits = boolPtr(false)
			reasons := make([]string, 0, len(nodes))
			for _, n := range nodes {
				reasons = append(reasons, describeNodeIssue(n, tolerated, true))
			}
			if len(reasons) == 0 {
				res.FitReason = "no nodes found in cluster"
			} else if healthyNodes == 0 {
				res.FitReason = fmt.Sprintf("no healthy nodes available (0/%d healthy): %s", len(nodes), strings.Join(reasons, "; "))
			} else {
				res.FitReason = fmt.Sprintf("no schedulable GPU nodes available (0/%d eligible): %s", len(nodes), strings.Join(reasons, "; "))
			}
			return res
		}

		if len(req.RoleDemands) > 0 {
			podDemands := make([]int, 0)
			roleSummary := make([]string, 0, len(req.RoleDemands))
			requiredGPUs := 0
			for _, d := range req.RoleDemands {
				reps := d.Replicas
				if reps <= 0 {
					reps = 1
				}
				gpus := d.GPUsPerReplica
				if gpus <= 0 {
					gpus = 1
				}
				roleLabel := strings.TrimSpace(d.Role)
				if roleLabel == "" {
					roleLabel = "worker"
				}
				roleSummary = append(roleSummary, fmt.Sprintf("%s:%dx%dGPU", roleLabel, reps, gpus))
				for i := 0; i < reps; i++ {
					podDemands = append(podDemands, gpus)
					requiredGPUs += gpus
				}
			}
			sort.Slice(podDemands, func(i, j int) bool { return podDemands[i] > podDemands[j] })

			remaining := make([]int, len(eligibleNodes))
			totalAlloc := 0
			maxPerNode := 0
			for i, n := range eligibleNodes {
				remaining[i] = n.AllocatableGPUs
				totalAlloc += n.AllocatableGPUs
				if n.AllocatableGPUs > maxPerNode {
					maxPerNode = n.AllocatableGPUs
				}
			}

			// Best-Fit Decreasing across eligible nodes to pack heterogeneous P/D pod demands.
			placedPods := 0
			for _, demand := range podDemands {
				bestIdx := -1
				bestRem := 0
				for i, rem := range remaining {
					if rem >= demand && (bestIdx == -1 || rem < bestRem) {
						bestIdx = i
						bestRem = rem
					}
				}
				if bestIdx != -1 {
					remaining[bestIdx] -= demand
					placedPods++
				}
			}

			aggFits := totalAlloc >= requiredGPUs
			fits := placedPods == len(podDemands)
			res.AggregateCapacityFits = boolPtr(aggFits)
			res.FitsNow = boolPtr(fits)
			summaryText := strings.Join(roleSummary, ", ")
			switch {
			case fits:
				res.FitReason = fmt.Sprintf("placement verified: %d pod(s) (%s, %d GPUs) fit across %d schedulable GPU node(s) (%d allocatable GPUs)", len(podDemands), summaryText, requiredGPUs, len(eligibleNodes), totalAlloc)
			case aggFits:
				res.FitReason = fmt.Sprintf("aggregate GPU capacity (%d) is sufficient for %d pod(s) (%s, %d GPUs), but per-node fragmentation limits placement to %d/%d pod(s) (max %d allocatable GPUs/node)", totalAlloc, len(podDemands), summaryText, requiredGPUs, placedPods, len(podDemands), maxPerNode)
			default:
				res.FitReason = fmt.Sprintf("insufficient allocatable GPU capacity: need %d GPUs for %d pod(s) (%s), but only %d allocatable GPUs available across %d schedulable GPU node(s)", requiredGPUs, len(podDemands), summaryText, totalAlloc, len(eligibleNodes))
			}
			return res
		}

		requiredGPUs := replicas * tp
		totalAlloc := 0
		maxPackable := 0
		maxPerNode := 0
		for _, n := range eligibleNodes {
			totalAlloc += n.AllocatableGPUs
			maxPackable += n.AllocatableGPUs / tp
			if n.AllocatableGPUs > maxPerNode {
				maxPerNode = n.AllocatableGPUs
			}
		}
		aggFits := totalAlloc >= requiredGPUs
		fits := maxPackable >= replicas
		res.AggregateCapacityFits = boolPtr(aggFits)
		res.FitsNow = boolPtr(fits)
		switch {
		case fits:
			res.FitReason = fmt.Sprintf("placement verified: %d replica(s) x TP=%d fits across %d schedulable GPU node(s) (%d allocatable GPUs, max %d packable)", replicas, tp, len(eligibleNodes), totalAlloc, maxPackable)
		case aggFits:
			res.FitReason = fmt.Sprintf("aggregate GPU capacity (%d) is sufficient for %d replica(s) x TP=%d (%d GPUs), but per-node fragmentation limits placement to %d replica(s) (max %d allocatable GPUs/node)", totalAlloc, replicas, tp, requiredGPUs, maxPackable, maxPerNode)
		default:
			res.FitReason = fmt.Sprintf("insufficient allocatable GPU capacity: need %d GPUs (%d replica(s) x TP=%d), but only %d allocatable GPUs available across %d schedulable GPU node(s)", requiredGPUs, replicas, tp, totalAlloc, len(eligibleNodes))
		}
		return res
	}

	// Non-GPU workload check.
	for _, n := range eligibleNodes {
		if n.AllocatableGPUs > 0 {
			res.SchedulableGPUNodes++
		}
	}
	fits := healthyNodes > 0 && len(eligibleNodes) > 0
	res.FitsNow = boolPtr(fits)
	res.AggregateCapacityFits = boolPtr(fits)
	if fits {
		res.FitReason = fmt.Sprintf("placement verified: %d healthy schedulable node(s) available", len(eligibleNodes))
	} else if len(nodes) == 0 {
		res.FitReason = "no nodes found in cluster"
	} else {
		reasons := make([]string, 0, len(nodes))
		for _, n := range nodes {
			reasons = append(reasons, describeNodeIssue(n, tolerated, false))
		}
		res.FitReason = fmt.Sprintf("no healthy schedulable nodes available: %s", strings.Join(reasons, "; "))
	}
	return res
}

func commonSafeStaticTaints(nodes []NodeInfo) []NodeTaint {
	if len(nodes) == 0 {
		return []NodeTaint{}
	}
	first := FilterSafeStaticTolerations(nodes[0].StaticTaints)
	if len(first) == 0 {
		return []NodeTaint{}
	}
	counts := make(map[string]int, len(first))
	byID := make(map[string]NodeTaint, len(first))
	for _, t := range first {
		id := taintID(t)
		counts[id] = 1
		byID[id] = t
	}
	for _, n := range nodes[1:] {
		safe := FilterSafeStaticTolerations(n.StaticTaints)
		present := make(map[string]struct{}, len(safe))
		for _, t := range safe {
			present[taintID(t)] = struct{}{}
		}
		for id := range counts {
			if _, ok := present[id]; ok {
				counts[id]++
			} else {
				delete(counts, id)
			}
		}
		if len(counts) == 0 {
			return []NodeTaint{}
		}
	}
	out := make([]NodeTaint, 0, len(counts))
	for id := range counts {
		out = append(out, byID[id])
	}
	sortTaints(out)
	return out
}

func allNoScheduleStaticTolerated(n NodeInfo, tolerated map[string]struct{}) bool {
	for _, t := range n.StaticTaints {
		if t.Effect != "NoSchedule" {
			continue
		}
		if _, ok := tolerated[taintID(t)]; !ok {
			return false
		}
	}
	return true
}

func describeNodeIssue(n NodeInfo, tolerated map[string]struct{}, requireGPU bool) string {
	issues := make([]string, 0, 4)
	if !n.Ready {
		issues = append(issues, "NotReady")
	}
	if len(n.PressureConditions) > 0 {
		issues = append(issues, "pressure="+strings.Join(n.PressureConditions, ","))
	}
	if !n.Schedulable && n.Ready && len(n.PressureConditions) == 0 && len(n.BlockingTaints) == 0 {
		issues = append(issues, "unschedulable")
	}
	if len(n.BlockingTaints) > 0 {
		parts := make([]string, 0, len(n.BlockingTaints))
		for _, t := range n.BlockingTaints {
			parts = append(parts, formatTaint(t))
		}
		issues = append(issues, "blockingTaints="+strings.Join(parts, ","))
	}
	unmatched := make([]string, 0)
	for _, t := range n.StaticTaints {
		if t.Effect != "NoSchedule" {
			continue
		}
		if _, ok := tolerated[taintID(t)]; !ok {
			unmatched = append(unmatched, formatTaint(t))
		}
	}
	if len(unmatched) > 0 {
		issues = append(issues, "untoleratedTaints="+strings.Join(unmatched, ","))
	}
	if requireGPU && n.AllocatableGPUs <= 0 {
		issues = append(issues, "0 allocatable GPUs")
	}
	if len(issues) == 0 {
		issues = append(issues, "eligible")
	}
	return fmt.Sprintf("%s (%s)", n.Name, strings.Join(issues, ", "))
}

func taintID(t NodeTaint) string {
	return t.Key + "\x00" + t.Value + "\x00" + t.Effect
}

func formatTaint(t NodeTaint) string {
	if t.Value == "" {
		return fmt.Sprintf("%s:%s", t.Key, t.Effect)
	}
	return fmt.Sprintf("%s=%s:%s", t.Key, t.Value, t.Effect)
}

func sortTaints(taints []NodeTaint) {
	sort.Slice(taints, func(i, j int) bool {
		if taints[i].Key != taints[j].Key {
			return taints[i].Key < taints[j].Key
		}
		if taints[i].Value != taints[j].Value {
			return taints[i].Value < taints[j].Value
		}
		return taints[i].Effect < taints[j].Effect
	})
}

func uniqueSortedStrings(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	out := uniqueStrings(items)
	sort.Strings(out)
	return out
}

func uniqueStrings(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	seen := make(map[string]struct{}, len(items))
	out := make([]string, 0, len(items))
	for _, item := range items {
		trimmed := strings.TrimSpace(item)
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

func cloneNodeInfos(nodes []NodeInfo) []NodeInfo {
	if len(nodes) == 0 {
		return []NodeInfo{}
	}
	out := make([]NodeInfo, len(nodes))
	for i, n := range nodes {
		out[i] = NodeInfo{
			Name:               n.Name,
			Ready:              n.Ready,
			Schedulable:        n.Schedulable,
			GPUSku:             n.GPUSku,
			GPUCount:           n.GPUCount,
			AllocatableGPUs:    n.AllocatableGPUs,
			PressureConditions: cloneStrings(n.PressureConditions),
			Taints:             cloneTaints(n.Taints),
			StaticTaints:       cloneTaints(n.StaticTaints),
			ConditionTaints:    cloneTaints(n.ConditionTaints),
			BlockingTaints:     cloneTaints(n.BlockingTaints),
		}
	}
	return out
}

func cloneTaints(src []NodeTaint) []NodeTaint {
	if len(src) == 0 {
		return []NodeTaint{}
	}
	out := make([]NodeTaint, len(src))
	copy(out, src)
	return out
}

func cloneStrings(src []string) []string {
	if len(src) == 0 {
		return []string{}
	}
	out := make([]string, len(src))
	copy(out, src)
	return out
}

func boolPtr(v bool) *bool {
	return &v
}

func (c *StubClient) GetDynamoPlatformStatus(_ context.Context, _ ClusterTarget) (DynamoPlatformStatus, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.dynamoSet {
		return c.dynamoStatus, c.dynamoErr
	}
	return DynamoPlatformStatus{
		Installed:  true,
		Namespace:  "dynamo-system",
		Version:    "v0.3.2",
		GroveReady: true,
		KaiEnabled: false,
		Message:    "dynamo-platform ready (stub)",
	}, nil
}

func (c *StubClient) ApplyManifest(_ context.Context, _ ClusterTarget, namespace, manifest string) error {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return errors.New("namespace is required")
	}
	name := "dynamo"
	canonical := strings.TrimSpace(manifest)
	if obj, err := decodeDynamoManifest(manifest); err == nil {
		if n := strings.TrimSpace(obj.GetName()); n != "" {
			name = n
		}
		obj.SetNamespace(ns)
		obj.SetName(name)
		canonical = canonicalManifestJSON(obj)
	}
	c.mu.Lock()
	if c.manifests == nil {
		c.manifests = make(map[string]string)
	}
	if c.namespaces == nil {
		c.namespaces = make(map[string]ManagedNamespace)
	}
	c.manifests[ns+"/"+name] = canonical
	if _, exists := c.namespaces[ns]; !exists {
		c.namespaces[ns] = ManagedNamespace{
			Name:              ns,
			PoolManaged:       strings.HasPrefix(ns, DefaultPoolNamespacePrefix),
			Phase:             "Active",
			ActiveDeployments: []string{},
			Protected:         IsProtectedNamespace(ns, defaultStorageNamespace),
		}
	}
	c.mu.Unlock()
	return nil
}

func (c *StubClient) GetDynamoDeployment(_ context.Context, _ ClusterTarget, namespace, name string) (DynamoDeploymentStatus, error) {
	if name == "" {
		name = "dynamo"
	}
	c.mu.RLock()
	manifest := c.manifests[namespace+"/"+name]
	c.mu.RUnlock()
	return DynamoDeploymentStatus{
		Name:      name,
		Namespace: namespace,
		Phase:     "ready",
		Ready:     true,
		Message:   "DynamoGraphDeployment ready (stub)",
		Manifest:  manifest,
	}, nil
}

func (c *StubClient) PatchDynamoDeployment(_ context.Context, _ string, namespace, name string, manifestJSON []byte) (string, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return "", errors.New("namespace is required")
	}
	if strings.TrimSpace(name) == "" {
		name = "dynamo"
	}
	obj, err := decodeDynamoManifest(string(manifestJSON))
	if err != nil {
		return "", err
	}
	obj.SetNamespace(ns)
	obj.SetName(name)
	canonical := canonicalManifestJSON(obj)
	c.mu.Lock()
	if c.manifests == nil {
		c.manifests = make(map[string]string)
	}
	c.manifests[ns+"/"+name] = canonical
	c.mu.Unlock()
	return canonical, nil
}

func (c *StubClient) WatchDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (<-chan DynamoDeploymentStatus, error) {
	ch := make(chan DynamoDeploymentStatus, 1)
	st, err := c.GetDynamoDeployment(ctx, target, namespace, name)
	if err == nil {
		ch <- st
	}
	close(ch)
	return ch, nil
}

func (c *StubClient) DeleteDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) error {
	if name == "" {
		name = "dynamo"
	}
	c.mu.RLock()
	delay := c.deleteDelay
	hook := c.deleteDeploymentHook
	c.mu.RUnlock()

	if delay > 0 {
		timer := time.NewTimer(delay)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		}
	}
	if hook != nil {
		if err := hook(ctx, target, namespace, name); err != nil {
			return err
		}
	}
	c.mu.Lock()
	delete(c.manifests, namespace+"/"+name)
	c.mu.Unlock()
	return nil
}

func (c *StubClient) stubManifestForNamespace(namespace string) string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if m, ok := c.manifests[namespace+"/dynamo"]; ok {
		return m
	}
	prefix := namespace + "/"
	for k, m := range c.manifests {
		if strings.HasPrefix(k, prefix) {
			return m
		}
	}
	return ""
}

func stubIsDisaggregated(manifest string) bool {
	if manifest == "" {
		return false
	}
	var doc struct {
		Spec struct {
			Components []struct {
				Type string `json:"type"`
			} `json:"components"`
		} `json:"spec"`
	}
	if err := json.Unmarshal([]byte(manifest), &doc); err != nil {
		return strings.Contains(manifest, `"prefill"`) && strings.Contains(manifest, `"decode"`)
	}
	hasPrefill, hasDecode := false, false
	for _, comp := range doc.Spec.Components {
		switch strings.ToLower(strings.TrimSpace(comp.Type)) {
		case "prefill":
			hasPrefill = true
		case "decode":
			hasDecode = true
		}
	}
	return hasPrefill && hasDecode
}

// SetDRAAllocations overrides ListDRAAllocations output for namespace (or "*" for default) in StubClient tests.
func (c *StubClient) SetDRAAllocations(namespace, apiVersion string, allocs []DRAClaimAllocation, err error) {
	key := strings.TrimSpace(namespace)
	if key == "" {
		key = "*"
	}
	c.mu.Lock()
	if c.draAllocations == nil {
		c.draAllocations = make(map[string][]DRAClaimAllocation)
	}
	if c.draAPIVersions == nil {
		c.draAPIVersions = make(map[string]string)
	}
	if c.draErrors == nil {
		c.draErrors = make(map[string]error)
	}
	c.draAllocations[key] = cloneDRAAllocations(allocs)
	c.draAPIVersions[key] = strings.TrimSpace(apiVersion)
	c.draErrors[key] = err
	c.mu.Unlock()
}

// SetStubPods overrides the non-runner pods returned by ListPods for namespace in StubClient tests.
func (c *StubClient) SetStubPods(namespace string, pods []PodDiagnostic) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return
	}
	c.mu.Lock()
	if c.stubPods == nil {
		c.stubPods = make(map[string][]PodDiagnostic)
	}
	c.stubPods[ns] = clonePodDiagnostics(pods)
	c.mu.Unlock()
}

func (c *StubClient) ListDRAAllocations(_ context.Context, _, namespace string) ([]DRAClaimAllocation, string, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return nil, "", errors.New("namespace is required")
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	for _, key := range []string{ns, "*"} {
		_, hasAlloc := c.draAllocations[key]
		err, hasErr := c.draErrors[key]
		ver, hasVer := c.draAPIVersions[key]
		if hasAlloc || hasErr || hasVer {
			if err != nil {
				return nil, ver, err
			}
			return cloneDRAAllocations(c.draAllocations[key]), ver, nil
		}
	}
	return []DRAClaimAllocation{}, "resource.k8s.io/v1", nil
}

func (c *StubClient) ListPods(_ context.Context, _ string, namespace string) ([]PodDiagnostic, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return nil, errors.New("namespace is required")
	}
	c.mu.RLock()
	customPods, hasCustom := c.stubPods[ns]
	c.mu.RUnlock()
	if hasCustom {
		return append(clonePodDiagnostics(customPods), c.stubRunnerPodDiagnostics(ns)...), nil
	}

	manifest := c.stubManifestForNamespace(ns)
	roleGPUs := parseManifestComponentGPUs(manifest)
	baseTime := time.Now().UTC().Add(-12 * time.Minute)
	makeHealthyPod := func(name, role, node string, offset time.Duration) PodDiagnostic {
		reqGPUs := 0
		if role != "frontend" {
			reqGPUs = 2
		}
		if parsed, ok := roleGPUs[role]; ok {
			reqGPUs = parsed
		}
		return PodDiagnostic{
			Name:          name,
			Namespace:     ns,
			Role:          role,
			Phase:         "Running",
			Ready:         true,
			RestartCount:  0,
			NodeName:      node,
			RequestedGPUs: reqGPUs,
			Containers: []ContainerDiagnostic{
				{
					Name:         "main",
					Ready:        true,
					State:        "running",
					RestartCount: 0,
				},
			},
			Conditions: []PodCondition{
				{Type: "PodScheduled", Status: "True"},
				{Type: "Ready", Status: "True"},
			},
			CreatedAt: baseTime.Add(offset),
		}
	}

	var pods []PodDiagnostic
	if stubIsDisaggregated(manifest) {
		pods = []PodDiagnostic{
			makeHealthyPod("dynamo-decode-0", "decode", "stub-gpu-node-1", 30*time.Second),
			makeHealthyPod("dynamo-frontend-0", "frontend", "stub-gpu-node-0", 0),
			makeHealthyPod("dynamo-prefill-0", "prefill", "stub-gpu-node-0", 15*time.Second),
		}
	} else {
		pods = []PodDiagnostic{
			makeHealthyPod("dynamo-frontend-0", "frontend", "stub-gpu-node-0", 0),
			makeHealthyPod("dynamo-worker-0", "worker", "stub-gpu-node-1", 15*time.Second),
		}
	}
	return append(pods, c.stubRunnerPodDiagnostics(ns)...), nil
}

func parseManifestComponentGPUs(manifest string) map[string]int {
	out := make(map[string]int)
	if strings.TrimSpace(manifest) == "" {
		return out
	}
	var doc struct {
		Spec struct {
			Components []struct {
				Type        string `json:"type"`
				PodTemplate struct {
					Spec struct {
						Containers []struct {
							Resources struct {
								Requests map[string]string `json:"requests"`
								Limits   map[string]string `json:"limits"`
							} `json:"resources"`
						} `json:"containers"`
					} `json:"spec"`
				} `json:"podTemplate"`
			} `json:"components"`
		} `json:"spec"`
	}
	if err := json.Unmarshal([]byte(manifest), &doc); err != nil {
		return out
	}
	for _, comp := range doc.Spec.Components {
		role := strings.ToLower(strings.TrimSpace(comp.Type))
		if role == "" {
			continue
		}
		sum := 0
		hasExplicit := false
		for _, ctr := range comp.PodTemplate.Spec.Containers {
			raw := strings.TrimSpace(ctr.Resources.Requests["nvidia.com/gpu"])
			if raw == "" {
				raw = strings.TrimSpace(ctr.Resources.Limits["nvidia.com/gpu"])
			}
			if raw == "" {
				continue
			}
			if qty, err := parseNonNegativeInt(raw); err == nil {
				sum += qty
				hasExplicit = true
			}
		}
		if hasExplicit {
			out[role] = sum
		}
	}
	return out
}

func parseNonNegativeInt(raw string) (int, error) {
	var n int
	_, err := fmt.Sscanf(strings.TrimSpace(raw), "%d", &n)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("invalid gpu count %q", raw)
	}
	return n, nil
}

func cloneDRAAllocations(in []DRAClaimAllocation) []DRAClaimAllocation {
	if len(in) == 0 {
		return []DRAClaimAllocation{}
	}
	out := make([]DRAClaimAllocation, len(in))
	for i, a := range in {
		cp := a
		if len(a.Devices) > 0 {
			cp.Devices = make([]DRAClaimDevice, len(a.Devices))
			copy(cp.Devices, a.Devices)
		}
		out[i] = cp
	}
	return out
}

func clonePodDiagnostics(in []PodDiagnostic) []PodDiagnostic {
	if len(in) == 0 {
		return []PodDiagnostic{}
	}
	out := make([]PodDiagnostic, len(in))
	for i, p := range in {
		cp := p
		cp.DRAClaims = cloneStrings(p.DRAClaims)
		if len(p.DRAClaims) == 0 {
			cp.DRAClaims = nil
		}
		if p.Containers != nil {
			cp.Containers = make([]ContainerDiagnostic, len(p.Containers))
			copy(cp.Containers, p.Containers)
		}
		cp.Conditions = clonePodConditions(p.Conditions)
		out[i] = cp
	}
	return out
}

func (c *StubClient) ListEvents(_ context.Context, _ string, namespace string) ([]ClusterEvent, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return nil, errors.New("namespace is required")
	}
	now := time.Now().UTC()
	targetPod := "dynamo-worker-0"
	if stubIsDisaggregated(c.stubManifestForNamespace(ns)) {
		targetPod = "dynamo-decode-0"
	}
	return []ClusterEvent{
		{
			Type:         "Warning",
			Reason:       "BackOff",
			Message:      redact.Sanitize("Back-off restarting container main during initial warmup (cache sync https://svc:stubpass@models.internal/cache)"),
			InvolvedKind: "Pod",
			InvolvedName: targetPod,
			Count:        1,
			FirstSeen:    now.Add(-4 * time.Minute),
			LastSeen:     now.Add(-2 * time.Minute),
		},
		{
			Type:         "Normal",
			Reason:       "Started",
			Message:      "Started container main",
			InvolvedKind: "Pod",
			InvolvedName: targetPod,
			Count:        1,
			FirstSeen:    now.Add(-2 * time.Minute),
			LastSeen:     now.Add(-90 * time.Second),
		},
		{
			Type:         "Normal",
			Reason:       "Scheduled",
			Message:      "Successfully assigned " + ns + "/" + targetPod + " to stub-gpu-node-1",
			InvolvedKind: "Pod",
			InvolvedName: targetPod,
			Count:        1,
			FirstSeen:    now.Add(-12 * time.Minute),
			LastSeen:     now.Add(-12 * time.Minute),
		},
	}, nil
}

func (c *StubClient) GetPodLogs(_ context.Context, _ string, namespace, podName, container string, tailLines, limitBytes int64) (PodLogResponse, error) {
	ns := strings.TrimSpace(namespace)
	pod := strings.TrimSpace(podName)
	if ns == "" || pod == "" {
		return PodLogResponse{}, errors.New("namespace and podName are required")
	}
	ctr := strings.TrimSpace(container)
	if ctr == "" {
		ctr = "main"
	}
	tail, limit := normalizeLogLimits(tailLines, limitBytes)
	rawLines := []string{
		fmt.Sprintf("2026-12-19T03:00:01Z INFO [%s/%s:%s] initializing NVIDIA Dynamo runtime", ns, pod, ctr),
		"2026-12-19T03:00:02Z INFO auth check env HF_TOKEN=hf_stubexample1234567890",
		"2026-12-19T03:00:03Z INFO upstream probe Authorization: Bearer stub-bearer-token-9999",
		"2026-12-19T03:00:04Z INFO cache sync endpoint https://svc:stubpass@models.internal/cache",
		"2026-12-19T03:00:05Z INFO model engine warmup completed; KV cache pool ready",
		"2026-12-19T03:00:06Z INFO serving OpenAI-compatible HTTP endpoint on :8000",
	}
	if int64(len(rawLines)) > tail {
		rawLines = rawLines[len(rawLines)-int(tail):]
	}
	sanitized := redact.Sanitize(strings.Join(rawLines, "\n")) + "\n"
	content, truncated := truncateUTF8(sanitized, int(limit))
	return PodLogResponse{
		PodName:       pod,
		Container:     ctr,
		Content:       content,
		Bytes:         len(content),
		Truncated:     truncated,
		UntrustedText: true,
	}, nil
}

func (c *StubClient) EnsureNamespace(_ context.Context, _ ClusterTarget, namespace string, labels map[string]string) error {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return errors.New("namespace is required")
	}
	c.mu.Lock()
	if c.namespaces == nil {
		c.namespaces = make(map[string]ManagedNamespace)
	}
	if _, exists := c.namespaces[ns]; !exists {
		c.namespaces[ns] = ManagedNamespace{
			Name:              ns,
			PoolManaged:       strings.HasPrefix(ns, DefaultPoolNamespacePrefix) || labels[LabelNamespacePool] == "true",
			Phase:             "Active",
			ActiveDeployments: []string{},
			Protected:         IsProtectedNamespace(ns, defaultStorageNamespace),
		}
	}
	c.mu.Unlock()
	return nil
}

func (c *StubClient) DeleteNamespace(ctx context.Context, target ClusterTarget, namespace string) error {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return errors.New("namespace is required")
	}
	if IsProtectedNamespace(ns, defaultStorageNamespace) {
		return fmt.Errorf("refusing to mutate protected namespace %q", ns)
	}
	c.mu.RLock()
	hook := c.deleteNamespaceHook
	c.mu.RUnlock()
	if hook != nil {
		if err := hook(ctx, target, ns); err != nil {
			return err
		}
	}
	prefix := ns + "/"
	c.mu.Lock()
	for k := range c.manifests {
		if strings.HasPrefix(k, prefix) {
			delete(c.manifests, k)
		}
	}
	delete(c.namespaces, ns)
	delete(c.leases, ns)
	c.mu.Unlock()
	return nil
}

func (c *StubClient) lockPoolCluster(clusterKey string) func() {
	key := strings.TrimSpace(clusterKey)
	if key == "" {
		key = "_default"
	}
	c.poolLocksMu.Lock()
	if c.poolLocks == nil {
		c.poolLocks = make(map[string]*sync.Mutex)
	}
	mu, ok := c.poolLocks[key]
	if !ok {
		mu = &sync.Mutex{}
		c.poolLocks[key] = mu
	}
	c.poolLocksMu.Unlock()
	mu.Lock()
	return mu.Unlock
}

func (c *StubClient) AcquirePoolNamespace(_ context.Context, _, poolPrefix, clusterID, deploymentID, instanceID string) (NamespaceClaim, error) {
	cid := strings.TrimSpace(clusterID)
	depID := strings.TrimSpace(deploymentID)
	if cid == "" {
		return NamespaceClaim{}, errors.New("clusterID is required to acquire pool namespace")
	}
	if depID == "" {
		return NamespaceClaim{}, errors.New("deploymentID is required to acquire pool namespace")
	}
	instID := strings.TrimSpace(instanceID)
	if instID == "" {
		instID = "gpuvortex-local"
	}
	prefix := strings.TrimSpace(poolPrefix)
	if prefix == "" {
		prefix = DefaultPoolNamespacePrefix
	}
	if IsProtectedNamespace(prefix+"01", defaultStorageNamespace) {
		return NamespaceClaim{}, fmt.Errorf("pool namespace prefix %q targets a protected namespace", prefix)
	}

	unlock := c.lockPoolCluster(cid)
	defer unlock()

	holder := FormatHolderIdentity(instID, cid, depID)
	now := time.Now().UTC()

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.namespaces == nil {
		c.namespaces = make(map[string]ManagedNamespace)
	}
	if c.leases == nil {
		c.leases = make(map[string]NamespaceClaim)
	}
	if c.poolConflictOnce == nil {
		c.poolConflictOnce = make(map[string]bool)
	}

	for slot := 1; slot <= maxPoolSlots; slot++ {
		nsName := fmt.Sprintf("%s%02d", prefix, slot)
		if IsProtectedNamespace(nsName, defaultStorageNamespace) {
			continue
		}
		if existingNS, ok := c.namespaces[nsName]; ok {
			if strings.EqualFold(existingNS.Phase, "Terminating") {
				continue
			}
			if existingNS.ActiveLease != nil && existingNS.ActiveLease.ClusterID != "" && existingNS.ActiveLease.ClusterID != cid {
				continue
			}
		}
		if c.stubHasManifestInNSLocked(nsName) {
			continue
		}
		if existingLease, ok := c.leases[nsName]; ok {
			if existingLease.ClusterID != "" && existingLease.ClusterID != cid {
				continue
			}
			expired := isLeaseExpired(existingLease.RenewedAt, existingLease.LeaseDurationSeconds, now)
			if existingLease.State != NamespaceClaimStateReleased && existingLease.HolderIdentity != "" && !expired {
				continue
			}
		}
		if c.poolConflictOnce[nsName] {
			delete(c.poolConflictOnce, nsName)
			continue
		}

		rv := fmt.Sprintf("%d", now.UnixNano())
		claim := NamespaceClaim{
			Namespace:            nsName,
			LeaseName:            DefaultNamespaceClaimLeaseName,
			HolderIdentity:       holder,
			ClusterID:            cid,
			DeploymentID:         depID,
			State:                NamespaceClaimStateOccupied,
			LeaseDurationSeconds: DefaultLeaseDurationSeconds,
			RenewedAt:            now,
			ResourceVersion:      rv,
		}
		c.leases[nsName] = claim
		leaseCopy := claim
		c.namespaces[nsName] = ManagedNamespace{
			Name:              nsName,
			PoolManaged:       true,
			Phase:             "Active",
			ActiveDeployments: []string{},
			ActiveLease:       &leaseCopy,
			LeaseExpired:      false,
			Protected:         false,
		}
		return claim, nil
	}
	return NamespaceClaim{}, fmt.Errorf("no available pool namespaces under prefix %q (checked %d slots)", prefix, maxPoolSlots)
}

func (c *StubClient) ReleasePoolNamespace(_ context.Context, _ string, claim NamespaceClaim) error {
	nsName := strings.TrimSpace(claim.Namespace)
	if nsName == "" {
		return errors.New("pool namespace is required to release lease")
	}
	if IsProtectedNamespace(nsName, defaultStorageNamespace) {
		return fmt.Errorf("refusing to release protected namespace %q", nsName)
	}
	expectedHolder := strings.TrimSpace(claim.HolderIdentity)
	if expectedHolder == "" {
		return errors.New("holderIdentity is required to verify lease ownership")
	}

	unlock := c.lockPoolCluster(claim.ClusterID)
	defer unlock()

	c.mu.Lock()
	defer c.mu.Unlock()
	current, ok := c.leases[nsName]
	if !ok {
		return fmt.Errorf("verify namespace lease ownership %s/%s: not found", nsName, DefaultNamespaceClaimLeaseName)
	}
	now := time.Now().UTC()
	if current.State == NamespaceClaimStateReleased || current.HolderIdentity == "" {
		return fmt.Errorf("cannot release pool namespace %q: lease is already released or unowned", nsName)
	}
	if current.HolderIdentity != expectedHolder {
		return fmt.Errorf("cannot release pool namespace %q: lease holder mismatch (held by %q, expected %q)", nsName, current.HolderIdentity, expectedHolder)
	}
	if claim.ClusterID != "" && current.ClusterID != "" && current.ClusterID != claim.ClusterID {
		return fmt.Errorf("cannot release pool namespace %q: cluster ownership mismatch", nsName)
	}
	if isLeaseExpired(current.RenewedAt, current.LeaseDurationSeconds, now) {
		return fmt.Errorf("cannot release pool namespace %q: lease has expired and ownership is no longer valid", nsName)
	}
	if c.stubHasManifestInNSLocked(nsName) {
		return fmt.Errorf("cannot release pool namespace %q: active DynamoGraphDeployment resource(s) still exist", nsName)
	}
	current.HolderIdentity = ""
	current.DeploymentID = ""
	current.State = NamespaceClaimStateReleased
	current.RenewedAt = now
	c.leases[nsName] = current
	if ns, exists := c.namespaces[nsName]; exists {
		ns.ActiveLease = nil
		ns.LeaseExpired = false
		c.namespaces[nsName] = ns
	}
	return nil
}

func (c *StubClient) ListManagedNamespaces(_ context.Context, _, dynamicPrefix, poolPrefix string) ([]ManagedNamespace, error) {
	dynPrefix := strings.TrimSpace(dynamicPrefix)
	if dynPrefix == "" {
		dynPrefix = "gpuvortex-run-"
	}
	pPrefix := strings.TrimSpace(poolPrefix)
	if pPrefix == "" {
		pPrefix = DefaultPoolNamespacePrefix
	}
	now := time.Now().UTC()

	c.mu.RLock()
	defer c.mu.RUnlock()

	names := make(map[string]struct{}, len(c.namespaces)+len(c.manifests))
	for ns := range c.namespaces {
		names[ns] = struct{}{}
	}
	for k := range c.manifests {
		if idx := strings.Index(k, "/"); idx > 0 {
			names[k[:idx]] = struct{}{}
		}
	}

	out := make([]ManagedNamespace, 0, len(names))
	for nsName := range names {
		isDyn := dynPrefix != "" && strings.HasPrefix(nsName, dynPrefix)
		isPool := pPrefix != "" && strings.HasPrefix(nsName, pPrefix)
		base, exists := c.namespaces[nsName]
		if !isDyn && !isPool && !exists {
			continue
		}
		item := ManagedNamespace{
			Name:              nsName,
			PoolManaged:       isPool || base.PoolManaged,
			Phase:             base.Phase,
			ActiveDeployments: c.stubManifestNamesInNSLocked(nsName),
			Protected:         IsProtectedNamespace(nsName, defaultStorageNamespace) || base.Protected,
		}
		if item.Phase == "" {
			item.Phase = "Active"
		}
		if len(base.ActiveDeployments) > 0 {
			item.ActiveDeployments = uniqueSortedStrings(append(item.ActiveDeployments, base.ActiveDeployments...))
		}
		if lease, ok := c.leases[nsName]; ok && lease.State != NamespaceClaimStateReleased && lease.HolderIdentity != "" {
			cp := lease
			item.ActiveLease = &cp
			item.LeaseExpired = isLeaseExpired(lease.RenewedAt, lease.LeaseDurationSeconds, now)
		} else if base.ActiveLease != nil && base.ActiveLease.State != NamespaceClaimStateReleased && base.ActiveLease.HolderIdentity != "" {
			cp := *base.ActiveLease
			item.ActiveLease = &cp
			item.LeaseExpired = base.LeaseExpired || isLeaseExpired(cp.RenewedAt, cp.LeaseDurationSeconds, now)
		}
		out = append(out, item)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Name < out[j].Name
	})
	return out, nil
}

func (c *StubClient) ProbeMonitoringStack(_ context.Context, _ string) ([]MonitoringComponentStatus, []string, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.monitoringSet {
		return cloneMonitoringComponents(c.monitoringComponents), cloneStrings(c.monitoringWarnings), c.monitoringErr
	}
	return []MonitoringComponentStatus{
		{
			Name:        "prometheus",
			Detected:    true,
			Status:      "ready",
			Namespace:   "monitoring",
			ServiceName: "prometheus-operated",
			Endpoint:    "http://prometheus-operated.monitoring.svc.cluster.local:9090",
			Detail:      "service monitoring/prometheus-operated detected (stub)",
		},
		{
			Name:        "dcgm-exporter",
			Detected:    true,
			Status:      "ready",
			Namespace:   "gpu-operator",
			ServiceName: "nvidia-dcgm-exporter",
			Endpoint:    "http://nvidia-dcgm-exporter.gpu-operator.svc.cluster.local:9400",
			Detail:      "service gpu-operator/nvidia-dcgm-exporter detected (stub)",
		},
		{
			Name:        "grafana",
			Detected:    true,
			Status:      "ready",
			Namespace:   "monitoring",
			ServiceName: "grafana",
			Endpoint:    "http://grafana.monitoring.svc.cluster.local:3000",
			Detail:      "deployment monitoring/grafana ready (1/1 available) (stub)",
		},
	}, []string{}, nil
}

func (c *StubClient) ProbeStorageReuse(_ context.Context, _ string, storageNamespace string) (StorageReuseProbe, error) {
	ns := strings.TrimSpace(storageNamespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.storageReuseSet {
		probe := cloneStorageReuseProbe(c.storageReuseProbe)
		if strings.TrimSpace(probe.Namespace) == "" {
			probe.Namespace = ns
		}
		return probe, c.storageReuseErr
	}
	present := true
	return StorageReuseProbe{
		Namespace:            ns,
		NamespaceExists:      true,
		AccessLevel:          InventoryVerified,
		HFTokenSecretPresent: &present,
		HFTokenSecretName:    defaultHFSecretName,
		PVCs: []ReusablePVCInfo{
			{
				Name:         "gpuvortex-model-cache",
				Capacity:     "500Gi",
				StorageClass: "standard-rwx",
				Phase:        "Bound",
				AccessModes:  []string{"ReadWriteMany"},
			},
		},
		Warnings: []string{},
	}, nil
}

func cloneStorageReuseProbe(in StorageReuseProbe) StorageReuseProbe {
	out := in
	if in.HFTokenSecretPresent != nil {
		v := *in.HFTokenSecretPresent
		out.HFTokenSecretPresent = &v
	}
	if len(in.PVCs) == 0 {
		out.PVCs = []ReusablePVCInfo{}
	} else {
		out.PVCs = make([]ReusablePVCInfo, len(in.PVCs))
		for i, pvc := range in.PVCs {
			cp := pvc
			if len(pvc.AccessModes) == 0 {
				cp.AccessModes = []string{}
			} else {
				cp.AccessModes = cloneStrings(pvc.AccessModes)
			}
			out.PVCs[i] = cp
		}
	}
	if len(in.Warnings) == 0 {
		out.Warnings = []string{}
	} else {
		out.Warnings = cloneStrings(in.Warnings)
	}
	return out
}

// SetCreateRunnerPodHook overrides CreateRunnerPod behavior in StubClient tests.
func (c *StubClient) SetCreateRunnerPodHook(fn func(ctx context.Context, kubeconfig string, req RunnerPodRequest) (RunnerPodStatus, error)) {
	c.mu.Lock()
	c.createRunnerPodHook = fn
	c.mu.Unlock()
}

// SetWaitRunnerStartedHook overrides WaitRunnerStarted behavior in StubClient tests.
func (c *StubClient) SetWaitRunnerStartedHook(fn func(ctx context.Context, kubeconfig, namespace, podName string, timeout time.Duration) (RunnerPodStatus, error)) {
	c.mu.Lock()
	c.waitRunnerStartedHook = fn
	c.mu.Unlock()
}

// SetCopyPodArtifactsHook overrides CopyPodArtifacts behavior in StubClient tests.
func (c *StubClient) SetCopyPodArtifactsHook(fn func(ctx context.Context, kubeconfig, namespace, podName, destDir string) ([]string, error)) {
	c.mu.Lock()
	c.copyPodArtifactsHook = fn
	c.mu.Unlock()
}

// SetDeletePodHook overrides DeletePod behavior in StubClient tests.
func (c *StubClient) SetDeletePodHook(fn func(ctx context.Context, kubeconfig, namespace, podName string) error) {
	c.mu.Lock()
	c.deletePodHook = fn
	c.mu.Unlock()
}

// SetRunnerHoldRunning keeps started stub runner pods in Running state until deleted (for stop tests).
func (c *StubClient) SetRunnerHoldRunning(hold bool) {
	c.mu.Lock()
	c.runnerHoldRunning = hold
	c.mu.Unlock()
}

// SetRunnerArtifacts configures raw artifact file contents returned by StubClient.CopyPodArtifacts.
// Use namespace="" and podName="" (or "*") as the default for any pod without a pod-specific override.
func (c *StubClient) SetRunnerArtifacts(namespace, podName string, files map[string][]byte) {
	key := stubRunnerKey(namespace, podName)
	cp := make(map[string][]byte, len(files))
	for k, v := range files {
		buf := make([]byte, len(v))
		copy(buf, v)
		cp[k] = buf
	}
	c.mu.Lock()
	if c.runnerArtifacts == nil {
		c.runnerArtifacts = make(map[string]map[string][]byte)
	}
	c.runnerArtifacts[key] = cp
	c.mu.Unlock()
}

// InjectRunnerImagePullBackOff configures WaitRunnerStarted to fail immediately with sanitized ImagePullBackOff diagnostics.
// Pass namespace="" and podName="" (or "*") to apply to the next runner pod regardless of generated name.
func (c *StubClient) InjectRunnerImagePullBackOff(namespace, podName, waitingMsg string, events []ClusterEvent) {
	sanitizedMsg := redact.Sanitize(waitingMsg)
	if sanitizedMsg == "" {
		sanitizedMsg = "Back-off pulling image"
	}
	recent := lastSanitizedEvents(events, 3)
	if len(recent) == 0 {
		now := time.Now().UTC()
		recent = []ClusterEvent{
			{
				Type:         "Warning",
				Reason:       "Failed",
				Message:      sanitizedMsg,
				InvolvedKind: "Pod",
				InvolvedName: podName,
				Count:        1,
				FirstSeen:    now,
				LastSeen:     now,
			},
		}
	}
	st := RunnerPodStatus{
		Name:           podName,
		Namespace:      namespace,
		Phase:          "Pending",
		WaitingReason:  "ImagePullBackOff",
		WaitingMessage: sanitizedMsg,
		Conditions: []PodCondition{
			{Type: "PodScheduled", Status: "True"},
			{Type: "Ready", Status: "False", Reason: "ContainersNotReady", Message: sanitizedMsg},
		},
		RecentEvents: recent,
	}
	st.FailureDetail = formatRunnerFailureDetail("runner container failed before starting (ImagePullBackOff)", st)
	c.mu.Lock()
	if c.runnerInjectedFailure == nil {
		c.runnerInjectedFailure = make(map[string]stubRunnerFailure)
	}
	c.runnerInjectedFailure[stubRunnerKey(namespace, podName)] = stubRunnerFailure{
		status: st,
		err:    fmt.Errorf("runner pod %s/%s failed before starting (ImagePullBackOff): %s", namespace, podName, st.FailureDetail),
	}
	c.mu.Unlock()
}

// InjectRunnerStartupTimeout configures WaitRunnerStarted to return ErrRunnerStartupTimeout with sanitized diagnostics.
func (c *StubClient) InjectRunnerStartupTimeout(namespace, podName string, events []ClusterEvent) {
	recent := lastSanitizedEvents(events, 3)
	st := RunnerPodStatus{
		Name:           podName,
		Namespace:      namespace,
		Phase:          "Pending",
		WaitingReason:  "ContainerCreating",
		WaitingMessage: "waiting for runner container to enter Running state",
		Conditions: []PodCondition{
			{Type: "PodScheduled", Status: "True"},
			{Type: "Ready", Status: "False", Reason: "ContainersNotReady", Message: "runner container not running"},
		},
		RecentEvents: recent,
	}
	st.FailureDetail = formatRunnerFailureDetail("runner container did not enter Running state before startup timeout", st)
	c.mu.Lock()
	if c.runnerInjectedFailure == nil {
		c.runnerInjectedFailure = make(map[string]stubRunnerFailure)
	}
	c.runnerInjectedFailure[stubRunnerKey(namespace, podName)] = stubRunnerFailure{
		status: st,
		err:    fmt.Errorf("%w: %s", ErrRunnerStartupTimeout, st.FailureDetail),
	}
	c.mu.Unlock()
}

// RecordedRunnerPodRequests returns deep-copied CreateRunnerPod requests observed by StubClient.
func (c *StubClient) RecordedRunnerPodRequests() []RunnerPodRequest {
	c.mu.RLock()
	defer c.mu.RUnlock()
	out := make([]RunnerPodRequest, len(c.runnerPodRequests))
	for i, req := range c.runnerPodRequests {
		cp := req
		cp.Command = cloneStrings(req.Command)
		cp.Args = cloneStrings(req.Args)
		cp.StaticTolerations = cloneTaints(req.StaticTolerations)
		if req.Env != nil {
			cp.Env = make(map[string]string, len(req.Env))
			for k, v := range req.Env {
				cp.Env[k] = v
			}
		}
		if req.Labels != nil {
			cp.Labels = make(map[string]string, len(req.Labels))
			for k, v := range req.Labels {
				cp.Labels[k] = v
			}
		}
		out[i] = cp
	}
	return out
}

// RecordedDeletedPods returns "namespace/podName" entries passed to StubClient.DeletePod.
func (c *StubClient) RecordedDeletedPods() []string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return cloneStrings(c.deletedPods)
}

// RecordedCopiedArtifactPods returns "namespace/podName" entries passed to StubClient.CopyPodArtifacts.
func (c *StubClient) RecordedCopiedArtifactPods() []string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return cloneStrings(c.copiedArtifactPods)
}

func (c *StubClient) CreateRunnerPod(ctx context.Context, kubeconfig string, req RunnerPodRequest) (RunnerPodStatus, error) {
	ns := strings.TrimSpace(req.Namespace)
	name := strings.TrimSpace(req.Name)
	img := strings.TrimSpace(req.Image)
	if ns == "" || name == "" || img == "" {
		return RunnerPodStatus{}, errors.New("namespace, name, and image are required for runner pod")
	}
	if IsProtectedNamespace(ns, defaultStorageNamespace) {
		return RunnerPodStatus{}, fmt.Errorf("refusing to create runner pod in protected namespace %q", ns)
	}
	c.mu.RLock()
	hook := c.createRunnerPodHook
	c.mu.RUnlock()
	if hook != nil {
		st, err := hook(ctx, kubeconfig, req)
		if err != nil {
			return st, err
		}
		return sanitizeRunnerPodStatus(st), nil
	}

	cleanReq := req
	cleanReq.Namespace = ns
	cleanReq.Name = name
	cleanReq.Image = img
	cleanReq.StaticTolerations = FilterSafeStaticTolerations(req.StaticTolerations)

	st := RunnerPodStatus{
		Name:         name,
		Namespace:    ns,
		Phase:        "Pending",
		Conditions:   []PodCondition{},
		RecentEvents: []ClusterEvent{},
	}
	c.mu.Lock()
	if c.runnerPods == nil {
		c.runnerPods = make(map[string]RunnerPodStatus)
	}
	c.runnerPodRequests = append(c.runnerPodRequests, cleanReq)
	c.runnerPods[ns+"/"+name] = st
	c.mu.Unlock()
	return cloneRunnerPodStatus(st), nil
}

func (c *StubClient) WaitRunnerStarted(ctx context.Context, kubeconfig, namespace, podName string, timeout time.Duration) (RunnerPodStatus, error) {
	ns := strings.TrimSpace(namespace)
	name := strings.TrimSpace(podName)
	if ns == "" || name == "" {
		return RunnerPodStatus{}, errors.New("namespace and podName are required")
	}
	c.mu.RLock()
	hook := c.waitRunnerStartedHook
	c.mu.RUnlock()
	if hook != nil {
		st, err := hook(ctx, kubeconfig, ns, name, timeout)
		return sanitizeRunnerPodStatus(st), err
	}

	key := ns + "/" + name
	c.mu.Lock()
	defer c.mu.Unlock()
	st, ok := c.runnerPods[key]
	if !ok {
		return RunnerPodStatus{}, fmt.Errorf("runner pod %s/%s not found", ns, name)
	}
	if fail, hasFail := c.lookupStubRunnerFailureLocked(ns, name); hasFail {
		out := cloneRunnerPodStatus(fail.status)
		out.Name = name
		out.Namespace = ns
		for i := range out.RecentEvents {
			if out.RecentEvents[i].InvolvedName == "" {
				out.RecentEvents[i].InvolvedName = name
			}
		}
		out = sanitizeRunnerPodStatus(out)
		c.runnerPods[key] = out
		return out, fail.err
	}

	st.Phase = "Running"
	st.RunnerContainerRunning = true
	st.RunnerContainerTerminated = false
	st.Conditions = []PodCondition{
		{Type: "PodScheduled", Status: "True"},
		{Type: "Ready", Status: "True"},
	}
	c.runnerPods[key] = cloneRunnerPodStatus(st)
	return cloneRunnerPodStatus(st), nil
}

func (c *StubClient) CopyPodArtifacts(ctx context.Context, kubeconfig, namespace, podName, destDir string) ([]string, error) {
	ns := strings.TrimSpace(namespace)
	name := strings.TrimSpace(podName)
	if ns == "" || name == "" {
		return nil, errors.New("namespace and podName are required")
	}
	c.mu.Lock()
	c.copiedArtifactPods = append(c.copiedArtifactPods, ns+"/"+name)
	hook := c.copyPodArtifactsHook
	files, ok := c.runnerArtifacts[ns+"/"+name]
	if !ok {
		files, ok = c.runnerArtifacts["*"]
	}
	c.mu.Unlock()
	if hook != nil {
		return hook(ctx, kubeconfig, ns, name, destDir)
	}
	if !ok || len(files) == 0 {
		files = map[string][]byte{
			"profile_export_aiperf.json": []byte(`{"time_to_first_token":{"avg":42.5,"p95":68.0,"p99":81.2,"unit":"ms"},"time_per_output_token":{"avg":11.4,"p95":15.2,"p99":17.9,"unit":"ms"},"request_latency":{"avg":2950.0,"p95":3410.0,"p99":3880.0,"unit":"ms"},"output_token_throughput":{"avg":712.5},"request_throughput":{"avg":2.8},"request_count":{"avg":64},"error_request_count":{"avg":0}}`),
		}
	}
	return WriteArtifactFilesSafe(files, destDir)
}

func (c *StubClient) DeletePod(ctx context.Context, kubeconfig, namespace, podName string) error {
	ns := strings.TrimSpace(namespace)
	name := strings.TrimSpace(podName)
	if ns == "" || name == "" {
		return errors.New("namespace and podName are required")
	}
	if IsProtectedNamespace(ns, defaultStorageNamespace) {
		return fmt.Errorf("refusing to delete pod in protected namespace %q", ns)
	}
	c.mu.Lock()
	c.deletedPods = append(c.deletedPods, ns+"/"+name)
	hook := c.deletePodHook
	delete(c.runnerPods, ns+"/"+name)
	c.mu.Unlock()
	if hook != nil {
		return hook(ctx, kubeconfig, ns, name)
	}
	return nil
}

func (c *StubClient) stubRunnerPodDiagnostics(namespace string) []PodDiagnostic {
	c.mu.RLock()
	defer c.mu.RUnlock()
	prefix := namespace + "/"
	out := make([]PodDiagnostic, 0)
	keys := make([]string, 0)
	for k := range c.runnerPods {
		if strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	for _, k := range keys {
		st := c.runnerPods[k]
		if st.RunnerContainerRunning && !c.runnerHoldRunning {
			out = append(out, PodDiagnostic{
				Name:      st.Name,
				Namespace: st.Namespace,
				Role:      "simulation-runner",
				Phase:     "Succeeded",
				Ready:     false,
				NodeName:  "stub-gpu-node-0",
				Containers: []ContainerDiagnostic{
					{
						Name:     RunnerContainerName,
						Ready:    false,
						State:    "terminated",
						Reason:   "Completed",
						ExitCode: 0,
					},
				},
				Conditions: clonePodConditions(st.Conditions),
				CreatedAt:  time.Now().UTC(),
			})
			continue
		}
		ctrState := "waiting"
		if st.RunnerContainerRunning {
			ctrState = "running"
		} else if st.RunnerContainerTerminated {
			ctrState = "terminated"
		}
		out = append(out, PodDiagnostic{
			Name:      st.Name,
			Namespace: st.Namespace,
			Role:      "simulation-runner",
			Phase:     st.Phase,
			Ready:     st.RunnerContainerRunning,
			NodeName:  "stub-gpu-node-0",
			Containers: []ContainerDiagnostic{
				{
					Name:     RunnerContainerName,
					Ready:    st.RunnerContainerRunning,
					State:    ctrState,
					Reason:   st.WaitingReason,
					Message:  st.WaitingMessage,
					ExitCode: st.ExitCode,
				},
			},
			Conditions: clonePodConditions(st.Conditions),
			CreatedAt:  time.Now().UTC(),
		})
	}
	return out
}

func (c *StubClient) lookupStubRunnerFailureLocked(ns, name string) (stubRunnerFailure, bool) {
	for _, candidate := range []string{
		ns + "/" + name,
		ns + "/*",
		"*/" + name,
		"*",
	} {
		if f, ok := c.runnerInjectedFailure[candidate]; ok {
			return f, true
		}
	}
	return stubRunnerFailure{}, false
}

func stubRunnerKey(namespace, podName string) string {
	ns := strings.TrimSpace(namespace)
	name := strings.TrimSpace(podName)
	if (ns == "" || ns == "*") && (name == "" || name == "*") {
		return "*"
	}
	if ns == "" {
		ns = "*"
	}
	if name == "" {
		name = "*"
	}
	return ns + "/" + name
}

func clonePodConditions(in []PodCondition) []PodCondition {
	if len(in) == 0 {
		return []PodCondition{}
	}
	out := make([]PodCondition, len(in))
	copy(out, in)
	return out
}

func cloneClusterEvents(in []ClusterEvent) []ClusterEvent {
	if len(in) == 0 {
		return []ClusterEvent{}
	}
	out := make([]ClusterEvent, len(in))
	copy(out, in)
	return out
}

func cloneRunnerPodStatus(st RunnerPodStatus) RunnerPodStatus {
	st.Conditions = clonePodConditions(st.Conditions)
	st.RecentEvents = cloneClusterEvents(st.RecentEvents)
	return st
}

func sanitizeRunnerPodStatus(st RunnerPodStatus) RunnerPodStatus {
	st = cloneRunnerPodStatus(st)
	st.WaitingMessage = redact.Sanitize(st.WaitingMessage)
	for i := range st.Conditions {
		st.Conditions[i].Message = redact.Sanitize(st.Conditions[i].Message)
	}
	for i := range st.RecentEvents {
		st.RecentEvents[i].Message = redact.Sanitize(st.RecentEvents[i].Message)
	}
	if st.FailureDetail != "" {
		capped, _ := truncateUTF8(redact.Sanitize(st.FailureDetail), int(MaxPodLogBytes))
		st.FailureDetail = capped
	}
	return st
}

func lastSanitizedEvents(events []ClusterEvent, limit int) []ClusterEvent {
	if len(events) == 0 || limit <= 0 {
		return []ClusterEvent{}
	}
	cp := make([]ClusterEvent, len(events))
	for i, ev := range events {
		ev.Message = redact.Sanitize(ev.Message)
		cp[i] = ev
	}
	sort.Slice(cp, func(i, j int) bool {
		if !cp[i].LastSeen.Equal(cp[j].LastSeen) {
			return cp[i].LastSeen.After(cp[j].LastSeen)
		}
		if cp[i].Reason != cp[j].Reason {
			return cp[i].Reason < cp[j].Reason
		}
		return cp[i].Message < cp[j].Message
	})
	if len(cp) > limit {
		cp = cp[:limit]
	}
	return cp
}

func formatRunnerFailureDetail(headline string, st RunnerPodStatus) string {
	parts := make([]string, 0, 8)
	if h := strings.TrimSpace(headline); h != "" {
		parts = append(parts, h)
	}
	phase := strings.TrimSpace(st.Phase)
	if phase == "" {
		phase = "Unknown"
	}
	parts = append(parts, "phase="+phase)
	if st.WaitingReason != "" || st.WaitingMessage != "" {
		if st.WaitingMessage != "" {
			parts = append(parts, fmt.Sprintf("waiting=%s (%s)", st.WaitingReason, st.WaitingMessage))
		} else {
			parts = append(parts, "waiting="+st.WaitingReason)
		}
	}
	if st.ExitCode != 0 {
		parts = append(parts, fmt.Sprintf("exitCode=%d", st.ExitCode))
	}
	for _, cond := range st.Conditions {
		if strings.EqualFold(cond.Status, "False") && (cond.Reason != "" || cond.Message != "") {
			parts = append(parts, fmt.Sprintf("condition/%s=%s (%s: %s)", cond.Type, cond.Status, cond.Reason, cond.Message))
		}
	}
	for _, ev := range st.RecentEvents {
		parts = append(parts, fmt.Sprintf("event/%s %s: %s", ev.Type, ev.Reason, ev.Message))
	}
	sanitized := redact.Sanitize(strings.Join(parts, "; "))
	capped, _ := truncateUTF8(sanitized, int(MaxPodLogBytes))
	return capped
}

func (c *StubClient) stubHasManifestInNSLocked(ns string) bool {
	prefix := ns + "/"
	for k := range c.manifests {
		if strings.HasPrefix(k, prefix) {
			return true
		}
	}
	if rec, ok := c.namespaces[ns]; ok && len(rec.ActiveDeployments) > 0 {
		return true
	}
	return false
}

func (c *StubClient) stubManifestNamesInNSLocked(ns string) []string {
	prefix := ns + "/"
	out := make([]string, 0)
	for k := range c.manifests {
		if strings.HasPrefix(k, prefix) {
			out = append(out, strings.TrimPrefix(k, prefix))
		}
	}
	sort.Strings(out)
	return out
}

func cloneManagedNamespace(ns ManagedNamespace) ManagedNamespace {
	ns.ActiveDeployments = uniqueSortedStrings(ns.ActiveDeployments)
	if ns.ActiveLease != nil {
		cp := *ns.ActiveLease
		ns.ActiveLease = &cp
	}
	return ns
}

func cloneMonitoringComponents(in []MonitoringComponentStatus) []MonitoringComponentStatus {
	if len(in) == 0 {
		return []MonitoringComponentStatus{}
	}
	out := make([]MonitoringComponentStatus, len(in))
	copy(out, in)
	return out
}

func (c *StubClient) EnsurePVC(_ context.Context, _ ClusterTarget, _ PVCRequest) error {
	return nil
}

func (c *StubClient) DeletePVC(_ context.Context, _ ClusterTarget, namespace, name string) error {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	volKey := ns + "/" + strings.TrimSpace(name)
	c.mu.Lock()
	delete(c.volumeArtifacts, volKey)
	c.mu.Unlock()
	return nil
}

const (
	defaultStorageNamespace = "gpuvortex-storage"
	defaultStubModelSize    = int64(16106127360)
)

func (c *StubClient) RunModelCacheJob(_ context.Context, _ string, req ModelCacheJobRequest) (JobStatus, error) {
	ns := strings.TrimSpace(req.Namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	if ns != defaultStorageNamespace {
		return JobStatus{}, fmt.Errorf("refusing to run model cache job in non-storage namespace %q", ns)
	}
	jobName := strings.TrimSpace(req.JobName)
	if jobName == "" {
		return JobStatus{}, errors.New("job name is required")
	}
	op := strings.TrimSpace(req.Operation)
	if op != "download" && op != "delete" {
		return JobStatus{}, fmt.Errorf("unsupported model cache job operation %q", op)
	}
	if err := validateCacheSubpath(req.TargetSubpath); err != nil {
		return JobStatus{}, err
	}
	cleanReq := req
	cleanReq.Namespace = ns
	cleanReq.JobName = jobName
	cleanReq.Operation = op
	cleanReq.StaticTolerations = FilterSafeStaticTolerations(req.StaticTolerations)

	key := ns + "/" + jobName
	volKey := ns + "/" + strings.TrimSpace(req.VolumeName)

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.jobs == nil {
		c.jobs = make(map[string]JobStatus)
	}
	if c.volumeArtifacts == nil {
		c.volumeArtifacts = make(map[string]map[string]VolumeScanArtifact)
	}
	c.jobRequests = append(c.jobRequests, cleanReq)

	if c.jobHandler != nil {
		if st, handled := c.jobHandler(cleanReq); handled {
			st.Name = jobName
			st.Namespace = ns
			st = sanitizeJobStatus(st)
			c.jobs[key] = st
			if st.Phase == "succeeded" {
				c.applyStubArtifactLocked(volKey, cleanReq, st)
			}
			return st, nil
		}
	}

	var st JobStatus
	if op == "download" {
		st = JobStatus{
			Name:      jobName,
			Namespace: ns,
			Phase:     "succeeded",
			Succeeded: 1,
			SizeBytes: defaultStubModelSize,
			NodeName:  "stub-gpu-node-0",
			Message:   "model cached (stub)",
		}
	} else {
		st = JobStatus{
			Name:      jobName,
			Namespace: ns,
			Phase:     "succeeded",
			Succeeded: 1,
			Message:   "model cache deleted (stub)",
		}
	}
	c.jobs[key] = st
	c.applyStubArtifactLocked(volKey, cleanReq, st)
	return st, nil
}

func (c *StubClient) applyStubArtifactLocked(volKey string, req ModelCacheJobRequest, st JobStatus) {
	if req.Operation == "download" {
		bySubpath, ok := c.volumeArtifacts[volKey]
		if !ok {
			bySubpath = make(map[string]VolumeScanArtifact)
			c.volumeArtifacts[volKey] = bySubpath
		}
		size := st.SizeBytes
		if size == 0 {
			size = defaultStubModelSize
		}
		nodes := []string{"stub-gpu-node-0"}
		if strings.TrimSpace(st.NodeName) != "" {
			nodes = []string{strings.TrimSpace(st.NodeName)}
		}
		bySubpath[req.TargetSubpath] = VolumeScanArtifact{
			RepoID:        req.RepoID,
			Revision:      req.Revision,
			TargetSubpath: req.TargetSubpath,
			SizeBytes:     size,
			Present:       true,
			Nodes:         nodes,
		}
		return
	}
	if bySubpath, ok := c.volumeArtifacts[volKey]; ok {
		delete(bySubpath, req.TargetSubpath)
	}
}

func (c *StubClient) GetJobStatus(_ context.Context, _ string, namespace, jobName string) (JobStatus, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	if ns != defaultStorageNamespace {
		return JobStatus{}, fmt.Errorf("refusing to inspect job in non-storage namespace %q", ns)
	}
	name := strings.TrimSpace(jobName)
	c.mu.RLock()
	st, ok := c.jobs[ns+"/"+name]
	c.mu.RUnlock()
	if !ok {
		return JobStatus{
			Name:      name,
			Namespace: ns,
			Phase:     "not_found",
			Message:   "job not found",
		}, nil
	}
	return sanitizeJobStatus(st), nil
}

func (c *StubClient) DeleteJob(_ context.Context, _ string, namespace, jobName string) error {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	if ns != defaultStorageNamespace {
		return fmt.Errorf("refusing to delete job in non-storage namespace %q", ns)
	}
	c.mu.Lock()
	delete(c.jobs, ns+"/"+strings.TrimSpace(jobName))
	c.mu.Unlock()
	return nil
}

func (c *StubClient) ScanStorageVolume(_ context.Context, _ string, namespace, volumeName, _, _ string) ([]VolumeScanArtifact, []string, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultStorageNamespace
	}
	if ns != defaultStorageNamespace {
		return nil, nil, fmt.Errorf("refusing to scan storage volume in non-storage namespace %q", ns)
	}
	volKey := ns + "/" + strings.TrimSpace(volumeName)
	c.mu.RLock()
	bySubpath := c.volumeArtifacts[volKey]
	artifacts := make([]VolumeScanArtifact, 0, len(bySubpath))
	for _, a := range bySubpath {
		artifacts = append(artifacts, cloneVolumeScanArtifact(a))
	}
	var nodes []string
	if len(c.scanNodes) > 0 {
		nodes = cloneStrings(c.scanNodes)
	} else {
		nodes = []string{"stub-gpu-node-0", "stub-gpu-node-1"}
	}
	c.mu.RUnlock()
	sort.Slice(artifacts, func(i, j int) bool {
		return artifacts[i].TargetSubpath < artifacts[j].TargetSubpath
	})
	return artifacts, nodes, nil
}

func sanitizeJobStatus(st JobStatus) JobStatus {
	if st.FailureDetail != "" {
		sanitized, _ := truncateUTF8(redact.Sanitize(st.FailureDetail), int(MaxPodLogBytes))
		st.FailureDetail = sanitized
	}
	if st.Message != "" {
		st.Message = redact.Sanitize(st.Message)
	}
	return st
}

func cloneVolumeScanArtifact(a VolumeScanArtifact) VolumeScanArtifact {
	a.Nodes = uniqueSortedStrings(a.Nodes)
	return a
}

func validateCacheSubpath(subpath string) error {
	if subpath == "" {
		return errors.New("target subpath is required")
	}
	if strings.HasPrefix(subpath, "/") || strings.HasSuffix(subpath, "/") {
		return fmt.Errorf("invalid target subpath %q: must be relative without leading or trailing slash", subpath)
	}
	if strings.Contains(subpath, "\\") || strings.ContainsRune(subpath, '\x00') || strings.Contains(subpath, "..") {
		return fmt.Errorf("invalid target subpath %q: forbidden path sequence", subpath)
	}
	for i := 0; i < len(subpath); i++ {
		ch := subpath[i]
		isValid := (ch >= 'a' && ch <= 'z') ||
			(ch >= 'A' && ch <= 'Z') ||
			(ch >= '0' && ch <= '9') ||
			ch == '.' || ch == '_' || ch == '-' || ch == '/'
		if !isValid {
			return fmt.Errorf("invalid target subpath %q: disallowed character", subpath)
		}
	}
	for _, seg := range strings.Split(subpath, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("invalid target subpath %q: invalid path segment", subpath)
		}
	}
	return nil
}

func normalizeLogLimits(tailLines, limitBytes int64) (int64, int64) {
	if tailLines <= 0 {
		tailLines = DefaultPodLogTailLines
	} else if tailLines > MaxPodLogTailLines {
		tailLines = MaxPodLogTailLines
	}
	if limitBytes <= 0 || limitBytes > MaxPodLogBytes {
		limitBytes = MaxPodLogBytes
	}
	return tailLines, limitBytes
}

func truncateUTF8(s string, maxBytes int) (string, bool) {
	if maxBytes <= 0 {
		return "", len(s) > 0
	}
	if len(s) <= maxBytes {
		return s, false
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut], true
}

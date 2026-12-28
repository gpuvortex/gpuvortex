// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

// ErrDuplicateRepoID is returned when creating or updating a custom model catalog entry whose repoId already exists.
var ErrDuplicateRepoID = errors.New("model catalog entry with repoId already exists")

// ClusterRecord persists registered Kubernetes cluster metadata.
type ClusterRecord struct {
	ID             string                 `json:"id"`
	Name           string                 `json:"name"`
	Description    string                 `json:"description"`
	KubeconfigSet  bool                   `json:"kubeconfigSet"`
	Kubeconfig     string                 `json:"-"`
	Ready          bool                   `json:"ready"`
	K8sVersion     string                 `json:"k8sVersion,omitempty"`
	InventoryLevel string                 `json:"inventoryLevel"`
	GPUs           []k8s.GPUGroup         `json:"gpus"`
	NodeSummary    k8s.ClusterNodeSummary `json:"nodeSummary"`
	Warnings       []string               `json:"warnings"`
	CreatedAt      time.Time              `json:"createdAt"`
}

// RoleConfig configures parallelism, replicas, and runtime tuning for a single Dynamo role.
type RoleConfig struct {
	Replicas             int      `json:"replicas"`
	TensorParallelSize   int      `json:"tensorParallelSize"`
	PipelineParallelSize int      `json:"pipelineParallelSize,omitempty"`
	DataParallelSize     int      `json:"dataParallelSize,omitempty"`
	ExpertParallelSize   int      `json:"expertParallelSize,omitempty"`
	DPAttention          bool     `json:"dpAttention,omitempty"`
	WideEPBackend        string   `json:"wideEpBackend,omitempty"`
	WideEPNumSlots       int      `json:"wideEpNumSlots,omitempty"`
	MaxModelLen          int      `json:"maxModelLen,omitempty"`
	GPUMemoryUtilization float64  `json:"gpuMemoryUtilization,omitempty"`
	EngineArgs           []string `json:"engineArgs,omitempty"`
}

// DeploymentRoles holds per-role Dynamo topology configurations.
type DeploymentRoles struct {
	Worker  *RoleConfig `json:"worker,omitempty"`
	Prefill *RoleConfig `json:"prefill,omitempty"`
	Decode  *RoleConfig `json:"decode,omitempty"`
}

// AutoscalingConfig defines optional replica autoscaling settings for a deployment.
type AutoscalingConfig struct {
	Enabled      bool    `json:"enabled"`
	MinReplicas  int     `json:"minReplicas,omitempty"`
	MaxReplicas  int     `json:"maxReplicas,omitempty"`
	TargetMetric string  `json:"targetMetric,omitempty"`
	TargetValue  float64 `json:"targetValue,omitempty"`
}

// Default and maximum limits applied to ListDeploymentPlans queries.
const (
	DefaultDeploymentPlanListLimit = 50
	MaxDeploymentPlanListLimit     = 200
)

// DeploymentPlan persists a frozen, digest-pinned deployment plan before execution.
type DeploymentPlan struct {
	ID                  string    `json:"id"`
	ClusterID           string    `json:"clusterId"`
	Name                string    `json:"name,omitempty"`
	Status              string    `json:"status"`
	DeploymentID        string    `json:"deploymentId,omitempty"`
	EstimateRunID       string    `json:"estimateRunId,omitempty"`
	Digest              string    `json:"digest"`
	RequestJSON         string    `json:"requestJson"`
	Manifest            string    `json:"manifest"`
	PreflightJSON       string    `json:"preflightJson"`
	CapacityJSON        string    `json:"capacityJson"`
	WorkloadJSON        string    `json:"workloadJson,omitempty"`
	CandidatesJSON      string    `json:"candidatesJson,omitempty"`
	SelectedCandidateID string    `json:"selectedCandidateId,omitempty"`
	CreatedAt           time.Time `json:"createdAt"`
	ExpiresAt           time.Time `json:"expiresAt"`
	UpdatedAt           string    `json:"updatedAt,omitempty"`
}

// DeploymentRecord persists a rendered and applied DynamoGraphDeployment.
type DeploymentRecord struct {
	ID                 string             `json:"id"`
	Name               string             `json:"name"`
	ClusterID          string             `json:"clusterId"`
	Namespace          string             `json:"namespace"`
	Model              string             `json:"model"`
	Preset             string             `json:"preset"`
	Engine             string             `json:"engine"`
	Replicas           int                `json:"replicas"`
	TensorPar          int                `json:"tensorParallelSize"`
	Roles              *DeploymentRoles   `json:"roles,omitempty"`
	Autoscaling        *AutoscalingConfig `json:"autoscaling,omitempty"`
	PlanID             string             `json:"planId,omitempty"`
	ModelCacheVolumeID string             `json:"modelCacheVolumeId,omitempty"`
	Status             string             `json:"status"`
	EndpointURL        string             `json:"endpointUrl"`
	Manifest           string             `json:"manifest"`
	CreatedAt          time.Time          `json:"createdAt"`
}

// VolumeRecord persists a registered cluster storage volume.
type VolumeRecord struct {
	ID         string    `json:"id"`
	ClusterID  string    `json:"clusterId"`
	Name       string    `json:"name"`
	Kind       string    `json:"kind"`
	Namespace  string    `json:"namespace"`
	Capacity   string    `json:"capacity"`
	Path       string    `json:"path"`
	Status     string    `json:"status"`
	LastScanAt string    `json:"lastScanAt,omitempty"`
	CreatedAt  time.Time `json:"createdAt"`
}

// ModelCacheRecord tracks a HuggingFace model cached on a volume.
type ModelCacheRecord struct {
	ID            string    `json:"id"`
	ClusterID     string    `json:"clusterId"`
	VolumeID      string    `json:"volumeId"`
	RepoID        string    `json:"repoId"`
	Revision      string    `json:"revision"`
	Status        string    `json:"status"`
	JobName       string    `json:"jobName,omitempty"`
	SizeBytes     int64     `json:"sizeBytes,omitempty"`
	FailureDetail string    `json:"failureDetail,omitempty"`
	ScannedNodes  []string  `json:"scannedNodes"`
	UpdatedAt     string    `json:"updatedAt,omitempty"`
	CreatedAt     time.Time `json:"createdAt"`
}

// ModelCatalogEntry persists a user-defined custom model catalog entry.
type ModelCatalogEntry struct {
	ID              string    `json:"id"`
	Name            string    `json:"name"`
	RepoID          string    `json:"repoId"`
	Publisher       string    `json:"publisher"`
	Task            string    `json:"task"`
	Dtype           string    `json:"dtype"`
	WeightGiB       float64   `json:"weightGiB"`
	ContextLength   int       `json:"contextLength"`
	MaxOutputTokens int       `json:"maxOutputTokens"`
	ParametersB     float64   `json:"parametersB"`
	InputTypes      []string  `json:"inputTypes"`
	OutputTypes     []string  `json:"outputTypes"`
	DefaultEngine   string    `json:"defaultEngine,omitempty"`
	DefaultPreset   string    `json:"defaultPreset,omitempty"`
	CreatedAt       time.Time `json:"createdAt"`
	UpdatedAt       time.Time `json:"updatedAt"`
}

// EstimateRun persists a single AISimulate support, replay, or recommendation run.
type EstimateRun struct {
	ID             string    `json:"id"`
	Kind           string    `json:"kind"`
	ClusterID      string    `json:"clusterId,omitempty"`
	Model          string    `json:"model"`
	RequestJSON    string    `json:"requestJson"`
	ResultJSON     string    `json:"resultJson"`
	Status         string    `json:"status"`
	RuntimeProfile string    `json:"runtimeProfile"`
	EngineVersion  string    `json:"engineVersion,omitempty"`
	ErrorDetail    string    `json:"errorDetail,omitempty"`
	CreatedAt      time.Time `json:"createdAt"`
}

// SimulationConfig defines parameters for a client-side AIPerf simulation run.
type SimulationConfig struct {
	DeploymentID          string `json:"deploymentId"`
	TraceID               string `json:"traceId"`
	Concurrency           int    `json:"concurrency"`
	RequestCount          int    `json:"requestCount"`
	InputTokens           int    `json:"inputTokens"`
	OutputTokens          int    `json:"outputTokens"`
	Streaming             bool   `json:"streaming"`
	TargetURL             string `json:"targetUrl,omitempty"`
	StartupTimeoutSeconds int    `json:"startupTimeoutSeconds,omitempty"`
}

// ClientMetrics captures client-side latency, throughput, and reliability results from a simulation run.
type ClientMetrics struct {
	TTFTAvgMs              float64 `json:"ttftAvgMs"`
	TTFTP95Ms              float64 `json:"ttftP95Ms"`
	TTFTP99Ms              float64 `json:"ttftP99Ms"`
	TPOTAvgMs              float64 `json:"tpotAvgMs"`
	TPOTP95Ms              float64 `json:"tpotP95Ms"`
	TPOTP99Ms              float64 `json:"tpotP99Ms"`
	E2EAvgMs               float64 `json:"e2eAvgMs"`
	E2EP95Ms               float64 `json:"e2eP95Ms"`
	E2EP99Ms               float64 `json:"e2eP99Ms"`
	OutputThroughputTokSec float64 `json:"outputThroughputTokSec"`
	RequestRateRps         float64 `json:"requestRateRps"`
	CompletedRequests      int     `json:"completedRequests"`
	FailedRequests         int     `json:"failedRequests"`
	ErrorRate              float64 `json:"errorRate"`
}

// SimulationRun persists an AIPerf simulation run and its collected client metrics.
type SimulationRun struct {
	ID            string           `json:"id"`
	DeploymentID  string           `json:"deploymentId"`
	ClusterID     string           `json:"clusterId"`
	Namespace     string           `json:"namespace"`
	Status        string           `json:"status"`
	Config        SimulationConfig `json:"config"`
	ClientMetrics *ClientMetrics   `json:"clientMetrics,omitempty"`
	Artifacts     []string         `json:"artifacts"`
	FailureDetail string           `json:"failureDetail,omitempty"`
	RunnerPodName string           `json:"runnerPodName,omitempty"`
	StartedAt     string           `json:"startedAt,omitempty"`
	FinishedAt    string           `json:"finishedAt,omitempty"`
	CreatedAt     time.Time        `json:"createdAt"`
}

// APIToken persists a revocable long-lived administrator API token.
// Only the SHA-256 hash of the secret portion is stored; SecretHash is never serialized to JSON.
type APIToken struct {
	ID         string     `json:"id"`
	Name       string     `json:"name"`
	Prefix     string     `json:"prefix"`
	SecretHash string     `json:"-"`
	ExpiresAt  *time.Time `json:"expiresAt"`
	LastUsedAt *time.Time `json:"lastUsedAt"`
	RevokedAt  *time.Time `json:"revokedAt"`
	CreatedAt  time.Time  `json:"createdAt"`
}

// Store defines the persistence contract for GPUVortex control-plane state.
type Store interface {
	ListClusters(ctx context.Context) ([]ClusterRecord, error)
	GetCluster(ctx context.Context, id string) (ClusterRecord, bool, error)
	SaveCluster(ctx context.Context, c ClusterRecord) error
	DeleteCluster(ctx context.Context, id string) (bool, error)

	ListDeployments(ctx context.Context) ([]DeploymentRecord, error)
	GetDeployment(ctx context.Context, id string) (DeploymentRecord, bool, error)
	SaveDeployment(ctx context.Context, d DeploymentRecord) error
	DeleteDeployment(ctx context.Context, id string) (bool, error)

	CreateDeploymentPlan(ctx context.Context, p DeploymentPlan) error
	GetDeploymentPlan(ctx context.Context, id string) (DeploymentPlan, bool, error)
	ListDeploymentPlans(ctx context.Context, clusterID string, limit int) ([]DeploymentPlan, error)
	UpdateDeploymentPlan(ctx context.Context, p DeploymentPlan) (bool, error)
	GetDeploymentStatusesByIDs(ctx context.Context, ids []string) (map[string]string, error)

	ListVolumes(ctx context.Context) ([]VolumeRecord, error)
	GetVolume(ctx context.Context, id string) (VolumeRecord, bool, error)
	SaveVolume(ctx context.Context, v VolumeRecord) error
	UpdateVolume(ctx context.Context, v VolumeRecord) (bool, error)
	DeleteVolume(ctx context.Context, id string) (bool, error)

	ListModelCache(ctx context.Context) ([]ModelCacheRecord, error)
	GetModelCache(ctx context.Context, id string) (ModelCacheRecord, bool, error)
	SaveModelCache(ctx context.Context, m ModelCacheRecord) error
	UpdateModelCache(ctx context.Context, m ModelCacheRecord) (bool, error)
	DeleteModelCache(ctx context.Context, id string) (bool, error)

	ListModelCatalogEntries(ctx context.Context) ([]ModelCatalogEntry, error)
	GetModelCatalogEntry(ctx context.Context, id string) (ModelCatalogEntry, bool, error)
	GetModelCatalogEntryByRepoID(ctx context.Context, repoID string) (ModelCatalogEntry, bool, error)
	CreateModelCatalogEntry(ctx context.Context, e ModelCatalogEntry) (ModelCatalogEntry, error)
	UpdateModelCatalogEntry(ctx context.Context, e ModelCatalogEntry) (ModelCatalogEntry, bool, error)
	DeleteModelCatalogEntry(ctx context.Context, id string) (bool, error)

	CreateEstimateRun(ctx context.Context, run EstimateRun) error
	GetEstimateRun(ctx context.Context, id string) (EstimateRun, bool, error)
	ListEstimateRuns(ctx context.Context) ([]EstimateRun, error)

	CreateSimulationRun(ctx context.Context, r SimulationRun) error
	GetSimulationRun(ctx context.Context, id string) (SimulationRun, bool, error)
	ListSimulationRuns(ctx context.Context) ([]SimulationRun, error)
	UpdateSimulationRun(ctx context.Context, r SimulationRun) (bool, error)
	DeleteSimulationRun(ctx context.Context, id string) (bool, error)

	CreateAPIToken(ctx context.Context, tok APIToken) error
	ListAPITokens(ctx context.Context) ([]APIToken, error)
	GetAPITokenByPrefix(ctx context.Context, prefix string) (APIToken, bool, error)
	GetAPIToken(ctx context.Context, id string) (APIToken, bool, error)
	TouchAPIToken(ctx context.Context, id string, usedAt time.Time) error
	RevokeAPIToken(ctx context.Context, id string, revokedAt time.Time) (bool, error)

	Close() error
}

// MemoryStore is a thread-safe in-memory repository for local control-plane state.
type MemoryStore struct {
	mu               sync.RWMutex
	clusters         map[string]ClusterRecord
	deployments      map[string]DeploymentRecord
	plans            map[string]DeploymentPlan
	volumes          map[string]VolumeRecord
	models           map[string]ModelCacheRecord
	catalogEntries   map[string]ModelCatalogEntry
	catalogByRepoID  map[string]string
	estimateRuns     map[string]EstimateRun
	simulationRuns   map[string]SimulationRun
	apiTokens        map[string]APIToken
	apiTokenByPrefix map[string]string
}

// NewMemoryStore initializes an empty MemoryStore.
func NewMemoryStore() *MemoryStore {
	return &MemoryStore{
		clusters:         make(map[string]ClusterRecord),
		deployments:      make(map[string]DeploymentRecord),
		plans:            make(map[string]DeploymentPlan),
		volumes:          make(map[string]VolumeRecord),
		models:           make(map[string]ModelCacheRecord),
		catalogEntries:   make(map[string]ModelCatalogEntry),
		catalogByRepoID:  make(map[string]string),
		estimateRuns:     make(map[string]EstimateRun),
		simulationRuns:   make(map[string]SimulationRun),
		apiTokens:        make(map[string]APIToken),
		apiTokenByPrefix: make(map[string]string),
	}
}

func (s *MemoryStore) ListClusters(_ context.Context) ([]ClusterRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ClusterRecord, 0, len(s.clusters))
	for _, c := range s.clusters {
		out = append(out, cloneCluster(c))
	}
	return out, nil
}

func (s *MemoryStore) GetCluster(_ context.Context, id string) (ClusterRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	c, ok := s.clusters[id]
	if !ok {
		return ClusterRecord{}, false, nil
	}
	return cloneCluster(c), true, nil
}

func (s *MemoryStore) SaveCluster(_ context.Context, c ClusterRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.clusters[c.ID] = cloneCluster(c)
	return nil
}

func (s *MemoryStore) DeleteCluster(_ context.Context, id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.clusters[id]
	if ok {
		delete(s.clusters, id)
	}
	return ok, nil
}

func (s *MemoryStore) ListDeployments(_ context.Context) ([]DeploymentRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]DeploymentRecord, 0, len(s.deployments))
	for _, d := range s.deployments {
		out = append(out, cloneDeployment(d))
	}
	return out, nil
}

func (s *MemoryStore) GetDeployment(_ context.Context, id string) (DeploymentRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	d, ok := s.deployments[id]
	if !ok {
		return DeploymentRecord{}, false, nil
	}
	return cloneDeployment(d), true, nil
}

func (s *MemoryStore) SaveDeployment(_ context.Context, d DeploymentRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.deployments[d.ID] = cloneDeployment(d)
	return nil
}

func (s *MemoryStore) DeleteDeployment(_ context.Context, id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.deployments[id]
	if ok {
		delete(s.deployments, id)
	}
	return ok, nil
}

func (s *MemoryStore) CreateDeploymentPlan(_ context.Context, p DeploymentPlan) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.plans[p.ID]; exists {
		return fmt.Errorf("deployment plan id %q already exists", p.ID)
	}
	s.plans[p.ID] = cloneDeploymentPlan(p)
	return nil
}

func (s *MemoryStore) GetDeploymentPlan(_ context.Context, id string) (DeploymentPlan, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	p, ok := s.plans[id]
	if !ok {
		return DeploymentPlan{}, false, nil
	}
	return cloneDeploymentPlan(p), true, nil
}

func (s *MemoryStore) ListDeploymentPlans(_ context.Context, clusterID string, limit int) ([]DeploymentPlan, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	filter := strings.TrimSpace(clusterID)
	limit = normalizeDeploymentPlanLimit(limit)
	out := make([]DeploymentPlan, 0, len(s.plans))
	for _, p := range s.plans {
		if filter != "" && p.ClusterID != filter {
			continue
		}
		out = append(out, cloneDeploymentPlan(p))
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].CreatedAt.After(out[j].CreatedAt)
		}
		return out[i].ID > out[j].ID
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

func (s *MemoryStore) UpdateDeploymentPlan(_ context.Context, p DeploymentPlan) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	existing, ok := s.plans[p.ID]
	if !ok {
		return false, nil
	}
	norm := cloneDeploymentPlan(p)
	existing.Name = norm.Name
	existing.Status = norm.Status
	existing.DeploymentID = norm.DeploymentID
	existing.EstimateRunID = norm.EstimateRunID
	existing.WorkloadJSON = norm.WorkloadJSON
	existing.CandidatesJSON = norm.CandidatesJSON
	existing.SelectedCandidateID = norm.SelectedCandidateID
	existing.UpdatedAt = norm.UpdatedAt
	s.plans[p.ID] = existing
	return true, nil
}

func (s *MemoryStore) GetDeploymentStatusesByIDs(_ context.Context, ids []string) (map[string]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make(map[string]string)
	for _, id := range dedupeNonEmptyStrings(ids) {
		if d, ok := s.deployments[id]; ok {
			out[id] = d.Status
		}
	}
	return out, nil
}

func (s *MemoryStore) ListVolumes(_ context.Context) ([]VolumeRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]VolumeRecord, 0, len(s.volumes))
	for _, v := range s.volumes {
		out = append(out, cloneVolume(v))
	}
	return out, nil
}

func (s *MemoryStore) GetVolume(_ context.Context, id string) (VolumeRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	v, ok := s.volumes[id]
	if !ok {
		return VolumeRecord{}, false, nil
	}
	return cloneVolume(v), true, nil
}

func (s *MemoryStore) SaveVolume(_ context.Context, v VolumeRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.volumes[v.ID] = cloneVolume(v)
	return nil
}

func (s *MemoryStore) UpdateVolume(_ context.Context, v VolumeRecord) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.volumes[v.ID]; !ok {
		return false, nil
	}
	s.volumes[v.ID] = cloneVolume(v)
	return true, nil
}

func (s *MemoryStore) DeleteVolume(_ context.Context, id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.volumes[id]
	if ok {
		delete(s.volumes, id)
	}
	return ok, nil
}

func (s *MemoryStore) ListModelCache(_ context.Context) ([]ModelCacheRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ModelCacheRecord, 0, len(s.models))
	for _, m := range s.models {
		out = append(out, cloneModelCache(m))
	}
	return out, nil
}

func (s *MemoryStore) GetModelCache(_ context.Context, id string) (ModelCacheRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	m, ok := s.models[id]
	if !ok {
		return ModelCacheRecord{}, false, nil
	}
	return cloneModelCache(m), true, nil
}

func (s *MemoryStore) SaveModelCache(_ context.Context, m ModelCacheRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.models[m.ID] = cloneModelCache(m)
	return nil
}

func (s *MemoryStore) UpdateModelCache(_ context.Context, m ModelCacheRecord) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.models[m.ID]; !ok {
		return false, nil
	}
	s.models[m.ID] = cloneModelCache(m)
	return true, nil
}

func (s *MemoryStore) DeleteModelCache(_ context.Context, id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.models[id]
	if ok {
		delete(s.models, id)
	}
	return ok, nil
}

func (s *MemoryStore) ListModelCatalogEntries(_ context.Context) ([]ModelCatalogEntry, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ModelCatalogEntry, 0, len(s.catalogEntries))
	for _, e := range s.catalogEntries {
		out = append(out, cloneModelCatalogEntry(e))
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].CreatedAt.After(out[j].CreatedAt)
		}
		return out[i].ID > out[j].ID
	})
	return out, nil
}

func (s *MemoryStore) GetModelCatalogEntry(_ context.Context, id string) (ModelCatalogEntry, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	e, ok := s.catalogEntries[id]
	if !ok {
		return ModelCatalogEntry{}, false, nil
	}
	return cloneModelCatalogEntry(e), true, nil
}

func (s *MemoryStore) GetModelCatalogEntryByRepoID(_ context.Context, repoID string) (ModelCatalogEntry, bool, error) {
	key := strings.TrimSpace(repoID)
	if key == "" {
		return ModelCatalogEntry{}, false, nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	id, ok := s.catalogByRepoID[key]
	if !ok {
		return ModelCatalogEntry{}, false, nil
	}
	e, ok := s.catalogEntries[id]
	if !ok {
		return ModelCatalogEntry{}, false, nil
	}
	return cloneModelCatalogEntry(e), true, nil
}

func (s *MemoryStore) CreateModelCatalogEntry(_ context.Context, e ModelCatalogEntry) (ModelCatalogEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	norm := cloneModelCatalogEntry(e)
	if _, exists := s.catalogEntries[norm.ID]; exists {
		return ModelCatalogEntry{}, fmt.Errorf("model catalog entry id %q already exists", norm.ID)
	}
	if _, exists := s.catalogByRepoID[norm.RepoID]; exists {
		return ModelCatalogEntry{}, fmt.Errorf("%w: %s", ErrDuplicateRepoID, norm.RepoID)
	}
	s.catalogEntries[norm.ID] = norm
	s.catalogByRepoID[norm.RepoID] = norm.ID
	return cloneModelCatalogEntry(norm), nil
}

func (s *MemoryStore) UpdateModelCatalogEntry(_ context.Context, e ModelCatalogEntry) (ModelCatalogEntry, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	norm := cloneModelCatalogEntry(e)
	existing, ok := s.catalogEntries[norm.ID]
	if !ok {
		return ModelCatalogEntry{}, false, nil
	}
	if otherID, exists := s.catalogByRepoID[norm.RepoID]; exists && otherID != norm.ID {
		return ModelCatalogEntry{}, false, fmt.Errorf("%w: %s", ErrDuplicateRepoID, norm.RepoID)
	}
	norm.CreatedAt = existing.CreatedAt
	if e.UpdatedAt.IsZero() {
		norm.UpdatedAt = time.Now().UTC()
	}
	if existing.RepoID != norm.RepoID {
		delete(s.catalogByRepoID, existing.RepoID)
	}
	s.catalogEntries[norm.ID] = norm
	s.catalogByRepoID[norm.RepoID] = norm.ID
	return cloneModelCatalogEntry(norm), true, nil
}

func (s *MemoryStore) DeleteModelCatalogEntry(_ context.Context, id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	existing, ok := s.catalogEntries[id]
	if !ok {
		return false, nil
	}
	delete(s.catalogEntries, id)
	if mappedID, exists := s.catalogByRepoID[existing.RepoID]; exists && mappedID == id {
		delete(s.catalogByRepoID, existing.RepoID)
	}
	return true, nil
}

func (s *MemoryStore) CreateEstimateRun(_ context.Context, run EstimateRun) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.estimateRuns[run.ID] = cloneEstimateRun(run)
	return nil
}

func (s *MemoryStore) GetEstimateRun(_ context.Context, id string) (EstimateRun, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	r, ok := s.estimateRuns[id]
	if !ok {
		return EstimateRun{}, false, nil
	}
	return cloneEstimateRun(r), true, nil
}

func (s *MemoryStore) ListEstimateRuns(_ context.Context) ([]EstimateRun, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]EstimateRun, 0, len(s.estimateRuns))
	for _, r := range s.estimateRuns {
		out = append(out, cloneEstimateRun(r))
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].CreatedAt.After(out[j].CreatedAt)
		}
		return out[i].ID > out[j].ID
	})
	return out, nil
}

func (s *MemoryStore) CreateSimulationRun(_ context.Context, r SimulationRun) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.simulationRuns[r.ID] = cloneSimulationRun(r)
	return nil
}

func (s *MemoryStore) GetSimulationRun(_ context.Context, id string) (SimulationRun, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	r, ok := s.simulationRuns[id]
	if !ok {
		return SimulationRun{}, false, nil
	}
	return cloneSimulationRun(r), true, nil
}

func (s *MemoryStore) ListSimulationRuns(_ context.Context) ([]SimulationRun, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]SimulationRun, 0, len(s.simulationRuns))
	for _, r := range s.simulationRuns {
		out = append(out, cloneSimulationRun(r))
	}
	return out, nil
}

func (s *MemoryStore) UpdateSimulationRun(_ context.Context, r SimulationRun) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.simulationRuns[r.ID]; !ok {
		return false, nil
	}
	s.simulationRuns[r.ID] = cloneSimulationRun(r)
	return true, nil
}

func (s *MemoryStore) DeleteSimulationRun(_ context.Context, id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.simulationRuns[id]
	if ok {
		delete(s.simulationRuns, id)
	}
	return ok, nil
}

func (s *MemoryStore) CreateAPIToken(_ context.Context, tok APIToken) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.apiTokens[tok.ID]; exists {
		return fmt.Errorf("api token id %q already exists", tok.ID)
	}
	if _, exists := s.apiTokenByPrefix[tok.Prefix]; exists {
		return fmt.Errorf("api token prefix %q already exists", tok.Prefix)
	}
	cloned := cloneAPIToken(tok)
	s.apiTokens[cloned.ID] = cloned
	s.apiTokenByPrefix[cloned.Prefix] = cloned.ID
	return nil
}

func (s *MemoryStore) ListAPITokens(_ context.Context) ([]APIToken, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]APIToken, 0, len(s.apiTokens))
	for _, tok := range s.apiTokens {
		out = append(out, cloneAPIToken(tok))
	}
	return out, nil
}

func (s *MemoryStore) GetAPITokenByPrefix(_ context.Context, prefix string) (APIToken, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	id, ok := s.apiTokenByPrefix[prefix]
	if !ok {
		return APIToken{}, false, nil
	}
	tok, ok := s.apiTokens[id]
	if !ok {
		return APIToken{}, false, nil
	}
	return cloneAPIToken(tok), true, nil
}

func (s *MemoryStore) GetAPIToken(_ context.Context, id string) (APIToken, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	tok, ok := s.apiTokens[id]
	if !ok {
		return APIToken{}, false, nil
	}
	return cloneAPIToken(tok), true, nil
}

func (s *MemoryStore) TouchAPIToken(_ context.Context, id string, usedAt time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	tok, ok := s.apiTokens[id]
	if !ok {
		return nil
	}
	if usedAt.IsZero() {
		usedAt = time.Now().UTC()
	} else {
		usedAt = usedAt.UTC()
	}
	tok.LastUsedAt = &usedAt
	s.apiTokens[id] = tok
	return nil
}

func (s *MemoryStore) RevokeAPIToken(_ context.Context, id string, revokedAt time.Time) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	tok, ok := s.apiTokens[id]
	if !ok {
		return false, nil
	}
	if tok.RevokedAt == nil {
		if revokedAt.IsZero() {
			revokedAt = time.Now().UTC()
		} else {
			revokedAt = revokedAt.UTC()
		}
		tok.RevokedAt = &revokedAt
		s.apiTokens[id] = tok
	}
	return true, nil
}
func (s *MemoryStore) Close() error {
	return nil
}

func cloneCluster(c ClusterRecord) ClusterRecord {
	if c.InventoryLevel == "" {
		c.InventoryLevel = k8s.InventoryVerified
	}
	if c.GPUs != nil {
		gpus := make([]k8s.GPUGroup, len(c.GPUs))
		copy(gpus, c.GPUs)
		c.GPUs = gpus
	} else {
		c.GPUs = []k8s.GPUGroup{}
	}
	if c.Warnings != nil {
		warnings := make([]string, len(c.Warnings))
		copy(warnings, c.Warnings)
		c.Warnings = warnings
	} else {
		c.Warnings = []string{}
	}
	c.NodeSummary = cloneNodeSummary(c.NodeSummary)
	return c
}

func cloneNodeSummary(s k8s.ClusterNodeSummary) k8s.ClusterNodeSummary {
	if s.CommonStaticTaints != nil {
		taints := make([]k8s.NodeTaint, len(s.CommonStaticTaints))
		copy(taints, s.CommonStaticTaints)
		s.CommonStaticTaints = taints
	} else {
		s.CommonStaticTaints = []k8s.NodeTaint{}
	}
	if s.RuntimeClasses != nil {
		rcs := make([]string, len(s.RuntimeClasses))
		copy(rcs, s.RuntimeClasses)
		s.RuntimeClasses = rcs
	} else {
		s.RuntimeClasses = []string{}
	}
	if s.Warnings != nil {
		warnings := make([]string, len(s.Warnings))
		copy(warnings, s.Warnings)
		s.Warnings = warnings
	} else {
		s.Warnings = []string{}
	}
	return s
}

func normalizeDeploymentPlanLimit(limit int) int {
	if limit <= 0 {
		return DefaultDeploymentPlanListLimit
	}
	if limit > MaxDeploymentPlanListLimit {
		return MaxDeploymentPlanListLimit
	}
	return limit
}

func dedupeNonEmptyStrings(ids []string) []string {
	if len(ids) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(ids))
	out := make([]string, 0, len(ids))
	for _, raw := range ids {
		id := strings.TrimSpace(raw)
		if id == "" {
			continue
		}
		if _, exists := seen[id]; exists {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	return out
}

func cloneDeploymentPlan(p DeploymentPlan) DeploymentPlan {
	if strings.TrimSpace(p.Status) == "" {
		p.Status = "planned"
	}
	if strings.TrimSpace(p.WorkloadJSON) == "" {
		p.WorkloadJSON = "{}"
	}
	if strings.TrimSpace(p.CandidatesJSON) == "" {
		p.CandidatesJSON = "[]"
	}
	return p
}

func cloneDeployment(d DeploymentRecord) DeploymentRecord {
	if d.Roles != nil {
		d.Roles = &DeploymentRoles{
			Worker:  cloneRoleConfig(d.Roles.Worker),
			Prefill: cloneRoleConfig(d.Roles.Prefill),
			Decode:  cloneRoleConfig(d.Roles.Decode),
		}
	}
	if d.Autoscaling != nil {
		as := *d.Autoscaling
		d.Autoscaling = &as
	}
	return d
}

func cloneRoleConfig(src *RoleConfig) *RoleConfig {
	if src == nil {
		return nil
	}
	cp := *src
	if src.EngineArgs != nil {
		args := make([]string, len(src.EngineArgs))
		copy(args, src.EngineArgs)
		cp.EngineArgs = args
	}
	return &cp
}

func cloneVolume(v VolumeRecord) VolumeRecord {
	if v.Status == "" {
		v.Status = "ready"
	}
	return v
}

func cloneModelCache(m ModelCacheRecord) ModelCacheRecord {
	if m.ScannedNodes != nil {
		nodes := make([]string, len(m.ScannedNodes))
		copy(nodes, m.ScannedNodes)
		m.ScannedNodes = nodes
	} else {
		m.ScannedNodes = []string{}
	}
	return m
}

func cloneModelCatalogEntry(e ModelCatalogEntry) ModelCatalogEntry {
	e.ID = strings.TrimSpace(e.ID)
	e.RepoID = strings.TrimSpace(e.RepoID)
	if e.InputTypes != nil {
		in := make([]string, len(e.InputTypes))
		copy(in, e.InputTypes)
		e.InputTypes = in
	} else {
		e.InputTypes = []string{}
	}
	if e.OutputTypes != nil {
		out := make([]string, len(e.OutputTypes))
		copy(out, e.OutputTypes)
		e.OutputTypes = out
	} else {
		e.OutputTypes = []string{}
	}
	now := time.Now().UTC()
	if e.CreatedAt.IsZero() {
		e.CreatedAt = now
	} else {
		e.CreatedAt = e.CreatedAt.UTC()
	}
	if e.UpdatedAt.IsZero() {
		e.UpdatedAt = e.CreatedAt
	} else {
		e.UpdatedAt = e.UpdatedAt.UTC()
	}
	return e
}

func cloneEstimateRun(r EstimateRun) EstimateRun {
	if r.RequestJSON == "" {
		r.RequestJSON = "{}"
	}
	if r.ResultJSON == "" {
		r.ResultJSON = "{}"
	}
	return r
}

func cloneSimulationRun(r SimulationRun) SimulationRun {
	if r.ClientMetrics != nil {
		m := *r.ClientMetrics
		r.ClientMetrics = &m
	}
	if r.Artifacts != nil {
		arts := make([]string, len(r.Artifacts))
		copy(arts, r.Artifacts)
		r.Artifacts = arts
	} else {
		r.Artifacts = []string{}
	}
	return r
}

func cloneTimePtr(t *time.Time) *time.Time {
	if t == nil {
		return nil
	}
	cp := t.UTC()
	return &cp
}

func cloneAPIToken(tok APIToken) APIToken {
	tok.ExpiresAt = cloneTimePtr(tok.ExpiresAt)
	tok.LastUsedAt = cloneTimePtr(tok.LastUsedAt)
	tok.RevokedAt = cloneTimePtr(tok.RevokedAt)
	tok.CreatedAt = tok.CreatedAt.UTC()
	return tok
}

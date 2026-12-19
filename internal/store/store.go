// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"context"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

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

// DeploymentRecord persists a rendered and applied DynamoGraphDeployment.
type DeploymentRecord struct {
	ID          string    `json:"id"`
	Name        string    `json:"name"`
	ClusterID   string    `json:"clusterId"`
	Namespace   string    `json:"namespace"`
	Model       string    `json:"model"`
	Preset      string    `json:"preset"`
	Engine      string    `json:"engine"`
	Replicas    int       `json:"replicas"`
	TensorPar   int       `json:"tensorParallelSize"`
	Status      string    `json:"status"`
	EndpointURL string    `json:"endpointUrl"`
	Manifest    string    `json:"manifest"`
	CreatedAt   time.Time `json:"createdAt"`
}

// VolumeRecord persists a registered cluster storage volume.
type VolumeRecord struct {
	ID        string    `json:"id"`
	ClusterID string    `json:"clusterId"`
	Name      string    `json:"name"`
	Kind      string    `json:"kind"`
	Namespace string    `json:"namespace"`
	Capacity  string    `json:"capacity"`
	Path      string    `json:"path"`
	CreatedAt time.Time `json:"createdAt"`
}

// ModelCacheRecord tracks a HuggingFace model cached on a volume.
type ModelCacheRecord struct {
	ID        string    `json:"id"`
	ClusterID string    `json:"clusterId"`
	VolumeID  string    `json:"volumeId"`
	RepoID    string    `json:"repoId"`
	Revision  string    `json:"revision"`
	Status    string    `json:"status"`
	CreatedAt time.Time `json:"createdAt"`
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

	ListVolumes(ctx context.Context) ([]VolumeRecord, error)
	GetVolume(ctx context.Context, id string) (VolumeRecord, bool, error)
	SaveVolume(ctx context.Context, v VolumeRecord) error
	DeleteVolume(ctx context.Context, id string) (bool, error)

	ListModelCache(ctx context.Context) ([]ModelCacheRecord, error)
	SaveModelCache(ctx context.Context, m ModelCacheRecord) error
	DeleteModelCache(ctx context.Context, id string) (bool, error)

	Close() error
}

// MemoryStore is a thread-safe in-memory repository for local control-plane state.
type MemoryStore struct {
	mu          sync.RWMutex
	clusters    map[string]ClusterRecord
	deployments map[string]DeploymentRecord
	volumes     map[string]VolumeRecord
	models      map[string]ModelCacheRecord
}

// NewMemoryStore initializes an empty MemoryStore.
func NewMemoryStore() *MemoryStore {
	return &MemoryStore{
		clusters:    make(map[string]ClusterRecord),
		deployments: make(map[string]DeploymentRecord),
		volumes:     make(map[string]VolumeRecord),
		models:      make(map[string]ModelCacheRecord),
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
		out = append(out, d)
	}
	return out, nil
}

func (s *MemoryStore) GetDeployment(_ context.Context, id string) (DeploymentRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	d, ok := s.deployments[id]
	return d, ok, nil
}

func (s *MemoryStore) SaveDeployment(_ context.Context, d DeploymentRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.deployments[d.ID] = d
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

func (s *MemoryStore) ListVolumes(_ context.Context) ([]VolumeRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]VolumeRecord, 0, len(s.volumes))
	for _, v := range s.volumes {
		out = append(out, v)
	}
	return out, nil
}

func (s *MemoryStore) GetVolume(_ context.Context, id string) (VolumeRecord, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	v, ok := s.volumes[id]
	return v, ok, nil
}

func (s *MemoryStore) SaveVolume(_ context.Context, v VolumeRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.volumes[v.ID] = v
	return nil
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
		out = append(out, m)
	}
	return out, nil
}

func (s *MemoryStore) SaveModelCache(_ context.Context, m ModelCacheRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.models[m.ID] = m
	return nil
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

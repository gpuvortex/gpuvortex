// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

// ClusterRecord persists registered Kubernetes cluster metadata.
type ClusterRecord struct {
	ID            string         `json:"id"`
	Name          string         `json:"name"`
	Description   string         `json:"description"`
	KubeconfigSet bool           `json:"kubeconfigSet"`
	Ready         bool           `json:"ready"`
	GPUs          []k8s.GPUGroup `json:"gpus"`
	CreatedAt     time.Time      `json:"createdAt"`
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

func (s *MemoryStore) ListClusters() []ClusterRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ClusterRecord, 0, len(s.clusters))
	for _, c := range s.clusters {
		out = append(out, c)
	}
	return out
}

func (s *MemoryStore) GetCluster(id string) (ClusterRecord, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	c, ok := s.clusters[id]
	return c, ok
}

func (s *MemoryStore) SaveCluster(c ClusterRecord) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.clusters[c.ID] = c
}

func (s *MemoryStore) DeleteCluster(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.clusters[id]
	if ok {
		delete(s.clusters, id)
	}
	return ok
}

func (s *MemoryStore) ListDeployments() []DeploymentRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]DeploymentRecord, 0, len(s.deployments))
	for _, d := range s.deployments {
		out = append(out, d)
	}
	return out
}

func (s *MemoryStore) GetDeployment(id string) (DeploymentRecord, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	d, ok := s.deployments[id]
	return d, ok
}

func (s *MemoryStore) SaveDeployment(d DeploymentRecord) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.deployments[d.ID] = d
}

func (s *MemoryStore) DeleteDeployment(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.deployments[id]
	if ok {
		delete(s.deployments, id)
	}
	return ok
}

func (s *MemoryStore) ListVolumes() []VolumeRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]VolumeRecord, 0, len(s.volumes))
	for _, v := range s.volumes {
		out = append(out, v)
	}
	return out
}

func (s *MemoryStore) SaveVolume(v VolumeRecord) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.volumes[v.ID] = v
}

func (s *MemoryStore) DeleteVolume(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.volumes[id]
	if ok {
		delete(s.volumes, id)
	}
	return ok
}

func (s *MemoryStore) ListModelCache() []ModelCacheRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ModelCacheRecord, 0, len(s.models))
	for _, m := range s.models {
		out = append(out, m)
	}
	return out
}

func (s *MemoryStore) SaveModelCache(m ModelCacheRecord) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.models[m.ID] = m
}

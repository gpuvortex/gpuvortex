// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

export interface LoginResponse {
  token: string;
  username: string;
  role: 'admin';
  expiresAt: number;
}

export type InventoryLevel = 'verified' | 'unverified';

export interface GPUGroup {
  vendor: string;
  resourceName: string;
  nodeCount: number;
  totalGpus: number;
  allocatableGpus: number;
}

export interface NodeTaint {
  key: string;
  value?: string;
  effect: string;
}

export interface NodeInfo {
  name: string;
  ready: boolean;
  schedulable: boolean;
  gpuSku?: string;
  gpuCount: number;
  allocatableGpus: number;
  pressureConditions: string[];
  taints: NodeTaint[];
  staticTaints: NodeTaint[];
  conditionTaints: NodeTaint[];
  blockingTaints: NodeTaint[];
}

export interface ClusterNodeSummary {
  totalNodes: number;
  readyNodes: number;
  schedulableNodes: number;
  pressuredNodes: number;
  taintedNodes: number;
  gpuNodes: number;
  commonStaticTaints: NodeTaint[];
  runtimeClasses: string[];
  runtimeClassStatus?: InventoryLevel;
  warnings: string[];
}

export interface ClusterNodesResponse {
  clusterId: string;
  inventoryLevel: InventoryLevel;
  summary: ClusterNodeSummary;
  nodes: NodeInfo[];
  warnings: string[];
}

export interface PlacementPreflightRequest {
  replicas: number;
  tensorParallelSize: number;
  requireGpu: boolean;
  runtimeClassName?: string;
}

export interface PlacementPreflightResult {
  totalNodes: number;
  healthyNodes: number;
  schedulableGpuNodes: number;
  fitsNow: boolean | null;
  fitReason: string;
  aggregateCapacityFits: boolean | null;
  inventoryLevel: InventoryLevel;
  autoTolerations: NodeTaint[];
  resolvedRuntimeClass?: string;
  nodeDiagnostics: NodeInfo[];
  warnings: string[];
}

export interface ClusterRecord {
  id: string;
  name: string;
  description: string;
  kubeconfigSet: boolean;
  ready: boolean;
  k8sVersion?: string;
  inventoryLevel: InventoryLevel;
  gpus: GPUGroup[];
  nodeSummary?: ClusterNodeSummary;
  warnings?: string[];
  createdAt: string;
}

export interface DynamoPlatformStatus {
  installed: boolean;
  namespace: string;
  version: string;
  groveReady: boolean;
  kaiEnabled: boolean;
  message: string;
}

export interface RoleConfig {
  replicas: number;
  tensorParallelSize: number;
  pipelineParallelSize?: number;
  dataParallelSize?: number;
  expertParallelSize?: number;
  maxModelLen?: number;
  gpuMemoryUtilization?: number;
  engineArgs?: string[];
}

export interface DeploymentRoles {
  worker?: RoleConfig;
  prefill?: RoleConfig;
  decode?: RoleConfig;
}

export interface AutoscalingConfig {
  enabled: boolean;
  minReplicas?: number;
  maxReplicas?: number;
  targetMetric?: string;
  targetValue?: number;
}

export interface CapacityEstimateRequest {
  clusterId?: string;
  model: string;
  preset?: string;
  engine?: string;
  quantization?: string;
  modelParamsBillions?: number;
  gpuMemoryGiB?: number;
  gpuMemoryUtilization?: number;
  maxModelLen?: number;
  replicas?: number;
  tensorParallelSize?: number;
  roles?: DeploymentRoles;
}

export interface RoleCapacityEstimate {
  role: string;
  gpusPerReplica: number;
  totalGpus: number;
  modelWeightGiB: number;
  vramPerGpuGiB: number;
  usableGpuMemoryGiB: number;
  kvCacheGiB: number;
  valid: boolean;
  issues: string[];
  recommendations: string[];
}

export interface CapacityEstimateResponse {
  model: string;
  quantization: string;
  inferredParamsBillions: number;
  gpuMemoryGiB: number;
  totalGpusRequired: number;
  valid: boolean;
  roles: RoleCapacityEstimate[];
  recommendations: string[];
}

export interface DeploymentPlanResponse {
  planId: string;
  planDigest: string;
  clusterId: string;
  namespace: string;
  expiresAt: string;
  capacity: CapacityEstimateResponse;
  preflight?: PlacementPreflightResult;
  manifest: string;
  warnings?: string[];
}

export interface DeploymentMutationPayload {
  name: string;
  clusterId?: string;
  model: string;
  preset: string;
  engine: string;
  replicas: number;
  tensorParallelSize: number;
  roles?: DeploymentRoles;
  autoscaling?: AutoscalingConfig;
  modelCacheVolumeId?: string;
  quantization?: string;
  evaluationMode?: boolean;
  planId?: string;
  expectedDigest?: string;
  runtimeClassName?: string;
}

export interface DeploymentRecord {
  id: string;
  name: string;
  clusterId: string;
  namespace: string;
  model: string;
  preset: 'dynamo-agg' | 'dynamo-kv-router' | 'dynamo-disagg';
  engine: 'vllm' | 'sglang' | 'trtllm';
  replicas: number;
  tensorParallelSize: number;
  roles?: DeploymentRoles;
  autoscaling?: AutoscalingConfig;
  planId?: string;
  modelCacheVolumeId?: string;
  status: string;
  endpointUrl: string;
  manifest: string;
  createdAt: string;
}

export interface VolumeRecord {
  id: string;
  clusterId: string;
  name: string;
  kind: 'local-disk' | 'nfs' | 'pvc';
  namespace: string;
  capacity: string;
  path: string;
  createdAt: string;
}

export interface ModelCacheRecord {
  id: string;
  clusterId: string;
  volumeId: string;
  repoId: string;
  revision: string;
  status: string;
  createdAt: string;
}

export interface TelemetryOverview {
  clusters: number;
  totalGpus: number;
  deployments: number;
  storageVolumes: number;
  cachedModels: number;
  stackComponents: Array<{ name: string; status: string; source: string }>;
}

const TOKEN_KEY = 'gpuvortex_admin_token';

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers);
  headers.set('Content-Type', 'application/json');
  if (token) headers.set('Authorization', `Bearer ${token}`);

  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { message?: string };
      if (data.message) message = data.message;
    } catch {
      // keep status fallback
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export const api = {
  login: (username: string, password: string) =>
    request<LoginResponse>('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  session: () => request<{ username: string; role: 'admin'; expiresAt: number }>('/api/v1/auth/session'),
  listClusters: () => request<{ items: ClusterRecord[] }>('/api/v1/clusters'),
  createCluster: (payload: { name: string; description: string; kubeconfig: string }) =>
    request<ClusterRecord>('/api/v1/clusters', { method: 'POST', body: JSON.stringify(payload) }),
  deleteCluster: (id: string) =>
    request<{ deleted: string }>(`/api/v1/clusters/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  clusterDynamo: (id: string) =>
    request<DynamoPlatformStatus>(`/api/v1/clusters/${encodeURIComponent(id)}/dynamo`),
  getClusterNodes: (id: string) =>
    request<ClusterNodesResponse>(`/api/v1/clusters/${encodeURIComponent(id)}/nodes`),
  probeClusterPlacement: (id: string, payload: PlacementPreflightRequest) =>
    request<PlacementPreflightResult>(`/api/v1/clusters/${encodeURIComponent(id)}/placement-probe`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  estimateCapacity: (payload: CapacityEstimateRequest) =>
    request<CapacityEstimateResponse>('/api/v1/capacity/estimate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listDeployments: () => request<{ items: DeploymentRecord[] }>('/api/v1/deployments'),
  previewDeployment: (payload: DeploymentMutationPayload) =>
    request<{
      namespace: string;
      endpointUrl: string;
      manifest: string;
      resolvedRuntimeClass?: string;
      autoTolerations?: NodeTaint[];
      preflight?: PlacementPreflightResult;
    }>('/api/v1/deployments/preview', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  createDeploymentPlan: (payload: DeploymentMutationPayload & { clusterId: string }) =>
    request<DeploymentPlanResponse>('/api/v1/deployments/plan', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  createDeployment: (payload: DeploymentMutationPayload & { clusterId: string }) =>
    request<
      DeploymentRecord & {
        warnings?: string[];
        preflight?: PlacementPreflightResult;
        capacity?: CapacityEstimateResponse;
      }
    >('/api/v1/deployments', { method: 'POST', body: JSON.stringify(payload) }),
  deleteDeployment: (id: string) =>
    request<{ deleted: string }>(`/api/v1/deployments/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listVolumes: () => request<{ items: VolumeRecord[] }>('/api/v1/storage/volumes'),
  createVolume: (payload: {
    clusterId: string;
    name: string;
    kind: string;
    namespace: string;
    capacity: string;
    path: string;
  }) => request<VolumeRecord>('/api/v1/storage/volumes', { method: 'POST', body: JSON.stringify(payload) }),
  deleteVolume: (id: string) =>
    request<{ deleted: string }>(`/api/v1/storage/volumes/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listModels: () => request<{ items: ModelCacheRecord[] }>('/api/v1/storage/models'),
  createModel: (payload: { clusterId: string; volumeId: string; repoId: string; revision: string }) =>
    request<ModelCacheRecord>('/api/v1/storage/models', { method: 'POST', body: JSON.stringify(payload) }),
  telemetryOverview: () => request<TelemetryOverview>('/api/v1/telemetry/overview'),
};

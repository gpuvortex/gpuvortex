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

export interface ReusablePVCInfo {
  name: string;
  capacity: string;
  storageClass?: string;
  phase: string;
  accessModes: string[];
}

export interface StorageReuseProbe {
  namespace: string;
  namespaceExists: boolean;
  accessLevel: InventoryLevel;
  hfTokenSecretPresent: boolean | null;
  hfTokenSecretName: string;
  pvcs: ReusablePVCInfo[];
  warnings: string[];
}

export interface MonitoringProbeStatus {
  stackComponents: StackComponent[];
  prometheus?: PrometheusStatus;
  warnings?: string[];
}

export interface SetupHint {
  component: string;
  severity: 'required' | 'recommended' | 'info' | string;
  title: string;
  summary: string;
  command: string;
  docsUrl?: string;
}

export interface ClusterProbeRequest {
  kubeconfig: string;
  storageNamespace?: string;
  prometheusUrl?: string;
}

export interface ClusterProbeResponse {
  ready: boolean;
  k8sVersion?: string;
  gpus: GPUGroup[];
  nodeSummary: ClusterNodeSummary;
  inventoryLevel: InventoryLevel;
  dynamo: DynamoPlatformStatus;
  storageReuse: StorageReuseProbe;
  monitoring: MonitoringProbeStatus;
  setupHints: SetupHint[];
  warnings: string[];
}

export interface AdoptVolumeSpec {
  name: string;
  kind?: 'local-disk' | 'nfs' | 'pvc' | string;
  capacity?: string;
  storageClass?: string;
  path?: string;
  namespace?: string;
}

export interface CreateClusterRequest {
  name: string;
  description: string;
  kubeconfig: string;
  adoptVolumes?: AdoptVolumeSpec[];
  scanAdoptedVolumes?: boolean;
}

export interface AdoptedVolumeScanSummary {
  volumeId: string;
  volumeName: string;
  scannedAt?: string;
  artifactsFound: number;
  updatedEntries: number;
  healedCount: number;
  staleCount: number;
  warning?: string;
}

export interface CreateClusterResponse extends ClusterRecord {
  adoptedVolumeIds?: string[];
  adoptedVolumes?: VolumeRecord[];
  scanResults?: AdoptedVolumeScanSummary[];
  scanWarnings?: string[];
}

export interface RoleConfig {
  replicas: number;
  tensorParallelSize: number;
  pipelineParallelSize?: number;
  dataParallelSize?: number;
  expertParallelSize?: number;
  dpAttention?: boolean;
  wideEpBackend?: '' | 'deepep' | 'nccl';
  wideEpNumSlots?: number;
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
  gpuSku?: string;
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
  gpuSku?: string;
  totalGpusRequired: number;
  valid: boolean;
  roles: RoleCapacityEstimate[];
  recommendations: string[];
  warnings?: string[];
}

export interface DeploymentPlanResponse {
  planId: string;
  planDigest: string;
  clusterId: string;
  namespace: string;
  name?: string;
  status?: string;
  estimateRunId?: string;
  selectedCandidateId?: string;
  createdAt?: string;
  expiresAt: string;
  capacity: CapacityEstimateResponse;
  preflight?: PlacementPreflightResult;
  manifest: string;
  warnings?: string[];
}

export type SavedPlanStatus =
  | 'planned'
  | 'deploying'
  | 'succeeded'
  | 'failed'
  | 'deleting'
  | 'delete_failed'
  | 'deleted'
  | 'expired'
  | string;

export interface DeploymentPlanSummary {
  id: string;
  name?: string;
  clusterId: string;
  digest: string;
  status: SavedPlanStatus;
  storedStatus?: string;
  deploymentId?: string;
  deploymentStatus?: string;
  isTerminal: boolean;
  estimateRunId?: string;
  selectedCandidateId?: string;
  model?: string;
  preset?: EstimatePreset | string;
  engine?: EstimateEngine | string;
  createdAt: string;
  expiresAt: string;
  updatedAt?: string;
}

export interface DeploymentPlanDetail extends DeploymentPlanSummary {
  requestJson: string;
  manifest?: string;
  preflightJson: string;
  capacityJson: string;
  workloadJson?: string;
  candidatesJson?: string;
  request?: DeploymentMutationPayload;
  preflight?: PlacementPreflightResult;
  capacity?: CapacityEstimateResponse;
  workload?: Record<string, unknown>;
  candidates?: EstimateRecommendationCandidate[];
}

export interface ListDeploymentPlansParams {
  clusterId?: string;
  limit?: number;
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
  gpuSku?: string;
  gpuMemoryGiB?: number;
  modelParamsBillions?: number;
  evaluationMode?: boolean;
  planId?: string;
  expectedDigest?: string;
  runtimeClassName?: string;
  estimateRunId?: string;
  workload?: Record<string, unknown>;
  candidates?: EstimateRecommendationCandidate[];
  selectedCandidateId?: string;
}

export interface DeploymentRecord {
  id: string;
  name: string;
  clusterId: string;
  namespace: string;
  model: string;
  preset: 'dynamo-agg' | 'dynamo-kv-router' | 'dynamo-disagg' | 'dynamo-wide-ep';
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
  status?: string;
  lastScanAt?: string;
  createdAt: string;
}

export interface ModelCacheRecord {
  id: string;
  clusterId: string;
  volumeId: string;
  repoId: string;
  revision: string;
  status: string;
  jobName?: string;
  sizeBytes?: number;
  failureDetail?: string;
  scannedNodes?: string[];
  updatedAt?: string;
  createdAt: string;
}

export interface DeleteModelCacheResponse {
  deleted: boolean;
  id: string;
  sharedSourcePreserved: boolean;
  jobName: string;
}

export interface VolumeScanArtifact {
  repoId: string;
  revision: string;
  targetSubpath: string;
  sizeBytes: number;
  present: boolean;
  nodes: string[];
}

export interface VolumeScanResponse {
  volume: VolumeRecord;
  scannedAt: string;
  scannedNodes: string[];
  artifacts: VolumeScanArtifact[];
  updatedEntries: number;
  healedCount: number;
  staleCount: number;
  items: ModelCacheRecord[];
}

export interface DeleteDeploymentResponse {
  deleted: boolean;
  id: string;
  status: 'deleted' | 'deleting' | string;
  message?: string;
}

export interface NamespaceClaim {
  namespace: string;
  leaseName: string;
  holderIdentity: string;
  clusterId: string;
  deploymentId: string;
  state: string;
  leaseDurationSeconds: number;
  renewedAt: string;
  resourceVersion?: string;
}

export interface OrphanNamespace {
  clusterId: string;
  clusterName: string;
  namespace: string;
  poolManaged: boolean;
  phase: string;
  reason: string;
  activeLease?: NamespaceClaim;
  protected: boolean;
}

export interface OrphanListResponse {
  items: OrphanNamespace[];
  warnings?: string[];
}

export interface OrphanCleanResult {
  namespace: string;
  action: 'deleted' | 'would_delete' | 'skipped' | string;
  reason: string;
}

export interface CleanOrphansResponse {
  clusterId: string;
  dryRun: boolean;
  deleted: string[];
  skipped: string[];
  results: OrphanCleanResult[];
}

export interface StackComponent {
  name: string;
  status: string;
  source: string;
  detected?: boolean;
  namespace?: string;
  serviceName?: string;
  endpoint?: string;
  detail?: string;
}

export interface NodeGPUMetrics {
  clusterId: string;
  clusterName: string;
  nodeName: string;
  matchedLabel?: string;
  gpuUtilizationPct?: number;
  memoryUsedMiB?: number;
  memoryFreeMiB?: number;
}

export interface PrometheusStatus {
  configured: boolean;
  reachable: boolean;
  status: string;
  endpoint?: string;
  detail?: string;
  nodeMetrics?: NodeGPUMetrics[];
}

export interface TelemetryOverview {
  clusters: number;
  totalGpus: number;
  deployments: number;
  storageVolumes: number;
  cachedModels: number;
  stackComponents: StackComponent[];
  prometheus?: PrometheusStatus;
  warnings?: string[];
}

export interface ComponentRuntimeConfig {
  name: string;
  type: string;
  replicas: number;
  engineArgs: string[];
  maxModelLen?: number;
  gpuMemoryUtilization?: number;
  env: Record<string, string>;
  protectedEnvKeys: string[];
}

export interface RuntimeConfigResponse {
  deploymentId: string;
  name: string;
  namespace: string;
  engine: string;
  preset: string;
  source: 'live' | 'stored' | string;
  components: Record<string, ComponentRuntimeConfig>;
  routerEnv: Record<string, string>;
  protectedEnvKeys: string[];
  manifest: string;
  warnings?: string[];
}

export interface ComponentRuntimePatch {
  replicas?: number;
  engineArgs?: string[];
  env?: Record<string, string>;
  unsetEnv?: string[];
  maxModelLen?: number;
  gpuMemoryUtilization?: number;
}

export interface RuntimeConfigPatchRequest {
  dryRun: boolean;
  components?: Record<string, ComponentRuntimePatch>;
  routerEnv?: Record<string, string>;
}

export interface RuntimeConfigPatchResponse {
  dryRun: boolean;
  applied: boolean;
  changed: boolean;
  diff: string;
  changedFields: string[];
  beforeManifest?: string;
  afterManifest?: string;
  manifest?: string;
  protectedEnvKeys: string[];
  warnings?: string[];
}

export interface ContainerDiagnostic {
  name: string;
  ready: boolean;
  state: 'running' | 'waiting' | 'terminated' | string;
  reason?: string;
  message?: string;
  exitCode?: number;
  restartCount: number;
}

export interface PodCondition {
  type: string;
  status: string;
  reason?: string;
  message?: string;
}

export interface PodDiagnostic {
  name: string;
  namespace: string;
  role: string;
  phase: string;
  ready: boolean;
  restartCount: number;
  nodeName?: string;
  containers: ContainerDiagnostic[];
  conditions: PodCondition[];
  createdAt: string;
}

export interface ClusterEvent {
  type: string;
  reason: string;
  message: string;
  involvedKind: string;
  involvedName: string;
  count: number;
  firstSeen: string;
  lastSeen: string;
}

export interface DiagnosticHighlight {
  category: 'scheduling' | 'volume_mount' | 'resource_claim' | 'crash_backoff' | 'image_pull' | 'warning' | string;
  severity: 'error' | 'warning' | string;
  source: string;
  reason: string;
  subject: string;
  message: string;
  count: number;
  untrustedText: boolean;
}

export interface DeploymentDiagnoseResponse {
  deploymentId: string;
  name: string;
  namespace: string;
  status: {
    name: string;
    namespace: string;
    phase: string;
    ready: boolean;
    message: string;
  };
  healthyPods: number;
  totalPods: number;
  warningEvents: number;
  pods: PodDiagnostic[];
  events: ClusterEvent[];
  highlights: DiagnosticHighlight[];
  warnings?: string[];
  untrustedText: boolean;
  truncated: boolean;
}

export interface PodLogResponse {
  podName: string;
  container: string;
  content: string;
  bytes: number;
  truncated: boolean;
  untrustedText: boolean;
}

export type EstimatePreset = 'dynamo-agg' | 'dynamo-kv-router' | 'dynamo-disagg' | 'dynamo-wide-ep';
export type EstimateEngine = 'vllm' | 'sglang' | 'trtllm';
export type EstimateQuantization = 'fp32' | 'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4';
export type EstimateObjective = 'find_configuration' | 'find_capacity';
export type EstimateStrategy = 'pareto' | 'min_gpus' | 'throughput_per_gpu' | 'e2e_latency' | 'throughput';
export type EstimateRunKind = 'support' | 'replay' | 'recommend';
export type EstimateRunStatus = 'succeeded' | 'failed' | 'canceled';

export interface EstimateStatusResponse {
  mode: string;
  provider: string;
  available: boolean;
  runtimeProfile: string;
  maxConcurrency: number;
  timeoutSeconds: number;
  detail: string;
}

export interface EstimateOffloadConfig {
  enabled: boolean;
  cpuKvCacheGiB?: number;
  kvCacheBytesPerToken?: number;
  prefixCachingEnabled: boolean;
}

export interface EstimateWorkloadConfig {
  inputTokens: number;
  outputTokens: number;
  targetConcurrency?: number;
  targetRequestRate?: number;
  cachedPrefixTokens?: number;
  randomRangeRatio?: number;
  seed?: number;
}

export interface EstimateSLAConfig {
  ttftTargetMs?: number;
  tpotTargetMs?: number;
  itlTargetMs?: number;
  e2eTargetMs?: number;
}

export interface EstimateSupportRequest {
  clusterId?: string;
  model: string;
  gpuSku?: string;
  engine?: string;
  engineVersion?: string;
  quantization?: string;
  preset?: string;
}

export interface EstimateSupportResponse {
  runId?: string;
  supported: boolean;
  reason?: string;
  supportedEngines: string[];
  supportedTopologies: string[];
  gpuSku: string;
  engineVersion?: string;
  runtimeProfile: string;
}

export interface EstimateRequestAccounting {
  completedRequests: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  cachedInputTokens: number;
  offloadedTokens: number;
  simulatedWindowSec: number;
}

export interface EstimatePredictedMetrics {
  ttftMs: number;
  tpotMs: number;
  itlMs: number;
  e2eMs: number;
  throughputTokensPerSec: number;
  requestRateRps: number;
  prefixCacheReusedRatio: number;
  requestAccounting: EstimateRequestAccounting;
}

export interface EstimateReplayRequest {
  clusterId?: string;
  model: string;
  gpuSku?: string;
  gpuMemoryGiB?: number;
  modelParamsBillions?: number;
  preset?: EstimatePreset;
  engine?: EstimateEngine;
  engineVersion?: string;
  quantization?: EstimateQuantization;
  replicas?: number;
  tensorParallelSize?: number;
  roles?: DeploymentRoles;
  workload: EstimateWorkloadConfig;
  offload?: EstimateOffloadConfig;
}

export interface EstimateReplayResponse {
  runId?: string;
  runtimeProfile: string;
  model: string;
  gpuSku: string;
  preset: EstimatePreset;
  roles: DeploymentRoles;
  totalGpus: number;
  engine: EstimateEngine;
  engineVersion: string;
  quantization: EstimateQuantization;
  workload: EstimateWorkloadConfig;
  offload?: EstimateOffloadConfig;
  ttftMs: number;
  tpotMs: number;
  itlMs: number;
  e2eMs: number;
  throughputTokensPerSec: number;
  requestRateRps: number;
  prefixCacheReusedRatio: number;
  requestAccounting: EstimateRequestAccounting;
  warnings: string[];
}

export interface EstimateIntBounds {
  min?: number;
  max?: number;
}

export interface EstimateRoleSearchBounds {
  replicas?: EstimateIntBounds;
  tensorParallelSize?: EstimateIntBounds;
  pipelineParallelSize?: EstimateIntBounds;
  dataParallelSize?: EstimateIntBounds;
  expertParallelSize?: EstimateIntBounds;
}

export interface EstimateSearchSpaceConfig {
  presets?: EstimatePreset[];
  engines?: EstimateEngine[];
  quantizations?: EstimateQuantization[];
  maxTotalGpus?: number;
  gpusPerNode?: number;
  worker?: EstimateRoleSearchBounds;
  prefill?: EstimateRoleSearchBounds;
  decode?: EstimateRoleSearchBounds;
}

export interface EstimateRecommendRequest {
  clusterId?: string;
  model: string;
  gpuSku?: string;
  gpuMemoryGiB?: number;
  modelParamsBillions?: number;
  objective?: EstimateObjective;
  strategy?: EstimateStrategy;
  preset?: EstimatePreset;
  engine?: EstimateEngine;
  engineVersion?: string;
  quantization?: EstimateQuantization;
  workload: EstimateWorkloadConfig;
  sla?: EstimateSLAConfig;
  offload?: EstimateOffloadConfig;
  searchSpace?: EstimateSearchSpaceConfig;
  maxCandidates?: number;
  jointSearch?: boolean;
  validateAdaptations?: boolean;
}

export interface EstimateFeasibleCapacity {
  maxConcurrency: number;
  maxRequestRateRps: number;
  maxThroughputTokensPerSec: number;
  limitingMetric: string;
}

export interface EstimateRecommendationCandidate {
  rank: number;
  preset: EstimatePreset;
  engine: EstimateEngine;
  engineVersion: string;
  quantization: EstimateQuantization;
  roles: DeploymentRoles;
  totalGpus: number;
  predictedMetrics: EstimatePredictedMetrics;
  slaMet: boolean;
  feasibleCapacity: EstimateFeasibleCapacity;
  offload?: EstimateOffloadConfig;
  score?: number;
  scoreSource?: string;
  establishedOptimizations?: string[];
  selectionReason?: string;
  alternativeReason?: string;
  capacityAdapted?: boolean;
  notes?: string[];
}

export interface EstimateExcludedCandidateSummary {
  preset: string;
  engine: string;
  totalGpus: number;
  reason: string;
}

export interface EstimateRecommendResponse {
  runId?: string;
  runtimeProfile: string;
  model: string;
  gpuSku: string;
  objective: EstimateObjective;
  strategy: EstimateStrategy;
  candidates: EstimateRecommendationCandidate[];
  excludedCandidates?: EstimateExcludedCandidateSummary[];
  defaultsApplied?: string[];
  warnings: string[];
}

export interface EstimateRunRecord {
  id: string;
  kind: EstimateRunKind | string;
  clusterId?: string;
  model: string;
  requestJson: string;
  resultJson: string;
  status: EstimateRunStatus | string;
  runtimeProfile: string;
  engineVersion?: string;
  errorDetail?: string;
  createdAt: string;
}

export interface EstimateListRunsParams {
  kind?: EstimateRunKind | '';
  clusterId?: string;
  limit?: number;
}

export interface EstimateDeployPrefill {
  id: string;
  sourceKind: 'replay' | 'recommend' | 'catalog';
  runId?: string;
  clusterId?: string;
  model: string;
  preset: EstimatePreset;
  engine: EstimateEngine;
  quantization?: 'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4';
  gpuSku?: string;
  roles: DeploymentRoles;
  workload?: EstimateWorkloadConfig;
  sla?: EstimateSLAConfig;
  offload?: EstimateOffloadConfig;
  predictedMetrics?: EstimatePredictedMetrics;
  totalGpus?: number;
  score?: number;
  establishedOptimizations?: string[];
  candidates?: EstimateRecommendationCandidate[];
  selectedCandidateId?: string;
  summary?: string;
}

export type CatalogModalityInput = 'text' | 'image' | 'audio' | 'video';
export type CatalogModalityOutput = 'text' | 'image' | 'audio' | 'video' | 'embedding' | 'score';

export interface CustomModelCatalogEntry {
  id: string;
  name: string;
  repoId: string;
  publisher: string;
  task: string;
  dtype: string;
  weightGiB: number;
  contextLength: number;
  maxOutputTokens: number;
  parametersB: number;
  inputTypes: CatalogModalityInput[];
  outputTypes: CatalogModalityOutput[];
  defaultEngine?: EstimateEngine | '';
  defaultPreset?: EstimatePreset | '';
  createdAt: string;
  updatedAt: string;
}

export interface UpsertModelCatalogPayload {
  name: string;
  repoId: string;
  publisher: string;
  task: string;
  dtype: string;
  weightGiB: number;
  contextLength: number;
  maxOutputTokens: number;
  parametersB: number;
  inputTypes: CatalogModalityInput[];
  outputTypes: CatalogModalityOutput[];
  defaultEngine?: EstimateEngine | '';
  defaultPreset?: EstimatePreset | '';
}

export interface CatalogModelPrefill {
  id: string;
  name: string;
  repoId: string;
  dtype?: string;
  parametersB?: number;
  defaultEngine?: EstimateEngine | '';
  defaultPreset?: EstimatePreset | '';
}

export type SimulationStatus = 'pending' | 'starting' | 'running' | 'succeeded' | 'failed' | 'stopped' | string;

export interface TraceDataset {
  id: string;
  name: string;
  description: string;
  category: string;
  inputTokensMean: number;
  inputTokensStdDev: number;
  inputTokensMin: number;
  inputTokensMax: number;
  outputTokensMean: number;
  outputTokensStdDev: number;
  outputTokensMin: number;
  outputTokensMax: number;
  defaultConcurrency: number;
  defaultRequestCount: number;
  prefixShareRatio: number;
  streamingRecommended: boolean;
}

export interface SimulationConfig {
  deploymentId: string;
  traceId: string;
  concurrency: number;
  requestCount: number;
  inputTokens: number;
  outputTokens: number;
  streaming: boolean;
  targetUrl?: string;
  startupTimeoutSeconds?: number;
}

export interface ClientMetrics {
  ttftAvgMs: number;
  ttftP95Ms: number;
  ttftP99Ms: number;
  tpotAvgMs: number;
  tpotP95Ms: number;
  tpotP99Ms: number;
  e2eAvgMs: number;
  e2eP95Ms: number;
  e2eP99Ms: number;
  outputThroughputTokSec: number;
  requestRateRps: number;
  completedRequests: number;
  failedRequests: number;
  errorRate: number;
}

export interface SimulationRun {
  id: string;
  deploymentId: string;
  clusterId: string;
  namespace: string;
  status: SimulationStatus;
  config: SimulationConfig;
  clientMetrics?: ClientMetrics;
  artifacts: string[];
  failureDetail?: string;
  runnerPodName?: string;
  startedAt?: string;
  finishedAt?: string;
  createdAt: string;
}

export interface CreateSimulationRequest {
  deploymentId: string;
  traceId: string;
  concurrency?: number;
  requestCount?: number;
  inputTokens?: number;
  outputTokens?: number;
  streaming?: boolean;
  targetUrl?: string;
  startupTimeoutSeconds?: number;
}

export interface MetricPoint {
  timestamp: string;
  value: number;
}

export interface ServingMetrics {
  queueDepth: number;
  runningRequests: number;
  waitingRequests: number;
  kvCacheUsageRatio: number;
  prefixCacheHitRatio: number;
  throughputTokSec: number;
}

export interface HardwareMetrics {
  gpuUtilizationPct: number;
  gpuMemoryUsedMiB: number;
  gpuMemoryTotalMiB: number;
  gpuPowerWatts: number;
  gpuTemperatureC: number;
}

export interface RoleTelemetry {
  role: string;
  serving: ServingMetrics;
  hardware: HardwareMetrics;
  series: Record<string, MetricPoint[]>;
}

export interface GraphOverviewTelemetry {
  scope: string;
  clientMetrics?: ClientMetrics;
  totalGpus: number;
  aggregateThroughputTokSec: number;
  nonAdditiveNote: string;
}

export interface NodeGPUAllocation {
  nodeName: string;
  gpuSku?: string;
  exactAccelerators: number | null;
  acceleratorDisplay: string;
  draClaims?: string[];
  podNames: string[];
}

export interface RoleHardwareAllocation {
  role: string;
  podCount: number;
  exactAccelerators: number | null;
  acceleratorDisplay: string;
  draStatus: 'verified' | 'unverified' | 'none' | string;
  nodes: NodeGPUAllocation[];
  warnings?: string[];
}

export interface SimulationTelemetryResponse {
  simulationId: string;
  deploymentId: string;
  status: SimulationStatus;
  windowStart: string;
  windowEnd: string;
  clockSkewSeconds: number;
  clockSkewWarning?: string;
  graphScope: GraphOverviewTelemetry;
  roles: Record<string, RoleTelemetry>;
  hardwareAllocation: RoleHardwareAllocation[];
  warnings?: string[];
}

export interface LatencyBreakdown {
  queueMs: number | null;
  prefillMs: number | null;
  decodeMs: number | null;
  kvTransferMs: number | null;
  totalMs: number | null;
  queueShare: number;
  prefillShare: number;
  decodeShare: number;
  kvTransferShare: number;
  estimated: boolean;
  note?: string;
}

export type BottleneckCategory =
  | 'kv_transfer_saturation'
  | 'queue_contention'
  | 'prefill_bound'
  | 'decode_bound'
  | 'pod_skew'
  | 'memory_pressure'
  | 'thermal_throttle'
  | 'clock_skew'
  | string;

export interface BottleneckFinding {
  rank: number;
  category: BottleneckCategory;
  severity: 'critical' | 'warning' | 'info' | string;
  scope: string;
  summary: string;
  evidence: string[];
  recommendation: string;
}

export interface ForensicsReport {
  simulationId: string;
  deploymentId: string;
  generatedAt: string;
  scope: string;
  latencyBreakdown: LatencyBreakdown;
  podSkewRatio: number | null;
  kvTransferSaturated: boolean;
  primaryBottleneck?: BottleneckFinding;
  findings: BottleneckFinding[];
  warnings?: string[];
}

export interface SLOTargets {
  avgTtftMs?: number;
  p95TtftMs?: number;
  p99TtftMs?: number;
  avgTpotMs?: number;
  p95TpotMs?: number;
  p99TpotMs?: number;
  avgE2eMs?: number;
  p95E2eMs?: number;
  p99E2eMs?: number;
}

export interface SLOCheckResult {
  metric: string;
  thresholdMs: number;
  actualMs: number | null;
  met: boolean | null;
  utilization: number | null;
  marginMs: number | null;
}

export interface RunSLOEvaluation {
  simulationId: string;
  sloConfigured: boolean;
  allMet: boolean | null;
  checks: SLOCheckResult[];
  missingMetrics?: string[];
}

export interface SimulationSummary {
  simulationId: string;
  deploymentId: string;
  deploymentName?: string;
  clusterId: string;
  model?: string;
  preset?: string;
  engine?: string;
  traceId?: string;
  status: SimulationStatus;
  load: number;
  concurrency: number;
  inputTokens: number;
  outputTokens: number;
  totalGpus: number;
  clientMetrics?: ClientMetrics;
}

export interface ViolationPoint {
  simulationId: string;
  load: number;
  violatedMetrics: string[];
}

export interface OperatingPoints {
  sloConfigured: boolean;
  sloMetLoad?: number;
  sloBoundaryLocated: boolean;
  sloUtilization?: number;
  sloGoodputRps?: number;
  sloViolationPoint?: ViolationPoint;
  sloNeverMet: boolean;
  recommendedDynamoPreset: string;
  recommendationReason: string;
}

export interface MetricDelta {
  absolute: number;
  percent: number | null;
}

export interface RunDeltaVsBaseline {
  baselineId: string;
  isBaseline: boolean;
  ttftAvgMs?: MetricDelta;
  ttftP95Ms?: MetricDelta;
  ttftP99Ms?: MetricDelta;
  tpotAvgMs?: MetricDelta;
  tpotP95Ms?: MetricDelta;
  tpotP99Ms?: MetricDelta;
  e2eAvgMs?: MetricDelta;
  e2eP95Ms?: MetricDelta;
  e2eP99Ms?: MetricDelta;
  outputThroughputTokSec?: MetricDelta;
  requestRateRps?: MetricDelta;
  goodputRps?: MetricDelta;
}

export interface GraphScopeMetadata {
  scope: string;
  nonAdditiveNote: string;
  totalGpus: number;
}

export interface ComparedRun {
  summary: SimulationSummary;
  clientMetrics?: ClientMetrics;
  goodputRps?: number;
  graphScope: GraphScopeMetadata;
  slo: RunSLOEvaluation;
  deltaVsBaseline?: RunDeltaVsBaseline;
}

export interface CompareRequest {
  simulationIds: string[];
  baselineId?: string;
  sloTargets?: SLOTargets;
}

export interface CompareResponse {
  scope: string;
  baselineId: string;
  runs: ComparedRun[];
  operatingPoints: OperatingPoints;
  warnings?: string[];
}

export interface SimulationReportDownload {
  blob: Blob;
  filename: string;
  contentType: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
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
    let code: string | undefined;
    try {
      const data = (await res.json()) as { code?: string; message?: string };
      if (data.message) message = data.message;
      if (data.code) code = data.code;
    } catch {
      // keep status fallback
    }
    throw new ApiError(message, res.status, code);
  }
  return (await res.json()) as T;
}

const SLO_TARGET_KEYS: Array<keyof SLOTargets> = [
  'avgTtftMs',
  'p95TtftMs',
  'p99TtftMs',
  'avgTpotMs',
  'p95TpotMs',
  'p99TpotMs',
  'avgE2eMs',
  'p95E2eMs',
  'p99E2eMs',
];

function extractContentDispositionFilename(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const quoted = /filename="([^"]+)"/i.exec(header);
  if (quoted && quoted[1]) return quoted[1];
  const bare = /filename=([^;\s]+)/i.exec(header);
  if (bare && bare[1]) return bare[1];
  return fallback;
}

export const api = {
  login: (username: string, password: string) =>
    request<LoginResponse>('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  session: () => request<{ username: string; role: 'admin'; expiresAt: number }>('/api/v1/auth/session'),
  listClusters: () => request<{ items: ClusterRecord[] }>('/api/v1/clusters'),
  probeCluster: (payload: ClusterProbeRequest, signal?: AbortSignal) =>
    request<ClusterProbeResponse>('/api/v1/clusters/probe', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),
  createCluster: (payload: CreateClusterRequest) =>
    request<CreateClusterResponse>('/api/v1/clusters', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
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
  getEstimateStatus: () => request<EstimateStatusResponse>('/api/v1/estimate/status'),
  checkEstimateSupport: (payload: EstimateSupportRequest) =>
    request<EstimateSupportResponse>('/api/v1/estimate/support', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runEstimateReplay: (payload: EstimateReplayRequest) =>
    request<EstimateReplayResponse>('/api/v1/estimate/replay', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runEstimateRecommend: (payload: EstimateRecommendRequest) =>
    request<EstimateRecommendResponse>('/api/v1/estimate/recommend', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listEstimateRuns: (params: EstimateListRunsParams = {}) => {
    const query = new URLSearchParams();
    if (params.kind) query.set('kind', params.kind);
    if (params.clusterId) query.set('clusterId', params.clusterId);
    if (params.limit !== undefined && params.limit > 0) query.set('limit', String(params.limit));
    const qs = query.toString();
    return request<{ items: EstimateRunRecord[] }>(`/api/v1/estimate/runs${qs ? `?${qs}` : ''}`);
  },
  getEstimateRun: (id: string) =>
    request<EstimateRunRecord>(`/api/v1/estimate/runs/${encodeURIComponent(id)}`),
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
  listDeploymentPlans: (params: ListDeploymentPlansParams = {}) => {
    const query = new URLSearchParams();
    if (params.clusterId) query.set('clusterId', params.clusterId);
    if (params.limit !== undefined && params.limit > 0) query.set('limit', String(params.limit));
    const qs = query.toString();
    return request<{ items: DeploymentPlanSummary[] }>(`/api/v1/deployments/plans${qs ? `?${qs}` : ''}`);
  },
  getDeploymentPlan: (id: string) =>
    request<DeploymentPlanDetail>(`/api/v1/deployments/plans/${encodeURIComponent(id)}`),
  createDeployment: (payload: DeploymentMutationPayload & { clusterId: string }) =>
    request<
      DeploymentRecord & {
        warnings?: string[];
        preflight?: PlacementPreflightResult;
        capacity?: CapacityEstimateResponse;
      }
    >('/api/v1/deployments', { method: 'POST', body: JSON.stringify(payload) }),
  deleteDeployment: (id: string) =>
    request<DeleteDeploymentResponse>(`/api/v1/deployments/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listOrphanNamespaces: (clusterId?: string) => {
    const qs = clusterId ? `?clusterId=${encodeURIComponent(clusterId)}` : '';
    return request<OrphanListResponse>(`/api/v1/deployments/orphans${qs}`);
  },
  cleanOrphanNamespaces: (payload: { clusterId: string; namespaces?: string[]; dryRun?: boolean }) =>
    request<CleanOrphansResponse>('/api/v1/deployments/orphans/clean', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getDeploymentRuntimeConfig: (id: string) =>
    request<RuntimeConfigResponse>(`/api/v1/deployments/${encodeURIComponent(id)}/runtime-config`),
  patchDeploymentRuntimeConfig: (id: string, payload: RuntimeConfigPatchRequest) =>
    request<RuntimeConfigPatchResponse>(`/api/v1/deployments/${encodeURIComponent(id)}/runtime-config`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  diagnoseDeployment: (id: string) =>
    request<DeploymentDiagnoseResponse>(`/api/v1/deployments/${encodeURIComponent(id)}/diagnose`),
  getDeploymentLogs: (
    id: string,
    params: { pod?: string; container?: string; tailLines?: number; limitBytes?: number } = {},
  ) => {
    const query = new URLSearchParams();
    if (params.pod) query.set('pod', params.pod);
    if (params.container) query.set('container', params.container);
    if (params.tailLines) query.set('tailLines', String(params.tailLines));
    if (params.limitBytes) query.set('limitBytes', String(params.limitBytes));
    const qs = query.toString();
    return request<PodLogResponse>(`/api/v1/deployments/${encodeURIComponent(id)}/logs${qs ? `?${qs}` : ''}`);
  },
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
  scanStorageVolume: (id: string) =>
    request<VolumeScanResponse>(`/api/v1/storage/volumes/${encodeURIComponent(id)}/scan`, { method: 'POST' }),
  listModels: () => request<{ items: ModelCacheRecord[] }>('/api/v1/storage/models'),
  createModel: (payload: { clusterId: string; volumeId: string; repoId: string; revision: string }) =>
    request<ModelCacheRecord>('/api/v1/storage/models', { method: 'POST', body: JSON.stringify(payload) }),
  deleteModelCache: (id: string) =>
    request<DeleteModelCacheResponse>(`/api/v1/storage/models/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listCatalogModels: () => request<{ items: CustomModelCatalogEntry[] }>('/api/v1/catalog/models'),
  createCatalogModel: (payload: UpsertModelCatalogPayload) =>
    request<CustomModelCatalogEntry>('/api/v1/catalog/models', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateCatalogModel: (id: string, payload: UpsertModelCatalogPayload) =>
    request<CustomModelCatalogEntry>(`/api/v1/catalog/models/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  deleteCatalogModel: (id: string) =>
    request<{ deleted: string }>(`/api/v1/catalog/models/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  telemetryOverview: () => request<TelemetryOverview>('/api/v1/telemetry/overview'),
  listTraces: () => request<{ items: TraceDataset[] }>('/api/v1/traces'),
  listSimulations: (deploymentId?: string) => {
    const qs = deploymentId ? `?deploymentId=${encodeURIComponent(deploymentId)}` : '';
    return request<{ items: SimulationRun[] }>(`/api/v1/simulations${qs}`);
  },
  createSimulation: (payload: CreateSimulationRequest) =>
    request<SimulationRun>('/api/v1/simulations', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getSimulation: (id: string) =>
    request<SimulationRun>(`/api/v1/simulations/${encodeURIComponent(id)}`),
  stopSimulation: (id: string) =>
    request<SimulationRun>(`/api/v1/simulations/${encodeURIComponent(id)}/stop`, {
      method: 'POST',
    }),
  deleteSimulation: (id: string) =>
    request<{ deleted: string }>(`/api/v1/simulations/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  getSimulationTelemetryLive: (id: string, params: { windowSeconds?: number; stepSeconds?: number } = {}) => {
    const query = new URLSearchParams();
    if (params.windowSeconds) query.set('windowSeconds', String(params.windowSeconds));
    if (params.stepSeconds) query.set('stepSeconds', String(params.stepSeconds));
    const qs = query.toString();
    return request<SimulationTelemetryResponse>(
      `/api/v1/simulations/${encodeURIComponent(id)}/telemetry/live${qs ? `?${qs}` : ''}`,
    );
  },
  getSimulationTelemetryPost: (id: string, params: { stepSeconds?: number } = {}) => {
    const query = new URLSearchParams();
    if (params.stepSeconds) query.set('stepSeconds', String(params.stepSeconds));
    const qs = query.toString();
    return request<SimulationTelemetryResponse>(
      `/api/v1/simulations/${encodeURIComponent(id)}/telemetry/post${qs ? `?${qs}` : ''}`,
    );
  },
  getSimulationForensics: (id: string) =>
    request<ForensicsReport>(`/api/v1/simulations/${encodeURIComponent(id)}/forensics`),
  downloadSimulationReportHtml: async (id: string, sloTargets?: SLOTargets): Promise<SimulationReportDownload> => {
    const query = new URLSearchParams();
    query.set('download', '1');
    if (sloTargets) {
      for (const key of SLO_TARGET_KEYS) {
        const val = sloTargets[key];
        if (typeof val === 'number' && Number.isFinite(val) && val > 0) {
          query.set(key, String(val));
        }
      }
    }
    const token = getToken();
    const headers = new Headers({ Accept: 'text/html' });
    if (token) headers.set('Authorization', `Bearer ${token}`);

    const res = await fetch(`/api/v1/simulations/${encodeURIComponent(id)}/report.html?${query.toString()}`, {
      method: 'GET',
      headers,
    });
    if (!res.ok) {
      let message = `Request failed (${res.status})`;
      let code: string | undefined;
      try {
        const data = (await res.json()) as { code?: string; message?: string };
        if (data.message) message = data.message;
        if (data.code) code = data.code;
      } catch {
        // keep status fallback
      }
      throw new ApiError(message, res.status, code);
    }
    const fallback = `gpuvortex-simulation-${id}.html`;
    const filename = extractContentDispositionFilename(res.headers.get('Content-Disposition'), fallback);
    const contentType = res.headers.get('Content-Type') || 'text/html';
    const blob = await res.blob();
    return { blob, filename, contentType };
  },
  compareEvaluations: (payload: CompareRequest) =>
    request<CompareResponse>('/api/v1/evaluations/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  Activity,
  AlertCircle,
  ClipboardCheck,
  Database,
  Minus,
  Rocket,
  Scale,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  TriangleAlert,
} from 'lucide-react';
import {
  api,
  type AutoscalingConfig,
  type CapacityEstimateResponse,
  type CatalogModelPrefill,
  type CleanOrphansResponse,
  type ClusterRecord,
  type DeploymentPlanDetail,
  type DeploymentPlanResponse,
  type DeploymentRecord,
  type DeploymentRoles,
  type EstimateDeployPrefill,
  type EstimatePreset,
  type EstimateRecommendationCandidate,
  type OrphanNamespace,
  type RoleConfig,
  type VolumeRecord,
} from '../../api/client';
import {
  formatWorkloadSummary,
  normalizeSharedWorkload,
  sharedWorkloadToPlanObject,
  type ReestimatePrefill,
  type SharedWorkloadProfile,
  type SimulationWorkloadPrefill,
} from '../../lib/simulationWorkloadDefaults';
import {
  Badge,
  Button,
  EmptyState,
  FieldLabel,
  FormError,
  Panel,
  SelectInput,
  StatusBadge,
  TextInput,
} from '../../ui';
import { ModelPickerModal } from '../catalog/ModelPickerModal';
import { getCandidateId } from './CandidateComparisonCards';
import { DiagnosticsDrawer } from './DiagnosticsDrawer';
import { OptimizationBreakdown } from './OptimizationBreakdown';
import { RuntimeConfigDrawer } from './RuntimeConfigDrawer';
import { SavedPlansPanel } from './SavedPlansPanel';
import {
  buildEstimateOriginFromCandidate,
  buildEstimateOriginFromPrefill,
  evaluateEstimateOriginDrift,
  transitionTopologyPreset,
  type EstimateOrigin,
} from './estimateOrigin';

const DEFAULT_ROLE: RoleConfig = {
  replicas: 1,
  tensorParallelSize: 1,
  pipelineParallelSize: 1,
  dataParallelSize: 1,
  expertParallelSize: 0,
  maxModelLen: 8192,
  gpuMemoryUtilization: 0.9,
};

function sanitizeRoleInput(role: RoleConfig): RoleConfig {
  const out: RoleConfig = {
    replicas: Math.max(1, Math.floor(role.replicas || 1)),
    tensorParallelSize: Math.max(1, Math.floor(role.tensorParallelSize || 1)),
    pipelineParallelSize: Math.max(1, Math.floor(role.pipelineParallelSize || 1)),
    dataParallelSize: Math.max(1, Math.floor(role.dataParallelSize || 1)),
    expertParallelSize: Math.max(0, Math.floor(role.expertParallelSize || 0)),
    maxModelLen: Math.max(0, Math.floor(role.maxModelLen || 0)),
    gpuMemoryUtilization:
      role.gpuMemoryUtilization && role.gpuMemoryUtilization > 0 ? role.gpuMemoryUtilization : 0.9,
  };
  if (role.dpAttention) {
    out.dpAttention = true;
  }
  if (role.wideEpBackend === 'deepep' || role.wideEpBackend === 'nccl') {
    out.wideEpBackend = role.wideEpBackend;
  }
  if (role.wideEpNumSlots && role.wideEpNumSlots > 0) {
    out.wideEpNumSlots = Math.floor(role.wideEpNumSlots);
  }
  return out;
}

function formatRoleSummary(dep: DeploymentRecord): string {
  if (dep.preset === 'dynamo-disagg' && dep.roles?.prefill && dep.roles?.decode) {
    const p = dep.roles.prefill;
    const d = dep.roles.decode;
    return `Prefill: ${p.replicas}xTP${p.tensorParallelSize} · Decode: ${d.replicas}xTP${d.tensorParallelSize}`;
  }
  if (dep.preset === 'dynamo-wide-ep' && dep.roles?.worker) {
    const w = dep.roles.worker;
    const dp = w.dataParallelSize || 1;
    const ep = w.expertParallelSize || w.tensorParallelSize * dp;
    const extras = [
      w.dpAttention ? 'DP-Attn' : '',
      w.wideEpBackend || '',
      w.wideEpNumSlots && w.wideEpNumSlots > 0 ? `slots=${w.wideEpNumSlots}` : '',
    ].filter(Boolean);
    return `replicas=${w.replicas}, TP=${w.tensorParallelSize}, DP=${dp}, EP=${ep}${extras.length ? ` · ${extras.join(' · ')}` : ''}`;
  }
  return `replicas=${dep.replicas}, TP=${dep.tensorParallelSize}`;
}

function RoleConfigFields({
  prefix,
  title,
  role,
  onChange,
}: {
  prefix: 'prefill' | 'decode';
  title: string;
  role: RoleConfig;
  onChange: (next: RoleConfig) => void;
}) {
  return (
    <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">{title}</span>
        <span className="text-xs font-mono tabular-nums text-theme-muted">
          {Math.max(1, role.replicas) *
            Math.max(1, role.tensorParallelSize) *
            Math.max(1, role.pipelineParallelSize || 1) *
            Math.max(1, role.dataParallelSize || 1)}{' '}
          GPUs total
        </span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div>
          <FieldLabel htmlFor={`dep-${prefix}-replicas`}>Replicas</FieldLabel>
          <TextInput
            id={`dep-${prefix}-replicas`}
            type="number"
            min={1}
            value={role.replicas}
            onChange={(e) => onChange({ ...role, replicas: Number(e.target.value) })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`dep-${prefix}-tp`}>TP</FieldLabel>
          <TextInput
            id={`dep-${prefix}-tp`}
            type="number"
            min={1}
            value={role.tensorParallelSize}
            onChange={(e) => onChange({ ...role, tensorParallelSize: Number(e.target.value) })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`dep-${prefix}-pp`}>PP</FieldLabel>
          <TextInput
            id={`dep-${prefix}-pp`}
            type="number"
            min={1}
            value={role.pipelineParallelSize ?? 1}
            onChange={(e) => onChange({ ...role, pipelineParallelSize: Number(e.target.value) })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`dep-${prefix}-dp`}>DP</FieldLabel>
          <TextInput
            id={`dep-${prefix}-dp`}
            type="number"
            min={1}
            value={role.dataParallelSize ?? 1}
            onChange={(e) => onChange({ ...role, dataParallelSize: Number(e.target.value) })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`dep-${prefix}-ep`}>EP</FieldLabel>
          <TextInput
            id={`dep-${prefix}-ep`}
            type="number"
            min={0}
            value={role.expertParallelSize ?? 0}
            onChange={(e) => onChange({ ...role, expertParallelSize: Number(e.target.value) })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`dep-${prefix}-max-len`}>Max Model Len</FieldLabel>
          <TextInput
            id={`dep-${prefix}-max-len`}
            type="number"
            min={256}
            step={256}
            value={role.maxModelLen ?? 8192}
            onChange={(e) => onChange({ ...role, maxModelLen: Number(e.target.value) })}
          />
        </div>
        <div className="col-span-2">
          <FieldLabel htmlFor={`dep-${prefix}-gpu-util`}>GPU Memory Util</FieldLabel>
          <TextInput
            id={`dep-${prefix}-gpu-util`}
            type="number"
            min={0.1}
            max={1}
            step={0.05}
            value={role.gpuMemoryUtilization ?? 0.9}
            onChange={(e) => onChange({ ...role, gpuMemoryUtilization: Number(e.target.value) })}
          />
        </div>
      </div>
    </div>
  );
}

interface WorkerParallelismState {
  pipelineParallelSize: number;
  dataParallelSize: number;
  expertParallelSize: number;
}

const DEFAULT_WORKER_PARALLELISM: WorkerParallelismState = {
  pipelineParallelSize: 1,
  dataParallelSize: 1,
  expertParallelSize: 0,
};

function deriveDeploymentName(model: string): string {
  const leaf = model.split('/').pop() || model;
  const normalized = leaf
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40);
  return normalized || 'dynamo-model';
}

function computeDeployFormKey(params: {
  clusterId: string;
  name: string;
  model: string;
  preset: EstimatePreset;
  engine: 'vllm' | 'sglang' | 'trtllm';
  quantization: 'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4';
  replicas: number;
  tp: number;
  roles?: DeploymentRoles;
  modelCacheVolumeId: string;
  autoscaling?: AutoscalingConfig;
}): string {
  return JSON.stringify(params);
}

function extractManifestNamespace(manifest?: string): string {
  if (!manifest) return '';
  try {
    const parsed = JSON.parse(manifest) as { metadata?: { namespace?: string } };
    return parsed?.metadata?.namespace || '';
  } catch {
    return '';
  }
}

export interface DeploymentsViewProps {
  prefill?: EstimateDeployPrefill | null;
  onPrefillConsumed?: () => void;
  onReestimate?: (prefill: ReestimatePrefill) => void;
  onApplyWorkloadToSimulation?: (prefill: SimulationWorkloadPrefill) => void;
}

export function DeploymentsView({
  prefill,
  onPrefillConsumed,
  onReestimate,
  onApplyWorkloadToSimulation,
}: DeploymentsViewProps = {}) {
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);
  const [deployments, setDeployments] = useState<DeploymentRecord[]>([]);
  const [deploymentsLoaded, setDeploymentsLoaded] = useState(false);
  const [volumes, setVolumes] = useState<VolumeRecord[]>([]);
  const [clusterId, setClusterId] = useState('');
  const [name, setName] = useState('qwen3-8b');
  const [model, setModel] = useState('Qwen/Qwen3-8B');
  const [preset, setPreset] = useState<'dynamo-agg' | 'dynamo-kv-router' | 'dynamo-disagg' | 'dynamo-wide-ep'>('dynamo-agg');
  const [engine, setEngine] = useState<'vllm' | 'sglang' | 'trtllm'>('vllm');
  const [quantization, setQuantization] = useState<'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4'>('bf16');
  const [replicas, setReplicas] = useState(1);
  const [tp, setTp] = useState(1);
  const [workerParallelism, setWorkerParallelism] = useState<WorkerParallelismState>({ ...DEFAULT_WORKER_PARALLELISM });
  const [dpAttention, setDpAttention] = useState(false);
  const [wideEpBackend, setWideEpBackend] = useState<'' | 'deepep' | 'nccl'>('');
  const [wideEpNumSlots, setWideEpNumSlots] = useState(0);
  const [prefillRole, setPrefillRole] = useState<RoleConfig>({ ...DEFAULT_ROLE });
  const [decodeRole, setDecodeRole] = useState<RoleConfig>({ ...DEFAULT_ROLE });
  const [appliedPrefillBanner, setAppliedPrefillBanner] = useState<{
    sourceKind: 'replay' | 'recommend' | 'catalog';
    runId?: string;
    model: string;
    preset: string;
    engine: string;
    summary?: string;
  } | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [estimateOrigin, setEstimateOrigin] = useState<EstimateOrigin | null>(null);
  const [inheritedWorkload, setInheritedWorkload] = useState<SharedWorkloadProfile | null>(null);
  const [planCandidates, setPlanCandidates] = useState<EstimateRecommendationCandidate[]>([]);
  const [selectedCandidateId, setSelectedCandidateId] = useState('');
  const [savedPlansRefreshSignal, setSavedPlansRefreshSignal] = useState(0);
  const [restoredPlanNotice, setRestoredPlanNotice] = useState('');
  const [modelCacheVolumeId, setModelCacheVolumeId] = useState('');
  const [autoscalingEnabled, setAutoscalingEnabled] = useState(false);
  const [autoscaleMin, setAutoscaleMin] = useState(1);
  const [autoscaleMax, setAutoscaleMax] = useState(4);
  const [capacity, setCapacity] = useState<CapacityEstimateResponse | null>(null);
  const [capacityError, setCapacityError] = useState('');
  const [estimating, setEstimating] = useState(false);
  const [plan, setPlan] = useState<DeploymentPlanResponse | null>(null);
  const [planFormKey, setPlanFormKey] = useState('');
  const [planning, setPlanning] = useState(false);
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [deploying, setDeploying] = useState(false);
  const [runtimeConfigDep, setRuntimeConfigDep] = useState<DeploymentRecord | null>(null);
  const [diagnosticsDep, setDiagnosticsDep] = useState<DeploymentRecord | null>(null);
  const [deleteBanner, setDeleteBanner] = useState('');
  const [orphans, setOrphans] = useState<OrphanNamespace[] | null>(null);
  const [orphanWarnings, setOrphanWarnings] = useState<string[]>([]);
  const [orphanCleanResult, setOrphanCleanResult] = useState<CleanOrphansResponse | null>(null);
  const [orphanError, setOrphanError] = useState('');
  const [scanningOrphans, setScanningOrphans] = useState(false);
  const [cleaningOrphans, setCleaningOrphans] = useState(false);
  const estimateSeqRef = useRef(0);

  const clusterVolumes = useMemo(
    () => volumes.filter((v) => v.clusterId === clusterId),
    [volumes, clusterId],
  );

  const hasCustomWorkerParallelism =
    workerParallelism.pipelineParallelSize > 1 ||
    workerParallelism.dataParallelSize > 1 ||
    workerParallelism.expertParallelSize > 0;

  const resolvedRoles = useMemo<DeploymentRoles | undefined>(() => {
    if (preset === 'dynamo-disagg') {
      return {
        prefill: sanitizeRoleInput(prefillRole),
        decode: sanitizeRoleInput(decodeRole),
      };
    }
    if (preset === 'dynamo-wide-ep') {
      return {
        worker: sanitizeRoleInput({
          ...DEFAULT_ROLE,
          replicas,
          tensorParallelSize: tp,
          pipelineParallelSize: workerParallelism.pipelineParallelSize,
          dataParallelSize: workerParallelism.dataParallelSize,
          expertParallelSize: workerParallelism.expertParallelSize,
          dpAttention,
          wideEpBackend,
          wideEpNumSlots,
        }),
      };
    }
    if (!hasCustomWorkerParallelism) return undefined;
    return {
      worker: sanitizeRoleInput({
        ...DEFAULT_ROLE,
        replicas,
        tensorParallelSize: tp,
        pipelineParallelSize: workerParallelism.pipelineParallelSize,
        dataParallelSize: workerParallelism.dataParallelSize,
        expertParallelSize: workerParallelism.expertParallelSize,
      }),
    };
  }, [preset, prefillRole, decodeRole, hasCustomWorkerParallelism, replicas, tp, workerParallelism, dpAttention, wideEpBackend, wideEpNumSlots]);

  const resolvedAutoscaling = useMemo<AutoscalingConfig | undefined>(() => {
    if (!autoscalingEnabled) return { enabled: false };
    return {
      enabled: true,
      minReplicas: Math.max(1, Math.floor(autoscaleMin || 1)),
      maxReplicas: Math.max(1, Math.floor(autoscaleMax || 1)),
    };
  }, [autoscalingEnabled, autoscaleMin, autoscaleMax]);

  const formKey = useMemo(
    () =>
      computeDeployFormKey({
        clusterId,
        name,
        model,
        preset,
        engine,
        quantization,
        replicas,
        tp,
        roles: resolvedRoles,
        modelCacheVolumeId,
        autoscaling: resolvedAutoscaling,
      }),
    [clusterId, name, model, preset, engine, quantization, replicas, tp, resolvedRoles, modelCacheVolumeId, resolvedAutoscaling],
  );

  const originDrift = useMemo(
    () =>
      evaluateEstimateOriginDrift(estimateOrigin, {
        model,
        preset,
        engine,
        quantization,
        replicas,
        tp,
        roles: resolvedRoles,
        prefillRole,
        decodeRole,
      }),
    [estimateOrigin, model, preset, engine, quantization, replicas, tp, resolvedRoles, prefillRole, decodeRole],
  );

  const activePlan = plan && planFormKey === formKey ? plan : null;

  const refresh = useCallback(async () => {
    const [clsRes, depRes, volRes] = await Promise.all([
      api.listClusters(),
      api.listDeployments(),
      api.listVolumes(),
    ]);
    setClusters(clsRes.items);
    setDeployments(depRes.items);
    setDeploymentsLoaded(true);
    setVolumes(volRes.items);
    if (!clusterId && clsRes.items.length > 0) setClusterId(clsRes.items[0].id);
  }, [clusterId]);

  useEffect(() => {
    refresh().catch((err: unknown) => setError(err instanceof Error ? err.message : 'Load failed'));
  }, [refresh]);

  const hasDeleting = useMemo(
    () => deployments.some((d) => d.status.trim().toLowerCase() === 'deleting'),
    [deployments],
  );

  useEffect(() => {
    if (!hasDeleting) return;
    const timer = window.setInterval(() => {
      refresh().catch(() => {
        // Keep polling gracefully while teardown continues in background.
      });
    }, 2000);
    return () => window.clearInterval(timer);
  }, [hasDeleting, refresh]);

  useEffect(() => {
    if (modelCacheVolumeId && !clusterVolumes.some((v) => v.id === modelCacheVolumeId)) {
      setModelCacheVolumeId('');
    }
  }, [clusterVolumes, modelCacheVolumeId]);

  useEffect(() => {
    if (plan && planFormKey !== formKey) {
      setPlan(null);
      setPlanFormKey('');
    }
  }, [plan, planFormKey, formKey]);

  useEffect(() => {
    const trimmedModel = model.trim();
    if (!trimmedModel) {
      setCapacity(null);
      setCapacityError('');
      return;
    }
    const seq = ++estimateSeqRef.current;
    const timer = window.setTimeout(() => {
      setEstimating(true);
      setCapacityError('');
      api
        .estimateCapacity({
          clusterId: clusterId || undefined,
          model: trimmedModel,
          preset,
          engine,
          quantization,
          replicas: Math.max(1, Math.floor(replicas || 1)),
          tensorParallelSize: Math.max(1, Math.floor(tp || 1)),
          roles: resolvedRoles,
        })
        .then((res) => {
          if (seq !== estimateSeqRef.current) return;
          setCapacity(res);
        })
        .catch((err: unknown) => {
          if (seq !== estimateSeqRef.current) return;
          setCapacity(null);
          setCapacityError(err instanceof Error ? err.message : 'Capacity estimate failed');
        })
        .finally(() => {
          if (seq === estimateSeqRef.current) setEstimating(false);
        });
    }, 180);

    return () => window.clearTimeout(timer);
  }, [clusterId, model, preset, engine, quantization, replicas, tp, resolvedRoles]);

  useEffect(() => {
    if (!prefill) return;
    setModel(prefill.model);
    setName(deriveDeploymentName(prefill.model));
    setPreset(prefill.preset);
    setEngine(prefill.engine);
    if (prefill.quantization) {
      setQuantization(prefill.quantization);
    }
    if (prefill.clusterId) {
      setClusterId(prefill.clusterId);
    }
    if (prefill.preset === 'dynamo-disagg') {
      const nextPrefill = sanitizeRoleInput({ ...DEFAULT_ROLE, ...prefill.roles.prefill });
      const nextDecode = sanitizeRoleInput({ ...DEFAULT_ROLE, ...prefill.roles.decode });
      setPrefillRole(nextPrefill);
      setDecodeRole(nextDecode);
      setReplicas(nextDecode.replicas);
      setTp(nextDecode.tensorParallelSize);
      setWorkerParallelism({ ...DEFAULT_WORKER_PARALLELISM });
      setDpAttention(false);
      setWideEpBackend('');
      setWideEpNumSlots(0);
    } else {
      const nextWorker = sanitizeRoleInput({ ...DEFAULT_ROLE, ...prefill.roles.worker });
      setReplicas(nextWorker.replicas);
      setTp(nextWorker.tensorParallelSize);
      setWorkerParallelism({
        pipelineParallelSize: nextWorker.pipelineParallelSize ?? 1,
        dataParallelSize: nextWorker.dataParallelSize ?? 1,
        expertParallelSize: nextWorker.expertParallelSize ?? 0,
      });
      if (prefill.preset === 'dynamo-wide-ep') {
        setDpAttention(Boolean(nextWorker.dpAttention));
        setWideEpBackend(nextWorker.wideEpBackend === 'deepep' || nextWorker.wideEpBackend === 'nccl' ? nextWorker.wideEpBackend : '');
        setWideEpNumSlots(nextWorker.wideEpNumSlots ?? 0);
      } else {
        setDpAttention(false);
        setWideEpBackend('');
        setWideEpNumSlots(0);
      }
    }
    setPlan(null);
    setPlanFormKey('');
    setPreview('');
    setError('');
    setRestoredPlanNotice('');
    setEstimateOrigin(buildEstimateOriginFromPrefill(prefill));
    setInheritedWorkload(
      prefill.workload || prefill.sla
        ? normalizeSharedWorkload(
            prefill.workload as unknown as Record<string, unknown> | undefined,
            prefill.sla,
          )
        : null,
    );
    setPlanCandidates(prefill.candidates ?? []);
    setSelectedCandidateId(prefill.selectedCandidateId ?? '');
    setAppliedPrefillBanner({
      sourceKind: prefill.sourceKind,
      runId: prefill.runId,
      model: prefill.model,
      preset: prefill.preset,
      engine: prefill.engine,
      summary: prefill.summary,
    });
    onPrefillConsumed?.();
  }, [prefill, onPrefillConsumed]);

  function handlePresetChange(nextPreset: EstimatePreset) {
    const next = transitionTopologyPreset(preset, nextPreset, {
      replicas,
      tp,
      prefillRole,
      decodeRole,
      defaultRole: DEFAULT_ROLE,
    });
    setPreset(nextPreset);
    setReplicas(next.replicas);
    setTp(next.tp);
    setPrefillRole(next.prefillRole);
    setDecodeRole(next.decodeRole);
  }

  function handleReestimateClick() {
    if (!onReestimate) return;
    const workload = inheritedWorkload ?? normalizeSharedWorkload(null);
    onReestimate({
      id: `reest-${Date.now()}`,
      targetTab: estimateOrigin?.sourceKind === 'recommend' && !originDrift.isStale ? 'recommend' : 'replay',
      clusterId: clusterId || undefined,
      model,
      preset,
      engine,
      quantization,
      gpuSku: estimateOrigin?.gpuSku,
      roles:
        preset === 'dynamo-disagg'
          ? {
              prefill: sanitizeRoleInput(prefillRole),
              decode: sanitizeRoleInput(decodeRole),
            }
          : resolvedRoles ?? {
              worker: sanitizeRoleInput({
                ...DEFAULT_ROLE,
                replicas,
                tensorParallelSize: tp,
              }),
            },
      workload,
      offload: estimateOrigin?.offload,
      sourceLabel: `Deployments workbench (${name || model})`,
      sourcePlanId: activePlan?.planId,
    });
  }

  function handleOpenWorkloadInEvaluations() {
    if (!onApplyWorkloadToSimulation || !inheritedWorkload) return;
    onApplyWorkloadToSimulation({
      id: `dep-sim-${Date.now()}`,
      sourceLabel: `Deploy Plan (${name || model})`,
      workload: inheritedWorkload,
    });
  }

  function handleResetDefaults() {
    setName('qwen3-8b');
    setModel('Qwen/Qwen3-8B');
    setPreset('dynamo-agg');
    setEngine('vllm');
    setQuantization('bf16');
    setReplicas(1);
    setTp(1);
    setWorkerParallelism({ ...DEFAULT_WORKER_PARALLELISM });
    setDpAttention(false);
    setWideEpBackend('');
    setWideEpNumSlots(0);
    setPrefillRole({ ...DEFAULT_ROLE });
    setDecodeRole({ ...DEFAULT_ROLE });
    setPlan(null);
    setPlanFormKey('');
    setPreview('');
    setError('');
    setRestoredPlanNotice('');
    setEstimateOrigin(null);
    setInheritedWorkload(null);
    setPlanCandidates([]);
    setSelectedCandidateId('');
    setAppliedPrefillBanner(null);
  }

  function buildPayload() {
    return {
      name,
      clusterId: clusterId || undefined,
      model,
      preset,
      engine,
      quantization,
      replicas: preset === 'dynamo-disagg' ? sanitizeRoleInput(decodeRole).replicas : replicas,
      tensorParallelSize: preset === 'dynamo-disagg' ? sanitizeRoleInput(decodeRole).tensorParallelSize : tp,
      roles: resolvedRoles,
      autoscaling: resolvedAutoscaling,
      modelCacheVolumeId: modelCacheVolumeId || undefined,
    };
  }

  function applySavedPlanToForm(detail: DeploymentPlanDetail, restoreActivePlan: boolean) {
    const req = detail.request;
    const nextClusterId = req?.clusterId || detail.clusterId || clusterId;
    const nextName = req?.name || detail.name || name;
    const nextModel = req?.model || detail.model || model;
    const rawPreset = (req?.preset || detail.preset || preset) as EstimatePreset;
    const nextPreset: EstimatePreset =
      rawPreset === 'dynamo-agg' ||
      rawPreset === 'dynamo-kv-router' ||
      rawPreset === 'dynamo-disagg' ||
      rawPreset === 'dynamo-wide-ep'
        ? rawPreset
        : 'dynamo-agg';
    const rawEngine = (req?.engine || detail.engine || engine) as 'vllm' | 'sglang' | 'trtllm';
    const nextEngine: 'vllm' | 'sglang' | 'trtllm' =
      rawEngine === 'sglang' || rawEngine === 'trtllm' ? rawEngine : 'vllm';
    const rawQuant = req?.quantization || quantization;
    const nextQuantization: 'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4' =
      rawQuant === 'fp16' || rawQuant === 'fp8' || rawQuant === 'int8' || rawQuant === 'int4'
        ? rawQuant
        : 'bf16';
    const nextVolumeId = req?.modelCacheVolumeId || '';

    let nextPrefillRole = { ...DEFAULT_ROLE };
    let nextDecodeRole = { ...DEFAULT_ROLE };
    let nextReplicas = Math.max(1, Math.floor(req?.replicas || 1));
    let nextTp = Math.max(1, Math.floor(req?.tensorParallelSize || 1));
    let nextWorkerParallelism: WorkerParallelismState = { ...DEFAULT_WORKER_PARALLELISM };
    let nextDpAttention = false;
    let nextWideEpBackend: '' | 'deepep' | 'nccl' = '';
    let nextWideEpNumSlots = 0;

    if (nextPreset === 'dynamo-disagg') {
      nextPrefillRole = sanitizeRoleInput({ ...DEFAULT_ROLE, ...req?.roles?.prefill });
      nextDecodeRole = sanitizeRoleInput({ ...DEFAULT_ROLE, ...req?.roles?.decode });
      nextReplicas = nextDecodeRole.replicas;
      nextTp = nextDecodeRole.tensorParallelSize;
    } else if (req?.roles?.worker) {
      const w = sanitizeRoleInput({ ...DEFAULT_ROLE, ...req.roles.worker });
      nextReplicas = w.replicas;
      nextTp = w.tensorParallelSize;
      nextWorkerParallelism = {
        pipelineParallelSize: w.pipelineParallelSize ?? 1,
        dataParallelSize: w.dataParallelSize ?? 1,
        expertParallelSize: w.expertParallelSize ?? 0,
      };
      if (nextPreset === 'dynamo-wide-ep') {
        nextDpAttention = Boolean(w.dpAttention);
        nextWideEpBackend = w.wideEpBackend === 'deepep' || w.wideEpBackend === 'nccl' ? w.wideEpBackend : '';
        nextWideEpNumSlots = w.wideEpNumSlots ?? 0;
      }
    }

    const nextAutoscalingEnabled = Boolean(req?.autoscaling?.enabled);
    const nextAutoscaleMin = Math.max(1, Math.floor(req?.autoscaling?.minReplicas || 1));
    const nextAutoscaleMax = Math.max(1, Math.floor(req?.autoscaling?.maxReplicas || 4));
    const nextAutoscaling: AutoscalingConfig = nextAutoscalingEnabled
      ? { enabled: true, minReplicas: nextAutoscaleMin, maxReplicas: nextAutoscaleMax }
      : { enabled: false };

    const hasCustomWorker =
      nextWorkerParallelism.pipelineParallelSize > 1 ||
      nextWorkerParallelism.dataParallelSize > 1 ||
      nextWorkerParallelism.expertParallelSize > 0;
    const nextRoles: DeploymentRoles | undefined =
      nextPreset === 'dynamo-disagg'
        ? { prefill: nextPrefillRole, decode: nextDecodeRole }
        : nextPreset === 'dynamo-wide-ep'
          ? {
              worker: sanitizeRoleInput({
                ...DEFAULT_ROLE,
                replicas: nextReplicas,
                tensorParallelSize: nextTp,
                pipelineParallelSize: nextWorkerParallelism.pipelineParallelSize,
                dataParallelSize: nextWorkerParallelism.dataParallelSize,
                expertParallelSize: nextWorkerParallelism.expertParallelSize,
                dpAttention: nextDpAttention,
                wideEpBackend: nextWideEpBackend,
                wideEpNumSlots: nextWideEpNumSlots,
              }),
            }
          : hasCustomWorker
            ? {
                worker: sanitizeRoleInput({
                  ...DEFAULT_ROLE,
                  replicas: nextReplicas,
                  tensorParallelSize: nextTp,
                  pipelineParallelSize: nextWorkerParallelism.pipelineParallelSize,
                  dataParallelSize: nextWorkerParallelism.dataParallelSize,
                  expertParallelSize: nextWorkerParallelism.expertParallelSize,
                }),
              }
            : undefined;

    setClusterId(nextClusterId);
    setName(nextName);
    setModel(nextModel);
    setPreset(nextPreset);
    setEngine(nextEngine);
    setQuantization(nextQuantization);
    setReplicas(nextReplicas);
    setTp(nextTp);
    setWorkerParallelism(nextWorkerParallelism);
    setDpAttention(nextDpAttention);
    setWideEpBackend(nextWideEpBackend);
    setWideEpNumSlots(nextWideEpNumSlots);
    setPrefillRole(nextPrefillRole);
    setDecodeRole(nextDecodeRole);
    setModelCacheVolumeId(nextVolumeId);
    setAutoscalingEnabled(nextAutoscalingEnabled);
    setAutoscaleMin(nextAutoscaleMin);
    setAutoscaleMax(nextAutoscaleMax);

    const hasWorkload = detail.workload && Object.keys(detail.workload).length > 0;
    setInheritedWorkload(hasWorkload ? normalizeSharedWorkload(detail.workload) : null);

    const candidates = Array.isArray(detail.candidates) ? detail.candidates : [];
    setPlanCandidates(candidates);
    setSelectedCandidateId(detail.selectedCandidateId || '');

    const matchedCandidate =
      candidates.find((c) => getCandidateId(c) === detail.selectedCandidateId) ?? candidates[0];
    if (matchedCandidate) {
      setEstimateOrigin(
        buildEstimateOriginFromCandidate(matchedCandidate, {
          model: nextModel,
          runId: detail.estimateRunId,
          selectedCandidateId: detail.selectedCandidateId || getCandidateId(matchedCandidate),
          gpuSku: req?.gpuSku,
        }),
      );
    } else {
      setEstimateOrigin(null);
    }

    const nextKey = computeDeployFormKey({
      clusterId: nextClusterId,
      name: nextName,
      model: nextModel,
      preset: nextPreset,
      engine: nextEngine,
      quantization: nextQuantization,
      replicas: nextReplicas,
      tp: nextTp,
      roles: nextRoles,
      modelCacheVolumeId: nextVolumeId,
      autoscaling: nextAutoscaling,
    });

    if (restoreActivePlan && detail.status.trim().toLowerCase() === 'planned' && detail.manifest) {
      const restoredPlan: DeploymentPlanResponse = {
        planId: detail.id,
        planDigest: detail.digest,
        clusterId: nextClusterId,
        namespace: extractManifestNamespace(detail.manifest),
        name: nextName,
        status: detail.status,
        estimateRunId: detail.estimateRunId,
        selectedCandidateId: detail.selectedCandidateId,
        createdAt: detail.createdAt,
        expiresAt: detail.expiresAt,
        capacity: detail.capacity ?? {
          model: nextModel,
          quantization: nextQuantization,
          inferredParamsBillions: 0,
          gpuMemoryGiB: 0,
          totalGpusRequired: 0,
          valid: true,
          roles: [],
          recommendations: [],
        },
        preflight: detail.preflight,
        manifest: detail.manifest,
      };
      setPlan(restoredPlan);
      setPlanFormKey(nextKey);
      if (detail.capacity) setCapacity(detail.capacity);
      setPreview(detail.manifest);
    } else {
      setPlan(null);
      setPlanFormKey('');
      setPreview(detail.manifest || '');
    }

    return {
      clusterId: nextClusterId,
      name: nextName,
      model: nextModel,
      preset: nextPreset,
      engine: nextEngine,
      quantization: nextQuantization,
      replicas: nextReplicas,
      tensorParallelSize: nextTp,
      roles: nextRoles,
      autoscaling: nextAutoscaling,
      modelCacheVolumeId: nextVolumeId || undefined,
      estimateRunId: detail.estimateRunId,
      workload: hasWorkload ? detail.workload : undefined,
      candidates: candidates.length > 0 ? candidates : undefined,
      selectedCandidateId: detail.selectedCandidateId || undefined,
    };
  }

  function handleRestoreSavedPlan(detail: DeploymentPlanDetail) {
    setError('');
    setAppliedPrefillBanner(null);
    applySavedPlanToForm(detail, true);
    setRestoredPlanNotice(
      `Restored saved plan ${detail.id} (${detail.status}).${
        detail.status.trim().toLowerCase() === 'expired'
          ? ' Generate a fresh plan before deploying.'
          : ''
      }`,
    );
  }

  async function handleReplanExpired(detail: DeploymentPlanDetail) {
    setError('');
    setAppliedPrefillBanner(null);
    const restored = applySavedPlanToForm(detail, false);
    if (!restored.clusterId) {
      setError('Select a target cluster before re-planning.');
      return;
    }
    setPlanning(true);
    try {
      const fresh = await api.createDeploymentPlan({
        ...restored,
        clusterId: restored.clusterId,
      });
      const nextKey = computeDeployFormKey({
        clusterId: restored.clusterId,
        name: restored.name,
        model: restored.model,
        preset: restored.preset,
        engine: restored.engine,
        quantization: restored.quantization,
        replicas: restored.replicas,
        tp: restored.tensorParallelSize,
        roles: restored.roles,
        modelCacheVolumeId: restored.modelCacheVolumeId || '',
        autoscaling: restored.autoscaling,
      });
      setPlan(fresh);
      setPlanFormKey(nextKey);
      setCapacity(fresh.capacity);
      setPreview(fresh.manifest);
      setSavedPlansRefreshSignal((s) => s + 1);
      setRestoredPlanNotice(`Re-planned expired snapshot ${detail.id} as fresh plan ${fresh.planId}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Re-plan failed');
    } finally {
      setPlanning(false);
    }
  }

  async function handlePreview() {
    setError('');
    try {
      const res = await api.previewDeployment(buildPayload());
      setPreview(res.manifest);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preview failed');
    }
  }

  async function handleGeneratePlan() {
    if (!clusterId) return;
    setError('');
    setPlanning(true);
    try {
      const res = await api.createDeploymentPlan({
        ...buildPayload(),
        clusterId,
        estimateRunId: estimateOrigin?.runId,
        workload: inheritedWorkload ? sharedWorkloadToPlanObject(inheritedWorkload) : undefined,
        candidates: planCandidates.length > 0 ? planCandidates : undefined,
        selectedCandidateId: selectedCandidateId || undefined,
      });
      setPlan(res);
      setPlanFormKey(formKey);
      setCapacity(res.capacity);
      setPreview(res.manifest);
      setSavedPlansRefreshSignal((s) => s + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Plan generation failed');
    } finally {
      setPlanning(false);
    }
  }

  async function handleCreate(event: FormEvent) {
    event.preventDefault();
    if (capacity !== null && !capacity.valid) return;
    setError('');
    setDeploying(true);
    try {
      await api.createDeployment({
        ...buildPayload(),
        clusterId,
        planId: activePlan?.planId,
        expectedDigest: activePlan?.planDigest,
      });
      setPlan(null);
      setPlanFormKey('');
      await refresh();
      setSavedPlansRefreshSignal((s) => s + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deploy failed');
    } finally {
      setDeploying(false);
    }
  }

  async function handleDelete(id: string) {
    setError('');
    setDeleteBanner('');
    try {
      const res = await api.deleteDeployment(id);
      if (res.status === 'deleting' || !res.deleted) {
        setDeleteBanner(res.message || `Deployment ${res.id} teardown continuing in background.`);
      }
      await refresh();
      setSavedPlansRefreshSignal((s) => s + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    }
  }

  async function handleInspectOrphans() {
    setOrphanError('');
    setOrphanCleanResult(null);
    setScanningOrphans(true);
    try {
      const res = await api.listOrphanNamespaces(clusterId || undefined);
      setOrphans(res.items);
      setOrphanWarnings(res.warnings ?? []);
    } catch (err) {
      setOrphanError(err instanceof Error ? err.message : 'Orphan scan failed');
    } finally {
      setScanningOrphans(false);
    }
  }

  async function handleCleanOrphans(dryRun: boolean) {
    if (!clusterId) {
      setOrphanError('Select a target cluster before cleaning orphan namespaces.');
      return;
    }
    setOrphanError('');
    setCleaningOrphans(true);
    try {
      const candidateNames = (orphans ?? [])
        .filter((o) => o.clusterId === clusterId)
        .map((o) => o.namespace);
      const res = await api.cleanOrphanNamespaces({
        clusterId,
        namespaces: candidateNames.length > 0 ? candidateNames : undefined,
        dryRun,
      });
      setOrphanCleanResult(res);
      if (!dryRun) {
        const refreshed = await api.listOrphanNamespaces(clusterId);
        setOrphans(refreshed.items);
        setOrphanWarnings(refreshed.warnings ?? []);
      }
    } catch (err) {
      setOrphanError(err instanceof Error ? err.message : 'Orphan cleanup failed');
    } finally {
      setCleaningOrphans(false);
    }
  }

  const capacityBlocked = capacity !== null && !capacity.valid;
  const capacityIssues = capacity ? capacity.roles.flatMap((r) => r.issues) : [];

  return (
    <div className="space-y-6">
      <Panel
        title="Deploy Dynamo Graph"
        subtitle="Render and launch DynamoGraphDeployment workloads into isolated gpuvortex-run-* namespaces."
      >
        <form onSubmit={handleCreate} className="space-y-4">
          {appliedPrefillBanner && (
            <div
              role="status"
              data-testid="deploy-estimate-prefill-banner"
              className="rounded-lg border border-accent/30 bg-accent-tint px-4 py-3 text-xs text-accent flex flex-wrap items-center justify-between gap-3"
            >
              <div className="space-y-0.5 min-w-0">
                <div className="font-semibold">
                  {appliedPrefillBanner.sourceKind === 'catalog'
                    ? 'Pre-filled from Model Catalog'
                    : `Pre-filled from AISimulate ${appliedPrefillBanner.sourceKind === 'recommend' ? 'recommendation' : 'replay'}`}
                  {appliedPrefillBanner.runId ? ` (${appliedPrefillBanner.runId})` : ''}
                </div>
                <div className="font-mono text-theme-text">
                  {appliedPrefillBanner.model} · {appliedPrefillBanner.preset} · {appliedPrefillBanner.engine}
                  {appliedPrefillBanner.summary ? ` · ${appliedPrefillBanner.summary}` : ''}
                </div>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <Button type="button" variant="secondary" size="xs" onClick={handleResetDefaults}>
                  Reset Defaults
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => setAppliedPrefillBanner(null)}
                >
                  Dismiss
                </Button>
              </div>
            </div>
          )}

          {restoredPlanNotice && (
            <div
              role="status"
              data-testid="deploy-restored-plan-banner"
              className="rounded-lg border border-accent/30 bg-accent-tint px-4 py-2.5 text-xs text-accent flex items-center justify-between gap-3"
            >
              <span>{restoredPlanNotice}</span>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                onClick={() => setRestoredPlanNotice('')}
              >
                Dismiss
              </Button>
            </div>
          )}

          {estimateOrigin && (
            <div
              data-testid={originDrift.isStale ? 'deploy-estimate-origin-stale' : 'deploy-estimate-origin-card'}
              className={
                originDrift.isStale
                  ? 'rounded-lg border border-warning/40 bg-warning-bg px-4 py-3 text-xs space-y-3'
                  : 'rounded-lg border border-theme-border bg-theme-bg px-4 py-3 text-xs space-y-3'
              }
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-theme-text">Estimate Origin</span>
                  <StatusBadge
                    status={originDrift.isStale ? 'stale' : 'ready'}
                    label={originDrift.isStale ? 'Stale — Re-estimate Required' : 'Aligned'}
                    size="xs"
                  />
                  {estimateOrigin.runId && (
                    <span className="font-mono text-theme-muted">{estimateOrigin.runId}</span>
                  )}
                  {!originDrift.isStale &&
                    typeof estimateOrigin.score === 'number' &&
                    Number.isFinite(estimateOrigin.score) && (
                      <Badge tone="info" size="xs" className="font-mono tabular-nums">
                        Score {estimateOrigin.score.toFixed(1)}
                      </Badge>
                    )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {onApplyWorkloadToSimulation && inheritedWorkload && (
                    <Button
                      type="button"
                      variant="secondary"
                      size="xs"
                      data-testid="deploy-open-evaluations-btn"
                      onClick={handleOpenWorkloadInEvaluations}
                    >
                      Open in Evaluations
                    </Button>
                  )}
                  {onReestimate && (
                    <Button
                      type="button"
                      variant={originDrift.isStale ? 'primary' : 'secondary'}
                      size="xs"
                      data-testid="deploy-reestimate-btn"
                      onClick={handleReestimateClick}
                    >
                      Re-estimate
                    </Button>
                  )}
                </div>
              </div>

              {originDrift.isStale ? (
                <div className="space-y-1 text-warning">
                  <div className="font-semibold">
                    Prior AISimulate predicted metrics are invalidated because topology drifted from estimate origin.
                  </div>
                  <div className="font-mono text-[11px]">{originDrift.reasons.join(' · ')}</div>
                </div>
              ) : (
                estimateOrigin.predictedMetrics && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono tabular-nums text-theme-text">
                    <div>
                      <span className="text-theme-muted">TTFT:</span>{' '}
                      {estimateOrigin.predictedMetrics.ttftMs.toFixed(1)} ms
                    </div>
                    <div>
                      <span className="text-theme-muted">TPOT:</span>{' '}
                      {estimateOrigin.predictedMetrics.tpotMs.toFixed(1)} ms
                    </div>
                    <div>
                      <span className="text-theme-muted">E2E:</span>{' '}
                      {estimateOrigin.predictedMetrics.e2eMs.toFixed(0)} ms
                    </div>
                    <div>
                      <span className="text-theme-muted">Throughput:</span>{' '}
                      {estimateOrigin.predictedMetrics.throughputTokensPerSec.toFixed(1)} tok/s
                    </div>
                  </div>
                )
              )}

              {inheritedWorkload && (
                <div
                  data-testid="deploy-inherited-workload"
                  className="text-[11px] font-mono text-theme-muted"
                >
                  Inherited workload: {formatWorkloadSummary(inheritedWorkload)}
                </div>
              )}

              <OptimizationBreakdown
                title="Optimizations"
                preset={preset}
                engine={engine}
                quantization={quantization}
                roles={resolvedRoles}
                offload={estimateOrigin.offload}
                establishedOptimizations={originDrift.isStale ? [] : estimateOrigin.establishedOptimizations}
                isValidated={!originDrift.isStale}
                compact
                showOffItems={false}
                testIdPrefix="deploy-opt"
              />
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-3">
            <div>
              <FieldLabel htmlFor="dep-cluster">Target Cluster</FieldLabel>
              <SelectInput
                id="dep-cluster"
                value={clusterId}
                onChange={(e) => setClusterId(e.target.value)}
                required
              >
                <option value="">Select cluster...</option>
                {clusters.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </SelectInput>
            </div>

            <div>
              <FieldLabel htmlFor="dep-name">Deployment Name</FieldLabel>
              <TextInput
                id="dep-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="qwen3-8b"
                required
              />
            </div>

            <div>
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <FieldLabel htmlFor="dep-model" className="mb-0">HuggingFace Model ID</FieldLabel>
                <button
                  type="button"
                  onClick={() => setPickerOpen(true)}
                  className="text-xs font-semibold text-accent hover:underline"
                >
                  Browse Catalog
                </button>
              </div>
              <TextInput
                id="dep-model"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="Qwen/Qwen3-8B"
                required
              />
            </div>

            <div>
              <FieldLabel htmlFor="dep-preset">Topology Preset</FieldLabel>
              <SelectInput
                id="dep-preset"
                value={preset}
                onChange={(e) => handlePresetChange(e.target.value as EstimatePreset)}
              >
                <option value="dynamo-agg">dynamo-agg (Aggregated)</option>
                <option value="dynamo-kv-router">dynamo-kv-router (KV-aware Routing)</option>
                <option value="dynamo-disagg">dynamo-disagg (Prefill / Decode Disaggregated)</option>
                <option value="dynamo-wide-ep">dynamo-wide-ep (Wide Expert Parallelism)</option>
              </SelectInput>
            </div>

            <div>
              <FieldLabel htmlFor="dep-engine">Inference Engine</FieldLabel>
              <SelectInput
                id="dep-engine"
                value={engine}
                onChange={(e) => setEngine(e.target.value as typeof engine)}
              >
                <option value="vllm">vLLM</option>
                <option value="sglang">SGLang</option>
                <option value="trtllm">TensorRT-LLM</option>
              </SelectInput>
            </div>

            <div>
              <FieldLabel htmlFor="dep-quantization">Quantization</FieldLabel>
              <SelectInput
                id="dep-quantization"
                value={quantization}
                onChange={(e) => setQuantization(e.target.value as typeof quantization)}
              >
                <option value="bf16">bf16 (2 B/param)</option>
                <option value="fp16">fp16 (2 B/param)</option>
                <option value="fp8">fp8 (1 B/param)</option>
                <option value="int8">int8 (1 B/param)</option>
                <option value="int4">int4 (0.5 B/param)</option>
              </SelectInput>
            </div>

            {preset !== 'dynamo-disagg' && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <FieldLabel htmlFor="dep-replicas">Replicas</FieldLabel>
                  <TextInput
                    id="dep-replicas"
                    type="number"
                    min={1}
                    value={replicas}
                    onChange={(e) => setReplicas(Number(e.target.value))}
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="dep-tp">Tensor Parallel</FieldLabel>
                  <TextInput
                    id="dep-tp"
                    type="number"
                    min={1}
                    value={tp}
                    onChange={(e) => setTp(Number(e.target.value))}
                  />
                </div>
              </div>
            )}

            <div>
              <FieldLabel htmlFor="dep-volume">Cached Model Volume</FieldLabel>
              <SelectInput
                id="dep-volume"
                value={modelCacheVolumeId}
                onChange={(e) => setModelCacheVolumeId(e.target.value)}
                disabled={!clusterId}
              >
                <option value="">None (pull from HuggingFace)</option>
                {clusterVolumes.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name} ({v.capacity} · {v.kind})
                  </option>
                ))}
              </SelectInput>
            </div>

            <div className="rounded-lg border border-theme-border bg-theme-bg px-3 py-2.5 flex flex-col justify-center gap-2">
              <label
                htmlFor="dep-autoscaling-enabled"
                className="flex items-center gap-2 text-xs font-semibold text-theme-text cursor-pointer"
              >
                <input
                  id="dep-autoscaling-enabled"
                  type="checkbox"
                  checked={autoscalingEnabled}
                  onChange={(e) => setAutoscalingEnabled(e.target.checked)}
                  className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)]"
                />
                <span>Enable automatic scaling</span>
              </label>
              {!autoscalingEnabled ? (
                <div>
                  <Badge tone="neutral" size="xs">
                    <Minus className="h-3 w-3" aria-hidden="true" />
                    <span>Autoscaling: Off</span>
                  </Badge>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <FieldLabel htmlFor="dep-autoscale-min">Min Replicas</FieldLabel>
                    <TextInput
                      id="dep-autoscale-min"
                      type="number"
                      min={1}
                      value={autoscaleMin}
                      onChange={(e) => setAutoscaleMin(Number(e.target.value))}
                    />
                  </div>
                  <div>
                    <FieldLabel htmlFor="dep-autoscale-max">Max Replicas</FieldLabel>
                    <TextInput
                      id="dep-autoscale-max"
                      type="number"
                      min={1}
                      value={autoscaleMax}
                      onChange={(e) => setAutoscaleMax(Number(e.target.value))}
                    />
                  </div>
                </div>
              )}
            </div>
          </div>

          {preset === 'dynamo-wide-ep' && (
            <div
              data-testid="wide-ep-options"
              className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                  Wide-EP Options (Explicit Opt-In)
                </span>
                <span className="text-xs font-mono tabular-nums text-theme-muted">
                  EP domain: TP {Math.max(1, tp)} × DP {Math.max(1, workerParallelism.dataParallelSize)} ={' '}
                  {Math.max(1, tp) * Math.max(1, workerParallelism.dataParallelSize)}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 items-end">
                <div>
                  <FieldLabel htmlFor="dep-wide-ep-dp">DP</FieldLabel>
                  <TextInput
                    id="dep-wide-ep-dp"
                    type="number"
                    min={1}
                    value={workerParallelism.dataParallelSize}
                    onChange={(e) =>
                      setWorkerParallelism((prev) => ({
                        ...prev,
                        dataParallelSize: Number(e.target.value),
                      }))
                    }
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="dep-wide-ep-ep">EP (0 = TP × DP)</FieldLabel>
                  <TextInput
                    id="dep-wide-ep-ep"
                    type="number"
                    min={0}
                    value={workerParallelism.expertParallelSize}
                    onChange={(e) =>
                      setWorkerParallelism((prev) => ({
                        ...prev,
                        expertParallelSize: Number(e.target.value),
                      }))
                    }
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="dep-wide-ep-backend">Wide-EP Backend</FieldLabel>
                  <SelectInput
                    id="dep-wide-ep-backend"
                    value={wideEpBackend}
                    onChange={(e) => setWideEpBackend(e.target.value as '' | 'deepep' | 'nccl')}
                  >
                    <option value="">Auto (engine default)</option>
                    <option value="deepep">deepep</option>
                    <option value="nccl">nccl</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="dep-wide-ep-num-slots">Expert Slots</FieldLabel>
                  <TextInput
                    id="dep-wide-ep-num-slots"
                    type="number"
                    min={0}
                    value={wideEpNumSlots}
                    onChange={(e) => setWideEpNumSlots(Number(e.target.value))}
                  />
                </div>
                <div className="flex items-center h-9">
                  <label
                    htmlFor="dep-wide-ep-dp-attention"
                    className="flex items-center gap-2 text-xs font-semibold text-theme-text cursor-pointer"
                  >
                    <input
                      id="dep-wide-ep-dp-attention"
                      type="checkbox"
                      checked={dpAttention}
                      onChange={(e) => setDpAttention(e.target.checked)}
                      className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)]"
                    />
                    <span>DP Attention</span>
                  </label>
                </div>
              </div>
            </div>
          )}

          {preset !== 'dynamo-disagg' && preset !== 'dynamo-wide-ep' && hasCustomWorkerParallelism && (
            <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-2">
              <div className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                Worker Parallelism Overrides
              </div>
              <div className="grid grid-cols-3 gap-3 max-w-md">
                <div>
                  <FieldLabel htmlFor="dep-worker-pp">PP</FieldLabel>
                  <TextInput
                    id="dep-worker-pp"
                    type="number"
                    min={1}
                    value={workerParallelism.pipelineParallelSize}
                    onChange={(e) =>
                      setWorkerParallelism((prev) => ({
                        ...prev,
                        pipelineParallelSize: Number(e.target.value),
                      }))
                    }
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="dep-worker-dp">DP</FieldLabel>
                  <TextInput
                    id="dep-worker-dp"
                    type="number"
                    min={1}
                    value={workerParallelism.dataParallelSize}
                    onChange={(e) =>
                      setWorkerParallelism((prev) => ({
                        ...prev,
                        dataParallelSize: Number(e.target.value),
                      }))
                    }
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="dep-worker-ep">EP</FieldLabel>
                  <TextInput
                    id="dep-worker-ep"
                    type="number"
                    min={0}
                    value={workerParallelism.expertParallelSize}
                    onChange={(e) =>
                      setWorkerParallelism((prev) => ({
                        ...prev,
                        expertParallelSize: Number(e.target.value),
                      }))
                    }
                  />
                </div>
              </div>
            </div>
          )}

          {preset === 'dynamo-disagg' && (
            <div className="grid gap-4 lg:grid-cols-2">
              <RoleConfigFields
                prefix="prefill"
                title="Prefill Role"
                role={prefillRole}
                onChange={setPrefillRole}
              />
              <RoleConfigFields
                prefix="decode"
                title="Decode Role"
                role={decodeRole}
                onChange={setDecodeRole}
              />
            </div>
          )}

          {(capacity || estimating || capacityError) && (
            <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-theme-text">Capacity &amp; VRAM Estimate</span>
                  {capacity ? (
                    <StatusBadge
                      status={capacity.valid ? 'ready' : 'failed'}
                      label={capacity.valid ? 'Capacity Valid' : 'Capacity Exceeded'}
                    />
                  ) : estimating ? (
                    <StatusBadge status="pending" label="Estimating" />
                  ) : null}
                </div>
                {capacity && (
                  <div className="text-xs font-mono tabular-nums text-theme-muted">
                    {capacity.totalGpusRequired} GPUs total · ~{capacity.inferredParamsBillions}B params ·{' '}
                    {capacity.gpuMemoryGiB} GiB/GPU · {capacity.quantization}
                  </div>
                )}
              </div>

              {capacityError && <FormError message={capacityError} />}

              {capacity && (
                <div className="grid gap-2 sm:grid-cols-2">
                  {capacity.roles.map((r) => (
                    <div
                      key={r.role}
                      className="rounded-lg border border-theme-border bg-theme-card px-3 py-2 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold uppercase text-theme-text">{r.role}</span>
                        <span className="font-mono tabular-nums text-theme-muted">
                          {r.totalGpus} GPU{r.totalGpus === 1 ? '' : 's'} ({r.gpusPerReplica}/replica)
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-2 font-mono tabular-nums text-theme-muted">
                        <span>Weights: {r.modelWeightGiB.toFixed(1)} GiB</span>
                        <span>VRAM/GPU: {r.vramPerGpuGiB.toFixed(1)} GiB</span>
                        <span>KV Cache: {r.kvCacheGiB.toFixed(1)} GiB</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {capacity && capacity.warnings && capacity.warnings.length > 0 && (
                <div
                  role="status"
                  data-testid="capacity-warnings"
                  className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1"
                >
                  {capacity.warnings.map((w) => (
                    <div key={w} className="flex items-start gap-1.5">
                      <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}

              {capacityBlocked && (
                <div
                  role="alert"
                  className="rounded-lg border border-danger/30 bg-danger-bg px-3 py-2 text-xs text-danger space-y-1"
                >
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>Insufficient VRAM for selected topology</span>
                  </div>
                  {capacityIssues.map((issue) => (
                    <div key={issue}>{issue}</div>
                  ))}
                  {capacity && capacity.recommendations.length > 0 && (
                    <div className="pt-1 text-theme-text">
                      Recommendations: {capacity.recommendations.join(' · ')}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {activePlan && (
            <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <ClipboardCheck className="h-4 w-4 text-accent" aria-hidden="true" />
                  <span className="text-xs font-semibold text-theme-text">Frozen Deployment Plan</span>
                  <span className="text-xs font-mono text-accent">{activePlan.planId}</span>
                  <span
                    className="text-xs font-mono text-theme-muted"
                    title={activePlan.planDigest}
                  >
                    {activePlan.planDigest.slice(0, 20)}...
                  </span>
                </div>
                {activePlan.preflight && (
                  <StatusBadge
                    status={
                      activePlan.preflight.fitsNow === null
                        ? 'unverified'
                        : activePlan.preflight.fitsNow
                          ? 'ready'
                          : 'failed'
                    }
                    label={
                      activePlan.preflight.fitsNow === null
                        ? 'Unverified'
                        : activePlan.preflight.fitsNow
                          ? 'Fits Now'
                          : 'Blocked'
                    }
                  />
                )}
              </div>
              {activePlan.preflight && (
                <div className="text-xs text-theme-muted">{activePlan.preflight.fitReason}</div>
              )}
              <div className="text-xs font-mono tabular-nums text-theme-muted">
                Expires: {new Date(activePlan.expiresAt).toLocaleString()}
              </div>
              {activePlan.warnings && activePlan.warnings.length > 0 && (
                <div className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1">
                  {activePlan.warnings.map((w) => (
                    <div key={w} className="flex items-start gap-1.5">
                      <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          <FormError message={error} />

          <div className="flex flex-wrap items-center gap-3">
            <Button
              type="submit"
              variant="primary"
              size="md"
              disabled={!clusterId || capacityBlocked}
              isLoading={deploying}
            >
              Deploy Dynamo Graph
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="md"
              onClick={handleGeneratePlan}
              disabled={!clusterId}
              isLoading={planning}
            >
              Generate Deployment Plan
            </Button>
            <Button type="button" variant="secondary" size="md" onClick={handlePreview}>
              Preview Manifest
            </Button>
          </div>

          {preview && (
            <pre className="rounded-lg border border-theme-border bg-theme-bg p-4 text-xs font-mono text-theme-text overflow-x-auto leading-relaxed">
              {preview}
            </pre>
          )}
        </form>
      </Panel>

      <Panel
        title="Active Deployments"
        subtitle={`${deployments.length} Dynamo workload${deployments.length === 1 ? '' : 's'} registered`}
        padding="none"
      >
        {deleteBanner && (
          <div
            role="status"
            className="mx-5 mt-4 rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning flex items-center gap-2"
          >
            <TriangleAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{deleteBanner}</span>
          </div>
        )}
        {deployments.length === 0 ? (
          <EmptyState
            icon={<Rocket className="h-5 w-5" />}
            title="No deployments running yet"
            description="Choose a target cluster and launch a DynamoGraphDeployment above."
          />
        ) : (
          <div className="divide-y divide-theme-border">
            {deployments.map((dep) => (
              <div
                key={dep.id}
                className="px-5 py-4 min-h-[52px] flex items-center justify-between gap-4 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-theme-text">{dep.name}</span>
                    <span className="text-xs font-mono text-theme-muted">{dep.namespace}</span>
                    <StatusBadge status={dep.status} />
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-theme-muted">
                    <span className="font-mono text-theme-text">{dep.model}</span>
                    <Badge tone="brand" size="xs">
                      {dep.preset}
                    </Badge>
                    <Badge tone="neutral" size="xs">
                      {dep.engine}
                    </Badge>
                    <span className="tabular-nums">{formatRoleSummary(dep)}</span>
                    {dep.autoscaling?.enabled && (
                      <Badge tone="info" size="xs">
                        <Scale className="h-3 w-3" aria-hidden="true" />
                        <span className="tabular-nums">
                          Autoscaling {dep.autoscaling.minReplicas}-{dep.autoscaling.maxReplicas}
                        </span>
                      </Badge>
                    )}
                    {dep.planId && (
                      <Badge tone="neutral" size="xs" className="font-mono">
                        <ClipboardCheck className="h-3 w-3" aria-hidden="true" />
                        <span>Plan: {dep.planId}</span>
                      </Badge>
                    )}
                    {dep.modelCacheVolumeId && (
                      <Badge tone="neutral" size="xs" className="font-mono">
                        <Database className="h-3 w-3" aria-hidden="true" />
                        <span>Cache: {dep.modelCacheVolumeId}</span>
                      </Badge>
                    )}
                  </div>
                  <div className="text-xs font-mono text-accent truncate">{dep.endpointUrl}</div>
                </div>
                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => setRuntimeConfigDep(dep)}
                    aria-label={`Runtime Config for ${dep.name}`}
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Runtime Config</span>
                  </Button>
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => setDiagnosticsDep(dep)}
                    aria-label={`Diagnostics & Logs for ${dep.name}`}
                  >
                    <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Diagnostics &amp; Logs</span>
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => handleDelete(dep.id)}
                    disabled={dep.status.trim().toLowerCase() === 'deleting'}
                    title={dep.status.trim().toLowerCase() === 'deleting' ? 'Teardown in progress' : 'Delete deployment'}
                    aria-label={`Delete deployment ${dep.name}`}
                    className="hover:text-danger hover:bg-danger-bg shrink-0"
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </Panel>

      <SavedPlansPanel
        deployments={deployments}
        deploymentsLoaded={deploymentsLoaded}
        refreshSignal={savedPlansRefreshSignal}
        onSyncDeployments={() => {
          refresh().catch(() => {});
        }}
        onRestorePlan={handleRestoreSavedPlan}
        onReplanExpired={(detail) => {
          void handleReplanExpired(detail);
        }}
      />

      <Panel
        title="Orphan Namespaces"
        subtitle="Inspect unreferenced workload namespaces while strictly protecting active Leases, active deployments, gpuvortex-storage, and system namespaces."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={handleInspectOrphans}
              isLoading={scanningOrphans}
            >
              <Search className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Inspect Orphans</span>
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={() => handleCleanOrphans(true)}
              disabled={!clusterId}
              isLoading={cleaningOrphans}
            >
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Dry Run Cleanup</span>
            </Button>
            <Button
              type="button"
              variant="danger"
              size="xs"
              onClick={() => handleCleanOrphans(false)}
              disabled={!clusterId || !orphans || orphans.length === 0}
              isLoading={cleaningOrphans}
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Clean Orphans</span>
            </Button>
          </div>
        }
      >
        <div className="space-y-3">
          {orphanError && <FormError message={orphanError} />}
          {orphanWarnings.length > 0 && (
            <div className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1">
              {orphanWarnings.map((w) => (
                <div key={w} className="flex items-start gap-1.5">
                  <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
          {orphanCleanResult && (
            <div
              role="status"
              className="rounded-lg border border-theme-border bg-theme-bg px-3 py-2 text-xs text-theme-text space-y-1"
            >
              <div className="font-semibold tabular-nums">
                {orphanCleanResult.dryRun ? 'Dry run complete' : 'Cleanup complete'}: {orphanCleanResult.deleted.length} deleted,{' '}
                {orphanCleanResult.skipped.length} protected/skipped ({orphanCleanResult.results.length} evaluated).
              </div>
              {orphanCleanResult.results.length > 0 && (
                <div className="font-mono text-theme-muted">
                  {orphanCleanResult.results.map((r) => `${r.namespace}: ${r.action} (${r.reason})`).join(' · ')}
                </div>
              )}
            </div>
          )}
          {orphans === null ? (
            <p className="text-xs text-theme-muted">
              Run <span className="font-semibold text-theme-text">Inspect Orphans</span> to scan dynamic and Lease-pooled namespaces on the selected cluster.
            </p>
          ) : orphans.length === 0 ? (
            <div className="flex items-center gap-2 text-xs text-ready">
              <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>No orphan namespaces detected. Active deployments, live Leases, gpuvortex-storage, and system namespaces remain protected.</span>
            </div>
          ) : (
            <div className="divide-y divide-theme-border rounded-lg border border-theme-border">
              {orphans.map((o) => (
                <div
                  key={`${o.clusterId}:${o.namespace}`}
                  className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 bg-theme-bg text-xs"
                >
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-semibold text-theme-text">{o.namespace}</span>
                      <Badge tone={o.poolManaged ? 'info' : 'neutral'} size="xs">
                        {o.poolManaged ? 'Pool Slot' : 'Dynamic'}
                      </Badge>
                      <span className="text-theme-muted">{o.clusterName}</span>
                    </div>
                    <div className="text-theme-muted">{o.reason}</div>
                  </div>
                  <StatusBadge status="warning" label="Orphan" />
                </div>
              ))}
            </div>
          )}
        </div>
      </Panel>

      {runtimeConfigDep && (
        <RuntimeConfigDrawer
          deployment={runtimeConfigDep}
          onClose={() => setRuntimeConfigDep(null)}
          onUpdated={refresh}
        />
      )}

      {diagnosticsDep && (
        <DiagnosticsDrawer
          deployment={diagnosticsDep}
          onClose={() => setDiagnosticsDep(null)}
        />
      )}

      <ModelPickerModal
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        onSelect={(picked: CatalogModelPrefill) => {
          setModel(picked.repoId);
          setName(deriveDeploymentName(picked.repoId));
          if (picked.defaultEngine) setEngine(picked.defaultEngine);
          if (picked.defaultPreset) handlePresetChange(picked.defaultPreset);
          if (
            picked.dtype === 'bf16' ||
            picked.dtype === 'fp16' ||
            picked.dtype === 'fp8' ||
            picked.dtype === 'int8' ||
            picked.dtype === 'int4'
          ) {
            setQuantization(picked.dtype);
          }
        }}
      />
    </div>
  );
}

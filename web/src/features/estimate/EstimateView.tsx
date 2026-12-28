// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';
import {
  Activity,
  ArrowRight,
  ChevronRight,
  History,
  Info,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
  X,
} from 'lucide-react';
import {
  ApiError,
  api,
  type CatalogModelPrefill,
  type ClusterRecord,
  type DeploymentRoles,
  type EstimateDeployPrefill,
  type EstimateEngine,
  type EstimateIntBounds,
  type EstimateObjective,
  type EstimateOffloadConfig,
  type EstimatePreset,
  type EstimateQuantization,
  type EstimateRecommendResponse,
  type EstimateRecommendationCandidate,
  type EstimateReplayResponse,
  type EstimateRoleSearchBounds,
  type EstimateRunKind,
  type EstimateRunRecord,
  type EstimateSLAConfig,
  type EstimateSearchSpaceConfig,
  type EstimateStatusResponse,
  type EstimateStrategy,
  type EstimateSupportResponse,
  type EstimateWorkloadConfig,
  type RoleConfig,
} from '../../api/client';
import { SimulationLoadField } from '../../components/SimulationLoadField';
import {
  SIMULATION_WORKLOAD_DEFAULTS,
  SYNTHETIC_DEFAULTS_NOTICE,
  acceleratorLimitPlaceholder,
  computeClusterHealthyGpus,
  createDefaultWorkloadForm,
  isUsingSyntheticWorkloadDefaults,
  sharedWorkloadToEstimateConfig,
  sharedWorkloadToFormState,
  validateSimulationLoadValue,
  workloadFormToSharedProfile,
  type ReestimatePrefill,
  type SimulationWorkloadPrefill,
  type WorkloadFormState,
} from '../../lib/simulationWorkloadDefaults';
import {
  CandidateComparisonCards,
  getCandidateId,
  type CandidateComparisonError,
} from '../deployments/CandidateComparisonCards';
import { OptimizationBreakdown } from '../deployments/OptimizationBreakdown';
import {
  Badge,
  Button,
  EmptyState,
  FieldLabel,
  FormError,
  Panel,
  SelectInput,
  StatCard,
  StatusBadge,
  TextInput,
  cx,
} from '../../ui';
import { ModelPickerModal } from '../catalog/ModelPickerModal';

type EstimatorTab = 'support' | 'replay' | 'recommend';

type DeployQuantization = 'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4';

interface RoleFormState {
  replicas: string;
  tensorParallelSize: string;
  pipelineParallelSize: string;
  dataParallelSize: string;
  expertParallelSize: string;
}

interface RoleBoundsFormState {
  replicasMin: string;
  replicasMax: string;
  tpMin: string;
  tpMax: string;
  ppMin: string;
  ppMax: string;
  dpMin: string;
  dpMax: string;
  epMin: string;
  epMax: string;
}

interface OffloadFormState {
  prefixCachingEnabled: boolean;
  enabled: boolean;
  cpuKvCacheGiB: string;
}

const DEFAULT_ROLE_FORM: RoleFormState = {
  replicas: '1',
  tensorParallelSize: '1',
  pipelineParallelSize: '1',
  dataParallelSize: '1',
  expertParallelSize: '0',
};

const EMPTY_ROLE_BOUNDS: RoleBoundsFormState = {
  replicasMin: '',
  replicasMax: '',
  tpMin: '',
  tpMax: '',
  ppMin: '',
  ppMax: '',
  dpMin: '',
  dpMax: '',
  epMin: '',
  epMax: '',
};

const DEFAULT_WORKLOAD_FORM: WorkloadFormState = createDefaultWorkloadForm();

const DEFAULT_OFFLOAD_FORM: OffloadFormState = {
  prefixCachingEnabled: false,
  enabled: false,
  cpuKvCacheGiB: String(SIMULATION_WORKLOAD_DEFAULTS.defaultJointOffloadGiB),
};

const ALL_PRESETS: EstimatePreset[] = ['dynamo-agg', 'dynamo-disagg', 'dynamo-kv-router'];

function toDeployQuantization(q?: EstimateQuantization): DeployQuantization | undefined {
  if (q === 'bf16' || q === 'fp16' || q === 'fp8' || q === 'int8' || q === 'int4') return q;
  return undefined;
}

function parsePositiveInt(raw: string, fallback = 1): number {
  const n = Math.floor(Number(raw));
  return Number.isFinite(n) && n >= 1 ? n : fallback;
}

function parseNonNegativeInt(raw: string, fallback = 0): number {
  const n = Math.floor(Number(raw));
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

function parseOptionalPositiveFloat(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const n = Number(trimmed);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

function parseOptionalNonNegativeInt(raw: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const n = Math.floor(Number(trimmed));
  return Number.isFinite(n) && n >= 0 ? n : undefined;
}

function roleFromForm(form: RoleFormState): RoleConfig {
  return {
    replicas: parsePositiveInt(form.replicas, 1),
    tensorParallelSize: parsePositiveInt(form.tensorParallelSize, 1),
    pipelineParallelSize: parsePositiveInt(form.pipelineParallelSize, 1),
    dataParallelSize: parsePositiveInt(form.dataParallelSize, 1),
    expertParallelSize: parseNonNegativeInt(form.expertParallelSize, 0),
  };
}

function countRoleGPUs(role: RoleConfig): number {
  return (
    Math.max(1, role.replicas) *
    Math.max(1, role.tensorParallelSize) *
    Math.max(1, role.pipelineParallelSize || 1) *
    Math.max(1, role.dataParallelSize || 1)
  );
}

function formatRoleToken(role?: RoleConfig): string {
  if (!role) return '1xTP1';
  const parts = [`${role.replicas}xTP${role.tensorParallelSize}`];
  if (role.pipelineParallelSize && role.pipelineParallelSize > 1) parts.push(`PP${role.pipelineParallelSize}`);
  if (role.dataParallelSize && role.dataParallelSize > 1) parts.push(`DP${role.dataParallelSize}`);
  if (role.expertParallelSize && role.expertParallelSize > 0) parts.push(`EP${role.expertParallelSize}`);
  return parts.join('/');
}

function formatRolesSummary(preset: EstimatePreset, roles: DeploymentRoles): string {
  if (preset === 'dynamo-disagg') {
    return `Prefill: ${formatRoleToken(roles.prefill)} · Decode: ${formatRoleToken(roles.decode)}`;
  }
  return `Worker: ${formatRoleToken(roles.worker)}`;
}

function roleToForm(role?: RoleConfig): RoleFormState {
  if (!role) return { ...DEFAULT_ROLE_FORM };
  return {
    replicas: String(Math.max(1, Math.floor(role.replicas || 1))),
    tensorParallelSize: String(Math.max(1, Math.floor(role.tensorParallelSize || 1))),
    pipelineParallelSize: String(Math.max(1, Math.floor(role.pipelineParallelSize || 1))),
    dataParallelSize: String(Math.max(1, Math.floor(role.dataParallelSize || 1))),
    expertParallelSize: String(Math.max(0, Math.floor(role.expertParallelSize || 0))),
  };
}

function buildWorkloadPayload(form: WorkloadFormState): EstimateWorkloadConfig {
  return sharedWorkloadToEstimateConfig(workloadFormToSharedProfile(form));
}

function buildOffloadPayload(engine: EstimateEngine, form: OffloadFormState): EstimateOffloadConfig | undefined {
  if (engine === 'vllm' && form.prefixCachingEnabled && form.enabled) {
    const gib = Number(form.cpuKvCacheGiB);
    return {
      enabled: true,
      prefixCachingEnabled: true,
      cpuKvCacheGiB: Number.isFinite(gib) && gib > 0 ? gib : 0,
    };
  }
  if (form.prefixCachingEnabled) {
    return {
      enabled: false,
      prefixCachingEnabled: true,
    };
  }
  return undefined;
}

function buildIntBounds(minRaw: string, maxRaw: string): EstimateIntBounds | undefined {
  const min = parseOptionalNonNegativeInt(minRaw);
  const max = parseOptionalNonNegativeInt(maxRaw);
  if ((!min || min === 0) && (!max || max === 0)) return undefined;
  const out: EstimateIntBounds = {};
  if (min && min > 0) out.min = min;
  if (max && max > 0) out.max = max;
  return out;
}

function buildRoleBounds(form: RoleBoundsFormState): EstimateRoleSearchBounds | undefined {
  const out: EstimateRoleSearchBounds = {};
  const replicas = buildIntBounds(form.replicasMin, form.replicasMax);
  const tensorParallelSize = buildIntBounds(form.tpMin, form.tpMax);
  const pipelineParallelSize = buildIntBounds(form.ppMin, form.ppMax);
  const dataParallelSize = buildIntBounds(form.dpMin, form.dpMax);
  const expertParallelSize = buildIntBounds(form.epMin, form.epMax);
  if (replicas) out.replicas = replicas;
  if (tensorParallelSize) out.tensorParallelSize = tensorParallelSize;
  if (pipelineParallelSize) out.pipelineParallelSize = pipelineParallelSize;
  if (dataParallelSize) out.dataParallelSize = dataParallelSize;
  if (expertParallelSize) out.expertParallelSize = expertParallelSize;
  return Object.keys(out).length > 0 ? out : undefined;
}

function formatEstimateError(err: unknown): string {
  if (err instanceof ApiError) {
    const prefix = `HTTP ${err.status}${err.code ? ` (${err.code})` : ''}`;
    let hint = '';
    if (err.code === 'estimate_busy' || err.status === 429) {
      hint = ' Admission queue is full; wait for an active simulation to finish and retry.';
    } else if (err.code === 'invalid_offload_config' || err.status === 422) {
      hint = ' CPU KV offload requires engine vllm, prefix caching enabled, and cache size > 0 GiB.';
    } else if (err.code === 'invalid_workload') {
      hint = ' Check token counts, cached prefix limit, and load mode inputs.';
    } else if (err.code === 'estimate_provider_unavailable' || err.status === 503) {
      hint = ' AISimulate provider is currently unreachable; no heuristic fallback is applied.';
    } else if (err.code === 'estimate_timeout' || err.status === 504) {
      hint = ' Execution exceeded the configured timeout deadline.';
    }
    return `${prefix}: ${err.message}${hint}`;
  }
  return err instanceof Error ? err.message : 'Estimate request failed';
}

function formatPrettyJSON(raw: string): string {
  if (!raw || !raw.trim()) return '{}';
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
}

function RoleInputs({
  idPrefix,
  title,
  value,
  onChange,
}: {
  idPrefix: string;
  title: string;
  value: RoleFormState;
  onChange: (next: RoleFormState) => void;
}) {
  const totalGpus = countRoleGPUs(roleFromForm(value));
  return (
    <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">{title}</span>
        <span className="text-xs font-mono tabular-nums text-theme-muted">
          {totalGpus} GPU{totalGpus === 1 ? '' : 's'}
        </span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        <div>
          <FieldLabel htmlFor={`${idPrefix}-replicas`}>Replicas</FieldLabel>
          <TextInput
            id={`${idPrefix}-replicas`}
            type="number"
            min={1}
            value={value.replicas}
            onChange={(e) => onChange({ ...value, replicas: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-tp`}>TP</FieldLabel>
          <TextInput
            id={`${idPrefix}-tp`}
            type="number"
            min={1}
            value={value.tensorParallelSize}
            onChange={(e) => onChange({ ...value, tensorParallelSize: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-pp`}>PP</FieldLabel>
          <TextInput
            id={`${idPrefix}-pp`}
            type="number"
            min={1}
            value={value.pipelineParallelSize}
            onChange={(e) => onChange({ ...value, pipelineParallelSize: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-dp`}>DP</FieldLabel>
          <TextInput
            id={`${idPrefix}-dp`}
            type="number"
            min={1}
            value={value.dataParallelSize}
            onChange={(e) => onChange({ ...value, dataParallelSize: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-ep`}>EP</FieldLabel>
          <TextInput
            id={`${idPrefix}-ep`}
            type="number"
            min={0}
            value={value.expertParallelSize}
            onChange={(e) => onChange({ ...value, expertParallelSize: e.target.value })}
          />
        </div>
      </div>
    </div>
  );
}

function WorkloadControls({
  idPrefix,
  value,
  onChange,
}: {
  idPrefix: string;
  value: WorkloadFormState;
  onChange: (next: WorkloadFormState) => void;
}) {
  const usingDefaults = isUsingSyntheticWorkloadDefaults(value);
  return (
    <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">
          Synthetic Workload
        </span>
        {usingDefaults && (
          <Badge
            tone="warning"
            size="xs"
            data-testid={`${idPrefix}-synthetic-defaults-notice`}
          >
            {SYNTHETIC_DEFAULTS_NOTICE}
          </Badge>
        )}
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <FieldLabel htmlFor={`${idPrefix}-input-tokens`}>Input Tokens</FieldLabel>
          <TextInput
            id={`${idPrefix}-input-tokens`}
            type="number"
            min={1}
            value={value.inputTokens}
            onChange={(e) => onChange({ ...value, inputTokens: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-output-tokens`}>Output Tokens</FieldLabel>
          <TextInput
            id={`${idPrefix}-output-tokens`}
            type="number"
            min={1}
            value={value.outputTokens}
            onChange={(e) => onChange({ ...value, outputTokens: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-cached-prefix`}>Cached Prefix Tokens</FieldLabel>
          <TextInput
            id={`${idPrefix}-cached-prefix`}
            type="number"
            min={0}
            value={value.cachedPrefixTokens}
            onChange={(e) => onChange({ ...value, cachedPrefixTokens: e.target.value })}
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-random-ratio`}>Random Range Ratio (0-1)</FieldLabel>
          <TextInput
            id={`${idPrefix}-random-ratio`}
            type="number"
            min={0}
            max={1}
            step={0.05}
            value={value.randomRangeRatio}
            onChange={(e) => onChange({ ...value, randomRangeRatio: e.target.value })}
          />
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-3 items-start">
        <div className="sm:col-span-2">
          <SimulationLoadField
            idPrefix={idPrefix}
            loadMode={value.loadMode}
            targetConcurrency={value.targetConcurrency}
            targetRequestRate={value.targetRequestRate}
            onChange={(next) =>
              onChange({
                ...value,
                loadMode: next.loadMode,
                targetConcurrency: next.targetConcurrency,
                targetRequestRate: next.targetRequestRate,
              })
            }
          />
        </div>
        <div>
          <FieldLabel htmlFor={`${idPrefix}-seed`}>Seed (optional)</FieldLabel>
          <TextInput
            id={`${idPrefix}-seed`}
            type="number"
            placeholder="deterministic"
            value={value.seed}
            onChange={(e) => onChange({ ...value, seed: e.target.value })}
          />
        </div>
      </div>
    </div>
  );
}

function OffloadControls({
  idPrefix,
  engine,
  value,
  onChange,
}: {
  idPrefix: string;
  engine: EstimateEngine;
  value: OffloadFormState;
  onChange: (next: OffloadFormState) => void;
}) {
  const offloadAllowed = engine === 'vllm' && value.prefixCachingEnabled;
  const helperReason =
    engine !== 'vllm'
      ? 'CPU KV offload requires engine vllm.'
      : !value.prefixCachingEnabled
        ? 'CPU KV offload requires prefix caching enabled.'
        : 'CPU KV offload active for simulated vllm prefix reuse.';

  return (
    <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">CPU KV Offload</span>
        <Badge tone={offloadAllowed ? 'info' : 'neutral'} size="xs">
          {offloadAllowed ? 'Eligible' : 'Gated'}
        </Badge>
      </div>
      <div className="grid gap-3 sm:grid-cols-3 items-center">
        <label
          htmlFor={`${idPrefix}-prefix-caching`}
          className="flex items-center gap-2 text-xs font-semibold text-theme-text cursor-pointer"
        >
          <input
            id={`${idPrefix}-prefix-caching`}
            type="checkbox"
            checked={value.prefixCachingEnabled}
            onChange={(e) => {
              const checked = e.target.checked;
              onChange({
                ...value,
                prefixCachingEnabled: checked,
                enabled: engine === 'vllm' && checked ? value.enabled : false,
              });
            }}
            className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)]"
          />
          <span>Enable prefix caching</span>
        </label>

        <label
          htmlFor={`${idPrefix}-offload-enabled`}
          className={cx(
            'flex items-center gap-2 text-xs font-semibold',
            offloadAllowed ? 'text-theme-text cursor-pointer' : 'text-theme-muted cursor-not-allowed opacity-70',
          )}
        >
          <input
            id={`${idPrefix}-offload-enabled`}
            type="checkbox"
            checked={offloadAllowed && value.enabled}
            disabled={!offloadAllowed}
            onChange={(e) => onChange({ ...value, enabled: offloadAllowed ? e.target.checked : false })}
            className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)] disabled:cursor-not-allowed"
          />
          <span>Enable CPU KV offload</span>
        </label>

        <div>
          <FieldLabel htmlFor={`${idPrefix}-offload-gib`}>CPU KV cache (GiB)</FieldLabel>
          <TextInput
            id={`${idPrefix}-offload-gib`}
            type="number"
            min={1}
            step={1}
            value={value.cpuKvCacheGiB}
            disabled={!offloadAllowed || !value.enabled}
            onChange={(e) => onChange({ ...value, cpuKvCacheGiB: e.target.value })}
          />
        </div>
      </div>
      <p className="text-xs text-theme-muted">{helperReason}</p>
    </div>
  );
}

function RoleBoundsGrid({
  idPrefix,
  title,
  value,
  onChange,
}: {
  idPrefix: string;
  title: string;
  value: RoleBoundsFormState;
  onChange: (next: RoleBoundsFormState) => void;
}) {
  const fields: Array<{ label: string; minKey: keyof RoleBoundsFormState; maxKey: keyof RoleBoundsFormState }> = [
    { label: 'Replicas', minKey: 'replicasMin', maxKey: 'replicasMax' },
    { label: 'TP', minKey: 'tpMin', maxKey: 'tpMax' },
    { label: 'PP', minKey: 'ppMin', maxKey: 'ppMax' },
    { label: 'DP', minKey: 'dpMin', maxKey: 'dpMax' },
    { label: 'EP', minKey: 'epMin', maxKey: 'epMax' },
  ];

  return (
    <div className="rounded-lg border border-theme-border bg-theme-card p-3 space-y-2">
      <div className="text-xs font-semibold text-theme-text">{title}</div>
      <div className="grid gap-2 sm:grid-cols-5">
        {fields.map((f) => (
          <div key={f.label} className="space-y-1">
            <span className="block text-[11px] font-medium text-theme-muted">{f.label} min / max</span>
            <div className="grid grid-cols-2 gap-1.5">
              <TextInput
                id={`${idPrefix}-${f.minKey}`}
                type="number"
                min={0}
                placeholder="min"
                value={value[f.minKey]}
                onChange={(e) => onChange({ ...value, [f.minKey]: e.target.value })}
              />
              <TextInput
                id={`${idPrefix}-${f.maxKey}`}
                type="number"
                min={0}
                placeholder="max"
                value={value[f.maxKey]}
                onChange={(e) => onChange({ ...value, [f.maxKey]: e.target.value })}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function RunDetailDrawer({
  run,
  loading,
  error,
  onClose,
}: {
  run: EstimateRunRecord | null;
  loading: boolean;
  error: string;
  onClose: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label={run ? `Estimate Run Detail — ${run.id}` : 'Estimate Run Detail'}
        className="w-full max-w-2xl h-full bg-theme-card border-l border-theme-border flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-theme-border flex items-center justify-between gap-3 shrink-0">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-theme-text">Estimate Run Detail</h2>
              {run && <Badge tone="brand" size="xs">{run.kind}</Badge>}
              {run && <StatusBadge status={run.status} size="xs" />}
            </div>
            {run && <div className="mt-0.5 text-xs font-mono text-theme-muted truncate">{run.id}</div>}
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label="Close run detail drawer"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          {loading && <div className="text-xs text-theme-muted">Loading run record...</div>}
          {error && <FormError message={error} />}
          {!loading && run && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                <div className="rounded-lg border border-theme-border bg-theme-bg p-3">
                  <div className="text-theme-muted">Model</div>
                  <div className="mt-1 font-mono font-semibold text-theme-text break-all">{run.model}</div>
                </div>
                <div className="rounded-lg border border-theme-border bg-theme-bg p-3">
                  <div className="text-theme-muted">Runtime Profile</div>
                  <div className="mt-1 font-mono text-theme-text break-all">{run.runtimeProfile}</div>
                </div>
                <div className="rounded-lg border border-theme-border bg-theme-bg p-3">
                  <div className="text-theme-muted">Created</div>
                  <div className="mt-1 font-mono tabular-nums text-theme-text">
                    {new Date(run.createdAt).toLocaleString()}
                  </div>
                </div>
              </div>

              {run.errorDetail && (
                <div
                  role="alert"
                  className="rounded-lg border border-danger/30 bg-danger-bg px-3 py-2 text-xs text-danger"
                >
                  <span className="font-semibold">Error Detail:</span> {run.errorDetail}
                </div>
              )}

              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-theme-text">Request JSON</div>
                <pre
                  data-testid="estimate-run-request-json"
                  className="rounded-lg border border-theme-border bg-theme-bg p-3 text-xs font-mono text-theme-text overflow-x-auto leading-relaxed"
                >
                  {formatPrettyJSON(run.requestJson)}
                </pre>
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-theme-text">Result JSON</div>
                <pre
                  data-testid="estimate-run-result-json"
                  className="rounded-lg border border-theme-border bg-theme-bg p-3 text-xs font-mono text-theme-text overflow-x-auto leading-relaxed"
                >
                  {formatPrettyJSON(run.resultJson)}
                </pre>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export interface EstimateViewProps {
  onApplyToDeploy: (prefill: EstimateDeployPrefill) => void;
  prefill?: CatalogModelPrefill | null;
  onPrefillConsumed?: () => void;
  reestimatePrefill?: ReestimatePrefill | null;
  onReestimatePrefillConsumed?: () => void;
  onApplyWorkloadToSimulation?: (prefill: SimulationWorkloadPrefill) => void;
}

export function EstimateView({
  onApplyToDeploy,
  prefill,
  onPrefillConsumed,
  reestimatePrefill,
  onReestimatePrefillConsumed,
  onApplyWorkloadToSimulation,
}: EstimateViewProps) {
  const [activeTab, setActiveTab] = useState<EstimatorTab>('support');
  const [pickerTarget, setPickerTarget] = useState<EstimatorTab | null>(null);
  const [status, setStatus] = useState<EstimateStatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [statusError, setStatusError] = useState('');
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);

  const [runs, setRuns] = useState<EstimateRunRecord[]>([]);
  const [runFilterKind, setRunFilterKind] = useState<EstimateRunKind | ''>('');
  const [runsLoading, setRunsLoading] = useState(false);
  const [runsError, setRunsError] = useState('');

  const [selectedRun, setSelectedRun] = useState<EstimateRunRecord | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerLoading, setDrawerLoading] = useState(false);
  const [drawerError, setDrawerError] = useState('');

  // Support Check state
  const [supportModel, setSupportModel] = useState('Qwen/Qwen3-8B');
  const [supportEngine, setSupportEngine] = useState<EstimateEngine>('vllm');
  const [supportPreset, setSupportPreset] = useState<EstimatePreset>('dynamo-agg');
  const [supportQuant, setSupportQuant] = useState<EstimateQuantization>('bf16');
  const [supportClusterId, setSupportClusterId] = useState('');
  const [supportGpuSku, setSupportGpuSku] = useState('H100-80GB');
  const [supportEngineVersion, setSupportEngineVersion] = useState('');
  const [supportResult, setSupportResult] = useState<EstimateSupportResponse | null>(null);
  const [supportError, setSupportError] = useState('');
  const [supportLoading, setSupportLoading] = useState(false);

  // Fixed Replay state
  const [replayModel, setReplayModel] = useState('Qwen/Qwen3-8B');
  const [replayEngine, setReplayEngine] = useState<EstimateEngine>('vllm');
  const [replayPreset, setReplayPreset] = useState<EstimatePreset>('dynamo-agg');
  const [replayQuant, setReplayQuant] = useState<EstimateQuantization>('bf16');
  const [replayClusterId, setReplayClusterId] = useState('');
  const [replayGpuSku, setReplayGpuSku] = useState('H100-80GB');
  const [replayWorker, setReplayWorker] = useState<RoleFormState>({ ...DEFAULT_ROLE_FORM });
  const [replayPrefill, setReplayPrefill] = useState<RoleFormState>({ ...DEFAULT_ROLE_FORM });
  const [replayDecode, setReplayDecode] = useState<RoleFormState>({ ...DEFAULT_ROLE_FORM });
  const [replayWorkload, setReplayWorkload] = useState<WorkloadFormState>({ ...DEFAULT_WORKLOAD_FORM });
  const [replayOffload, setReplayOffload] = useState<OffloadFormState>({ ...DEFAULT_OFFLOAD_FORM });
  const [replayResult, setReplayResult] = useState<EstimateReplayResponse | null>(null);
  const [replayError, setReplayError] = useState('');
  const [replayLoading, setReplayLoading] = useState(false);

  // Topology Recommend state
  const [recModel, setRecModel] = useState('Qwen/Qwen3-8B');
  const [recEngine, setRecEngine] = useState<EstimateEngine>('vllm');
  const [recQuant, setRecQuant] = useState<EstimateQuantization>('bf16');
  const [recObjective, setRecObjective] = useState<EstimateObjective>('find_configuration');
  const [recStrategy, setRecStrategy] = useState<EstimateStrategy>('pareto');
  const [recClusterId, setRecClusterId] = useState('');
  const [recGpuSku, setRecGpuSku] = useState('H100-80GB');
  const [recMaxCandidates, setRecMaxCandidates] = useState('8');
  const [recSlaTtft, setRecSlaTtft] = useState('250');
  const [recSlaTpot, setRecSlaTpot] = useState('35');
  const [recSlaItl, setRecSlaItl] = useState('');
  const [recSlaE2e, setRecSlaE2e] = useState('');
  const [recWorkload, setRecWorkload] = useState<WorkloadFormState>({ ...DEFAULT_WORKLOAD_FORM });
  const [recOffload, setRecOffload] = useState<OffloadFormState>({ ...DEFAULT_OFFLOAD_FORM });
  const [recPresets, setRecPresets] = useState<EstimatePreset[]>(['dynamo-agg', 'dynamo-kv-router', 'dynamo-disagg']);
  const [recJointSearch, setRecJointSearch] = useState(true);
  const [recMaxTotalGpus, setRecMaxTotalGpus] = useState('');
  const [recGpusPerNode, setRecGpusPerNode] = useState('8');
  const [recWorkerBounds, setRecWorkerBounds] = useState<RoleBoundsFormState>({ ...EMPTY_ROLE_BOUNDS });
  const [recPrefillBounds, setRecPrefillBounds] = useState<RoleBoundsFormState>({ ...EMPTY_ROLE_BOUNDS });
  const [recDecodeBounds, setRecDecodeBounds] = useState<RoleBoundsFormState>({ ...EMPTY_ROLE_BOUNDS });
  const [recResult, setRecResult] = useState<EstimateRecommendResponse | null>(null);
  const [recError, setRecError] = useState('');
  const [recApiError, setRecApiError] = useState<CandidateComparisonError | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState('');
  const [recLoading, setRecLoading] = useState(false);
  const [reestimateBanner, setReestimateBanner] = useState<{
    sourceLabel: string;
    preset: string;
    model: string;
  } | null>(null);

  const selectedRecClusterHealthyGpus = useMemo(() => {
    if (!recClusterId) return undefined;
    const found = clusters.find((c) => c.id === recClusterId);
    return computeClusterHealthyGpus(found);
  }, [clusters, recClusterId]);

  // Enforce strict CPU KV offload gating when engine or prefix caching changes.
  useEffect(() => {
    if ((replayEngine !== 'vllm' || !replayOffload.prefixCachingEnabled) && replayOffload.enabled) {
      setReplayOffload((prev) => ({ ...prev, enabled: false }));
    }
  }, [replayEngine, replayOffload.prefixCachingEnabled, replayOffload.enabled]);

  useEffect(() => {
    if ((recEngine !== 'vllm' || !recOffload.prefixCachingEnabled) && recOffload.enabled) {
      setRecOffload((prev) => ({ ...prev, enabled: false }));
    }
  }, [recEngine, recOffload.prefixCachingEnabled, recOffload.enabled]);

  const loadStatusAndClusters = useCallback(async () => {
    setStatusLoading(true);
    setStatusError('');
    try {
      const [statusRes, clustersRes] = await Promise.all([
        api.getEstimateStatus(),
        api.listClusters(),
      ]);
      setStatus(statusRes);
      setClusters(clustersRes.items);
    } catch (err) {
      setStatusError(formatEstimateError(err));
    } finally {
      setStatusLoading(false);
    }
  }, []);

  const loadRuns = useCallback(async (kindFilter: EstimateRunKind | '' = runFilterKind) => {
    setRunsLoading(true);
    setRunsError('');
    try {
      const res = await api.listEstimateRuns({
        kind: kindFilter || undefined,
        limit: 25,
      });
      setRuns(res.items);
    } catch (err) {
      setRunsError(formatEstimateError(err));
    } finally {
      setRunsLoading(false);
    }
  }, [runFilterKind]);

  useEffect(() => {
    void loadStatusAndClusters();
  }, [loadStatusAndClusters]);

  useEffect(() => {
    void loadRuns(runFilterKind);
  }, [loadRuns, runFilterKind]);

  useEffect(() => {
    if (!prefill) return;
    setSupportModel(prefill.repoId);
    setReplayModel(prefill.repoId);
    setRecModel(prefill.repoId);
    if (prefill.defaultEngine) {
      setSupportEngine(prefill.defaultEngine);
      setReplayEngine(prefill.defaultEngine);
      setRecEngine(prefill.defaultEngine);
    }
    if (prefill.defaultPreset) {
      setSupportPreset(prefill.defaultPreset);
      setReplayPreset(prefill.defaultPreset);
    }
    if (
      prefill.dtype === 'bf16' ||
      prefill.dtype === 'fp16' ||
      prefill.dtype === 'fp8' ||
      prefill.dtype === 'int8' ||
      prefill.dtype === 'int4' ||
      prefill.dtype === 'fp32'
    ) {
      setSupportQuant(prefill.dtype);
      setReplayQuant(prefill.dtype);
      setRecQuant(prefill.dtype);
    }
    onPrefillConsumed?.();
  }, [prefill, onPrefillConsumed]);

  useEffect(() => {
    if (!reestimatePrefill) return;
    const wf = sharedWorkloadToFormState(reestimatePrefill.workload);
    setReplayModel(reestimatePrefill.model);
    setReplayEngine(reestimatePrefill.engine);
    setReplayPreset(reestimatePrefill.preset);
    if (reestimatePrefill.quantization) setReplayQuant(reestimatePrefill.quantization);
    if (reestimatePrefill.clusterId !== undefined) setReplayClusterId(reestimatePrefill.clusterId);
    if (reestimatePrefill.gpuSku) setReplayGpuSku(reestimatePrefill.gpuSku);
    setReplayWorkload(wf);
    if (reestimatePrefill.roles.worker) setReplayWorker(roleToForm(reestimatePrefill.roles.worker));
    if (reestimatePrefill.roles.prefill) setReplayPrefill(roleToForm(reestimatePrefill.roles.prefill));
    if (reestimatePrefill.roles.decode) setReplayDecode(roleToForm(reestimatePrefill.roles.decode));
    if (reestimatePrefill.offload) {
      setReplayOffload({
        prefixCachingEnabled: Boolean(reestimatePrefill.offload.prefixCachingEnabled),
        enabled: Boolean(reestimatePrefill.offload.enabled),
        cpuKvCacheGiB:
          reestimatePrefill.offload.cpuKvCacheGiB && reestimatePrefill.offload.cpuKvCacheGiB > 0
            ? String(reestimatePrefill.offload.cpuKvCacheGiB)
            : String(SIMULATION_WORKLOAD_DEFAULTS.defaultJointOffloadGiB),
      });
    }

    setRecModel(reestimatePrefill.model);
    setRecEngine(reestimatePrefill.engine);
    if (reestimatePrefill.quantization) setRecQuant(reestimatePrefill.quantization);
    if (reestimatePrefill.clusterId !== undefined) setRecClusterId(reestimatePrefill.clusterId);
    if (reestimatePrefill.gpuSku) setRecGpuSku(reestimatePrefill.gpuSku);
    setRecWorkload(wf);
    if (reestimatePrefill.workload.sla) {
      setRecSlaTtft(reestimatePrefill.workload.sla.ttftTargetMs ? String(reestimatePrefill.workload.sla.ttftTargetMs) : '');
      setRecSlaTpot(reestimatePrefill.workload.sla.tpotTargetMs ? String(reestimatePrefill.workload.sla.tpotTargetMs) : '');
      setRecSlaItl(reestimatePrefill.workload.sla.itlTargetMs ? String(reestimatePrefill.workload.sla.itlTargetMs) : '');
      setRecSlaE2e(reestimatePrefill.workload.sla.e2eTargetMs ? String(reestimatePrefill.workload.sla.e2eTargetMs) : '');
    }
    setActiveTab(reestimatePrefill.targetTab);
    setReestimateBanner({
      sourceLabel: reestimatePrefill.sourceLabel || 'Deployments workbench',
      preset: reestimatePrefill.preset,
      model: reestimatePrefill.model,
    });
    onReestimatePrefillConsumed?.();
  }, [reestimatePrefill, onReestimatePrefillConsumed]);

  async function handleSupportSubmit(e: FormEvent) {
    e.preventDefault();
    setSupportError('');
    setSupportLoading(true);
    try {
      const res = await api.checkEstimateSupport({
        model: supportModel.trim(),
        engine: supportEngine,
        preset: supportPreset,
        quantization: supportQuant,
        clusterId: supportClusterId || undefined,
        gpuSku: supportGpuSku.trim() || undefined,
        engineVersion: supportEngineVersion.trim() || undefined,
      });
      setSupportResult(res);
      await loadRuns(runFilterKind);
    } catch (err) {
      setSupportResult(null);
      setSupportError(formatEstimateError(err));
    } finally {
      setSupportLoading(false);
    }
  }

  async function handleReplaySubmit(e: FormEvent) {
    e.preventDefault();
    const loadErr = validateSimulationLoadValue(
      replayWorkload.loadMode,
      replayWorkload.loadMode === 'concurrency'
        ? replayWorkload.targetConcurrency
        : replayWorkload.targetRequestRate,
    );
    if (loadErr) {
      setReplayError(loadErr);
      return;
    }
    setReplayError('');
    setReplayLoading(true);
    try {
      const roles: DeploymentRoles =
        replayPreset === 'dynamo-disagg'
          ? {
              prefill: roleFromForm(replayPrefill),
              decode: roleFromForm(replayDecode),
            }
          : {
              worker: roleFromForm(replayWorker),
            };
      const res = await api.runEstimateReplay({
        model: replayModel.trim(),
        engine: replayEngine,
        preset: replayPreset,
        quantization: replayQuant,
        clusterId: replayClusterId || undefined,
        gpuSku: replayGpuSku.trim() || undefined,
        roles,
        workload: buildWorkloadPayload(replayWorkload),
        offload: buildOffloadPayload(replayEngine, replayOffload),
      });
      setReplayResult(res);
      await loadRuns(runFilterKind);
    } catch (err) {
      setReplayResult(null);
      setReplayError(formatEstimateError(err));
    } finally {
      setReplayLoading(false);
    }
  }

  function handleToggleRecPreset(preset: EstimatePreset) {
    setRecPresets((prev) =>
      prev.includes(preset) ? prev.filter((p) => p !== preset) : [...prev, preset],
    );
  }

  async function handleRecommendSubmit(e: FormEvent) {
    e.preventDefault();
    const loadErr = validateSimulationLoadValue(
      recWorkload.loadMode,
      recWorkload.loadMode === 'concurrency'
        ? recWorkload.targetConcurrency
        : recWorkload.targetRequestRate,
    );
    if (loadErr) {
      setRecError(loadErr);
      return;
    }
    setRecError('');
    setRecApiError(null);
    setRecLoading(true);
    try {
      const sla: EstimateSLAConfig = {};
      const ttft = parseOptionalPositiveFloat(recSlaTtft);
      const tpot = parseOptionalPositiveFloat(recSlaTpot);
      const itl = parseOptionalPositiveFloat(recSlaItl);
      const e2e = parseOptionalPositiveFloat(recSlaE2e);
      if (ttft !== undefined) sla.ttftTargetMs = ttft;
      if (tpot !== undefined) sla.tpotTargetMs = tpot;
      if (itl !== undefined) sla.itlTargetMs = itl;
      if (e2e !== undefined) sla.e2eTargetMs = e2e;

      const workerBounds = buildRoleBounds(recWorkerBounds);
      const prefillBounds = buildRoleBounds(recPrefillBounds);
      const decodeBounds = buildRoleBounds(recDecodeBounds);
      const maxTotalGpus = parseOptionalNonNegativeInt(recMaxTotalGpus);
      const gpusPerNode = parseOptionalNonNegativeInt(recGpusPerNode);

      const searchSpace: EstimateSearchSpaceConfig = {};
      if (recPresets.length > 0) searchSpace.presets = recPresets;
      if (maxTotalGpus && maxTotalGpus > 0) searchSpace.maxTotalGpus = maxTotalGpus;
      if (gpusPerNode && gpusPerNode > 0) searchSpace.gpusPerNode = gpusPerNode;
      if (workerBounds) searchSpace.worker = workerBounds;
      if (prefillBounds) searchSpace.prefill = prefillBounds;
      if (decodeBounds) searchSpace.decode = decodeBounds;

      const maxCandidates = parseOptionalNonNegativeInt(recMaxCandidates);
      const res = await api.runEstimateRecommend({
        model: recModel.trim(),
        engine: recEngine,
        quantization: recQuant,
        objective: recObjective,
        strategy: recStrategy,
        clusterId: recClusterId || undefined,
        gpuSku: recGpuSku.trim() || undefined,
        workload: buildWorkloadPayload(recWorkload),
        sla: Object.keys(sla).length > 0 ? sla : undefined,
        offload: buildOffloadPayload(recEngine, recOffload),
        searchSpace: Object.keys(searchSpace).length > 0 ? searchSpace : undefined,
        maxCandidates: maxCandidates && maxCandidates > 0 ? maxCandidates : undefined,
        jointSearch: recJointSearch,
        validateAdaptations: true,
      });
      setRecResult(res);
      setRecApiError(null);
      setSelectedCandidateId(res.candidates.length > 0 ? getCandidateId(res.candidates[0]) : '');
      await loadRuns(runFilterKind);
    } catch (err) {
      setRecResult(null);
      setSelectedCandidateId('');
      if (err instanceof ApiError) {
        setRecApiError({
          status: err.status,
          code: err.code,
          message: formatEstimateError(err),
        });
      } else {
        setRecApiError({
          message: formatEstimateError(err),
        });
      }
    } finally {
      setRecLoading(false);
    }
  }

  async function handleInspectRun(id: string) {
    setDrawerOpen(true);
    setDrawerLoading(true);
    setDrawerError('');
    setSelectedRun(null);
    try {
      const detail = await api.getEstimateRun(id);
      setSelectedRun(detail);
    } catch (err) {
      setDrawerError(formatEstimateError(err));
    } finally {
      setDrawerLoading(false);
    }
  }

  function currentRecSla(): EstimateSLAConfig | undefined {
    const sla: EstimateSLAConfig = {};
    const ttft = parseOptionalPositiveFloat(recSlaTtft);
    const tpot = parseOptionalPositiveFloat(recSlaTpot);
    const itl = parseOptionalPositiveFloat(recSlaItl);
    const e2e = parseOptionalPositiveFloat(recSlaE2e);
    if (ttft !== undefined) sla.ttftTargetMs = ttft;
    if (tpot !== undefined) sla.tpotTargetMs = tpot;
    if (itl !== undefined) sla.itlTargetMs = itl;
    if (e2e !== undefined) sla.e2eTargetMs = e2e;
    return Object.keys(sla).length > 0 ? sla : undefined;
  }

  function applyReplayResult(res: EstimateReplayResponse) {
    onApplyToDeploy({
      id: `replay-${res.runId || Date.now()}`,
      sourceKind: 'replay',
      runId: res.runId,
      clusterId: replayClusterId || undefined,
      model: res.model,
      preset: res.preset,
      engine: res.engine,
      quantization: toDeployQuantization(res.quantization),
      gpuSku: res.gpuSku,
      roles: res.roles,
      workload: res.workload,
      offload: res.offload,
      totalGpus: res.totalGpus,
      predictedMetrics: {
        ttftMs: res.ttftMs,
        tpotMs: res.tpotMs,
        itlMs: res.itlMs,
        e2eMs: res.e2eMs,
        throughputTokensPerSec: res.throughputTokensPerSec,
        requestRateRps: res.requestRateRps,
        prefixCacheReusedRatio: res.prefixCacheReusedRatio,
        requestAccounting: res.requestAccounting,
      },
      summary: `${res.totalGpus} GPUs · TTFT ${res.ttftMs.toFixed(1)} ms · TPOT ${res.tpotMs.toFixed(1)} ms`,
    });
  }

  function applyCandidate(res: EstimateRecommendResponse, cand: EstimateRecommendationCandidate) {
    const candId = getCandidateId(cand);
    onApplyToDeploy({
      id: `rec-${res.runId || Date.now()}-r${cand.rank}`,
      sourceKind: 'recommend',
      runId: res.runId,
      clusterId: recClusterId || undefined,
      model: res.model,
      preset: cand.preset,
      engine: cand.engine,
      quantization: toDeployQuantization(cand.quantization),
      gpuSku: res.gpuSku,
      roles: cand.roles,
      workload: buildWorkloadPayload(recWorkload),
      sla: currentRecSla(),
      offload: cand.offload,
      predictedMetrics: cand.predictedMetrics,
      totalGpus: cand.totalGpus,
      score: cand.score,
      establishedOptimizations: cand.establishedOptimizations,
      candidates: res.candidates,
      selectedCandidateId: candId,
      summary: `Rank #${cand.rank} · ${cand.totalGpus} GPUs · TTFT ${cand.predictedMetrics.ttftMs.toFixed(1)} ms · TPOT ${cand.predictedMetrics.tpotMs.toFixed(1)} ms`,
    });
  }

  const tabs: Array<{ id: EstimatorTab; label: string; Icon: typeof ShieldCheck }> = [
    { id: 'support', label: 'Support Check', Icon: ShieldCheck },
    { id: 'replay', label: 'Fixed Replay', Icon: Activity },
    { id: 'recommend', label: 'Topology Recommend', Icon: Sparkles },
  ];

  return (
    <div className="space-y-6">
      {/* Provider status strip */}
      <Panel padding="sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">
              AISimulate Provider
            </span>
            {status ? (
              <>
                <Badge tone="brand" size="xs" data-testid="estimate-status-mode">
                  {status.mode}
                </Badge>
                <StatusBadge
                  status={status.available ? 'available' : 'unavailable'}
                  size="xs"
                  data-testid="estimate-status-availability"
                />
                <span className="text-xs font-mono text-theme-muted" data-testid="estimate-status-profile">
                  {status.runtimeProfile}
                </span>
                <span className="text-xs tabular-nums text-theme-muted">
                  maxConcurrency={status.maxConcurrency} · timeout={status.timeoutSeconds}s
                </span>
              </>
            ) : statusLoading ? (
              <StatusBadge status="pending" label="Checking" size="xs" />
            ) : (
              <StatusBadge status="unavailable" size="xs" />
            )}
          </div>
          <Button
            variant="secondary"
            size="xs"
            onClick={() => void loadStatusAndClusters()}
            isLoading={statusLoading}
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh Status</span>
          </Button>
        </div>
        {status?.detail && <p className="mt-2 text-xs text-theme-muted">{status.detail}</p>}
        {statusError && <FormError message={statusError} className="mt-2" />}
      </Panel>

      {/* Simulated estimates disclaimer */}
      <div
        role="note"
        data-testid="estimate-disclaimer"
        className="rounded-lg border border-warning/30 bg-warning-bg px-4 py-3 text-xs text-warning flex items-start gap-2.5"
      >
        <Info className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
        <div className="space-y-0.5">
          <div className="font-semibold">
            AISimulate Simulated Estimates — Not Live Cluster Telemetry
          </div>
          <p>
            Outputs below are modeled AISimulate engine-replay estimates driven by synthetic workload parameters.
            They are not live cluster observations or benchmark guarantees. Always validate selected topologies
            with deployment preflight checks.
          </p>
        </div>
      </div>

      {/* Re-estimate prefill banner */}
      {reestimateBanner && (
        <div
          role="status"
          data-testid="estimate-reestimate-banner"
          className="rounded-lg border border-accent/30 bg-accent-tint px-4 py-3 text-xs text-accent flex flex-wrap items-center justify-between gap-3"
        >
          <div className="space-y-0.5">
            <div className="font-semibold">
              Pre-filled for re-estimation from {reestimateBanner.sourceLabel}
            </div>
            <div className="font-mono text-theme-text">
              {reestimateBanner.model} · {reestimateBanner.preset}
            </div>
          </div>
          <Button type="button" variant="ghost" size="xs" onClick={() => setReestimateBanner(null)}>
            Dismiss
          </Button>
        </div>
      )}

      {/* Mode tabs */}
      <div className="space-y-4">
        <div
          role="tablist"
          aria-label="Estimator modes"
          className="flex flex-wrap gap-2 border-b border-theme-border pb-3"
        >
          {tabs.map(({ id, label, Icon }) => {
            const selected = activeTab === id;
            return (
              <button
                key={id}
                role="tab"
                type="button"
                aria-selected={selected}
                onClick={() => setActiveTab(id)}
                className={cx(
                  'inline-flex items-center gap-2 min-h-10 px-4 rounded-lg border text-sm font-semibold transition-colors duration-[120ms]',
                  selected
                    ? 'border-accent bg-accent-tint text-accent'
                    : 'border-theme-border bg-theme-card text-theme-muted hover:text-theme-text hover:bg-theme-bg',
                )}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Support Check tab */}
        {activeTab === 'support' && (
          <Panel
            title="Support Check"
            subtitle="Verify whether a model, engine, quantization, and NVIDIA Dynamo topology tuple is covered by the active AISimulate profile."
          >
            <form onSubmit={handleSupportSubmit} className="space-y-4">
              <div className="grid gap-4 md:grid-cols-3">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <FieldLabel htmlFor="est-support-model" className="mb-0">Model</FieldLabel>
                    <button
                      type="button"
                      onClick={() => setPickerTarget('support')}
                      className="text-xs font-semibold text-accent hover:underline"
                    >
                      Browse Catalog
                    </button>
                  </div>
                  <TextInput
                    id="est-support-model"
                    value={supportModel}
                    onChange={(e) => setSupportModel(e.target.value)}
                    placeholder="Qwen/Qwen3-8B"
                    required
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="est-support-engine">Engine</FieldLabel>
                  <SelectInput
                    id="est-support-engine"
                    value={supportEngine}
                    onChange={(e) => setSupportEngine(e.target.value as EstimateEngine)}
                  >
                    <option value="vllm">vllm</option>
                    <option value="sglang">sglang</option>
                    <option value="trtllm">trtllm</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-support-preset">Topology Preset</FieldLabel>
                  <SelectInput
                    id="est-support-preset"
                    value={supportPreset}
                    onChange={(e) => setSupportPreset(e.target.value as EstimatePreset)}
                  >
                    <option value="dynamo-agg">dynamo-agg</option>
                    <option value="dynamo-disagg">dynamo-disagg</option>
                    <option value="dynamo-kv-router">dynamo-kv-router</option>
                    <option value="dynamo-wide-ep">dynamo-wide-ep</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-support-quant">Quantization</FieldLabel>
                  <SelectInput
                    id="est-support-quant"
                    value={supportQuant}
                    onChange={(e) => setSupportQuant(e.target.value as EstimateQuantization)}
                  >
                    <option value="bf16">bf16</option>
                    <option value="fp16">fp16</option>
                    <option value="fp8">fp8</option>
                    <option value="int8">int8</option>
                    <option value="int4">int4</option>
                    <option value="fp32">fp32</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-support-cluster">Cluster (optional)</FieldLabel>
                  <SelectInput
                    id="est-support-cluster"
                    value={supportClusterId}
                    onChange={(e) => setSupportClusterId(e.target.value)}
                  >
                    <option value="">None (use GPU SKU)</option>
                    {clusters.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-support-gpu-sku">GPU SKU</FieldLabel>
                  <TextInput
                    id="est-support-gpu-sku"
                    value={supportGpuSku}
                    onChange={(e) => setSupportGpuSku(e.target.value)}
                    placeholder="H100-80GB"
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="est-support-engine-version">Engine Version (optional)</FieldLabel>
                  <TextInput
                    id="est-support-engine-version"
                    value={supportEngineVersion}
                    onChange={(e) => setSupportEngineVersion(e.target.value)}
                    placeholder="auto"
                  />
                </div>
              </div>

              <FormError message={supportError} />

              <Button type="submit" variant="primary" size="md" isLoading={supportLoading}>
                Check Support
              </Button>
            </form>

            {supportResult && (
              <div
                data-testid="estimate-support-result"
                className="mt-5 rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusBadge
                      status={supportResult.supported ? 'supported' : 'unsupported'}
                    />
                    <span className="text-xs font-mono text-theme-text">{supportResult.gpuSku}</span>
                    {supportResult.engineVersion && (
                      <Badge tone="neutral" size="xs" className="font-mono">
                        v{supportResult.engineVersion}
                      </Badge>
                    )}
                    <span className="text-xs font-mono text-theme-muted">
                      {supportResult.runtimeProfile}
                    </span>
                  </div>
                  {supportResult.runId && (
                    <span className="text-xs font-mono text-theme-muted">{supportResult.runId}</span>
                  )}
                </div>
                {supportResult.reason && (
                  <p className="text-xs text-theme-text">{supportResult.reason}</p>
                )}
                <div className="grid gap-3 sm:grid-cols-2 text-xs">
                  <div className="space-y-1.5">
                    <div className="font-semibold text-theme-muted">Supported Engines</div>
                    <div className="flex flex-wrap gap-1.5">
                      {supportResult.supportedEngines.map((eng) => (
                        <Badge key={eng} tone="neutral" size="xs" className="font-mono">
                          {eng}
                        </Badge>
                      ))}
                    </div>
                  </div>
                  <div className="space-y-1.5">
                    <div className="font-semibold text-theme-muted">Supported Topologies</div>
                    <div className="flex flex-wrap gap-1.5">
                      {supportResult.supportedTopologies.map((top) => (
                        <Badge key={top} tone="brand" size="xs" className="font-mono">
                          {top}
                        </Badge>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </Panel>
        )}

        {/* Fixed Replay tab */}
        {activeTab === 'replay' && (
          <Panel
            title="Fixed Replay"
            subtitle="Evaluate a concrete Dynamo role topology against a synthetic workload using AISimulate engine replay."
          >
            <form onSubmit={handleReplaySubmit} className="space-y-4">
              <div className="grid gap-4 md:grid-cols-3">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <FieldLabel htmlFor="est-replay-model" className="mb-0">Model</FieldLabel>
                    <button
                      type="button"
                      onClick={() => setPickerTarget('replay')}
                      className="text-xs font-semibold text-accent hover:underline"
                    >
                      Browse Catalog
                    </button>
                  </div>
                  <TextInput
                    id="est-replay-model"
                    value={replayModel}
                    onChange={(e) => setReplayModel(e.target.value)}
                    placeholder="Qwen/Qwen3-8B"
                    required
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="est-replay-engine">Engine</FieldLabel>
                  <SelectInput
                    id="est-replay-engine"
                    value={replayEngine}
                    onChange={(e) => setReplayEngine(e.target.value as EstimateEngine)}
                  >
                    <option value="vllm">vllm</option>
                    <option value="sglang">sglang</option>
                    <option value="trtllm">trtllm</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-replay-preset">Topology Preset</FieldLabel>
                  <SelectInput
                    id="est-replay-preset"
                    value={replayPreset}
                    onChange={(e) => setReplayPreset(e.target.value as EstimatePreset)}
                  >
                    <option value="dynamo-agg">dynamo-agg</option>
                    <option value="dynamo-disagg">dynamo-disagg</option>
                    <option value="dynamo-kv-router">dynamo-kv-router</option>
                    <option value="dynamo-wide-ep">dynamo-wide-ep</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-replay-quant">Quantization</FieldLabel>
                  <SelectInput
                    id="est-replay-quant"
                    value={replayQuant}
                    onChange={(e) => setReplayQuant(e.target.value as EstimateQuantization)}
                  >
                    <option value="bf16">bf16</option>
                    <option value="fp16">fp16</option>
                    <option value="fp8">fp8</option>
                    <option value="int8">int8</option>
                    <option value="int4">int4</option>
                    <option value="fp32">fp32</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-replay-cluster">Cluster (optional)</FieldLabel>
                  <SelectInput
                    id="est-replay-cluster"
                    value={replayClusterId}
                    onChange={(e) => setReplayClusterId(e.target.value)}
                  >
                    <option value="">None (use GPU SKU)</option>
                    {clusters.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-replay-gpu-sku">GPU SKU</FieldLabel>
                  <TextInput
                    id="est-replay-gpu-sku"
                    value={replayGpuSku}
                    onChange={(e) => setReplayGpuSku(e.target.value)}
                    placeholder="H100-80GB"
                  />
                </div>
              </div>

              {replayPreset === 'dynamo-disagg' ? (
                <div className="grid gap-4 lg:grid-cols-2">
                  <RoleInputs
                    idPrefix="est-replay-prefill"
                    title="Prefill Role"
                    value={replayPrefill}
                    onChange={setReplayPrefill}
                  />
                  <RoleInputs
                    idPrefix="est-replay-decode"
                    title="Decode Role"
                    value={replayDecode}
                    onChange={setReplayDecode}
                  />
                </div>
              ) : (
                <RoleInputs
                  idPrefix="est-replay-worker"
                  title="Worker Role"
                  value={replayWorker}
                  onChange={setReplayWorker}
                />
              )}

              <WorkloadControls
                idPrefix="est-replay"
                value={replayWorkload}
                onChange={setReplayWorkload}
              />

              <OffloadControls
                idPrefix="est-replay"
                engine={replayEngine}
                value={replayOffload}
                onChange={setReplayOffload}
              />

              <FormError message={replayError} />

              <Button type="submit" variant="primary" size="md" isLoading={replayLoading}>
                Run Fixed Replay
              </Button>
            </form>

            {replayResult && (
              <div data-testid="estimate-replay-result" className="mt-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-theme-border bg-theme-bg px-4 py-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge tone="brand" size="xs">Simulated Replay</Badge>
                      <Badge tone="neutral" size="xs">{replayResult.preset}</Badge>
                      <Badge tone="neutral" size="xs">{replayResult.engine}</Badge>
                      <span className="text-xs font-mono tabular-nums text-theme-text">
                        {replayResult.totalGpus} GPUs · {replayResult.gpuSku}
                      </span>
                    </div>
                    <div className="text-xs font-mono text-theme-muted">
                      {formatRolesSummary(replayResult.preset, replayResult.roles)}
                      {replayResult.runId ? ` · ${replayResult.runId}` : ''}
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {onApplyWorkloadToSimulation && (
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() =>
                          onApplyWorkloadToSimulation({
                            id: `est-replay-sim-${replayResult.runId || Date.now()}`,
                            sourceLabel: `AISimulate Replay (${replayResult.model})`,
                            workload: workloadFormToSharedProfile(replayWorkload),
                          })
                        }
                      >
                        Carry Workload to Evaluations
                      </Button>
                    )}
                    <Button
                      type="button"
                      variant="primary"
                      size="sm"
                      onClick={() => applyReplayResult(replayResult)}
                    >
                      <span>Apply to Dynamo Deploy</span>
                      <ArrowRight className="h-4 w-4" aria-hidden="true" />
                    </Button>
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <StatCard
                    title="TTFT (ms)"
                    value={replayResult.ttftMs.toFixed(2)}
                    tone="brand"
                  />
                  <StatCard
                    title="TPOT (ms)"
                    value={replayResult.tpotMs.toFixed(2)}
                    tone="info"
                  />
                  <StatCard
                    title="ITL (ms)"
                    value={replayResult.itlMs.toFixed(2)}
                    tone="info"
                  />
                  <StatCard
                    title="E2E Latency (ms)"
                    value={replayResult.e2eMs.toFixed(2)}
                    tone="neutral"
                  />
                  <StatCard
                    title="Throughput (tok/s)"
                    value={replayResult.throughputTokensPerSec.toFixed(2)}
                    tone="success"
                  />
                  <StatCard
                    title="Request Rate (req/s)"
                    value={replayResult.requestRateRps.toFixed(2)}
                    tone="neutral"
                  />
                  <StatCard
                    title="Prefix Cache Reuse"
                    value={`${(replayResult.prefixCacheReusedRatio * 100).toFixed(1)}%`}
                    hint={`ratio ${replayResult.prefixCacheReusedRatio.toFixed(4)}`}
                    tone="brand"
                  />
                  <StatCard
                    title="Completed Requests"
                    value={String(replayResult.requestAccounting.completedRequests)}
                    hint={`${replayResult.requestAccounting.simulatedWindowSec}s window`}
                    tone="neutral"
                  />
                </div>

                <div className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 text-xs space-y-1.5">
                  <div className="font-semibold text-theme-text">Request Accounting (Simulated)</div>
                  <div className="grid gap-2 sm:grid-cols-4 font-mono tabular-nums text-theme-muted">
                    <span>Input tok: {replayResult.requestAccounting.totalInputTokens.toLocaleString()}</span>
                    <span>Output tok: {replayResult.requestAccounting.totalOutputTokens.toLocaleString()}</span>
                    <span>Cached tok: {replayResult.requestAccounting.cachedInputTokens.toLocaleString()}</span>
                    <span>Offloaded tok: {replayResult.requestAccounting.offloadedTokens.toLocaleString()}</span>
                  </div>
                </div>

                <OptimizationBreakdown
                  title="Optimizations"
                  preset={replayResult.preset}
                  engine={replayResult.engine}
                  quantization={replayResult.quantization}
                  roles={replayResult.roles}
                  offload={replayResult.offload}
                  isValidated
                  testIdPrefix="replay-opt"
                />

                {replayResult.warnings.length > 0 && (
                  <div className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1">
                    {replayResult.warnings.map((w) => (
                      <div key={w} className="flex items-start gap-1.5">
                        <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </Panel>
        )}

        {/* Topology Recommend tab */}
        {activeTab === 'recommend' && (
          <Panel
            title="Topology Recommend"
            subtitle="Search Dynamo-ready aggregated and disaggregated configurations meeting SLA targets and GPU budgets."
          >
            <form onSubmit={handleRecommendSubmit} className="space-y-4">
              <div className="grid gap-4 md:grid-cols-4">
                <div className="md:col-span-2">
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <FieldLabel htmlFor="est-rec-model" className="mb-0">Model</FieldLabel>
                    <button
                      type="button"
                      onClick={() => setPickerTarget('recommend')}
                      className="text-xs font-semibold text-accent hover:underline"
                    >
                      Browse Catalog
                    </button>
                  </div>
                  <TextInput
                    id="est-rec-model"
                    value={recModel}
                    onChange={(e) => setRecModel(e.target.value)}
                    placeholder="Qwen/Qwen3-8B"
                    required
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="est-rec-engine">Engine</FieldLabel>
                  <SelectInput
                    id="est-rec-engine"
                    value={recEngine}
                    onChange={(e) => setRecEngine(e.target.value as EstimateEngine)}
                  >
                    <option value="vllm">vllm</option>
                    <option value="sglang">sglang</option>
                    <option value="trtllm">trtllm</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-rec-quant">Quantization</FieldLabel>
                  <SelectInput
                    id="est-rec-quant"
                    value={recQuant}
                    onChange={(e) => setRecQuant(e.target.value as EstimateQuantization)}
                  >
                    <option value="bf16">bf16</option>
                    <option value="fp16">fp16</option>
                    <option value="fp8">fp8</option>
                    <option value="int8">int8</option>
                    <option value="int4">int4</option>
                    <option value="fp32">fp32</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-rec-objective">Objective</FieldLabel>
                  <SelectInput
                    id="est-rec-objective"
                    value={recObjective}
                    onChange={(e) => setRecObjective(e.target.value as EstimateObjective)}
                  >
                    <option value="find_configuration">find_configuration</option>
                    <option value="find_capacity">find_capacity</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-rec-strategy">Strategy</FieldLabel>
                  <SelectInput
                    id="est-rec-strategy"
                    value={recStrategy}
                    onChange={(e) => setRecStrategy(e.target.value as EstimateStrategy)}
                  >
                    <option value="pareto">pareto</option>
                    <option value="min_gpus">min_gpus</option>
                    <option value="throughput_per_gpu">throughput_per_gpu</option>
                    <option value="e2e_latency">e2e_latency</option>
                    <option value="throughput">throughput</option>
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-rec-cluster">Cluster (optional)</FieldLabel>
                  <SelectInput
                    id="est-rec-cluster"
                    value={recClusterId}
                    onChange={(e) => setRecClusterId(e.target.value)}
                  >
                    <option value="">None (use GPU SKU)</option>
                    {clusters.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </SelectInput>
                </div>
                <div>
                  <FieldLabel htmlFor="est-rec-gpu-sku">GPU SKU</FieldLabel>
                  <TextInput
                    id="est-rec-gpu-sku"
                    value={recGpuSku}
                    onChange={(e) => setRecGpuSku(e.target.value)}
                    placeholder="H100-80GB"
                  />
                </div>
              </div>

              <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                  SLA Targets (optional ms)
                </div>
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <div>
                    <FieldLabel htmlFor="est-rec-sla-ttft">TTFT target (ms)</FieldLabel>
                    <TextInput
                      id="est-rec-sla-ttft"
                      type="number"
                      min={1}
                      placeholder="optional"
                      value={recSlaTtft}
                      onChange={(e) => setRecSlaTtft(e.target.value)}
                    />
                  </div>
                  <div>
                    <FieldLabel htmlFor="est-rec-sla-tpot">TPOT target (ms)</FieldLabel>
                    <TextInput
                      id="est-rec-sla-tpot"
                      type="number"
                      min={1}
                      placeholder="optional"
                      value={recSlaTpot}
                      onChange={(e) => setRecSlaTpot(e.target.value)}
                    />
                  </div>
                  <div>
                    <FieldLabel htmlFor="est-rec-sla-itl">ITL target (ms)</FieldLabel>
                    <TextInput
                      id="est-rec-sla-itl"
                      type="number"
                      min={1}
                      placeholder="optional"
                      value={recSlaItl}
                      onChange={(e) => setRecSlaItl(e.target.value)}
                    />
                  </div>
                  <div>
                    <FieldLabel htmlFor="est-rec-sla-e2e">E2E target (ms)</FieldLabel>
                    <TextInput
                      id="est-rec-sla-e2e"
                      type="number"
                      min={1}
                      placeholder="optional"
                      value={recSlaE2e}
                      onChange={(e) => setRecSlaE2e(e.target.value)}
                    />
                  </div>
                  <div>
                    <FieldLabel htmlFor="est-rec-max-candidates">Max Candidates</FieldLabel>
                    <TextInput
                      id="est-rec-max-candidates"
                      type="number"
                      min={1}
                      max={32}
                      value={recMaxCandidates}
                      onChange={(e) => setRecMaxCandidates(e.target.value)}
                    />
                  </div>
                </div>
              </div>

              <WorkloadControls
                idPrefix="est-rec"
                value={recWorkload}
                onChange={setRecWorkload}
              />

              <OffloadControls
                idPrefix="est-rec"
                engine={recEngine}
                value={recOffload}
                onChange={setRecOffload}
              />

              <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                    Search Space
                  </span>
                  <label
                    htmlFor="est-rec-joint-search"
                    className="flex items-center gap-2 text-xs font-semibold text-theme-text cursor-pointer"
                  >
                    <input
                      id="est-rec-joint-search"
                      type="checkbox"
                      checked={recJointSearch}
                      onChange={(e) => setRecJointSearch(e.target.checked)}
                      className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)]"
                    />
                    <span>Joint topology &amp; KV optimization search</span>
                  </label>
                </div>
                <div className="grid gap-3 md:grid-cols-3 items-end">
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-theme-text">Presets</div>
                    <div className="flex flex-wrap gap-3">
                      {ALL_PRESETS.map((preset) => (
                        <label
                          key={preset}
                          className="flex items-center gap-1.5 text-xs text-theme-text cursor-pointer"
                        >
                          <input
                            type="checkbox"
                            checked={recPresets.includes(preset)}
                            onChange={() => handleToggleRecPreset(preset)}
                            className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)]"
                          />
                          <span className="font-mono">{preset}</span>
                        </label>
                      ))}
                    </div>
                  </div>
                  <div>
                    <FieldLabel htmlFor="est-rec-max-gpus">Max Total GPUs</FieldLabel>
                    <TextInput
                      id="est-rec-max-gpus"
                      type="number"
                      min={1}
                      placeholder={acceleratorLimitPlaceholder(selectedRecClusterHealthyGpus)}
                      value={recMaxTotalGpus}
                      onChange={(e) => setRecMaxTotalGpus(e.target.value)}
                    />
                    <p className="mt-1 text-[11px] text-theme-muted">
                      {selectedRecClusterHealthyGpus
                        ? `Cluster healthy cap: ${selectedRecClusterHealthyGpus} GPUs`
                        : `Default limit: ${SIMULATION_WORKLOAD_DEFAULTS.maxTotalGpus} GPUs`}
                    </p>
                  </div>
                  <div>
                    <FieldLabel htmlFor="est-rec-gpus-per-node">GPUs Per Node</FieldLabel>
                    <TextInput
                      id="est-rec-gpus-per-node"
                      type="number"
                      min={1}
                      value={recGpusPerNode}
                      onChange={(e) => setRecGpusPerNode(e.target.value)}
                    />
                  </div>
                </div>

                <details className="rounded-lg border border-theme-border bg-theme-bg px-3 py-2">
                  <summary className="cursor-pointer text-xs font-semibold text-theme-text select-none">
                    Optional Per-Role Search Bounds (worker / prefill / decode)
                  </summary>
                  <div className="mt-3 space-y-3">
                    <RoleBoundsGrid
                      idPrefix="est-rec-bound-worker"
                      title="Worker Bounds"
                      value={recWorkerBounds}
                      onChange={setRecWorkerBounds}
                    />
                    <RoleBoundsGrid
                      idPrefix="est-rec-bound-prefill"
                      title="Prefill Bounds"
                      value={recPrefillBounds}
                      onChange={setRecPrefillBounds}
                    />
                    <RoleBoundsGrid
                      idPrefix="est-rec-bound-decode"
                      title="Decode Bounds"
                      value={recDecodeBounds}
                      onChange={setRecDecodeBounds}
                    />
                  </div>
                </details>
              </div>

              <FormError message={recError} />

              <Button type="submit" variant="primary" size="md" isLoading={recLoading}>
                Recommend Topologies
              </Button>
            </form>

            {(recResult || recApiError) && (
              <div data-testid="estimate-recommend-result" className="mt-6 space-y-4">
                <CandidateComparisonCards
                  candidates={recResult?.candidates ?? []}
                  excludedCandidates={recResult?.excludedCandidates}
                  defaultsApplied={recResult?.defaultsApplied}
                  warnings={recResult?.warnings}
                  error={recApiError}
                  selectedCandidateId={selectedCandidateId}
                  onSelectCandidate={(id) => setSelectedCandidateId(id)}
                  onApplyCandidate={(cand) => recResult && applyCandidate(recResult, cand)}
                  isSyntheticDefaults={
                    isUsingSyntheticWorkloadDefaults(recWorkload) ||
                    Boolean(recResult?.defaultsApplied?.length)
                  }
                  runId={recResult?.runId}
                  strategy={recResult?.strategy}
                  objective={recResult?.objective}
                  model={recResult?.model}
                  gpuSku={recResult?.gpuSku}
                />

                {recResult && recResult.candidates.length > 0 && (
                  <div className="overflow-x-auto rounded-lg border border-theme-border">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead className="bg-theme-bg border-b border-theme-border text-theme-muted uppercase tracking-wide">
                        <tr>
                          <th className="px-3 py-2.5 font-semibold">Rank</th>
                          <th className="px-3 py-2.5 font-semibold">Topology</th>
                          <th className="px-3 py-2.5 font-semibold text-right">GPUs</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Latency (TTFT / TPOT / E2E)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Throughput / RPS</th>
                          <th className="px-3 py-2.5 font-semibold">Feasible Capacity</th>
                          <th className="px-3 py-2.5 font-semibold">SLA</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-theme-border bg-theme-card">
                        {recResult.candidates.map((cand) => (
                          <tr
                            key={`${cand.rank}-${cand.preset}-${cand.engine}-${cand.quantization}`}
                            data-testid={`estimate-candidate-row-${cand.rank}`}
                            data-preset={cand.preset}
                            className="hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
                          >
                            <td className="px-3 py-3 font-mono tabular-nums font-semibold text-theme-text align-top">
                              #{cand.rank}
                            </td>
                            <td className="px-3 py-3 space-y-1 align-top">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <Badge tone="brand" size="xs" className="font-mono">
                                  {cand.preset}
                                </Badge>
                                <Badge tone="neutral" size="xs" className="font-mono">
                                  {cand.engine}
                                </Badge>
                                <Badge tone="neutral" size="xs" className="font-mono">
                                  {cand.quantization}
                                </Badge>
                              </div>
                              <div className="font-mono text-theme-text">
                                {formatRolesSummary(cand.preset, cand.roles)}
                              </div>
                              {cand.notes && cand.notes.length > 0 && (
                                <div className="text-[11px] text-theme-muted max-w-xs">
                                  {cand.notes.join(' · ')}
                                </div>
                              )}
                            </td>
                            <td className="px-3 py-3 text-right font-mono tabular-nums font-semibold text-theme-text align-top">
                              {cand.totalGpus}
                            </td>
                            <td className="px-3 py-3 text-right font-mono tabular-nums text-theme-text align-top whitespace-nowrap">
                              <div>{cand.predictedMetrics.ttftMs.toFixed(1)} ms TTFT</div>
                              <div className="text-theme-muted">
                                {cand.predictedMetrics.tpotMs.toFixed(1)} ms TPOT ·{' '}
                                {cand.predictedMetrics.e2eMs.toFixed(0)} ms E2E
                              </div>
                            </td>
                            <td className="px-3 py-3 text-right font-mono tabular-nums text-theme-text align-top whitespace-nowrap">
                              <div>{cand.predictedMetrics.throughputTokensPerSec.toFixed(1)} tok/s</div>
                              <div className="text-theme-muted">
                                {cand.predictedMetrics.requestRateRps.toFixed(2)} req/s
                              </div>
                            </td>
                            <td className="px-3 py-3 font-mono tabular-nums text-theme-muted align-top whitespace-nowrap">
                              <div className="text-theme-text">
                                c={cand.feasibleCapacity.maxConcurrency} ·{' '}
                                {cand.feasibleCapacity.maxRequestRateRps.toFixed(2)} req/s
                              </div>
                              <div>
                                {cand.feasibleCapacity.maxThroughputTokensPerSec.toFixed(0)} tok/s (limit:{' '}
                                {cand.feasibleCapacity.limitingMetric})
                              </div>
                            </td>
                            <td className="px-3 py-3 align-top">
                              <StatusBadge
                                status={cand.slaMet ? 'ready' : 'warning'}
                                label={cand.slaMet ? 'SLA Met' : 'SLA Missed'}
                                size="xs"
                              />
                            </td>
                            <td className="px-3 py-3 text-right align-top">
                              <Button
                                type="button"
                                variant="secondary"
                                size="xs"
                                onClick={() => applyCandidate(recResult, cand)}
                              >
                                <span>Apply to Dynamo Deploy</span>
                                <ArrowRight className="h-3 w-3" aria-hidden="true" />
                              </Button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </Panel>
        )}
      </div>

      {/* Persisted Run History */}
      <Panel
        title="Run History"
        subtitle="Persisted AISimulate support, replay, and recommendation runs. Select any row to inspect request and result JSON."
        padding="none"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <SelectInput
              aria-label="Filter run history by kind"
              value={runFilterKind}
              onChange={(e) => setRunFilterKind(e.target.value as EstimateRunKind | '')}
              className="min-h-8 py-1 text-xs w-auto"
            >
              <option value="">All kinds</option>
              <option value="support">support</option>
              <option value="replay">replay</option>
              <option value="recommend">recommend</option>
            </SelectInput>
            <Button
              variant="secondary"
              size="xs"
              onClick={() => void loadRuns(runFilterKind)}
              isLoading={runsLoading}
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </Button>
          </div>
        }
      >
        {runsError && (
          <div className="p-4 border-b border-theme-border">
            <FormError message={runsError} />
          </div>
        )}
        {runs.length === 0 ? (
          <EmptyState
            icon={<History className="h-5 w-5" />}
            title="No estimate runs recorded yet"
            description="Run a Support Check, Fixed Replay, or Topology Recommend query above to populate history."
          />
        ) : (
          <div className="divide-y divide-theme-border" data-testid="estimate-run-history">
            {runs.map((run) => (
              <button
                key={run.id}
                type="button"
                onClick={() => void handleInspectRun(run.id)}
                className="w-full min-h-[52px] px-5 py-3 flex flex-wrap items-center justify-between gap-3 text-left hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <div className="min-w-0 flex flex-wrap items-center gap-2">
                  <Badge tone="brand" size="xs" className="font-mono">
                    {run.kind}
                  </Badge>
                  <span className="font-mono text-xs font-semibold text-theme-text truncate">
                    {run.model}
                  </span>
                  <StatusBadge status={run.status} size="xs" />
                  <span className="text-xs font-mono text-theme-muted">{run.runtimeProfile}</span>
                  {run.engineVersion && (
                    <Badge tone="neutral" size="xs" className="font-mono">
                      v{run.engineVersion}
                    </Badge>
                  )}
                </div>
                <div className="flex items-center gap-2 text-xs text-theme-muted shrink-0">
                  <span className="font-mono tabular-nums">
                    {new Date(run.createdAt).toLocaleString()}
                  </span>
                  <ChevronRight className="h-4 w-4" aria-hidden="true" />
                </div>
              </button>
            ))}
          </div>
        )}
      </Panel>

      {drawerOpen && (
        <RunDetailDrawer
          run={selectedRun}
          loading={drawerLoading}
          error={drawerError}
          onClose={() => {
            setDrawerOpen(false);
            setSelectedRun(null);
            setDrawerError('');
          }}
        />
      )}

      <ModelPickerModal
        open={pickerTarget !== null}
        onClose={() => setPickerTarget(null)}
        onSelect={(picked) => {
          const validQuant =
            picked.dtype === 'bf16' ||
            picked.dtype === 'fp16' ||
            picked.dtype === 'fp8' ||
            picked.dtype === 'int8' ||
            picked.dtype === 'int4' ||
            picked.dtype === 'fp32'
              ? picked.dtype
              : undefined;
          if (pickerTarget === 'support') {
            setSupportModel(picked.repoId);
            if (picked.defaultEngine) setSupportEngine(picked.defaultEngine);
            if (picked.defaultPreset) setSupportPreset(picked.defaultPreset);
            if (validQuant) setSupportQuant(validQuant);
          } else if (pickerTarget === 'replay') {
            setReplayModel(picked.repoId);
            if (picked.defaultEngine) setReplayEngine(picked.defaultEngine);
            if (picked.defaultPreset) setReplayPreset(picked.defaultPreset);
            if (validQuant) setReplayQuant(validQuant);
          } else if (pickerTarget === 'recommend') {
            setRecModel(picked.repoId);
            if (picked.defaultEngine) setRecEngine(picked.defaultEngine);
            if (validQuant) setRecQuant(validQuant);
          }
        }}
      />
    </div>
  );
}

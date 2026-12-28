// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type {
  ClusterRecord,
  DeploymentRoles,
  EstimateEngine,
  EstimateOffloadConfig,
  EstimatePreset,
  EstimateQuantization,
  EstimateSLAConfig,
  EstimateWorkloadConfig,
} from '../api/client';
import type { SLOFormState } from '../features/simulation/sloUtils';

export const SIMULATION_WORKLOAD_DEFAULTS = {
  inputTokens: 1024,
  outputTokens: 128,
  cachedPrefixTokens: 0,
  targetConcurrency: 10,
  maxTotalGpus: 32,
  defaultJointOffloadGiB: 64,
  defaultRequestRate: 4,
} as const;

export const SYNTHETIC_DEFAULTS_NOTICE = 'Synthetic defaults — not measured traffic';

export type SimulationLoadMode = 'concurrency' | 'rate';

export interface WorkloadFormState {
  inputTokens: string;
  outputTokens: string;
  loadMode: SimulationLoadMode;
  targetConcurrency: string;
  targetRequestRate: string;
  cachedPrefixTokens: string;
  randomRangeRatio: string;
  seed: string;
}

export interface SharedWorkloadProfile {
  inputTokens: number;
  outputTokens: number;
  cachedPrefixTokens: number;
  loadMode: SimulationLoadMode;
  targetConcurrency?: number;
  targetRequestRate?: number;
  randomRangeRatio?: number;
  seed?: number;
  sla?: EstimateSLAConfig;
}

export interface ReestimatePrefill {
  id: string;
  targetTab: 'replay' | 'recommend';
  clusterId?: string;
  model: string;
  preset: EstimatePreset;
  engine: EstimateEngine;
  quantization?: EstimateQuantization;
  gpuSku?: string;
  roles: DeploymentRoles;
  workload: SharedWorkloadProfile;
  offload?: EstimateOffloadConfig;
  sourceLabel?: string;
  sourcePlanId?: string;
}

export interface SimulationWorkloadPrefill {
  id: string;
  sourceLabel: string;
  deploymentId?: string;
  deploymentName?: string;
  workload: SharedWorkloadProfile;
}

export function acceleratorLimitPlaceholder(healthyGpus?: number): string {
  if (typeof healthyGpus === 'number' && Number.isFinite(healthyGpus) && healthyGpus > 0) {
    return String(Math.min(SIMULATION_WORKLOAD_DEFAULTS.maxTotalGpus, Math.floor(healthyGpus)));
  }
  return String(SIMULATION_WORKLOAD_DEFAULTS.maxTotalGpus);
}

export function computeClusterHealthyGpus(cluster?: ClusterRecord | null): number | undefined {
  if (!cluster) return undefined;
  let allocatable = 0;
  for (const group of cluster.gpus || []) {
    if (group.allocatableGpus > 0) {
      allocatable += group.allocatableGpus;
    }
  }
  if (cluster.nodeSummary && cluster.nodeSummary.totalNodes > 0) {
    const healthyNodes = Math.min(cluster.nodeSummary.readyNodes, cluster.nodeSummary.schedulableNodes);
    if (healthyNodes <= 0) return undefined;
    if (healthyNodes < cluster.nodeSummary.totalNodes && allocatable > 0) {
      const scaled = Math.floor((allocatable * healthyNodes) / cluster.nodeSummary.totalNodes);
      return scaled > 0 ? scaled : undefined;
    }
  }
  return allocatable > 0 ? allocatable : undefined;
}

export function createDefaultWorkloadForm(): WorkloadFormState {
  return {
    inputTokens: String(SIMULATION_WORKLOAD_DEFAULTS.inputTokens),
    outputTokens: String(SIMULATION_WORKLOAD_DEFAULTS.outputTokens),
    loadMode: 'concurrency',
    targetConcurrency: String(SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency),
    targetRequestRate: '',
    cachedPrefixTokens: String(SIMULATION_WORKLOAD_DEFAULTS.cachedPrefixTokens),
    randomRangeRatio: '0',
    seed: '',
  };
}

export function isUsingSyntheticWorkloadDefaults(
  value: WorkloadFormState | SharedWorkloadProfile,
): boolean {
  const inputTokens =
    typeof value.inputTokens === 'string' ? Math.floor(Number(value.inputTokens)) : value.inputTokens;
  const outputTokens =
    typeof value.outputTokens === 'string' ? Math.floor(Number(value.outputTokens)) : value.outputTokens;
  const cachedPrefixTokens =
    typeof value.cachedPrefixTokens === 'string'
      ? Math.floor(Number(value.cachedPrefixTokens || 0))
      : value.cachedPrefixTokens;
  const isDefaultTokens =
    inputTokens === SIMULATION_WORKLOAD_DEFAULTS.inputTokens &&
    outputTokens === SIMULATION_WORKLOAD_DEFAULTS.outputTokens &&
    cachedPrefixTokens === SIMULATION_WORKLOAD_DEFAULTS.cachedPrefixTokens;
  if (!isDefaultTokens) return false;
  if (value.loadMode === 'rate') {
    const rate =
      typeof value.targetRequestRate === 'string'
        ? Number(value.targetRequestRate)
        : (value.targetRequestRate ?? 0);
    return !(Number.isFinite(rate) && rate > 0);
  }
  const conc =
    typeof value.targetConcurrency === 'string'
      ? Math.floor(Number(value.targetConcurrency))
      : (value.targetConcurrency ?? SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency);
  return conc === SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency;
}

export function validateSimulationLoadValue(mode: SimulationLoadMode, raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) {
    return mode === 'concurrency'
      ? 'Target concurrency must be a positive integer (>= 1).'
      : 'Target request rate (QPS) must be a positive number (> 0).';
  }
  const parsed = Number(trimmed);
  if (mode === 'concurrency') {
    if (!Number.isFinite(parsed) || !Number.isInteger(parsed) || parsed < 1) {
      return 'Target concurrency must be a positive integer (>= 1).';
    }
    return null;
  }
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return 'Target request rate (QPS) must be a positive number (> 0).';
  }
  return null;
}

function asPositiveInt(value: unknown): number | undefined {
  const n = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : NaN;
  if (!Number.isFinite(n) || n < 1) return undefined;
  return Math.floor(n);
}

function asNonNegativeInt(value: unknown): number | undefined {
  const n = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : NaN;
  if (!Number.isFinite(n) || n < 0) return undefined;
  return Math.floor(n);
}

function asPositiveFloat(value: unknown): number | undefined {
  const n = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : NaN;
  if (!Number.isFinite(n) || n <= 0) return undefined;
  return n;
}

function normalizeSlaObject(raw: unknown): EstimateSLAConfig | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const obj = raw as Record<string, unknown>;
  const sla: EstimateSLAConfig = {};
  const ttft = asPositiveFloat(obj.ttftTargetMs);
  const tpot = asPositiveFloat(obj.tpotTargetMs);
  const itl = asPositiveFloat(obj.itlTargetMs);
  const e2e = asPositiveFloat(obj.e2eTargetMs);
  if (ttft !== undefined) sla.ttftTargetMs = ttft;
  if (tpot !== undefined) sla.tpotTargetMs = tpot;
  if (itl !== undefined) sla.itlTargetMs = itl;
  if (e2e !== undefined) sla.e2eTargetMs = e2e;
  return Object.keys(sla).length > 0 ? sla : undefined;
}

export function normalizeSharedWorkload(
  raw?: Partial<EstimateWorkloadConfig> | Record<string, unknown> | null,
  explicitSla?: EstimateSLAConfig,
): SharedWorkloadProfile {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const inputTokens = asPositiveInt(obj.inputTokens) ?? SIMULATION_WORKLOAD_DEFAULTS.inputTokens;
  const outputTokens = asPositiveInt(obj.outputTokens) ?? SIMULATION_WORKLOAD_DEFAULTS.outputTokens;
  const cachedPrefixTokens = Math.min(
    inputTokens,
    asNonNegativeInt(obj.cachedPrefixTokens) ?? SIMULATION_WORKLOAD_DEFAULTS.cachedPrefixTokens,
  );
  const rate = asPositiveFloat(obj.targetRequestRate);
  const conc = asPositiveInt(obj.targetConcurrency);

  const loadMode: SimulationLoadMode = rate !== undefined && conc === undefined ? 'rate' : 'concurrency';
  const ratioRaw = typeof obj.randomRangeRatio === 'number' ? obj.randomRangeRatio : Number(obj.randomRangeRatio);
  const randomRangeRatio =
    Number.isFinite(ratioRaw) && ratioRaw > 0 && ratioRaw <= 1 ? ratioRaw : undefined;
  const seedRaw = typeof obj.seed === 'number' ? obj.seed : typeof obj.seed === 'string' && obj.seed.trim() !== '' ? Number(obj.seed) : NaN;
  const seed = Number.isFinite(seedRaw) ? Math.trunc(seedRaw) : undefined;
  const sla = normalizeSlaObject(explicitSla ?? obj.sla);

  const profile: SharedWorkloadProfile = {
    inputTokens,
    outputTokens,
    cachedPrefixTokens,
    loadMode,
  };
  if (loadMode === 'rate' && rate !== undefined) {
    profile.targetRequestRate = rate;
  } else {
    profile.targetConcurrency = conc ?? SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency;
  }
  if (randomRangeRatio !== undefined) profile.randomRangeRatio = randomRangeRatio;
  if (seed !== undefined) profile.seed = seed;
  if (sla) profile.sla = sla;
  return profile;
}

export function workloadFormToSharedProfile(
  form: WorkloadFormState,
  sla?: EstimateSLAConfig,
): SharedWorkloadProfile {
  const inputTokens = asPositiveInt(form.inputTokens) ?? SIMULATION_WORKLOAD_DEFAULTS.inputTokens;
  const outputTokens = asPositiveInt(form.outputTokens) ?? SIMULATION_WORKLOAD_DEFAULTS.outputTokens;
  const cachedPrefixTokens = Math.min(
    inputTokens,
    asNonNegativeInt(form.cachedPrefixTokens) ?? SIMULATION_WORKLOAD_DEFAULTS.cachedPrefixTokens,
  );
  const ratio = Number(form.randomRangeRatio);
  const randomRangeRatio = Number.isFinite(ratio) && ratio > 0 && ratio <= 1 ? ratio : undefined;
  const seedTrimmed = form.seed.trim();
  const parsedSeed = seedTrimmed !== '' ? Math.trunc(Number(seedTrimmed)) : NaN;
  const seed = Number.isFinite(parsedSeed) ? parsedSeed : undefined;

  const profile: SharedWorkloadProfile = {
    inputTokens,
    outputTokens,
    cachedPrefixTokens,
    loadMode: form.loadMode,
  };
  if (form.loadMode === 'rate') {
    profile.targetRequestRate =
      asPositiveFloat(form.targetRequestRate) ?? SIMULATION_WORKLOAD_DEFAULTS.defaultRequestRate;
  } else {
    profile.targetConcurrency =
      asPositiveInt(form.targetConcurrency) ?? SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency;
  }
  if (randomRangeRatio !== undefined) profile.randomRangeRatio = randomRangeRatio;
  if (seed !== undefined) profile.seed = seed;
  const normalizedSla = normalizeSlaObject(sla);
  if (normalizedSla) profile.sla = normalizedSla;
  return profile;
}

export function sharedWorkloadToFormState(profile: SharedWorkloadProfile): WorkloadFormState {
  const norm = normalizeSharedWorkload(profile as unknown as Record<string, unknown>, profile.sla);
  return {
    inputTokens: String(norm.inputTokens),
    outputTokens: String(norm.outputTokens),
    loadMode: norm.loadMode,
    targetConcurrency:
      norm.loadMode === 'concurrency'
        ? String(norm.targetConcurrency ?? SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency)
        : '',
    targetRequestRate:
      norm.loadMode === 'rate'
        ? String(norm.targetRequestRate ?? SIMULATION_WORKLOAD_DEFAULTS.defaultRequestRate)
        : '',
    cachedPrefixTokens: String(norm.cachedPrefixTokens),
    randomRangeRatio: norm.randomRangeRatio !== undefined ? String(norm.randomRangeRatio) : '0',
    seed: norm.seed !== undefined ? String(norm.seed) : '',
  };
}

export function sharedWorkloadToEstimateConfig(profile: SharedWorkloadProfile): EstimateWorkloadConfig {
  const payload: EstimateWorkloadConfig = {
    inputTokens: profile.inputTokens,
    outputTokens: profile.outputTokens,
  };
  if (profile.loadMode === 'rate' && profile.targetRequestRate && profile.targetRequestRate > 0) {
    payload.targetRequestRate = profile.targetRequestRate;
  } else {
    payload.targetConcurrency =
      profile.targetConcurrency && profile.targetConcurrency >= 1
        ? Math.floor(profile.targetConcurrency)
        : SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency;
  }
  if (profile.cachedPrefixTokens > 0) {
    payload.cachedPrefixTokens = profile.cachedPrefixTokens;
  }
  if (profile.randomRangeRatio !== undefined && profile.randomRangeRatio > 0) {
    payload.randomRangeRatio = profile.randomRangeRatio;
  }
  if (profile.seed !== undefined && Number.isFinite(profile.seed)) {
    payload.seed = Math.trunc(profile.seed);
  }
  return payload;
}

export function sharedWorkloadToPlanObject(profile: SharedWorkloadProfile): Record<string, unknown> {
  const obj: Record<string, unknown> = {
    inputTokens: profile.inputTokens,
    outputTokens: profile.outputTokens,
    cachedPrefixTokens: profile.cachedPrefixTokens,
  };
  if (profile.loadMode === 'rate' && profile.targetRequestRate && profile.targetRequestRate > 0) {
    obj.targetRequestRate = profile.targetRequestRate;
  } else {
    obj.targetConcurrency =
      profile.targetConcurrency && profile.targetConcurrency >= 1
        ? Math.floor(profile.targetConcurrency)
        : SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency;
  }
  if (profile.randomRangeRatio !== undefined && profile.randomRangeRatio > 0) {
    obj.randomRangeRatio = profile.randomRangeRatio;
  }
  if (profile.seed !== undefined && Number.isFinite(profile.seed)) {
    obj.seed = Math.trunc(profile.seed);
  }
  if (profile.sla && Object.keys(profile.sla).length > 0) {
    obj.sla = { ...profile.sla };
  }
  return obj;
}

export function sharedWorkloadToSimulationSloForm(sla?: EstimateSLAConfig): Partial<SLOFormState> {
  if (!sla) return {};
  const out: Partial<SLOFormState> = {};
  if (sla.ttftTargetMs && sla.ttftTargetMs > 0) out.avgTtftMs = String(sla.ttftTargetMs);
  if (sla.tpotTargetMs && sla.tpotTargetMs > 0) out.avgTpotMs = String(sla.tpotTargetMs);
  if (sla.e2eTargetMs && sla.e2eTargetMs > 0) out.avgE2eMs = String(sla.e2eTargetMs);
  return out;
}

export function estimateConcurrencyFromWorkload(profile: SharedWorkloadProfile): number {
  if (profile.loadMode === 'rate') {
    const qps =
      profile.targetRequestRate && profile.targetRequestRate > 0
        ? profile.targetRequestRate
        : 1;
    return Math.max(1, Math.min(1024, Math.round(qps * 3)));
  }
  return Math.max(
    1,
    Math.min(1024, Math.floor(profile.targetConcurrency ?? SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency)),
  );
}

export function formatWorkloadSummary(profile: SharedWorkloadProfile): string {
  const load =
    profile.loadMode === 'rate'
      ? `QPS=${profile.targetRequestRate ?? SIMULATION_WORKLOAD_DEFAULTS.defaultRequestRate}`
      : `C=${profile.targetConcurrency ?? SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency}`;
  const parts = [
    `${profile.inputTokens} in / ${profile.outputTokens} out`,
    `prefix ${profile.cachedPrefixTokens}`,
    load,
  ];
  if (profile.sla) {
    const slaParts: string[] = [];
    if (profile.sla.ttftTargetMs) slaParts.push(`TTFT<=${profile.sla.ttftTargetMs}ms`);
    if (profile.sla.tpotTargetMs) slaParts.push(`TPOT<=${profile.sla.tpotTargetMs}ms`);
    if (profile.sla.itlTargetMs) slaParts.push(`ITL<=${profile.sla.itlTargetMs}ms`);
    if (profile.sla.e2eTargetMs) slaParts.push(`E2E<=${profile.sla.e2eTargetMs}ms`);
    if (slaParts.length > 0) parts.push(`SLA ${slaParts.join(', ')}`);
  }
  return parts.join(' · ');
}

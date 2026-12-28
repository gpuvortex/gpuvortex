// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type {
  DeploymentRoles,
  EstimateDeployPrefill,
  EstimateEngine,
  EstimateOffloadConfig,
  EstimatePredictedMetrics,
  EstimatePreset,
  EstimateRecommendationCandidate,
  RoleConfig,
} from '../../api/client';

export interface EstimateOrigin {
  sourceKind: 'replay' | 'recommend';
  runId?: string;
  selectedCandidateId?: string;
  model: string;
  preset: EstimatePreset;
  engine: EstimateEngine;
  quantization?: 'bf16' | 'fp16' | 'fp8' | 'int8' | 'int4';
  gpuSku?: string;
  roles: DeploymentRoles;
  totalGpus?: number;
  score?: number;
  predictedMetrics?: EstimatePredictedMetrics;
  offload?: EstimateOffloadConfig;
  establishedOptimizations?: string[];
  summary?: string;
}

export interface OriginDriftResult {
  isStale: boolean;
  reasons: string[];
}

export interface TopologyTransitionState {
  replicas: number;
  tp: number;
  prefillRole: RoleConfig;
  decodeRole: RoleConfig;
  defaultRole: RoleConfig;
}

export interface TopologyTransitionResult {
  replicas: number;
  tp: number;
  prefillRole: RoleConfig;
  decodeRole: RoleConfig;
}

function normInt(val: number | undefined, fallback: number): number {
  const n = Math.floor(val ?? fallback);
  return Number.isFinite(n) ? n : fallback;
}

function diffRole(
  roleName: string,
  originRole: RoleConfig | undefined,
  currentRole: RoleConfig | undefined,
  reasons: string[],
) {
  if (!originRole && !currentRole) return;
  if (!originRole || !currentRole) {
    reasons.push(`${roleName} role changed`);
    return;
  }
  if (normInt(originRole.replicas, 1) !== normInt(currentRole.replicas, 1)) {
    reasons.push(`${roleName} replicas ${normInt(originRole.replicas, 1)} → ${normInt(currentRole.replicas, 1)}`);
  }
  if (normInt(originRole.tensorParallelSize, 1) !== normInt(currentRole.tensorParallelSize, 1)) {
    reasons.push(
      `${roleName} TP ${normInt(originRole.tensorParallelSize, 1)} → ${normInt(currentRole.tensorParallelSize, 1)}`,
    );
  }
  if (normInt(originRole.pipelineParallelSize, 1) !== normInt(currentRole.pipelineParallelSize, 1)) {
    reasons.push(
      `${roleName} PP ${normInt(originRole.pipelineParallelSize, 1)} → ${normInt(currentRole.pipelineParallelSize, 1)}`,
    );
  }
  if (normInt(originRole.dataParallelSize, 1) !== normInt(currentRole.dataParallelSize, 1)) {
    reasons.push(
      `${roleName} DP ${normInt(originRole.dataParallelSize, 1)} → ${normInt(currentRole.dataParallelSize, 1)}`,
    );
  }
  if (normInt(originRole.expertParallelSize, 0) !== normInt(currentRole.expertParallelSize, 0)) {
    reasons.push(
      `${roleName} EP ${normInt(originRole.expertParallelSize, 0)} → ${normInt(currentRole.expertParallelSize, 0)}`,
    );
  }
}

export function evaluateEstimateOriginDrift(
  origin: EstimateOrigin | null,
  current: {
    model: string;
    preset: EstimatePreset;
    engine: EstimateEngine;
    quantization: string;
    replicas: number;
    tp: number;
    roles?: DeploymentRoles;
    prefillRole: RoleConfig;
    decodeRole: RoleConfig;
  },
): OriginDriftResult {
  if (!origin) return { isStale: false, reasons: [] };
  const reasons: string[] = [];

  if (origin.model.trim() !== current.model.trim()) {
    reasons.push(`model ${origin.model} → ${current.model}`);
  }
  if (origin.preset !== current.preset) {
    reasons.push(`preset ${origin.preset} → ${current.preset}`);
  }
  if (origin.engine !== current.engine) {
    reasons.push(`engine ${origin.engine} → ${current.engine}`);
  }
  if (origin.quantization && origin.quantization !== current.quantization) {
    reasons.push(`quantization ${origin.quantization} → ${current.quantization}`);
  }

  if (origin.preset === current.preset) {
    if (current.preset === 'dynamo-disagg') {
      diffRole('prefill', origin.roles.prefill, current.prefillRole, reasons);
      diffRole('decode', origin.roles.decode, current.decodeRole, reasons);
    } else {
      const originWorker = origin.roles.worker ?? {
        replicas: current.replicas,
        tensorParallelSize: current.tp,
        pipelineParallelSize: 1,
        dataParallelSize: 1,
        expertParallelSize: 0,
      };
      const currentWorker = current.roles?.worker ?? {
        replicas: current.replicas,
        tensorParallelSize: current.tp,
        pipelineParallelSize: 1,
        dataParallelSize: 1,
        expertParallelSize: 0,
      };
      diffRole('worker', originWorker, currentWorker, reasons);
    }
  }

  return {
    isStale: reasons.length > 0,
    reasons,
  };
}

export function transitionTopologyPreset(
  prevPreset: EstimatePreset,
  nextPreset: EstimatePreset,
  state: TopologyTransitionState,
): TopologyTransitionResult {
  const safeReplicas = Math.max(1, Math.floor(state.replicas || 1));
  const safeTP = Math.max(1, Math.floor(state.tp || 1));

  if (prevPreset === nextPreset) {
    return {
      replicas: safeReplicas,
      tp: safeTP,
      prefillRole: state.prefillRole,
      decodeRole: state.decodeRole,
    };
  }

  // Non-disagg -> dynamo-disagg: carry worker TP and replicas into prefill/decode defaults.
  if (prevPreset !== 'dynamo-disagg' && nextPreset === 'dynamo-disagg') {
    return {
      replicas: safeReplicas,
      tp: safeTP,
      prefillRole: {
        ...state.defaultRole,
        ...state.prefillRole,
        replicas: Math.max(1, Math.floor(state.prefillRole.replicas || 1)),
        tensorParallelSize: safeTP,
      },
      decodeRole: {
        ...state.defaultRole,
        ...state.decodeRole,
        replicas: safeReplicas,
        tensorParallelSize: safeTP,
      },
    };
  }

  // dynamo-disagg -> non-disagg: carry decode TP and replicas back into worker controls.
  if (prevPreset === 'dynamo-disagg' && nextPreset !== 'dynamo-disagg') {
    const decodeReplicas = Math.max(1, Math.floor(state.decodeRole.replicas || safeReplicas));
    const decodeTP = Math.max(1, Math.floor(state.decodeRole.tensorParallelSize || safeTP));
    return {
      replicas: decodeReplicas,
      tp: decodeTP,
      prefillRole: state.prefillRole,
      decodeRole: state.decodeRole,
    };
  }

  // Switching between non-disagg presets preserves TP and replicas as-is.
  return {
    replicas: safeReplicas,
    tp: safeTP,
    prefillRole: state.prefillRole,
    decodeRole: state.decodeRole,
  };
}

export function buildEstimateOriginFromPrefill(prefill: EstimateDeployPrefill): EstimateOrigin | null {
  if (prefill.sourceKind !== 'replay' && prefill.sourceKind !== 'recommend') {
    return null;
  }
  return {
    sourceKind: prefill.sourceKind,
    runId: prefill.runId,
    selectedCandidateId: prefill.selectedCandidateId,
    model: prefill.model,
    preset: prefill.preset,
    engine: prefill.engine,
    quantization: prefill.quantization,
    gpuSku: prefill.gpuSku,
    roles: prefill.roles,
    totalGpus: prefill.totalGpus,
    score: prefill.score,
    predictedMetrics: prefill.predictedMetrics,
    offload: prefill.offload,
    establishedOptimizations: prefill.establishedOptimizations,
    summary: prefill.summary,
  };
}

export function buildEstimateOriginFromCandidate(
  cand: EstimateRecommendationCandidate,
  context: {
    model: string;
    runId?: string;
    selectedCandidateId?: string;
    gpuSku?: string;
  },
): EstimateOrigin {
  const quant =
    cand.quantization === 'bf16' ||
    cand.quantization === 'fp16' ||
    cand.quantization === 'fp8' ||
    cand.quantization === 'int8' ||
    cand.quantization === 'int4'
      ? cand.quantization
      : undefined;
  return {
    sourceKind: 'recommend',
    runId: context.runId,
    selectedCandidateId: context.selectedCandidateId,
    model: context.model,
    preset: cand.preset,
    engine: cand.engine,
    quantization: quant,
    gpuSku: context.gpuSku,
    roles: cand.roles,
    totalGpus: cand.totalGpus,
    score: cand.score,
    predictedMetrics: cand.predictedMetrics,
    offload: cand.offload,
    establishedOptimizations: cand.establishedOptimizations,
    summary: `Rank #${cand.rank} · ${cand.totalGpus} GPUs · TTFT ${cand.predictedMetrics.ttftMs.toFixed(1)} ms · TPOT ${cand.predictedMetrics.tpotMs.toFixed(1)} ms`,
  };
}

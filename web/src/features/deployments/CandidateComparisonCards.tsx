// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { ArrowRight, ChevronDown, Cpu, Info, TriangleAlert } from 'lucide-react';
import type {
  DeploymentRoles,
  EstimateExcludedCandidateSummary,
  EstimatePreset,
  EstimateRecommendationCandidate,
  RoleConfig,
} from '../../api/client';
import { SYNTHETIC_DEFAULTS_NOTICE } from '../../lib/simulationWorkloadDefaults';
import { Badge, Button, EmptyState, StatusBadge, cx } from '../../ui';
import { OptimizationBreakdown } from './OptimizationBreakdown';

export interface CandidateComparisonError {
  status?: number;
  code?: string;
  message: string;
}

export interface CandidateComparisonCardsProps {
  candidates: EstimateRecommendationCandidate[];
  excludedCandidates?: EstimateExcludedCandidateSummary[];
  defaultsApplied?: string[];
  warnings?: string[];
  error?: CandidateComparisonError | null;
  selectedCandidateId?: string;
  onSelectCandidate?: (candidateId: string, candidate: EstimateRecommendationCandidate) => void;
  onApplyCandidate?: (candidate: EstimateRecommendationCandidate) => void;
  isSyntheticDefaults?: boolean;
  runId?: string;
  strategy?: string;
  objective?: string;
  model?: string;
  gpuSku?: string;
}

export function getCandidateId(cand: EstimateRecommendationCandidate): string {
  const offloadTag = cand.offload?.enabled ? '-offload' : '';
  return `cand-r${cand.rank}-${cand.preset}-${cand.engine}-${cand.quantization}-${cand.totalGpus}g${offloadTag}`;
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

export function CandidateComparisonCards({
  candidates,
  excludedCandidates = [],
  defaultsApplied = [],
  warnings = [],
  error,
  selectedCandidateId,
  onSelectCandidate,
  onApplyCandidate,
  isSyntheticDefaults = false,
  runId,
  strategy,
  objective,
  model,
  gpuSku,
}: CandidateComparisonCardsProps) {
  if (error) {
    return (
      <div
        role="alert"
        data-testid="candidate-comparison-error"
        className="rounded-lg border border-danger/40 bg-danger-bg px-4 py-4 text-xs text-danger space-y-1.5"
      >
        <div className="flex flex-wrap items-center gap-2 font-semibold">
          <TriangleAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>AISimulate Recommendation Failed</span>
          {error.status !== undefined && (
            <Badge tone="danger" size="xs" className="font-mono">
              HTTP {error.status}
            </Badge>
          )}
          {error.code && (
            <Badge tone="neutral" size="xs" className="font-mono">
              {error.code}
            </Badge>
          )}
        </div>
        <p className="font-mono leading-relaxed">{error.message}</p>
        <p className="text-theme-text">
          No candidate metrics were fabricated and no fallback draft was generated.
        </p>
      </div>
    );
  }

  const showSyntheticNotice = isSyntheticDefaults || defaultsApplied.length > 0;
  const selectedCand =
    candidates.find((cand) => getCandidateId(cand) === selectedCandidateId) ?? candidates[0] ?? null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="brand" size="xs">Simulated Recommendations</Badge>
          {model && <span className="font-mono text-theme-text">{model}</span>}
          {(gpuSku || objective || strategy) && (
            <span className="text-theme-muted">
              {[gpuSku, objective, strategy].filter(Boolean).join(' · ')}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono tabular-nums text-theme-muted">
            {candidates.length} candidate{candidates.length === 1 ? '' : 's'}
            {runId ? ` · ${runId}` : ''}
          </span>
          {onApplyCandidate && selectedCand && (
            <Button
              type="button"
              variant="primary"
              size="xs"
              data-testid="apply-selected-candidate-btn"
              onClick={() => onApplyCandidate(selectedCand)}
            >
              <span>Apply Selected to Deploy Plan</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
          )}
        </div>
      </div>

      {showSyntheticNotice && (
        <div
          role="note"
          data-testid="synthetic-defaults-notice"
          className="rounded-lg border border-warning/30 bg-warning-bg px-3.5 py-2.5 text-xs text-warning space-y-1"
        >
          <div className="flex items-center gap-1.5 font-semibold">
            <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{SYNTHETIC_DEFAULTS_NOTICE}</span>
          </div>
          {defaultsApplied.length > 0 && (
            <div className="font-mono text-[11px] leading-relaxed">
              {defaultsApplied.join(' · ')}
            </div>
          )}
        </div>
      )}

      {warnings.length > 0 && (
        <div className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1">
          {warnings.map((w) => (
            <div key={w} className="flex items-start gap-1.5">
              <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {candidates.length === 0 ? (
        <div data-testid="candidate-comparison-empty">
          <EmptyState
            icon={<Cpu className="h-5 w-5" />}
            title="Zero feasible candidates returned"
            description="AISimulate returned 0 candidates for the current search bounds and constraints. No fallback metrics or default draft were fabricated."
          />
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3" data-testid="candidate-comparison-cards">
          {candidates.map((cand) => {
            const candidateId = getCandidateId(cand);
            const isSelected = selectedCand ? getCandidateId(selectedCand) === candidateId : false;
            const scoreDisplay =
              typeof cand.score === 'number' && Number.isFinite(cand.score)
                ? cand.score.toFixed(1)
                : '—';

            return (
              <div
                key={candidateId}
                data-testid={`candidate-card-${cand.rank}`}
                data-candidate-id={candidateId}
                data-preset={cand.preset}
                data-selected={isSelected ? 'true' : 'false'}
                className={cx(
                  'rounded-lg border bg-theme-card p-4 flex flex-col gap-3 transition-colors duration-[120ms]',
                  isSelected ? 'border-accent bg-accent-tint/20' : 'border-theme-border',
                )}
              >
                <div className="flex items-start justify-between gap-2">
                  <label className="flex items-center gap-2 cursor-pointer min-w-0">
                    <input
                      type="radio"
                      name="joint-candidate-selection"
                      checked={isSelected}
                      onChange={() => onSelectCandidate?.(candidateId, cand)}
                      aria-label={`Select candidate #${cand.rank} ${cand.preset}`}
                      className="h-4 w-4 accent-[var(--brand-accent)] shrink-0"
                    />
                    <span className="font-mono text-sm font-semibold text-theme-text">
                      #{cand.rank}
                    </span>
                    <Badge tone="brand" size="xs" className="font-mono">
                      {cand.preset}
                    </Badge>
                    <Badge tone="neutral" size="xs" className="font-mono">
                      {cand.engine}
                    </Badge>
                  </label>
                  <StatusBadge
                    status={cand.slaMet ? 'ready' : 'warning'}
                    label={cand.slaMet ? 'SLA Met' : 'SLA Missed'}
                    size="xs"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Badge
                      tone="info"
                      size="xs"
                      className="font-mono tabular-nums"
                      data-testid={`candidate-score-${cand.rank}`}
                    >
                      Score {scoreDisplay}
                    </Badge>
                    <Badge tone="neutral" size="xs" className="font-mono tabular-nums">
                      {cand.totalGpus} GPU{cand.totalGpus === 1 ? '' : 's'}
                    </Badge>
                    <Badge tone="neutral" size="xs" className="font-mono">
                      {cand.quantization}
                    </Badge>
                    {cand.capacityAdapted && (
                      <Badge tone="warning" size="xs">
                        Adapted
                      </Badge>
                    )}
                  </div>
                </div>

                <div className="text-xs font-mono text-theme-text">
                  {formatRolesSummary(cand.preset, cand.roles)}
                </div>

                <div className="grid grid-cols-2 gap-2 rounded-lg border border-theme-border bg-theme-bg p-2.5 text-xs font-mono tabular-nums">
                  <div>
                    <div className="text-[11px] font-sans text-theme-muted">TTFT</div>
                    <div className="font-semibold text-theme-text">
                      {cand.predictedMetrics.ttftMs.toFixed(1)} ms
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-sans text-theme-muted">TPOT</div>
                    <div className="font-semibold text-theme-text">
                      {cand.predictedMetrics.tpotMs.toFixed(1)} ms
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-sans text-theme-muted">E2E</div>
                    <div className="font-semibold text-theme-text">
                      {cand.predictedMetrics.e2eMs.toFixed(0)} ms
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-sans text-theme-muted">Throughput</div>
                    <div className="font-semibold text-theme-text">
                      {cand.predictedMetrics.throughputTokensPerSec.toFixed(1)} tok/s
                    </div>
                  </div>
                </div>

                {cand.selectionReason && (
                  <p
                    data-testid={`candidate-selection-reason-${cand.rank}`}
                    className="text-[11px] leading-relaxed text-ready"
                  >
                    <span className="font-semibold">Selected:</span> {cand.selectionReason}
                  </p>
                )}

                {cand.alternativeReason && (
                  <p
                    data-testid={`candidate-alternative-reason-${cand.rank}`}
                    className="text-[11px] leading-relaxed text-theme-muted"
                  >
                    <span className="font-semibold text-theme-text">Why alternative:</span>{' '}
                    {cand.alternativeReason}
                  </p>
                )}

                <OptimizationBreakdown
                  title="Optimizations"
                  preset={cand.preset}
                  engine={cand.engine}
                  quantization={cand.quantization}
                  roles={cand.roles}
                  offload={cand.offload}
                  establishedOptimizations={cand.establishedOptimizations}
                  isValidated
                  compact
                  showOffItems={false}
                  testIdPrefix={`candidate-${cand.rank}-opt`}
                />

                {onApplyCandidate && (
                  <div className="mt-auto pt-1 flex justify-end">
                    <Button
                      type="button"
                      variant={isSelected ? 'primary' : 'secondary'}
                      size="xs"
                      data-testid={`candidate-apply-${cand.rank}`}
                      onClick={() => onApplyCandidate(cand)}
                    >
                      <span>Apply to Deploy Plan</span>
                      <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </Button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {excludedCandidates.length > 0 && (
        <details
          data-testid="excluded-candidates-section"
          className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 text-xs"
        >
          <summary className="cursor-pointer font-semibold text-theme-text select-none flex items-center gap-1.5 list-none">
            <ChevronDown className="h-3.5 w-3.5 text-theme-muted" aria-hidden="true" />
            <span>Excluded Candidates ({excludedCandidates.length})</span>
          </summary>
          <div className="mt-3 divide-y divide-theme-border rounded-lg border border-theme-border bg-theme-card overflow-hidden">
            {excludedCandidates.map((item, idx) => (
              <div
                key={`${item.preset}-${item.engine}-${item.totalGpus}-${idx}`}
                className="px-3 py-2 flex flex-wrap items-center justify-between gap-2"
              >
                <span className="font-mono text-theme-text">
                  {item.preset} / {item.engine} · {item.totalGpus} GPU{item.totalGpus === 1 ? '' : 's'}
                </span>
                <span className="text-theme-muted">{item.reason}</span>
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

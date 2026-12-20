// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState } from 'react';
import { GitCompareArrows, Info, TriangleAlert, X } from 'lucide-react';
import {
  api,
  type CompareResponse,
  type MetricDelta,
  type RunSLOEvaluation,
} from '../../api/client';
import { Badge, Button, FieldLabel, FormError, SelectInput, StatusBadge, TextInput, cx } from '../../ui';
import {
  EMPTY_SLO_FORM,
  SLO_FIELD_META,
  formatMs,
  formatNumber,
  parseSLOTargetsFromForm,
  type SLOFormState,
} from './sloUtils';

interface RunCompareDrawerProps {
  simulationIds: string[];
  sloForm: SLOFormState;
  onSloFormChange: (next: SLOFormState) => void;
  onClose: () => void;
}

function renderDelta(delta: MetricDelta | undefined, lowerIsBetter: boolean, decimals = 1, unit = '') {
  if (!delta) return <span className="text-theme-muted">—</span>;
  const sign = delta.absolute > 0 ? '+' : '';
  const absText = `${sign}${delta.absolute.toFixed(decimals)}${unit ? ` ${unit}` : ''}`;
  const pctText =
    delta.percent !== null ? ` (${delta.percent > 0 ? '+' : ''}${delta.percent.toFixed(1)}%)` : '';

  const isZero = Math.abs(delta.absolute) < 1e-6;
  const improved = lowerIsBetter ? delta.absolute < 0 : delta.absolute > 0;
  const toneClass = isZero ? 'text-theme-muted' : improved ? 'text-ready' : 'text-danger';

  return (
    <span className={cx('font-mono text-[11px] tabular-nums block', toneClass)}>
      {absText}
      {pctText}
    </span>
  );
}

function sloSummaryBadge(slo: RunSLOEvaluation) {
  if (!slo.sloConfigured) return <StatusBadge status="none" label="No SLO" size="xs" />;
  if (slo.allMet === true) return <StatusBadge status="met" label="SLO Met" size="xs" />;
  if (slo.allMet === false) return <StatusBadge status="violated" label="Violated" size="xs" />;
  return <StatusBadge status="warning" label="Incomplete" size="xs" />;
}

export function RunCompareDrawer({
  simulationIds,
  sloForm,
  onSloFormChange,
  onClose,
}: RunCompareDrawerProps) {
  const [baselineId, setBaselineId] = useState(simulationIds[0] || '');
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!simulationIds.includes(baselineId)) {
      setBaselineId(simulationIds[0] || '');
    }
  }, [simulationIds, baselineId]);

  const runCompare = useCallback(
    async (activeBaseline: string, activeSloForm: SLOFormState) => {
      if (simulationIds.length === 0) return;
      const parsed = parseSLOTargetsFromForm(activeSloForm);
      if (parsed.error) {
        setError(parsed.error);
        return;
      }
      setLoading(true);
      setError('');
      try {
        const res = await api.compareEvaluations({
          simulationIds,
          baselineId: activeBaseline || simulationIds[0],
          sloTargets: parsed.targets,
        });
        setResult(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to compare simulation runs');
      } finally {
        setLoading(false);
      }
    },
    [simulationIds],
  );

  useEffect(() => {
    if (baselineId) {
      void runCompare(baselineId, sloForm);
    }
    // Re-query when opened or baseline changes; SLO edits apply explicitly on Apply button click.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baselineId, simulationIds]);

  function handleClearSlo() {
    onSloFormChange({ ...EMPTY_SLO_FORM });
    void runCompare(baselineId, EMPTY_SLO_FORM);
  }

  const op = result?.operatingPoints;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40">
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Run Comparison"
        className="w-full max-w-5xl h-full bg-theme-card border-l border-theme-border shadow-xl flex flex-col"
      >
        <div className="shrink-0 px-6 py-4 border-b border-theme-border flex items-center justify-between gap-4">
          <div className="min-w-0 flex items-center gap-2.5">
            <GitCompareArrows className="h-5 w-5 text-accent shrink-0" aria-hidden="true" />
            <div className="min-w-0">
              <h2 className="truncate text-lg font-semibold text-theme-text">Run Comparison &amp; SLO Knees</h2>
              <p className="text-xs text-theme-muted">
                Comparing {simulationIds.length} simulation {simulationIds.length === 1 ? 'run' : 'runs'} at whole-graph
                scope
              </p>
            </div>
          </div>
          <Button variant="ghost" size="icon" aria-label="Close run comparison drawer" onClick={onClose}>
            <X className="h-5 w-5" aria-hidden="true" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-4">
            <div className="grid gap-4 sm:grid-cols-[260px_1fr] items-end">
              <div>
                <FieldLabel htmlFor="compare-baseline">Baseline Run</FieldLabel>
                <SelectInput
                  id="compare-baseline"
                  value={baselineId}
                  onChange={(e) => setBaselineId(e.target.value)}
                >
                  {simulationIds.map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </SelectInput>
              </div>
              <div className="flex flex-wrap items-center justify-end gap-2">
                <Button variant="secondary" size="xs" onClick={handleClearSlo} disabled={loading}>
                  Clear SLOs
                </Button>
                <Button
                  variant="primary"
                  size="xs"
                  isLoading={loading}
                  onClick={() => void runCompare(baselineId, sloForm)}
                >
                  Apply &amp; Compare
                </Button>
              </div>
            </div>

            <div className="border-t border-theme-border pt-3">
              <div className="text-xs font-semibold text-theme-text mb-2">Optional SLO Targets (ms)</div>
              <div className="grid gap-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
                {SLO_FIELD_META.map((field) => (
                  <div key={field.key}>
                    <FieldLabel htmlFor={`compare-slo-${field.key}`}>{field.label}</FieldLabel>
                    <TextInput
                      id={`compare-slo-${field.key}`}
                      type="number"
                      min="0.01"
                      step="any"
                      placeholder={field.placeholder}
                      value={sloForm[field.key]}
                      onChange={(e) => onSloFormChange({ ...sloForm, [field.key]: e.target.value })}
                    />
                  </div>
                ))}
              </div>
            </div>
          </div>

          {error && <FormError message={error} />}

          {result?.warnings && result.warnings.length > 0 && (
            <div
              role="alert"
              data-testid="compare-warnings"
              className="rounded-lg border border-warning/40 bg-warning-bg px-4 py-3 text-xs text-warning space-y-1"
            >
              <div className="font-semibold">Comparison Warnings</div>
              {result.warnings.map((w) => (
                <div key={w} className="flex items-start gap-2">
                  <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}

          {op && (
            <div
              data-testid="operating-points-summary"
              className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-theme-text">Operating Points &amp; SLO Knee</h3>
                <div className="flex flex-wrap items-center gap-2">
                  {!op.sloConfigured ? (
                    <StatusBadge status="none" label="No SLO Configured" size="xs" />
                  ) : op.sloBoundaryLocated ? (
                    <StatusBadge status="verified" label="SLO Boundary Located" size="xs" />
                  ) : op.sloNeverMet ? (
                    <StatusBadge status="violated" label="SLO Never Met" size="xs" />
                  ) : (
                    <StatusBadge status="met" label="SLO Met" size="xs" />
                  )}
                </div>
              </div>

              <div className="grid gap-3 grid-cols-2 lg:grid-cols-4">
                <SummaryTile label="SLO Met Load" value={op.sloMetLoad !== undefined ? `C=${op.sloMetLoad}` : '—'} />
                <SummaryTile
                  label="SLO Utilization"
                  value={op.sloUtilization !== undefined ? `${(op.sloUtilization * 100).toFixed(1)}%` : '—'}
                />
                <SummaryTile
                  label="SLO Goodput (RPS)"
                  value={op.sloGoodputRps !== undefined ? `${formatNumber(op.sloGoodputRps, 2)} req/s` : '—'}
                />
                <SummaryTile
                  label="First Violation Point"
                  value={
                    op.sloViolationPoint
                      ? `C=${op.sloViolationPoint.load} (${op.sloViolationPoint.simulationId})`
                      : 'None'
                  }
                  hint={
                    op.sloViolationPoint?.violatedMetrics.length
                      ? `Breached: ${op.sloViolationPoint.violatedMetrics.join(', ')}`
                      : undefined
                  }
                />
              </div>

              <div className="rounded-lg border border-accent/30 bg-accent-tint/40 px-4 py-3 flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1 min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-accent">Recommended Dynamo Preset</span>
                    <Badge tone="brand" size="xs" className="font-mono">
                      {op.recommendedDynamoPreset}
                    </Badge>
                  </div>
                  <p className="text-xs text-theme-text leading-relaxed">{op.recommendationReason}</p>
                </div>
              </div>
            </div>
          )}

          {result && (
            <div className="space-y-3">
              <div className="flex items-start gap-2 text-xs text-theme-muted">
                <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-accent" aria-hidden="true" />
                <span>
                  All comparison metrics and baseline deltas reflect whole-graph client observations (non-additive across
                  Dynamo roles).
                </span>
              </div>

              <div className="overflow-x-auto rounded-lg border border-theme-border">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-theme-border bg-theme-bg font-semibold text-theme-muted">
                      <th className="py-3 px-3">Run</th>
                      <th className="py-3 px-3">Deployment</th>
                      <th className="py-3 px-3 text-right">Load / GPUs</th>
                      <th className="py-3 px-3">SLO Status</th>
                      <th className="py-3 px-3 text-right">TTFT P95</th>
                      <th className="py-3 px-3 text-right">TPOT P95</th>
                      <th className="py-3 px-3 text-right">E2E P95</th>
                      <th className="py-3 px-3 text-right">Throughput</th>
                      <th className="py-3 px-3 text-right">Goodput</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-theme-border">
                    {result.runs.map((entry) => {
                      const isBase = entry.deltaVsBaseline?.isBaseline || entry.summary.simulationId === result.baselineId;
                      const cm = entry.clientMetrics;
                      const d = entry.deltaVsBaseline;

                      return (
                        <tr
                          key={entry.summary.simulationId}
                          data-testid={`compare-row-${entry.summary.simulationId}`}
                          className={isBase ? 'bg-accent-tint/25' : undefined}
                        >
                          <td className="py-3 px-3 align-top">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono font-semibold text-theme-text">
                                {entry.summary.simulationId}
                              </span>
                              {isBase && (
                                <Badge tone="brand" size="xs">
                                  Baseline
                                </Badge>
                              )}
                            </div>
                            <div className="mt-0.5 font-mono text-[11px] text-theme-muted">
                              {entry.summary.traceId || '—'}
                            </div>
                          </td>
                          <td className="py-3 px-3 align-top">
                            <div className="font-semibold text-theme-text">
                              {entry.summary.deploymentName || entry.summary.deploymentId}
                            </div>
                            <div className="font-mono text-[11px] text-theme-muted">
                              {entry.summary.preset || '—'} · {entry.summary.model || '—'}
                            </div>
                          </td>
                          <td className="py-3 px-3 align-top text-right font-mono tabular-nums">
                            <div className="font-semibold text-theme-text">C={entry.summary.load}</div>
                            <div className="text-[11px] text-theme-muted">{entry.graphScope.totalGpus} GPUs</div>
                          </td>
                          <td className="py-3 px-3 align-top space-y-1">
                            {sloSummaryBadge(entry.slo)}
                            {entry.slo.sloConfigured && entry.slo.checks.length > 0 && (
                              <div className="flex flex-wrap gap-1 pt-0.5">
                                {entry.slo.checks.map((chk) => (
                                  <Badge
                                    key={chk.metric}
                                    tone={chk.met === true ? 'success' : chk.met === false ? 'danger' : 'warning'}
                                    size="xs"
                                    className="font-mono"
                                  >
                                    {chk.metric}
                                  </Badge>
                                ))}
                              </div>
                            )}
                          </td>
                          <td className="py-3 px-3 align-top text-right tabular-nums">
                            <div className="font-mono font-semibold text-theme-text">
                              {cm ? formatMs(cm.ttftP95Ms, 1) : '—'}
                            </div>
                            {!isBase && renderDelta(d?.ttftP95Ms, true, 1, 'ms')}
                          </td>
                          <td className="py-3 px-3 align-top text-right tabular-nums">
                            <div className="font-mono font-semibold text-theme-text">
                              {cm ? formatMs(cm.tpotP95Ms, 2) : '—'}
                            </div>
                            {!isBase && renderDelta(d?.tpotP95Ms, true, 2, 'ms')}
                          </td>
                          <td className="py-3 px-3 align-top text-right tabular-nums">
                            <div className="font-mono font-semibold text-theme-text">
                              {cm ? formatMs(cm.e2eP95Ms, 1) : '—'}
                            </div>
                            {!isBase && renderDelta(d?.e2eP95Ms, true, 1, 'ms')}
                          </td>
                          <td className="py-3 px-3 align-top text-right tabular-nums">
                            <div className="font-mono font-semibold text-theme-text">
                              {cm ? `${formatNumber(cm.outputThroughputTokSec, 1)} tok/s` : '—'}
                            </div>
                            {!isBase && renderDelta(d?.outputThroughputTokSec, false, 1, 'tok/s')}
                          </td>
                          <td className="py-3 px-3 align-top text-right tabular-nums">
                            <div className="font-mono font-semibold text-theme-text">
                              {entry.goodputRps !== undefined ? `${formatNumber(entry.goodputRps, 2)} req/s` : '—'}
                            </div>
                            {!isBase && renderDelta(d?.goodputRps, false, 2, 'req/s')}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function SummaryTile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-theme-border bg-theme-card px-3.5 py-2.5 min-w-0">
      <div className="text-[11px] font-medium text-theme-muted truncate">{label}</div>
      <div className="mt-1 font-mono text-sm font-bold tabular-nums text-theme-text truncate">{value}</div>
      {hint && <div className="mt-0.5 text-[11px] text-danger break-words">{hint}</div>}
    </div>
  );
}

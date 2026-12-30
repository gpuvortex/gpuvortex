// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  GitCompareArrows,
  Play,
  RefreshCw,
  Square,
  Trash2,
  TriangleAlert,
} from 'lucide-react';
import {
  ApiError,
  type CreateSimulationRequest,
  type DeploymentRecord,
  type SimulationRun,
  type TraceDataset,
} from '../../api/client';
import {
  estimateConcurrencyFromWorkload,
  formatWorkloadSummary,
  sharedWorkloadToSimulationSloForm,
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
import {
  SLO_FIELD_META,
  formatDateTimeCompact,
  formatMs,
  formatNumber,
  formatRatioPct,
  isActiveSimulationStatus,
  parseSLOTargetsFromForm,
  type SLOFormState,
} from './sloUtils';

interface SimulationLaunchPanelProps {
  deployments: DeploymentRecord[];
  traces: TraceDataset[];
  runs: SimulationRun[];
  loading: boolean;
  selectedRunId: string | null;
  selectedCompareIds: string[];
  sloForm: SLOFormState;
  onSloFormChange: (next: SLOFormState) => void;
  workloadPrefill?: SimulationWorkloadPrefill | null;
  onWorkloadPrefillConsumed?: () => void;
  onLaunch: (payload: CreateSimulationRequest) => Promise<void>;
  onStopRun: (runId: string) => Promise<void>;
  onDeleteRun: (runId: string) => Promise<void>;
  onSelectRun: (runId: string) => void;
  onToggleCompareId: (runId: string) => void;
  onOpenCompare: () => void;
  onRefresh: () => void;
}

export function SimulationLaunchPanel({
  deployments,
  traces,
  runs,
  loading,
  selectedRunId,
  selectedCompareIds,
  sloForm,
  onSloFormChange,
  workloadPrefill,
  onWorkloadPrefillConsumed,
  onLaunch,
  onStopRun,
  onDeleteRun,
  onSelectRun,
  onToggleCompareId,
  onOpenCompare,
  onRefresh,
}: SimulationLaunchPanelProps) {
  const [deploymentId, setDeploymentId] = useState('');
  const [traceId, setTraceId] = useState('');
  const [concurrency, setConcurrency] = useState('16');
  const [requestCount, setRequestCount] = useState('128');
  const [inputTokens, setInputTokens] = useState('896');
  const [outputTokens, setOutputTokens] = useState('256');
  const [startupTimeoutSeconds, setStartupTimeoutSeconds] = useState('300');
  const [targetUrl, setTargetUrl] = useState('');
  const [streaming, setStreaming] = useState(true);
  const [showSloFields, setShowSloFields] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [launchError, setLaunchError] = useState<string>('');
  const [gateError, setGateError] = useState<{ code: string; message: string } | null>(null);
  const [rowBusyId, setRowBusyId] = useState<string | null>(null);
  const [inheritedBanner, setInheritedBanner] = useState<{ sourceLabel: string; summary: string } | null>(null);
  const prefillAppliedRef = useRef(false);

  useEffect(() => {
    if (!workloadPrefill) return;
    prefillAppliedRef.current = true;
    setInputTokens(String(workloadPrefill.workload.inputTokens));
    setOutputTokens(String(workloadPrefill.workload.outputTokens));
    setConcurrency(String(estimateConcurrencyFromWorkload(workloadPrefill.workload)));
    if (workloadPrefill.deploymentId) {
      setDeploymentId(workloadPrefill.deploymentId);
    }
    const mappedSlo = sharedWorkloadToSimulationSloForm(workloadPrefill.workload.sla);
    if (Object.keys(mappedSlo).length > 0) {
      onSloFormChange({ ...sloForm, ...mappedSlo });
      setShowSloFields(true);
    }
    setInheritedBanner({
      sourceLabel: workloadPrefill.sourceLabel,
      summary: formatWorkloadSummary(workloadPrefill.workload),
    });
    onWorkloadPrefillConsumed?.();
  }, [workloadPrefill, onWorkloadPrefillConsumed, onSloFormChange, sloForm]);

  useEffect(() => {
    if (!deploymentId && deployments.length > 0) {
      const preferred = deployments.find((d) => !d.autoscaling?.enabled) || deployments[0];
      setDeploymentId(preferred.id);
    } else if (deploymentId && deployments.length > 0 && !deployments.some((d) => d.id === deploymentId)) {
      setDeploymentId(deployments[0].id);
    }
  }, [deployments, deploymentId]);

  useEffect(() => {
    if (!traceId && traces.length > 0) {
      const first = traces[0];
      setTraceId(first.id);
      if (!prefillAppliedRef.current) {
        setConcurrency(String(first.defaultConcurrency));
        setRequestCount(String(first.defaultRequestCount));
        setInputTokens(String(first.inputTokensMean));
        setOutputTokens(String(first.outputTokensMean));
        setStreaming(first.streamingRecommended);
      }
    }
  }, [traces, traceId]);

  const selectedDeployment = useMemo(
    () => deployments.find((d) => d.id === deploymentId) || null,
    [deployments, deploymentId],
  );
  const selectedTrace = useMemo(() => traces.find((t) => t.id === traceId) || null, [traces, traceId]);

  const deploymentMap = useMemo(() => {
    const map = new Map<string, DeploymentRecord>();
    for (const d of deployments) map.set(d.id, d);
    return map;
  }, [deployments]);

  function handleTraceChange(nextTraceId: string) {
    setTraceId(nextTraceId);
    const trace = traces.find((t) => t.id === nextTraceId);
    if (!trace) return;
    setConcurrency(String(trace.defaultConcurrency));
    setRequestCount(String(trace.defaultRequestCount));
    setInputTokens(String(trace.inputTokensMean));
    setOutputTokens(String(trace.outputTokensMean));
    setStreaming(trace.streamingRecommended);
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setLaunchError('');
    setGateError(null);

    if (!deploymentId) {
      setLaunchError('Select a target Dynamo deployment before launching a simulation.');
      return;
    }
    if (!traceId) {
      setLaunchError('Select a trace dataset.');
      return;
    }

    const parsedSlo = parseSLOTargetsFromForm(sloForm);
    if (parsedSlo.error) {
      setLaunchError(parsedSlo.error);
      return;
    }

    const conc = Math.floor(Number(concurrency));
    const reqCnt = Math.floor(Number(requestCount));
    const inTok = Math.floor(Number(inputTokens));
    const outTok = Math.floor(Number(outputTokens));
    const timeoutSec = Math.floor(Number(startupTimeoutSeconds));

    if (!Number.isFinite(conc) || conc < 1 || conc > 1024) {
      setLaunchError('Concurrency must be an integer between 1 and 1024.');
      return;
    }
    if (!Number.isFinite(reqCnt) || reqCnt < 1 || reqCnt > 100000) {
      setLaunchError('Request count must be an integer between 1 and 100000.');
      return;
    }
    if (!Number.isFinite(inTok) || inTok < 1) {
      setLaunchError('Input tokens must be at least 1.');
      return;
    }
    if (!Number.isFinite(outTok) || outTok < 1) {
      setLaunchError('Output tokens must be at least 1.');
      return;
    }
    if (!Number.isFinite(timeoutSec) || timeoutSec < 5) {
      setLaunchError('Startup timeout must be at least 5 seconds.');
      return;
    }

    const payload: CreateSimulationRequest = {
      deploymentId,
      traceId,
      concurrency: conc,
      requestCount: reqCnt,
      inputTokens: inTok,
      outputTokens: outTok,
      streaming,
      startupTimeoutSeconds: timeoutSec,
    };
    if (targetUrl.trim()) {
      payload.targetUrl = targetUrl.trim();
    }

    setSubmitting(true);
    try {
      await onLaunch(payload);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 422 || err.code === 'autoscaling_disabled_for_evaluation')) {
        setGateError({
          code: err.code || 'autoscaling_disabled_for_evaluation',
          message: err.message,
        });
      } else {
        setLaunchError(err instanceof Error ? err.message : 'Failed to launch simulation');
      }
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRowStop(runId: string) {
    setRowBusyId(runId);
    try {
      await onStopRun(runId);
    } finally {
      setRowBusyId(null);
    }
  }

  async function handleRowDelete(runId: string) {
    setRowBusyId(runId);
    try {
      await onDeleteRun(runId);
    } finally {
      setRowBusyId(null);
    }
  }

  const compareDisabled = selectedCompareIds.length === 0 || selectedCompareIds.length > 20;

  return (
    <div className="space-y-6">
      <Panel
        title="Launch Evaluation Simulation"
        subtitle="Execute a deterministic workload trace against a fixed-replica DynamoGraphDeployment."
      >
        <form onSubmit={handleSubmit} className="space-y-4">
          {inheritedBanner && (
            <div
              role="status"
              data-testid="sim-inherited-workload-banner"
              className="rounded-lg border border-accent/30 bg-accent-tint px-4 py-2.5 text-xs text-accent flex flex-wrap items-center justify-between gap-2"
            >
              <div className="space-y-0.5">
                <div className="font-semibold">Inherited workload from {inheritedBanner.sourceLabel}</div>
                <div className="font-mono text-theme-text">{inheritedBanner.summary}</div>
              </div>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                onClick={() => setInheritedBanner(null)}
              >
                Dismiss
              </Button>
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <FieldLabel htmlFor="sim-deployment">Target Deployment</FieldLabel>
              <SelectInput
                id="sim-deployment"
                value={deploymentId}
                onChange={(e) => {
                  setDeploymentId(e.target.value);
                  setGateError(null);
                  setLaunchError('');
                }}
                disabled={deployments.length === 0}
              >
                {deployments.length === 0 ? (
                  <option value="">No deployments available</option>
                ) : (
                  deployments.map((dep) => (
                    <option key={dep.id} value={dep.id}>
                      {dep.name} ({dep.preset} · {dep.model}){dep.autoscaling?.enabled ? ' · Autoscaling ON' : ''}
                    </option>
                  ))
                )}
              </SelectInput>
            </div>

            <div>
              <FieldLabel htmlFor="sim-trace">Trace Dataset</FieldLabel>
              <SelectInput
                id="sim-trace"
                value={traceId}
                onChange={(e) => handleTraceChange(e.target.value)}
                disabled={traces.length === 0}
              >
                {traces.length === 0 ? (
                  <option value="">Loading traces...</option>
                ) : (
                  traces.map((trace) => (
                    <option key={trace.id} value={trace.id}>
                      {trace.name} ({trace.id})
                    </option>
                  ))
                )}
              </SelectInput>
            </div>
          </div>

          {selectedDeployment?.autoscaling?.enabled && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-lg border border-warning/30 bg-warning-bg px-3.5 py-2.5 text-xs text-warning"
            >
              <TriangleAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                Deployment <span className="font-mono font-semibold">{selectedDeployment.name}</span> has autoscaling
                enabled. Submitting will trigger the backend <span className="font-mono">422</span> evaluation gate
                because reproducible evaluations require fixed replica counts.
              </span>
            </div>
          )}

          {selectedTrace && (
            <div className="rounded-lg border border-theme-border bg-theme-bg px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="space-y-0.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone="brand" size="xs">
                    {selectedTrace.category}
                  </Badge>
                  <span className="text-theme-text font-medium">{selectedTrace.description}</span>
                </div>
                <div className="font-mono text-[11px] text-theme-muted tabular-nums">
                  Input: {selectedTrace.inputTokensMin}–{selectedTrace.inputTokensMax} tok (mean{' '}
                  {selectedTrace.inputTokensMean}) · Output: {selectedTrace.outputTokensMin}–
                  {selectedTrace.outputTokensMax} tok (mean {selectedTrace.outputTokensMean}) · Prefix share:{' '}
                  {formatRatioPct(selectedTrace.prefixShareRatio, 0)}
                </div>
              </div>
            </div>
          )}

          <div className="grid gap-4 grid-cols-2 md:grid-cols-5">
            <div>
              <FieldLabel htmlFor="sim-concurrency">Concurrency</FieldLabel>
              <TextInput
                id="sim-concurrency"
                type="number"
                min={1}
                max={1024}
                value={concurrency}
                onChange={(e) => setConcurrency(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="sim-request-count">Request Count</FieldLabel>
              <TextInput
                id="sim-request-count"
                type="number"
                min={1}
                max={100000}
                value={requestCount}
                onChange={(e) => setRequestCount(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="sim-input-tokens">Input Tokens</FieldLabel>
              <TextInput
                id="sim-input-tokens"
                type="number"
                min={1}
                value={inputTokens}
                onChange={(e) => setInputTokens(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="sim-output-tokens">Output Tokens</FieldLabel>
              <TextInput
                id="sim-output-tokens"
                type="number"
                min={1}
                value={outputTokens}
                onChange={(e) => setOutputTokens(e.target.value)}
              />
            </div>
            <div className="col-span-2 md:col-span-1">
              <FieldLabel htmlFor="sim-startup-timeout">Startup Timeout (s)</FieldLabel>
              <TextInput
                id="sim-startup-timeout"
                type="number"
                min={5}
                value={startupTimeoutSeconds}
                onChange={(e) => setStartupTimeoutSeconds(e.target.value)}
              />
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-[1fr_auto] md:items-end">
            <div>
              <FieldLabel htmlFor="sim-target-url">Target Frontend URL Override (Optional)</FieldLabel>
              <TextInput
                id="sim-target-url"
                type="url"
                placeholder="http://dynamo-frontend.<namespace>.svc.cluster.local:8000"
                value={targetUrl}
                onChange={(e) => setTargetUrl(e.target.value)}
                className="font-mono text-xs"
              />
            </div>
            <label
              htmlFor="sim-streaming"
              className="min-h-11 inline-flex items-center gap-2 rounded-lg border border-theme-border bg-theme-bg px-3 text-sm text-theme-text cursor-pointer select-none"
            >
              <input
                id="sim-streaming"
                type="checkbox"
                checked={streaming}
                onChange={(e) => setStreaming(e.target.checked)}
                className="h-4 w-4 accent-[var(--brand-accent)]"
              />
              <span>Streaming SSE</span>
            </label>
          </div>

          <div className="rounded-lg border border-theme-border bg-theme-bg">
            <button
              type="button"
              onClick={() => setShowSloFields((prev) => !prev)}
              aria-expanded={showSloFields}
              className="w-full min-h-11 px-3.5 py-2 flex items-center justify-between text-xs font-semibold text-theme-text"
            >
              <span>Optional SLO Thresholds (used in Compare &amp; Report downloads)</span>
              {showSloFields ? (
                <ChevronUp className="h-4 w-4 text-theme-muted" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-theme-muted" aria-hidden="true" />
              )}
            </button>
            {showSloFields && (
              <div className="px-3.5 pb-3.5 pt-1 border-t border-theme-border grid gap-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
                {SLO_FIELD_META.map((field) => (
                  <div key={field.key}>
                    <FieldLabel htmlFor={`launch-slo-${field.key}`}>{field.label}</FieldLabel>
                    <TextInput
                      id={`launch-slo-${field.key}`}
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
            )}
          </div>

          {gateError && (
            <div
              role="alert"
              data-testid="autoscaling-gate-error"
              className="rounded-lg border border-danger/40 bg-danger-bg px-4 py-3 text-xs text-danger space-y-1"
            >
              <div className="flex flex-wrap items-center gap-2 font-semibold">
                <TriangleAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>422 Evaluation Autoscaling Gate</span>
                <span className="font-mono text-[11px] font-normal px-1.5 py-0.5 rounded bg-theme-card border border-danger/30">
                  {gateError.code}
                </span>
              </div>
              <p className="leading-relaxed">{gateError.message}</p>
            </div>
          )}

          {launchError && <FormError message={launchError} />}

          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-theme-muted">
              Percentiles are collected strictly at whole-graph scope. Disable autoscaling before launching evaluations.
            </p>
            <Button type="submit" isLoading={submitting} disabled={deployments.length === 0 || !traceId}>
              <Play className="h-4 w-4" aria-hidden="true" />
              <span>Launch Simulation</span>
            </Button>
          </div>
        </form>
      </Panel>

      <Panel
        title="Simulation Runs"
        subtitle="Select a run to monitor live or inspect post-run telemetry. Check 1–20 runs to compare SLO knees."
        padding="none"
        actions={
          <>
            <Button variant="secondary" size="xs" onClick={onRefresh} disabled={loading}>
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </Button>
            <Button
              variant="primary"
              size="xs"
              disabled={compareDisabled}
              onClick={onOpenCompare}
              data-testid="compare-selected-btn"
            >
              <GitCompareArrows className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Compare Selected ({selectedCompareIds.length})</span>
            </Button>
          </>
        }
      >
        {runs.length === 0 ? (
          <EmptyState
            icon={<Activity className="h-5 w-5" aria-hidden="true" />}
            title="No simulation runs yet"
            description="Launch an evaluation simulation against a fixed-replica Dynamo deployment to inspect telemetry, forensics, and offline reports."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-theme-border bg-theme-bg text-xs font-semibold text-theme-muted">
                  <th className="py-3 px-4 w-10">
                    <span className="sr-only">Select</span>
                  </th>
                  <th className="py-3 px-3">Run ID</th>
                  <th className="py-3 px-3">Deployment</th>
                  <th className="py-3 px-3">Trace &amp; Load</th>
                  <th className="py-3 px-3">Status</th>
                  <th className="py-3 px-3 text-right">TTFT P95</th>
                  <th className="py-3 px-3 text-right">TPOT P95</th>
                  <th className="py-3 px-3 text-right">Throughput</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-theme-border">
                {runs.map((run) => {
                  const dep = deploymentMap.get(run.deploymentId);
                  const active = isActiveSimulationStatus(run.status);
                  const selected = selectedRunId === run.id;
                  const checked = selectedCompareIds.includes(run.id);
                  const busy = rowBusyId === run.id;
                  const cm = run.clientMetrics;

                  return (
                    <tr
                      key={run.id}
                      data-testid={`simulation-row-${run.id}`}
                      className={selected ? 'min-h-[52px] bg-accent-tint/35' : 'min-h-[52px] hover:bg-theme-bg/70'}
                    >
                      <td className="py-3 px-4 align-middle">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => onToggleCompareId(run.id)}
                          aria-label={`Select simulation ${run.id} for comparison`}
                          className="h-4 w-4 accent-[var(--brand-accent)]"
                        />
                      </td>
                      <td className="py-3 px-3 align-middle">
                        <div className="font-mono text-xs font-semibold text-theme-text">{run.id}</div>
                        <div className="text-[11px] text-theme-muted tabular-nums">
                          {formatDateTimeCompact(run.createdAt)}
                        </div>
                      </td>
                      <td className="py-3 px-3 align-middle">
                        <div className="text-xs font-semibold text-theme-text">{dep?.name || run.deploymentId}</div>
                        <div className="text-[11px] text-theme-muted font-mono">
                          {dep ? `${dep.preset} · ${dep.model}` : run.namespace}
                        </div>
                      </td>
                      <td className="py-3 px-3 align-middle">
                        <div className="font-mono text-xs text-theme-text">{run.config.traceId}</div>
                        <div className="text-[11px] text-theme-muted tabular-nums">
                          C={run.config.concurrency} · N={run.config.requestCount} · {run.config.inputTokens}/
                          {run.config.outputTokens} tok
                        </div>
                      </td>
                      <td className="py-3 px-3 align-middle">
                        <StatusBadge status={run.status} />
                        {run.failureDetail && (
                          <div className="mt-1 max-w-[200px] truncate text-[11px] text-danger" title={run.failureDetail}>
                            {run.failureDetail}
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-3 align-middle text-right font-mono text-xs tabular-nums text-theme-text">
                        {cm ? formatMs(cm.ttftP95Ms, 1) : '—'}
                      </td>
                      <td className="py-3 px-3 align-middle text-right font-mono text-xs tabular-nums text-theme-text">
                        {cm ? formatMs(cm.tpotP95Ms, 2) : '—'}
                      </td>
                      <td className="py-3 px-3 align-middle text-right font-mono text-xs tabular-nums text-theme-text">
                        {cm ? `${formatNumber(cm.outputThroughputTokSec, 1)} tok/s` : '—'}
                      </td>
                      <td className="py-3 px-4 align-middle">
                        <div className="flex items-center justify-end gap-1.5">
                          <Button
                            size="xs"
                            variant={selected ? 'primary' : 'secondary'}
                            aria-label={`${active ? 'Monitor' : 'Analyze'} simulation ${run.id}`}
                            onClick={() => onSelectRun(run.id)}
                          >
                            {active ? 'Monitor' : 'Analyze'}
                          </Button>
                          {active && (
                            <Button
                              size="xs"
                              variant="dangerOutline"
                              isLoading={busy}
                              aria-label={`Stop simulation ${run.id}`}
                              onClick={() => void handleRowStop(run.id)}
                            >
                              <Square className="h-3 w-3" aria-hidden="true" />
                              <span>Stop</span>
                            </Button>
                          )}
                          <Button
                            size="xs"
                            variant="dangerOutline"
                            isLoading={busy}
                            aria-label={`Delete simulation ${run.id}`}
                            onClick={() => void handleRowDelete(run.id)}
                          >
                            <Trash2 className="h-3 w-3" aria-hidden="true" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}

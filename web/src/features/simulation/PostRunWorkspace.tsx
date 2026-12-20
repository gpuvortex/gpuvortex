// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  Download,
  Info,
  RefreshCw,
  ShieldAlert,
  TriangleAlert,
} from 'lucide-react';
import {
  api,
  type BottleneckFinding,
  type DeploymentRecord,
  type ForensicsReport,
  type RoleHardwareAllocation,
  type RoleTelemetry,
  type SLOTargets,
  type SimulationRun,
  type SimulationTelemetryResponse,
} from '../../api/client';
import { Badge, Button, FieldLabel, FormError, Panel, SelectInput, StatusBadge, cx } from '../../ui';
import { LatencyBreakdownChart, SparklineChart } from './SvgCharts';
import {
  NON_ADDITIVE_PERCENTILES_FALLBACK,
  canonicalSortRoles,
  formatBottleneckCategory,
  formatDateTimeCompact,
  formatMs,
  formatNumber,
  formatRatioPct,
  formatWindowDuration,
  pickPreferredLiveRole,
  roleDisplayName,
  triggerBlobDownload,
} from './sloUtils';

type PostRunTab = 'overview' | 'serving' | 'hardware' | 'bottlenecks';

interface PostRunWorkspaceProps {
  run: SimulationRun;
  deployment?: DeploymentRecord;
  sloTargets?: SLOTargets;
}

const TABS: Array<{ id: PostRunTab; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'serving', label: 'Serving' },
  { id: 'hardware', label: 'Hardware' },
  { id: 'bottlenecks', label: 'Bottlenecks' },
];

function draBadgeLabel(status: string): string {
  switch (status.trim().toLowerCase()) {
    case 'verified':
      return 'DRA Verified';
    case 'unverified':
      return 'DRA Unverified';
    default:
      return 'No DRA';
  }
}

export function PostRunWorkspace({ run, deployment, sloTargets }: PostRunWorkspaceProps) {
  const [activeTab, setActiveTab] = useState<PostRunTab>('overview');
  const [selectedRole, setSelectedRole] = useState<string>('graph');
  const [telemetry, setTelemetry] = useState<SimulationTelemetryResponse | null>(null);
  const [forensics, setForensics] = useState<ForensicsReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState('');

  const requestSeqRef = useRef(0);

  const loadWorkspace = useCallback(async () => {
    const seq = ++requestSeqRef.current;
    setLoading(true);
    setError('');
    try {
      const [telRes, frRes] = await Promise.all([
        api.getSimulationTelemetryPost(run.id),
        api.getSimulationForensics(run.id),
      ]);
      if (requestSeqRef.current !== seq) return;
      setTelemetry(telRes);
      setForensics(frRes);
    } catch (err) {
      if (requestSeqRef.current !== seq) return;
      setError(err instanceof Error ? err.message : 'Failed to load post-run analysis');
    } finally {
      if (requestSeqRef.current === seq) setLoading(false);
    }
  }, [run.id]);

  useEffect(() => {
    setSelectedRole('graph');
    setDownloadError('');
    void loadWorkspace();
  }, [loadWorkspace, run.status]);

  const roleOptions = useMemo(() => {
    const set = new Set<string>();
    if (telemetry) {
      for (const r of Object.keys(telemetry.roles)) set.add(r);
      for (const h of telemetry.hardwareAllocation) set.add(h.role);
    }
    return canonicalSortRoles(set);
  }, [telemetry]);

  useEffect(() => {
    if (selectedRole !== 'graph' && roleOptions.length > 0 && !roleOptions.includes(selectedRole)) {
      setSelectedRole('graph');
    }
  }, [roleOptions, selectedRole]);

  // Mandatory Overview Scope Lock: Overview ALWAYS renders whole-graph scope with dropdown disabled.
  const effectiveScope = activeTab === 'overview' ? 'graph' : selectedRole;

  const nonAdditiveNote = telemetry?.graphScope.nonAdditiveNote || NON_ADDITIVE_PERCENTILES_FALLBACK;

  const combinedWarnings = useMemo(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const w of [...(telemetry?.warnings || []), ...(forensics?.warnings || [])]) {
      const trimmed = w.trim();
      if (!trimmed || seen.has(trimmed)) continue;
      seen.add(trimmed);
      out.push(trimmed);
    }
    return out;
  }, [telemetry, forensics]);

  async function handleDownloadReport() {
    setDownloading(true);
    setDownloadError('');
    try {
      const { blob, filename } = await api.downloadSimulationReportHtml(run.id, sloTargets);
      triggerBlobDownload(blob, filename);
    } catch (err) {
      setDownloadError(err instanceof Error ? err.message : 'Failed to download offline HTML report');
    } finally {
      setDownloading(false);
    }
  }

  const clientMetrics = telemetry?.graphScope.clientMetrics || run.clientMetrics;
  const primaryChartRole =
    effectiveScope !== 'graph' ? effectiveScope : pickPreferredLiveRole(roleOptions);
  const focusedRoleTelemetry: RoleTelemetry | undefined =
    telemetry && primaryChartRole ? telemetry.roles[primaryChartRole] : undefined;

  const visibleAllocations: RoleHardwareAllocation[] = useMemo(() => {
    const all = telemetry?.hardwareAllocation || [];
    if (effectiveScope === 'graph') return all;
    return all.filter((a) => a.role === effectiveScope);
  }, [telemetry, effectiveScope]);

  const roleScopedFindings: BottleneckFinding[] = useMemo(() => {
    if (!forensics || effectiveScope === 'graph') return [];
    return forensics.findings.filter((f) => f.scope === effectiveScope);
  }, [forensics, effectiveScope]);

  const graphFindings: BottleneckFinding[] = useMemo(() => {
    if (!forensics) return [];
    if (effectiveScope === 'graph') return forensics.findings;
    return forensics.findings.filter((f) => f.scope !== effectiveScope);
  }, [forensics, effectiveScope]);

  return (
    <Panel
      title="Post-Run Analysis Workspace"
      subtitle={`${deployment?.name || run.deploymentId} · ${run.id} · trace ${run.config.traceId}`}
      actions={
        <>
          <StatusBadge status={telemetry?.status || run.status} />
          <Button variant="secondary" size="xs" onClick={() => void loadWorkspace()} isLoading={loading}>
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </Button>
          <Button
            variant="primary"
            size="xs"
            onClick={() => void handleDownloadReport()}
            isLoading={downloading}
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Download HTML Report</span>
          </Button>
        </>
      }
    >
      <div className="space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-theme-border pb-4">
          <div role="tablist" aria-label="Post-run analysis tabs" className="flex flex-wrap gap-1.5">
            {TABS.map((tab) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`post-run-tab-${tab.id}`}
                  role="tab"
                  type="button"
                  aria-selected={selected}
                  aria-controls={`post-run-panel-${tab.id}`}
                  onClick={() => setActiveTab(tab.id)}
                  className={cx(
                    'min-h-10 px-4 py-2 rounded-lg text-sm font-semibold transition-colors duration-[120ms] border',
                    selected
                      ? 'bg-accent-tint text-accent border-accent/40'
                      : 'bg-theme-bg text-theme-muted border-theme-border hover:text-theme-text hover:border-control-line',
                  )}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          <div className="w-full lg:w-80 space-y-1.5">
            <FieldLabel htmlFor="post-run-role-scope">Telemetry Role Scope</FieldLabel>
            <SelectInput
              id="post-run-role-scope"
              aria-label="Telemetry Role Scope"
              aria-describedby={activeTab === 'overview' ? 'overview-scope-note' : undefined}
              value={effectiveScope}
              disabled={activeTab === 'overview'}
              onChange={(e) => setSelectedRole(e.target.value)}
            >
              <option value="graph">Whole Graph (DynamoGraphDeployment)</option>
              {roleOptions.map((role) => (
                <option key={role} value={role}>
                  {roleDisplayName(role)}
                </option>
              ))}
            </SelectInput>
            {activeTab === 'overview' && (
              <p id="overview-scope-note" className="text-[11px] leading-snug text-theme-muted flex items-start gap-1.5">
                <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-accent" aria-hidden="true" />
                <span>
                  Overview is locked to whole-graph scope because latency percentiles are non-additive across Dynamo
                  roles. Switch to Serving, Hardware, or Bottlenecks to filter by role.
                </span>
              </p>
            )}
          </div>
        </div>

        {telemetry?.clockSkewWarning && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning-bg px-4 py-3 text-xs text-warning"
          >
            <TriangleAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              <strong>Clock Skew ({telemetry.clockSkewSeconds >= 0 ? '+' : ''}{telemetry.clockSkewSeconds.toFixed(2)}s):</strong>{' '}
              {telemetry.clockSkewWarning}
            </span>
          </div>
        )}

        {downloadError && <FormError message={downloadError} />}
        {error && <FormError message={error} />}

        {loading && !telemetry ? (
          <div className="py-10 text-center text-sm text-theme-muted">Loading post-run telemetry and forensics...</div>
        ) : (
          telemetry && (
            <>
              {activeTab === 'overview' && (
                <div
                  id="post-run-panel-overview"
                  role="tabpanel"
                  aria-labelledby="post-run-tab-overview"
                  className="space-y-5"
                >
                  <div className="rounded-lg border border-accent/30 bg-accent-tint/40 px-4 py-3 text-xs text-theme-text flex items-start gap-2">
                    <Info className="h-4 w-4 shrink-0 mt-0.5 text-accent" aria-hidden="true" />
                    <span>{nonAdditiveNote}</span>
                  </div>

                  <div className="grid gap-3 grid-cols-2 lg:grid-cols-5">
                    <KpiBlock
                      label="TTFT (Avg / P95 / P99)"
                      primary={clientMetrics ? formatMs(clientMetrics.ttftP95Ms, 1) : '—'}
                      detail={
                        clientMetrics
                          ? `Avg ${formatMs(clientMetrics.ttftAvgMs, 1)} · P99 ${formatMs(clientMetrics.ttftP99Ms, 1)}`
                          : 'No client metrics'
                      }
                    />
                    <KpiBlock
                      label="TPOT (Avg / P95 / P99)"
                      primary={clientMetrics ? formatMs(clientMetrics.tpotP95Ms, 2) : '—'}
                      detail={
                        clientMetrics
                          ? `Avg ${formatMs(clientMetrics.tpotAvgMs, 2)} · P99 ${formatMs(clientMetrics.tpotP99Ms, 2)}`
                          : 'No client metrics'
                      }
                    />
                    <KpiBlock
                      label="E2E Latency (P95)"
                      primary={clientMetrics ? formatMs(clientMetrics.e2eP95Ms, 1) : '—'}
                      detail={
                        clientMetrics
                          ? `Avg ${formatMs(clientMetrics.e2eAvgMs, 1)} · P99 ${formatMs(clientMetrics.e2eP99Ms, 1)}`
                          : 'No client metrics'
                      }
                    />
                    <KpiBlock
                      label="Aggregate Throughput"
                      primary={`${formatNumber(telemetry.graphScope.aggregateThroughputTokSec, 1)} tok/s`}
                      detail={clientMetrics ? `${formatNumber(clientMetrics.requestRateRps, 2)} req/s` : '—'}
                    />
                    <KpiBlock
                      label="Total GPUs & Reliability"
                      primary={`${telemetry.graphScope.totalGpus} GPUs`}
                      detail={
                        clientMetrics
                          ? `${clientMetrics.completedRequests} ok · ${clientMetrics.failedRequests} err (${formatRatioPct(clientMetrics.errorRate)})`
                          : '—'
                      }
                    />
                  </div>

                  {forensics && (
                    <div className="rounded-lg border border-theme-border bg-theme-card p-4 space-y-4">
                      <LatencyBreakdownChart breakdown={forensics.latencyBreakdown} testId="overview-latency-breakdown" />
                      {forensics.primaryBottleneck && (
                        <div className="rounded-lg border border-theme-border bg-theme-bg p-3.5 flex flex-wrap items-start justify-between gap-3">
                          <div className="space-y-1 min-w-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-xs font-semibold text-theme-text">Primary Bottleneck</span>
                              <StatusBadge status={forensics.primaryBottleneck.severity} size="xs" />
                              <Badge tone="neutral" size="xs">
                                {formatBottleneckCategory(forensics.primaryBottleneck.category)}
                              </Badge>
                            </div>
                            <p className="text-xs text-theme-text">{forensics.primaryBottleneck.summary}</p>
                          </div>
                          <Button variant="secondary" size="xs" onClick={() => setActiveTab('bottlenecks')}>
                            Inspect Bottlenecks
                          </Button>
                        </div>
                      )}
                    </div>
                  )}

                  <div className="rounded-lg border border-theme-border bg-theme-bg p-4">
                    <div className="text-xs font-semibold text-theme-text mb-3">Run Metadata</div>
                    <dl className="grid gap-3 grid-cols-2 md:grid-cols-4 text-xs">
                      <MetaItem label="Trace ID" value={run.config.traceId} mono />
                      <MetaItem label="Concurrency / Requests" value={`C=${run.config.concurrency} · N=${run.config.requestCount}`} mono />
                      <MetaItem label="Input / Output Tokens" value={`${run.config.inputTokens} / ${run.config.outputTokens}`} mono />
                      <MetaItem label="Streaming SSE" value={run.config.streaming ? 'Enabled' : 'Disabled'} />
                      <MetaItem label="Preset / Engine" value={deployment ? `${deployment.preset} · ${deployment.engine}` : '—'} mono />
                      <MetaItem label="Namespace" value={run.namespace || '—'} mono />
                      <MetaItem label="Window Span" value={formatWindowDuration(telemetry.windowStart, telemetry.windowEnd)} mono />
                      <MetaItem label="Finished" value={formatDateTimeCompact(run.finishedAt || run.createdAt)} mono />
                    </dl>
                  </div>
                </div>
              )}

              {activeTab === 'serving' && (
                <div
                  id="post-run-panel-serving"
                  role="tabpanel"
                  aria-labelledby="post-run-tab-serving"
                  className="space-y-5"
                >
                  {effectiveScope === 'graph' && (
                    <div className="overflow-x-auto rounded-lg border border-theme-border">
                      <table className="w-full text-left border-collapse text-xs">
                        <thead>
                          <tr className="border-b border-theme-border bg-theme-bg font-semibold text-theme-muted">
                            <th className="py-2.5 px-3">Role</th>
                            <th className="py-2.5 px-3 text-right">Queue Depth</th>
                            <th className="py-2.5 px-3 text-right">Running</th>
                            <th className="py-2.5 px-3 text-right">Waiting</th>
                            <th className="py-2.5 px-3 text-right">KV Cache Usage</th>
                            <th className="py-2.5 px-3 text-right">Prefix Cache Hit</th>
                            <th className="py-2.5 px-3 text-right">Throughput (tok/s)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-theme-border">
                          {roleOptions.map((role) => {
                            const rt = telemetry.roles[role];
                            if (!rt) return null;
                            return (
                              <tr key={role} className="min-h-[44px] hover:bg-theme-bg/60">
                                <td className="py-2.5 px-3 font-semibold text-theme-text">{roleDisplayName(role)}</td>
                                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{formatNumber(rt.serving.queueDepth, 2)}</td>
                                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{formatNumber(rt.serving.runningRequests, 2)}</td>
                                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{formatNumber(rt.serving.waitingRequests, 2)}</td>
                                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{formatRatioPct(rt.serving.kvCacheUsageRatio)}</td>
                                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{formatRatioPct(rt.serving.prefixCacheHitRatio)}</td>
                                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{formatNumber(rt.serving.throughputTokSec, 1)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {focusedRoleTelemetry ? (
                    <>
                      <div className="flex items-center justify-between gap-2 text-xs text-theme-muted">
                        <span className="inline-flex items-center gap-1.5 font-semibold text-theme-text">
                          <Activity className="h-4 w-4 text-accent" aria-hidden="true" />
                          <span>
                            Serving Telemetry — {roleDisplayName(focusedRoleTelemetry.role)}
                            {effectiveScope === 'graph' ? ' (primary role series)' : ''}
                          </span>
                        </span>
                        <span className="font-mono tabular-nums">
                          Window: {formatWindowDuration(telemetry.windowStart, telemetry.windowEnd)}
                        </span>
                      </div>

                      <div className="grid gap-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
                        <KpiBlock label="Queue Depth" primary={formatNumber(focusedRoleTelemetry.serving.queueDepth, 2)} />
                        <KpiBlock label="Running Requests" primary={formatNumber(focusedRoleTelemetry.serving.runningRequests, 2)} />
                        <KpiBlock label="Waiting Requests" primary={formatNumber(focusedRoleTelemetry.serving.waitingRequests, 2)} />
                        <KpiBlock label="KV Cache Usage" primary={formatRatioPct(focusedRoleTelemetry.serving.kvCacheUsageRatio)} />
                        <KpiBlock label="Prefix Cache Hit" primary={formatRatioPct(focusedRoleTelemetry.serving.prefixCacheHitRatio)} />
                        <KpiBlock label="Throughput" primary={`${formatNumber(focusedRoleTelemetry.serving.throughputTokSec, 1)} tok/s`} />
                      </div>

                      <div className="grid gap-4 md:grid-cols-2">
                        <SparklineChart
                          testId="serving-chart-throughput"
                          title="Throughput"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          unit="tok/s"
                          series={[
                            {
                              label: 'Throughput',
                              points: focusedRoleTelemetry.series.throughputTokSec || [],
                              colorVar: 'var(--chart-series-1)',
                            },
                          ]}
                        />
                        <SparklineChart
                          testId="serving-chart-requests"
                          title="Running vs Waiting Requests"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          series={[
                            {
                              label: 'Running',
                              points: focusedRoleTelemetry.series.runningRequests || [],
                              colorVar: 'var(--chart-series-2)',
                            },
                            {
                              label: 'Waiting',
                              points: focusedRoleTelemetry.series.waitingRequests || [],
                              colorVar: 'var(--chart-series-3)',
                            },
                          ]}
                        />
                        <SparklineChart
                          testId="serving-chart-queue"
                          title="Queue Depth"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          series={[
                            {
                              label: 'Queue Depth',
                              points: focusedRoleTelemetry.series.queueDepth || [],
                              colorVar: 'var(--chart-series-4)',
                            },
                          ]}
                        />
                        <SparklineChart
                          testId="serving-chart-cache"
                          title="KV Cache Usage & Prefix Hit Ratio"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          unit="%"
                          minY={0}
                          maxY={100}
                          series={[
                            {
                              label: 'KV Usage',
                              points: focusedRoleTelemetry.series.kvCacheUsageRatio || [],
                              colorVar: 'var(--chart-series-5)',
                              scale: 100,
                            },
                            {
                              label: 'Prefix Hit',
                              points: focusedRoleTelemetry.series.prefixCacheHitRatio || [],
                              colorVar: 'var(--chart-series-2)',
                              scale: 100,
                            },
                          ]}
                        />
                      </div>
                    </>
                  ) : (
                    <div className="rounded-lg border border-dashed border-theme-border p-6 text-center text-xs text-theme-muted">
                      No serving telemetry recorded for the selected scope.
                    </div>
                  )}
                </div>
              )}

              {activeTab === 'hardware' && (
                <div
                  id="post-run-panel-hardware"
                  role="tabpanel"
                  aria-labelledby="post-run-tab-hardware"
                  className="space-y-5"
                >
                  <div className="space-y-3">
                    <div className="flex items-center gap-2 text-xs font-semibold text-theme-text">
                      <Cpu className="h-4 w-4 text-accent" aria-hidden="true" />
                      <span>Per-Role Isolated Hardware &amp; DRA Allocations</span>
                    </div>

                    {visibleAllocations.length === 0 ? (
                      <div className="rounded-lg border border-dashed border-theme-border p-5 text-xs text-theme-muted">
                        No hardware allocations found for {roleDisplayName(effectiveScope)}.
                      </div>
                    ) : (
                      <div className="space-y-3">
                        {visibleAllocations.map((alloc) => (
                          <div
                            key={alloc.role}
                            data-testid={`hardware-alloc-${alloc.role}`}
                            className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="text-sm font-semibold text-theme-text">
                                  {roleDisplayName(alloc.role)}
                                </span>
                                <Badge tone="neutral" size="xs">
                                  {alloc.podCount} {alloc.podCount === 1 ? 'pod' : 'pods'}
                                </Badge>
                                <Badge
                                  tone={alloc.exactAccelerators === null ? 'warning' : 'brand'}
                                  size="xs"
                                  className="font-mono tabular-nums"
                                >
                                  Accelerators: {alloc.acceleratorDisplay}
                                </Badge>
                              </div>
                              <StatusBadge status={alloc.draStatus} label={draBadgeLabel(alloc.draStatus)} size="xs" />
                            </div>

                            {alloc.warnings && alloc.warnings.length > 0 && (
                              <div className="rounded border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1">
                                {alloc.warnings.map((w) => (
                                  <div key={w} className="flex items-start gap-1.5">
                                    <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                                    <span>{w}</span>
                                  </div>
                                ))}
                              </div>
                            )}

                            {alloc.nodes.length > 0 && (
                              <div className="overflow-x-auto rounded border border-theme-border bg-theme-card">
                                <table className="w-full text-left border-collapse text-xs">
                                  <thead>
                                    <tr className="border-b border-theme-border bg-theme-bg/70 text-theme-muted font-semibold">
                                      <th className="py-2 px-3">Node</th>
                                      <th className="py-2 px-3">GPU SKU</th>
                                      <th className="py-2 px-3 text-right">Accelerators</th>
                                      <th className="py-2 px-3">DRA Claims</th>
                                      <th className="py-2 px-3">Pods</th>
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-theme-border">
                                    {alloc.nodes.map((node) => (
                                      <tr key={`${alloc.role}-${node.nodeName}`}>
                                        <td className="py-2 px-3 font-mono text-theme-text">{node.nodeName}</td>
                                        <td className="py-2 px-3 font-mono text-theme-muted">{node.gpuSku || '-'}</td>
                                        <td className="py-2 px-3 text-right font-mono tabular-nums font-semibold text-theme-text">
                                          {node.acceleratorDisplay}
                                        </td>
                                        <td className="py-2 px-3">
                                          {node.draClaims && node.draClaims.length > 0 ? (
                                            <div className="flex flex-wrap gap-1">
                                              {node.draClaims.map((claim) => (
                                                <Badge key={claim} tone="info" size="xs" className="font-mono">
                                                  {claim}
                                                </Badge>
                                              ))}
                                            </div>
                                          ) : (
                                            <span className="text-theme-muted">—</span>
                                          )}
                                        </td>
                                        <td className="py-2 px-3 font-mono text-[11px] text-theme-muted">
                                          {node.podNames.join(', ')}
                                        </td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {focusedRoleTelemetry && (
                    <div className="space-y-3">
                      <div className="text-xs font-semibold text-theme-text">
                        NVIDIA DCGM Telemetry — {roleDisplayName(focusedRoleTelemetry.role)}
                        {effectiveScope === 'graph' ? ' (primary GPU role)' : ''}
                      </div>

                      <div className="grid gap-3 grid-cols-2 lg:grid-cols-4">
                        <KpiBlock
                          label="GPU Utilization"
                          primary={`${formatNumber(focusedRoleTelemetry.hardware.gpuUtilizationPct, 1)}%`}
                        />
                        <KpiBlock
                          label="GPU Memory (Used / Total)"
                          primary={`${formatNumber(focusedRoleTelemetry.hardware.gpuMemoryUsedMiB, 0)} MiB`}
                          detail={`of ${formatNumber(focusedRoleTelemetry.hardware.gpuMemoryTotalMiB, 0)} MiB`}
                        />
                        <KpiBlock
                          label="GPU Power Usage"
                          primary={`${formatNumber(focusedRoleTelemetry.hardware.gpuPowerWatts, 1)} W`}
                        />
                        <KpiBlock
                          label="GPU Temperature"
                          primary={`${formatNumber(focusedRoleTelemetry.hardware.gpuTemperatureC, 1)} °C`}
                        />
                      </div>

                      <div className="grid gap-4 md:grid-cols-2">
                        <SparklineChart
                          testId="hardware-chart-util"
                          title="GPU Utilization"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          unit="%"
                          minY={0}
                          maxY={100}
                          series={[
                            {
                              label: 'GPU Util',
                              points: focusedRoleTelemetry.series.gpuUtilizationPct || [],
                              colorVar: 'var(--chart-series-1)',
                            },
                          ]}
                        />
                        <SparklineChart
                          testId="hardware-chart-memory"
                          title="GPU Memory Used"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          unit="MiB"
                          decimals={0}
                          series={[
                            {
                              label: 'Memory Used',
                              points: focusedRoleTelemetry.series.gpuMemoryUsedMiB || [],
                              colorVar: 'var(--chart-series-2)',
                            },
                          ]}
                        />
                        <SparklineChart
                          testId="hardware-chart-power"
                          title="GPU Power Draw"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          unit="W"
                          series={[
                            {
                              label: 'Power',
                              points: focusedRoleTelemetry.series.gpuPowerWatts || [],
                              colorVar: 'var(--chart-series-3)',
                            },
                          ]}
                        />
                        <SparklineChart
                          testId="hardware-chart-temp"
                          title="GPU Temperature"
                          subtitle={roleDisplayName(focusedRoleTelemetry.role)}
                          unit="°C"
                          series={[
                            {
                              label: 'Temperature',
                              points: focusedRoleTelemetry.series.gpuTemperatureC || [],
                              colorVar: 'var(--chart-series-5)',
                            },
                          ]}
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}

              {activeTab === 'bottlenecks' && forensics && (
                <div
                  id="post-run-panel-bottlenecks"
                  role="tabpanel"
                  aria-labelledby="post-run-tab-bottlenecks"
                  className="space-y-5"
                >
                  <div className="rounded-lg border border-theme-border bg-theme-card p-4">
                    <LatencyBreakdownChart breakdown={forensics.latencyBreakdown} testId="bottlenecks-latency-breakdown" />
                  </div>

                  <div className="grid gap-3 sm:grid-cols-3">
                    <div className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 flex items-center justify-between gap-2">
                      <div>
                        <div className="text-[11px] font-medium text-theme-muted">Pod Skew Ratio</div>
                        <div className="mt-1 font-mono text-lg font-bold tabular-nums text-theme-text">
                          {forensics.podSkewRatio !== null ? `${forensics.podSkewRatio.toFixed(2)}x` : 'N/A'}
                        </div>
                      </div>
                      <Badge tone={forensics.podSkewRatio !== null && forensics.podSkewRatio >= 1.5 ? 'warning' : 'neutral'} size="xs">
                        {forensics.podSkewRatio !== null ? 'Measured' : 'Single / Unavailable'}
                      </Badge>
                    </div>

                    <div className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 flex items-center justify-between gap-2">
                      <div>
                        <div className="text-[11px] font-medium text-theme-muted">KV Transfer Saturation</div>
                        <div className="mt-1 text-sm font-semibold text-theme-text">
                          {forensics.kvTransferSaturated ? 'Saturated' : 'Normal'}
                        </div>
                      </div>
                      <StatusBadge
                        status={forensics.kvTransferSaturated ? 'critical' : 'healthy'}
                        label={forensics.kvTransferSaturated ? 'Saturated' : 'Normal'}
                        size="xs"
                      />
                    </div>

                    <div className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 flex items-center justify-between gap-2">
                      <div>
                        <div className="text-[11px] font-medium text-theme-muted">Findings Count</div>
                        <div className="mt-1 font-mono text-lg font-bold tabular-nums text-theme-text">
                          {forensics.findings.length}
                        </div>
                      </div>
                      {forensics.primaryBottleneck && (
                        <StatusBadge status={forensics.primaryBottleneck.severity} size="xs" />
                      )}
                    </div>
                  </div>

                  {effectiveScope !== 'graph' && (
                    <div className="space-y-3">
                      <div className="text-xs font-semibold text-theme-text">
                        Findings Scoped to {roleDisplayName(effectiveScope)}
                      </div>
                      {roleScopedFindings.length === 0 ? (
                        <div className="rounded-lg border border-dashed border-theme-border bg-theme-bg px-4 py-3 text-xs text-theme-muted">
                          No role-specific bottleneck findings tripped for {roleDisplayName(effectiveScope)}. Whole-graph
                          context findings remain visible below.
                        </div>
                      ) : (
                        <div className="space-y-3">
                          {roleScopedFindings.map((finding) => (
                            <FindingCard key={`${finding.rank}-${finding.category}-${finding.scope}`} finding={finding} highlighted />
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="space-y-3">
                    <div className="text-xs font-semibold text-theme-text">
                      {effectiveScope === 'graph' ? 'Ranked Bottleneck Findings' : 'Whole-Graph Context Findings'}
                    </div>
                    {graphFindings.length === 0 ? (
                      <div className="rounded-lg border border-dashed border-theme-border bg-theme-bg px-4 py-4 text-xs text-theme-muted">
                        No bottleneck findings reported for this simulation run.
                      </div>
                    ) : (
                      <div className="space-y-3">
                        {graphFindings.map((finding) => (
                          <FindingCard key={`${finding.rank}-${finding.category}-${finding.scope}`} finding={finding} />
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {combinedWarnings.length > 0 && (
                <div className="rounded-lg border border-warning/30 bg-warning-bg px-4 py-3 text-xs text-warning space-y-1">
                  {combinedWarnings.map((w) => (
                    <div key={w} className="flex items-start gap-2">
                      <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}
            </>
          )
        )}
      </div>
    </Panel>
  );
}

function KpiBlock({ label, primary, detail }: { label: string; primary: string; detail?: string }) {
  return (
    <div className="rounded-lg border border-theme-border bg-theme-bg px-3.5 py-3 min-w-0">
      <div className="text-[11px] font-medium text-theme-muted truncate">{label}</div>
      <div className="mt-1 font-mono text-base font-bold tabular-nums text-theme-text truncate">{primary}</div>
      {detail && <div className="mt-0.5 text-[11px] text-theme-muted tabular-nums truncate">{detail}</div>}
    </div>
  );
}

function MetaItem({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="text-[11px] text-theme-muted">{label}</dt>
      <dd className={cx('mt-0.5 text-theme-text truncate', mono && 'font-mono')}>{value}</dd>
    </div>
  );
}

function FindingCard({ finding, highlighted = false }: { finding: BottleneckFinding; highlighted?: boolean }) {
  return (
    <div
      data-testid={`bottleneck-finding-${finding.rank}`}
      className={cx(
        'rounded-lg border p-4 space-y-3',
        highlighted ? 'border-accent/50 bg-accent-tint/25' : 'border-theme-border bg-theme-bg',
      )}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <Badge tone="brand" size="xs" className="font-mono">
            #{finding.rank}
          </Badge>
          <StatusBadge status={finding.severity} size="xs" />
          <Badge tone="neutral" size="xs">
            {formatBottleneckCategory(finding.category)}
          </Badge>
          <Badge tone="neutral" size="xs" className="font-mono">
            scope: {finding.scope}
          </Badge>
        </div>
        {highlighted && (
          <Badge tone="brand" size="xs">
            <ShieldAlert className="h-3 w-3" aria-hidden="true" />
            <span>Role Match</span>
          </Badge>
        )}
      </div>

      <p className="text-sm font-semibold text-theme-text leading-snug">{finding.summary}</p>

      {finding.evidence.length > 0 && (
        <div className="space-y-1">
          <div className="text-[11px] font-semibold text-theme-muted uppercase tracking-wide">Evidence</div>
          <ul className="space-y-1">
            {finding.evidence.map((ev) => (
              <li
                key={ev}
                className="font-mono text-xs text-theme-text bg-theme-card border border-theme-border rounded px-2.5 py-1.5 break-words"
              >
                {ev}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="rounded border border-accent/25 bg-accent-tint/35 px-3 py-2 text-xs text-theme-text">
        <span className="font-semibold text-accent">Recommendation: </span>
        <span>{finding.recommendation}</span>
      </div>
    </div>
  );
}

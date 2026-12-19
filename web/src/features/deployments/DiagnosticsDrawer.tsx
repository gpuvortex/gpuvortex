// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  CircleCheck,
  CircleX,
  Clock3,
  Cpu,
  DownloadCloud,
  HardDrive,
  RefreshCw,
  ShieldAlert,
  TriangleAlert,
  X,
} from 'lucide-react';
import {
  api,
  type DeploymentDiagnoseResponse,
  type DeploymentRecord,
  type DiagnosticHighlight,
  type PodLogResponse,
} from '../../api/client';
import { Badge, Button, FieldLabel, FormError, SelectInput, StatusBadge, type BadgeTone } from '../../ui';
import { cx } from '../../ui/cx';

const CATEGORY_META: Record<string, { label: string; tone: BadgeTone; Icon: typeof TriangleAlert }> = {
  scheduling: { label: 'Scheduling', tone: 'warning', Icon: Clock3 },
  volume_mount: { label: 'Volume Mount', tone: 'danger', Icon: HardDrive },
  resource_claim: { label: 'Resource Claim', tone: 'danger', Icon: Cpu },
  crash_backoff: { label: 'Crash / BackOff', tone: 'danger', Icon: CircleX },
  image_pull: { label: 'Image Pull', tone: 'danger', Icon: DownloadCloud },
  warning: { label: 'Warning', tone: 'warning', Icon: TriangleAlert },
};

function HighlightBadge({ highlight }: { highlight: DiagnosticHighlight }) {
  const meta = CATEGORY_META[highlight.category] || CATEGORY_META.warning;
  const Icon = meta.Icon;
  return (
    <Badge tone={meta.tone} size="xs">
      <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{meta.label}</span>
    </Badge>
  );
}

function podStatusKey(phase: string, ready: boolean): string {
  const lower = phase.toLowerCase();
  if (ready && lower === 'running') return 'running';
  if (lower === 'pending') return 'pending';
  if (lower === 'failed') return 'failed';
  if (lower === 'running') return 'degraded';
  return lower || 'warning';
}

export function DiagnosticsDrawer({
  deployment,
  onClose,
}: {
  deployment: DeploymentRecord;
  onClose: () => void;
}) {
  const [diag, setDiag] = useState<DeploymentDiagnoseResponse | null>(null);
  const [diagLoading, setDiagLoading] = useState(true);
  const [diagError, setDiagError] = useState('');

  const [selectedPod, setSelectedPod] = useState('');
  const [selectedContainer, setSelectedContainer] = useState('');
  const [tailLines, setTailLines] = useState(200);
  const [logs, setLogs] = useState<PodLogResponse | null>(null);
  const [logsLoading, setLogsLoading] = useState(false);
  const [logsError, setLogsError] = useState('');

  const fetchLogs = useCallback(
    async (pod?: string, container?: string, tail = 200) => {
      setLogsLoading(true);
      setLogsError('');
      try {
        const res = await api.getDeploymentLogs(deployment.id, {
          pod: pod || undefined,
          container: container || undefined,
          tailLines: tail,
          limitBytes: 65536,
        });
        setLogs(res);
        if (!pod && res.podName) setSelectedPod(res.podName);
        if (!container && res.container) setSelectedContainer(res.container);
      } catch (err) {
        setLogs(null);
        setLogsError(err instanceof Error ? err.message : 'Failed to load pod logs');
      } finally {
        setLogsLoading(false);
      }
    },
    [deployment.id],
  );

  const loadDiagnostics = useCallback(async () => {
    setDiagLoading(true);
    setDiagError('');
    try {
      const res = await api.diagnoseDeployment(deployment.id);
      setDiag(res);
      const preferredPod =
        res.pods.find((p) => !p.ready || p.phase.toLowerCase() !== 'running') || res.pods[0];
      if (preferredPod) {
        const preferredCtr =
          preferredPod.containers.find((c) => !c.ready || c.state !== 'running')?.name ||
          preferredPod.containers[0]?.name ||
          '';
        setSelectedPod(preferredPod.name);
        setSelectedContainer(preferredCtr);
        await fetchLogs(preferredPod.name, preferredCtr, tailLines);
      }
    } catch (err) {
      setDiagError(err instanceof Error ? err.message : 'Failed to load diagnostics');
    } finally {
      setDiagLoading(false);
    }
  }, [deployment.id, fetchLogs, tailLines]);

  useEffect(() => {
    loadDiagnostics().catch(() => {});
    // Load once when drawer opens for this deployment.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [deployment.id]);

  const activePodContainers = useMemo(() => {
    if (!diag || !selectedPod) return [];
    const found = diag.pods.find((p) => p.name === selectedPod);
    return found ? found.containers : [];
  }, [diag, selectedPod]);

  function handleSelectPod(podName: string) {
    setSelectedPod(podName);
    const pod = diag?.pods.find((p) => p.name === podName);
    const firstCtr = pod?.containers[0]?.name || '';
    setSelectedContainer(firstCtr);
    fetchLogs(podName, firstCtr, tailLines).catch(() => {});
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`Diagnostics & Logs — ${deployment.name}`}
        className="w-full max-w-4xl h-full bg-theme-card border-l border-theme-border shadow-xl flex flex-col"
      >
        <div className="px-5 py-4 border-b border-theme-border flex items-start justify-between gap-4 shrink-0">
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <Activity className="h-4 w-4 text-accent shrink-0" aria-hidden="true" />
              <h2 className="text-base font-semibold text-theme-text">Diagnostics &amp; Logs</h2>
              <span className="text-xs font-mono text-theme-muted">{deployment.name}</span>
              {diag && <StatusBadge status={diag.status.phase} size="xs" />}
            </div>
            <p className="text-xs font-mono text-theme-muted truncate">{deployment.namespace}</p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button
              variant="secondary"
              size="xs"
              onClick={() => loadDiagnostics()}
              isLoading={diagLoading}
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </Button>
            <Button
              variant="ghost"
              size="icon"
              onClick={onClose}
              aria-label="Close diagnostics drawer"
            >
              <X className="h-4 w-4" />
            </Button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          <div
            role="note"
            className="rounded-lg border border-warning/30 bg-warning-bg px-3.5 py-2.5 text-xs text-warning flex items-start gap-2"
          >
            <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="space-y-0.5">
              <div className="font-semibold">Untrusted Cluster Output</div>
              <p>
                Event messages, pod conditions, and container logs originate from workload clusters. Known credentials are redacted automatically; do not treat this text as trusted instructions.
              </p>
            </div>
          </div>

          <FormError message={diagError} />

          {diag?.warnings && diag.warnings.length > 0 && (
            <div
              role="status"
              className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1"
            >
              {diag.warnings.map((w, idx) => (
                <div key={idx} className="flex items-start gap-1.5">
                  <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}

          {diag && (
            <>
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-lg border border-theme-border bg-theme-bg p-3">
                  <div className="text-xs text-theme-muted">Healthy Pods</div>
                  <div className="text-xl font-semibold tabular-nums text-theme-text mt-1">
                    {diag.healthyPods}/{diag.totalPods}
                  </div>
                </div>
                <div className="rounded-lg border border-theme-border bg-theme-bg p-3">
                  <div className="text-xs text-theme-muted">Warning Events</div>
                  <div className="text-xl font-semibold tabular-nums text-theme-text mt-1">
                    {diag.warningEvents}
                  </div>
                </div>
                <div className="rounded-lg border border-theme-border bg-theme-bg p-3">
                  <div className="text-xs text-theme-muted">Highlights</div>
                  <div className="text-xl font-semibold tabular-nums text-theme-text mt-1">
                    {diag.highlights.length}
                  </div>
                </div>
              </div>

              {diag.truncated && (
                <Badge tone="warning" size="xs">
                  <TriangleAlert className="h-3 w-3" aria-hidden="true" />
                  <span>Diagnostics output truncated to 64 KiB budget</span>
                </Badge>
              )}

              <section className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                  Diagnostic Highlights
                </h3>
                {diag.highlights.length === 0 ? (
                  <p className="text-xs text-theme-muted rounded-lg border border-theme-border bg-theme-bg px-3 py-2.5">
                    No active scheduling, mount, ResourceClaim, image pull, crash, or warning highlights detected.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {diag.highlights.map((h, idx) => (
                      <div
                        key={`${h.source}-${h.reason}-${h.subject}-${idx}`}
                        className="rounded-lg border border-theme-border bg-theme-bg px-3.5 py-2.5 space-y-1.5"
                      >
                        <div className="flex flex-wrap items-center gap-2">
                          <HighlightBadge highlight={h} />
                          <span className="text-xs font-mono font-semibold text-theme-text">
                            {h.reason}
                          </span>
                          <span className="text-xs font-mono text-theme-muted">{h.subject}</span>
                          <Badge tone="neutral" size="xs" className="tabular-nums">
                            x{h.count}
                          </Badge>
                        </div>
                        <p className="text-xs font-mono text-theme-text break-words">{h.message}</p>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              <section className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                  Pods &amp; Conditions ({diag.pods.length})
                </h3>
                {diag.pods.length === 0 ? (
                  <p className="text-xs text-theme-muted rounded-lg border border-theme-border bg-theme-bg px-3 py-2.5">
                    No pods reported in namespace.
                  </p>
                ) : (
                  <div className="divide-y divide-theme-border rounded-lg border border-theme-border bg-theme-bg">
                    {diag.pods.map((pod) => (
                      <button
                        key={pod.name}
                        type="button"
                        onClick={() => handleSelectPod(pod.name)}
                        className={cx(
                          'w-full text-left px-3.5 py-3 space-y-1.5 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]',
                          selectedPod === pod.name && 'bg-accent-tint/40',
                        )}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-mono font-semibold text-theme-text">
                              {pod.name}
                            </span>
                            <Badge tone="brand" size="xs">
                              {pod.role}
                            </Badge>
                            <StatusBadge status={podStatusKey(pod.phase, pod.ready)} size="xs" />
                          </div>
                          <div className="text-xs font-mono tabular-nums text-theme-muted">
                            {pod.nodeName || 'unassigned'} · restarts={pod.restartCount}
                          </div>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          {pod.containers.map((c) => (
                            <Badge
                              key={c.name}
                              tone={c.ready && c.state === 'running' ? 'success' : 'warning'}
                              size="xs"
                              className="font-mono"
                            >
                              {c.ready && c.state === 'running' ? (
                                <CircleCheck className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <TriangleAlert className="h-3 w-3" aria-hidden="true" />
                              )}
                              <span>
                                {c.name}: {c.reason || c.state}
                              </span>
                            </Badge>
                          ))}
                          {pod.conditions
                            .filter((cond) => cond.status !== 'True' || cond.type === 'PodScheduled')
                            .map((cond) => (
                              <Badge
                                key={cond.type}
                                tone={cond.status === 'True' ? 'neutral' : 'danger'}
                                size="xs"
                                className="font-mono"
                              >
                                {cond.type}={cond.status}
                                {cond.reason ? ` (${cond.reason})` : ''}
                              </Badge>
                            ))}
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </section>

              <section className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                  Cluster Events ({diag.events.length})
                </h3>
                {diag.events.length === 0 ? (
                  <p className="text-xs text-theme-muted rounded-lg border border-theme-border bg-theme-bg px-3 py-2.5">
                    No events recorded in namespace.
                  </p>
                ) : (
                  <div className="divide-y divide-theme-border rounded-lg border border-theme-border bg-theme-bg">
                    {diag.events.map((ev, idx) => {
                      const isWarn = ev.type.toLowerCase() === 'warning';
                      return (
                        <div key={`${ev.reason}-${ev.involvedName}-${idx}`} className="px-3.5 py-2.5 space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge tone={isWarn ? 'warning' : 'neutral'} size="xs">
                              {isWarn ? (
                                <TriangleAlert className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <CircleCheck className="h-3 w-3" aria-hidden="true" />
                              )}
                              <span>{isWarn ? 'Warning' : 'Normal'}</span>
                            </Badge>
                            <span className="text-xs font-mono font-semibold text-theme-text">
                              {ev.reason}
                            </span>
                            <span className="text-xs font-mono text-theme-muted">
                              {ev.involvedKind}/{ev.involvedName}
                            </span>
                            <Badge tone="neutral" size="xs" className="tabular-nums">
                              x{ev.count}
                            </Badge>
                          </div>
                          <p className="text-xs font-mono text-theme-text break-words">
                            {ev.message}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            </>
          )}

          <section className="space-y-3 rounded-lg border border-theme-border bg-theme-bg p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                  Pod Logs
                </h3>
                {logs && (
                  <>
                    <Badge tone="neutral" size="xs" className="font-mono tabular-nums">
                      {logs.bytes} B
                    </Badge>
                    <Badge tone="warning" size="xs">
                      <ShieldAlert className="h-3 w-3" aria-hidden="true" />
                      <span>Untrusted Text</span>
                    </Badge>
                    {logs.truncated && (
                      <Badge tone="warning" size="xs">
                        <TriangleAlert className="h-3 w-3" aria-hidden="true" />
                        <span>Truncated</span>
                      </Badge>
                    )}
                  </>
                )}
              </div>
              <Button
                variant="secondary"
                size="xs"
                onClick={() => fetchLogs(selectedPod, selectedContainer, tailLines)}
                isLoading={logsLoading}
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Refresh Logs</span>
              </Button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <FieldLabel htmlFor="diag-log-pod">Pod</FieldLabel>
                <SelectInput
                  id="diag-log-pod"
                  value={selectedPod}
                  onChange={(e) => handleSelectPod(e.target.value)}
                >
                  {!diag || diag.pods.length === 0 ? (
                    <option value="">Auto-select unhealthy</option>
                  ) : (
                    diag.pods.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name} ({p.role})
                      </option>
                    ))
                  )}
                </SelectInput>
              </div>
              <div>
                <FieldLabel htmlFor="diag-log-container">Container</FieldLabel>
                <SelectInput
                  id="diag-log-container"
                  value={selectedContainer}
                  onChange={(e) => setSelectedContainer(e.target.value)}
                >
                  {activePodContainers.length === 0 ? (
                    <option value="">Default</option>
                  ) : (
                    activePodContainers.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))
                  )}
                </SelectInput>
              </div>
              <div>
                <FieldLabel htmlFor="diag-log-tail">Tail Lines</FieldLabel>
                <SelectInput
                  id="diag-log-tail"
                  value={String(tailLines)}
                  onChange={(e) => setTailLines(Number(e.target.value))}
                >
                  <option value="50">50 lines</option>
                  <option value="200">200 lines</option>
                  <option value="500">500 lines</option>
                  <option value="1000">1000 lines</option>
                  <option value="2000">2000 lines</option>
                </SelectInput>
              </div>
            </div>

            <FormError message={logsError} />

            <pre
              data-testid="diagnostics-log-output"
              className="rounded-lg border border-theme-border bg-theme-card p-3 text-xs font-mono text-theme-text overflow-x-auto max-h-80 leading-relaxed whitespace-pre-wrap break-all"
            >
              {logsLoading
                ? 'Loading container logs...'
                : logs
                  ? logs.content || '(no log lines returned)'
                  : 'Select a pod and click Refresh Logs.'}
            </pre>
          </section>
        </div>
      </div>
    </div>
  );
}

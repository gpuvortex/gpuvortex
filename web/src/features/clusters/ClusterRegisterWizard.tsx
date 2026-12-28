// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useReducer, useRef, useState, type FormEvent } from 'react';
import {
  Check,
  Copy,
  ExternalLink,
  HardDrive,
  Info,
  KeyRound,
  RefreshCw,
  ShieldAlert,
  TriangleAlert,
  X,
} from 'lucide-react';
import {
  api,
  type ClusterProbeResponse,
  type CreateClusterResponse,
  type SetupHint,
} from '../../api/client';
import {
  Badge,
  Button,
  FieldLabel,
  FormError,
  Panel,
  StatusBadge,
  TextArea,
  TextInput,
  cx,
} from '../../ui';
import {
  DEFAULT_STORAGE_NAMESPACE,
  buildCreateClusterRequest,
  buildProbeRequest,
  createInitialWizardState,
  getAdvancedSettingsDiff,
  getProbeRequestKey,
  hasNonDefaultAdvancedSettings,
  shouldAutoProbe,
  wizardReducer,
  type BasicWizardStep,
} from './wizardState';

export interface ClusterRegisterWizardProps {
  onClusterCreated: (created: CreateClusterResponse) => Promise<void> | void;
}

const AUTO_PROBE_DEBOUNCE_MS = 250;

const BASIC_STEPS: Array<{ id: BasicWizardStep; label: string }> = [
  { id: 'setup', label: '1. Setup' },
  { id: 'review', label: '2. Review' },
  { id: 'register', label: '3. Register' },
];

function isAbortError(err: unknown): boolean {
  if (err instanceof DOMException && err.name === 'AbortError') return true;
  return typeof err === 'object' && err !== null && 'name' in err && (err as { name?: unknown }).name === 'AbortError';
}

function hintSeverityMeta(severity: string): { status: string; label: string } {
  const key = severity.trim().toLowerCase();
  if (key === 'required') return { status: 'critical', label: 'Required' };
  if (key === 'recommended') return { status: 'warning', label: 'Recommended' };
  return { status: 'info', label: 'Info' };
}

function pvcPhaseStatus(phase: string): string {
  const key = phase.trim().toLowerCase();
  if (key === 'bound') return 'ready';
  if (key === 'pending') return 'pending';
  if (key === 'lost') return 'error';
  return key || 'neutral';
}

function formatRegistrationNotice(created: CreateClusterResponse): string | null {
  const adopted = created.adoptedVolumes ?? [];
  const scanResults = created.scanResults ?? [];
  const scanWarnings = created.scanWarnings ?? [];
  if (adopted.length === 0 && scanWarnings.length === 0) {
    return null;
  }
  const parts: string[] = [`Registered ${created.name}`];
  if (adopted.length > 0) {
    const names = adopted.map((v) => v.name).join(', ');
    parts.push(`adopted ${adopted.length} volume${adopted.length === 1 ? '' : 's'} (${names})`);
  }
  if (scanResults.length > 0) {
    const okCount = scanResults.filter((r) => !r.warning).length;
    parts.push(`scanned ${okCount}/${scanResults.length}`);
  }
  if (scanWarnings.length > 0) {
    parts.push(`warnings: ${scanWarnings.join('; ')}`);
  }
  return `${parts.join(' — ')}.`;
}

export function ClusterRegisterWizard({ onClusterCreated }: ClusterRegisterWizardProps) {
  const [state, dispatch] = useReducer(wizardReducer, undefined, createInitialWizardState);
  const [probeResult, setProbeResult] = useState<ClusterProbeResponse | null>(null);
  const [probing, setProbing] = useState(false);
  const [probeError, setProbeError] = useState('');
  const [submitError, setSubmitError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [registerNotice, setRegisterNotice] = useState<string | null>(null);
  const [registerNoticeHasWarning, setRegisterNoticeHasWarning] = useState(false);
  const [copiedHintKey, setCopiedHintKey] = useState<string | null>(null);

  const debounceRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const probeSeqRef = useRef(0);
  const lastProbedKeyRef = useRef('');
  const copyTimerRef = useRef<number | null>(null);

  const cancelPendingProbe = useCallback(() => {
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    probeSeqRef.current += 1;
    setProbing(false);
  }, []);

  useEffect(() => {
    return () => {
      cancelPendingProbe();
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, [cancelPendingProbe]);

  const executeProbe = useCallback(
    async (probeKey: string) => {
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = ++probeSeqRef.current;
      lastProbedKeyRef.current = probeKey;
      setProbing(true);
      setProbeError('');
      try {
        const res = await api.probeCluster(buildProbeRequest(state), controller.signal);
        if (seq !== probeSeqRef.current) return;
        setProbeResult(res);
        dispatch({ type: 'reconcile_probe', probe: res });
      } catch (err) {
        if (isAbortError(err)) {
          if (lastProbedKeyRef.current === probeKey) {
            lastProbedKeyRef.current = '';
          }
          return;
        }
        if (seq !== probeSeqRef.current) return;
        setProbeResult(null);
        setProbeError(err instanceof Error ? err.message : 'Cluster readiness probe failed');
      } finally {
        if (seq === probeSeqRef.current) {
          abortRef.current = null;
          setProbing(false);
        }
      }
    },
    [state],
  );

  const probeKey = getProbeRequestKey(state);
  const autoProbeEligible = shouldAutoProbe(state);

  useEffect(() => {
    if (!autoProbeEligible || submitting) {
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      return;
    }
    if (probeKey === lastProbedKeyRef.current) {
      return;
    }
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
    }
    debounceRef.current = window.setTimeout(() => {
      debounceRef.current = null;
      void executeProbe(probeKey);
    }, AUTO_PROBE_DEBOUNCE_MS);

    return () => {
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
    };
  }, [autoProbeEligible, executeProbe, probeKey, submitting]);

  function handleReprobe() {
    setSubmitError('');
    setRegisterNotice(null);
    void executeProbe(probeKey);
  }

  function handleGoToReview() {
    setSubmitError('');
    if (!state.name.trim()) {
      setSubmitError('Cluster name is required before reviewing.');
      return;
    }
    dispatch({ type: 'set_step', step: 'review' });
  }

  async function handleCopyHint(hint: SetupHint, key: string) {
    try {
      await navigator.clipboard?.writeText(hint.command);
      setCopiedHintKey(key);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedHintKey((prev) => (prev === key ? null : prev));
        copyTimerRef.current = null;
      }, 2000);
    } catch {
      setProbeError('Clipboard copy is unavailable in this browser context. Select and copy the command manually.');
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setSubmitError('');
    setRegisterNotice(null);
    if (!state.name.trim()) {
      setSubmitError('Cluster name is required.');
      return;
    }

    cancelPendingProbe();
    setSubmitting(true);
    if (state.mode === 'basic') {
      dispatch({ type: 'set_step', step: 'register' });
    }

    try {
      const created = await api.createCluster(buildCreateClusterRequest(state));
      const notice = formatRegistrationNotice(created);
      setProbeResult(null);
      setProbeError('');
      lastProbedKeyRef.current = '';
      dispatch({ type: 'reset_after_register' });
      if (notice) {
        setRegisterNotice(notice);
        setRegisterNoticeHasWarning(Boolean(created.scanWarnings && created.scanWarnings.length > 0));
      }
      await onClusterCreated(created);
    } catch (err) {
      if (state.mode === 'basic') {
        dispatch({ type: 'set_step', step: 'setup' });
      }
      setSubmitError(err instanceof Error ? err.message : 'Create failed');
    } finally {
      setSubmitting(false);
    }
  }

  const advancedDiffs = getAdvancedSettingsDiff(state);
  const showPreservedNote = state.mode === 'basic' && hasNonDefaultAdvancedSettings(state);
  const selectedNames = new Set(state.adoptVolumes.map((v) => v.name));
  const totalGpuCount = probeResult
    ? probeResult.gpus.reduce((sum, group) => sum + group.totalGpus, 0)
    : 0;
  const allocatableGpuCount = probeResult
    ? probeResult.gpus.reduce((sum, group) => sum + group.allocatableGpus, 0)
    : 0;
  const showSetupFields = state.mode === 'advanced' || state.step !== 'review';

  return (
    <Panel
      title="Register Kubernetes Cluster"
      subtitle="Connect a cluster via kubeconfig or in-cluster context and verify NVIDIA Dynamo, storage, and monitoring readiness."
      actions={
        <div
          className="inline-flex rounded-lg border border-theme-border bg-theme-bg p-0.5"
          role="group"
          aria-label="Cluster registration mode"
        >
          <button
            type="button"
            data-testid="wizard-mode-basic"
            aria-pressed={state.mode === 'basic'}
            disabled={submitting}
            onClick={() => dispatch({ type: 'request_mode_switch', mode: 'basic' })}
            className={cx(
              'rounded-md px-3 py-1.5 text-xs font-semibold transition-colors duration-[120ms]',
              state.mode === 'basic'
                ? 'bg-accent text-accent-ink'
                : 'text-theme-muted hover:text-theme-text hover:bg-theme-card',
            )}
          >
            Basic (Quick Setup)
          </button>
          <button
            type="button"
            data-testid="wizard-mode-advanced"
            aria-pressed={state.mode === 'advanced'}
            disabled={submitting}
            onClick={() => dispatch({ type: 'request_mode_switch', mode: 'advanced' })}
            className={cx(
              'rounded-md px-3 py-1.5 text-xs font-semibold transition-colors duration-[120ms]',
              state.mode === 'advanced'
                ? 'bg-accent text-accent-ink'
                : 'text-theme-muted hover:text-theme-text hover:bg-theme-card',
            )}
          >
            Advanced
          </button>
        </div>
      }
    >
      <div className="space-y-4">
        {registerNotice && (
          <div
            data-testid="wizard-register-result"
            role="status"
            className={cx(
              'flex items-start justify-between gap-3 rounded-lg border px-3.5 py-2.5 text-xs font-medium tabular-nums',
              registerNoticeHasWarning
                ? 'border-warning/30 bg-warning-bg text-warning'
                : 'border-ready/30 bg-ready-bg text-ready',
            )}
          >
            <span>{registerNotice}</span>
            <button
              type="button"
              onClick={() => setRegisterNotice(null)}
              aria-label="Dismiss registration notice"
              className="shrink-0 opacity-80 hover:opacity-100"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        )}

        {state.pendingModeSwitchTo === 'basic' && (
          <div
            data-testid="wizard-mode-switch-confirm"
            role="status"
            className="rounded-lg border border-warning/30 bg-warning-bg px-4 py-3 text-xs text-warning space-y-2.5"
          >
            <div className="flex items-start gap-2">
              <TriangleAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
              <div className="space-y-1">
                <p className="font-semibold">
                  Switching to Basic mode will hide non-default advanced settings (all entered values are preserved).
                </p>
                <ul className="list-disc pl-4 space-y-0.5 font-mono">
                  {advancedDiffs.map((diff) => (
                    <li key={diff.field}>
                      {diff.label}: {diff.currentValue} (default: {diff.defaultValue})
                    </li>
                  ))}
                </ul>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                variant="secondary"
                size="xs"
                onClick={() => dispatch({ type: 'confirm_mode_switch' })}
              >
                Switch to Basic (Preserve Values)
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                onClick={() => dispatch({ type: 'cancel_mode_switch' })}
              >
                Stay in Advanced
              </Button>
            </div>
          </div>
        )}

        {showPreservedNote && (
          <div
            data-testid="wizard-preserved-advanced-note"
            className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-theme-border bg-accent-tint/50 px-3.5 py-2 text-xs text-theme-text"
          >
            <div className="flex items-start gap-2 min-w-0">
              <Info className="h-3.5 w-3.5 text-accent shrink-0 mt-0.5" aria-hidden="true" />
              <span className="break-words">
                Preserved advanced overrides:{' '}
                <span className="font-mono">
                  {advancedDiffs.map((d) => `${d.label}=${d.currentValue}`).join(', ')}
                </span>
              </span>
            </div>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => dispatch({ type: 'request_mode_switch', mode: 'advanced' })}
            >
              Edit in Advanced
            </Button>
          </div>
        )}

        {state.mode === 'basic' && (
          <nav
            data-testid="wizard-stepper"
            aria-label="Cluster registration steps"
            className="flex flex-wrap items-center gap-2"
          >
            {BASIC_STEPS.map((stepMeta) => {
              const active = state.step === stepMeta.id;
              const isRegister = stepMeta.id === 'register';
              return (
                <button
                  key={stepMeta.id}
                  type="button"
                  disabled={submitting || isRegister}
                  aria-current={active ? 'step' : undefined}
                  onClick={() => {
                    if (stepMeta.id === 'setup') {
                      setSubmitError('');
                      dispatch({ type: 'set_step', step: 'setup' });
                    } else if (stepMeta.id === 'review') {
                      handleGoToReview();
                    }
                  }}
                  className={cx(
                    'rounded border px-2.5 py-1 text-xs font-semibold transition-colors duration-[120ms]',
                    active
                      ? 'border-accent bg-accent-tint text-accent'
                      : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text',
                    (submitting || isRegister) && 'cursor-default',
                  )}
                >
                  {stepMeta.label}
                </button>
              );
            })}
          </nav>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          {showSetupFields && (
            <>
              <div className="grid gap-4 md:grid-cols-2">
                <div>
                  <FieldLabel htmlFor="cluster-name">Cluster Name</FieldLabel>
                  <TextInput
                    id="cluster-name"
                    value={state.name}
                    onChange={(e) => {
                      setSubmitError('');
                      setRegisterNotice(null);
                      dispatch({ type: 'set_field', field: 'name', value: e.target.value });
                    }}
                    placeholder="prod-h100"
                    required
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="cluster-desc">Description</FieldLabel>
                  <TextInput
                    id="cluster-desc"
                    value={state.description}
                    onChange={(e) =>
                      dispatch({ type: 'set_field', field: 'description', value: e.target.value })
                    }
                    placeholder="Optional region or rack note"
                  />
                </div>
              </div>

              <div>
                <FieldLabel htmlFor="cluster-kubeconfig">Kubeconfig YAML (Optional)</FieldLabel>
                <TextArea
                  id="cluster-kubeconfig"
                  rows={2}
                  value={state.kubeconfig}
                  onChange={(e) =>
                    dispatch({ type: 'set_field', field: 'kubeconfig', value: e.target.value })
                  }
                  placeholder="Leave blank for local stub or in-cluster registration"
                />
              </div>

              {state.mode === 'advanced' && (
                <div
                  data-testid="wizard-advanced-overrides"
                  className="grid gap-4 md:grid-cols-2 rounded-lg border border-theme-border bg-theme-bg p-4"
                >
                  <div>
                    <FieldLabel htmlFor="cluster-storage-namespace">
                      Storage Namespace Override (Optional)
                    </FieldLabel>
                    <TextInput
                      id="cluster-storage-namespace"
                      value={state.storageNamespace}
                      onChange={(e) =>
                        dispatch({
                          type: 'set_field',
                          field: 'storageNamespace',
                          value: e.target.value,
                        })
                      }
                      placeholder={DEFAULT_STORAGE_NAMESPACE}
                      className="font-mono text-xs"
                    />
                  </div>
                  <div>
                    <FieldLabel htmlFor="cluster-prometheus-url">
                      Prometheus URL Override (Optional)
                    </FieldLabel>
                    <TextInput
                      id="cluster-prometheus-url"
                      value={state.prometheusUrl}
                      onChange={(e) =>
                        dispatch({
                          type: 'set_field',
                          field: 'prometheusUrl',
                          value: e.target.value,
                        })
                      }
                      placeholder="http://prometheus-operated.monitoring.svc:9090"
                      className="font-mono text-xs"
                    />
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-theme-muted">
                  {state.mode === 'basic'
                    ? 'Read-only readiness probe runs automatically once cluster name and connection source are ready.'
                    : 'Run a read-only readiness probe with your advanced overrides before registering.'}
                </p>
                <Button
                  type="button"
                  variant="secondary"
                  size="xs"
                  data-testid="wizard-reprobe-btn"
                  isLoading={probing}
                  disabled={submitting}
                  onClick={handleReprobe}
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{probeResult ? 'Re-probe' : 'Probe Cluster'}</span>
                </Button>
              </div>

              <FormError message={probeError} />

              {probeResult && (
                <div
                  data-testid="wizard-probe-results"
                  className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-theme-text">
                        Read-Only Readiness Probe
                      </span>
                      <StatusBadge
                        status={probeResult.ready ? 'ready' : 'offline'}
                        size="xs"
                      />
                      <StatusBadge status={probeResult.inventoryLevel} size="xs" />
                      {probeResult.k8sVersion && (
                        <Badge tone="neutral" size="xs" className="font-mono">
                          {probeResult.k8sVersion}
                        </Badge>
                      )}
                    </div>
                  </div>

                  {probeResult.inventoryLevel === 'unverified' && (
                    <div
                      role="status"
                      className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning flex items-start gap-2"
                    >
                      <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>
                        Inventory is unverified due to Kubernetes RBAC restrictions (403 Forbidden).
                        Node, GPU, or storage counts may be incomplete.
                      </span>
                    </div>
                  )}

                  <div className="grid gap-3 md:grid-cols-2">
                    <div className="rounded-lg border border-theme-border bg-theme-card p-3 space-y-2">
                      <div className="text-xs font-semibold text-theme-text">
                        GPU & Node Inventory
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {probeResult.gpus.length > 0 ? (
                          probeResult.gpus.map((g, idx) => (
                            <Badge
                              key={`${g.vendor}-${idx}`}
                              tone="neutral"
                              size="xs"
                              className="tabular-nums"
                            >
                              {g.allocatableGpus}/{g.totalGpus} allocatable · {g.totalGpus}x {g.vendor} ({g.nodeCount} nodes)
                            </Badge>
                          ))
                        ) : (
                          <Badge tone="neutral" size="xs">
                            No GPU inventory reported
                          </Badge>
                        )}
                        <Badge tone="neutral" size="xs" className="tabular-nums">
                          {probeResult.nodeSummary.gpuNodes} GPU nodes ·{' '}
                          {probeResult.nodeSummary.schedulableNodes}/
                          {probeResult.nodeSummary.totalNodes} schedulable
                        </Badge>
                        {probeResult.nodeSummary.runtimeClasses.length > 0 && (
                          <Badge tone="brand" size="xs">
                            RuntimeClass: {probeResult.nodeSummary.runtimeClasses.join(', ')}
                          </Badge>
                        )}
                      </div>
                      {probeResult.gpus.length > 0 && (
                        <p className="text-xs font-mono text-theme-muted tabular-nums">
                          Resources: {probeResult.gpus.map((g) => g.resourceName).join(', ')} ·{' '}
                          {allocatableGpuCount}/{totalGpuCount} GPUs allocatable
                        </p>
                      )}
                    </div>

                    <div className="rounded-lg border border-theme-border bg-theme-card p-3 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-theme-text">
                          NVIDIA Dynamo Platform
                        </span>
                        <StatusBadge
                          status={probeResult.dynamo.installed ? 'ready' : 'warning'}
                          label={probeResult.dynamo.installed ? 'Installed' : 'Not Installed'}
                          size="xs"
                        />
                      </div>
                      <p className="text-xs text-theme-muted break-words">
                        Dynamo {probeResult.dynamo.version} · {probeResult.dynamo.namespace} —{' '}
                        {probeResult.dynamo.message}
                      </p>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge
                          tone={probeResult.dynamo.groveReady ? 'success' : 'neutral'}
                          size="xs"
                        >
                          Grove: {probeResult.dynamo.groveReady ? 'Ready' : 'Not Ready'}
                        </Badge>
                        <Badge
                          tone={probeResult.dynamo.kaiEnabled ? 'info' : 'neutral'}
                          size="xs"
                        >
                          KAI: {probeResult.dynamo.kaiEnabled ? 'Enabled' : 'Disabled'}
                        </Badge>
                      </div>
                    </div>
                  </div>

                  <div className="rounded-lg border border-theme-border bg-theme-card p-3 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <HardDrive className="h-4 w-4 text-accent shrink-0" aria-hidden="true" />
                        <span className="text-xs font-semibold text-theme-text">
                          Storage Reuse & Secrets
                        </span>
                        <Badge tone="neutral" size="xs" className="font-mono">
                          {probeResult.storageReuse.namespace}
                        </Badge>
                        <Badge
                          tone={probeResult.storageReuse.namespaceExists ? 'success' : 'neutral'}
                          size="xs"
                        >
                          {probeResult.storageReuse.namespaceExists
                            ? 'Namespace Exists'
                            : 'Not Created Yet'}
                        </Badge>
                        <StatusBadge
                          status={probeResult.storageReuse.accessLevel}
                          size="xs"
                        />
                      </div>

                      <div
                        data-testid="probe-hf-token-status"
                        className="flex flex-wrap items-center gap-2"
                      >
                        <KeyRound className="h-3.5 w-3.5 text-theme-muted shrink-0" aria-hidden="true" />
                        <span className="text-xs font-mono text-theme-muted">
                          {probeResult.storageReuse.hfTokenSecretName || 'gpuvortex-hf-token'}
                        </span>
                        {probeResult.storageReuse.hfTokenSecretPresent === true && (
                          <StatusBadge status="ready" label="Present" size="xs" />
                        )}
                        {probeResult.storageReuse.hfTokenSecretPresent === false && (
                          <StatusBadge status="warning" label="Missing" size="xs" />
                        )}
                        {probeResult.storageReuse.hfTokenSecretPresent === null && (
                          <StatusBadge status="unverified" label="Unverified" size="xs" />
                        )}
                      </div>
                    </div>

                    <p className="text-xs text-theme-muted">
                      {probeResult.storageReuse.hfTokenSecretPresent === true
                        ? 'Secret detected (value never read).'
                        : probeResult.storageReuse.hfTokenSecretPresent === false
                          ? 'Optional — required only for gated HuggingFace models.'
                          : 'RBAC restricted — Secret existence is unverified.'}
                    </p>

                    {probeResult.storageReuse.pvcs.length === 0 ? (
                      <p className="text-xs text-theme-muted">
                        No existing reusable PVCs found in{' '}
                        <span className="font-mono">{probeResult.storageReuse.namespace}</span>.
                      </p>
                    ) : (
                      <div className="space-y-2">
                        <div className="text-xs font-semibold text-theme-text">
                          Reusable PVCs to Adopt (Optional)
                        </div>
                        <div className="divide-y divide-theme-border rounded-lg border border-theme-border">
                          {probeResult.storageReuse.pvcs.map((pvc) => {
                            const checkboxId = `adopt-pvc-${pvc.name}`;
                            const checked = selectedNames.has(pvc.name);
                            return (
                              <label
                                key={pvc.name}
                                htmlFor={checkboxId}
                                className="flex flex-wrap items-center justify-between gap-3 px-3 py-2.5 cursor-pointer hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
                              >
                                <div className="flex items-start gap-2.5 min-w-0">
                                  <input
                                    id={checkboxId}
                                    type="checkbox"
                                    checked={checked}
                                    onChange={() =>
                                      dispatch({
                                        type: 'toggle_adopt_pvc',
                                        pvc,
                                        namespace: probeResult.storageReuse.namespace,
                                      })
                                    }
                                    className="mt-0.5 h-4 w-4 rounded border-control-line accent-[var(--brand-accent)]"
                                  />
                                  <div className="min-w-0 space-y-1">
                                    <div className="flex flex-wrap items-center gap-2">
                                      <span className="text-xs font-mono font-semibold text-theme-text">
                                        {pvc.name}
                                      </span>
                                      <StatusBadge
                                        status={pvcPhaseStatus(pvc.phase)}
                                        label={pvc.phase}
                                        size="xs"
                                      />
                                    </div>
                                    <div className="text-xs font-mono text-theme-muted tabular-nums">
                                      {pvc.capacity}
                                      {pvc.storageClass ? ` · ${pvc.storageClass}` : ''}
                                      {pvc.accessModes.length > 0
                                        ? ` · ${pvc.accessModes.join(', ')}`
                                        : ''}
                                    </div>
                                  </div>
                                </div>
                              </label>
                            );
                          })}
                        </div>

                        <label
                          htmlFor="cluster-scan-adopted"
                          data-testid="wizard-scan-adopted-toggle"
                          className={cx(
                            'flex items-center gap-2 text-xs',
                            state.adoptVolumes.length === 0
                              ? 'text-theme-muted cursor-not-allowed'
                              : 'text-theme-text cursor-pointer',
                          )}
                        >
                          <input
                            id="cluster-scan-adopted"
                            type="checkbox"
                            disabled={state.adoptVolumes.length === 0}
                            checked={state.scanAdoptedVolumes}
                            onChange={(e) =>
                              dispatch({ type: 'set_scan_adopted', enabled: e.target.checked })
                            }
                            className="h-4 w-4 rounded border-control-line accent-[var(--brand-accent)] disabled:opacity-50"
                          />
                          <span>Scan adopted volumes after registration</span>
                        </label>
                      </div>
                    )}
                  </div>

                  <div className="rounded-lg border border-theme-border bg-theme-card p-3 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-theme-text">
                        Monitoring Stack Status
                      </span>
                      {probeResult.monitoring.prometheus && (
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs text-theme-muted">External Prometheus:</span>
                          <StatusBadge
                            status={probeResult.monitoring.prometheus.status}
                            size="xs"
                          />
                        </div>
                      )}
                    </div>
                    <div className="grid gap-2 md:grid-cols-3">
                      {probeResult.monitoring.stackComponents.map((comp) => (
                        <div
                          key={comp.name}
                          className="rounded-lg border border-theme-border bg-theme-bg p-2.5 space-y-1"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-theme-text truncate">
                              {comp.name}
                            </span>
                            <StatusBadge status={comp.status} size="xs" />
                          </div>
                          {(comp.namespace || comp.serviceName) && (
                            <div className="text-xs font-mono text-accent truncate">
                              {comp.namespace ? `${comp.namespace}/` : ''}
                              {comp.serviceName || comp.name}
                            </div>
                          )}
                          {comp.detail && (
                            <div className="text-xs text-theme-muted break-words">
                              {comp.detail}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                    {probeResult.monitoring.prometheus?.endpoint && (
                      <p className="text-xs font-mono text-theme-muted break-all">
                        Endpoint: {probeResult.monitoring.prometheus.endpoint}
                      </p>
                    )}
                  </div>

                  {probeResult.setupHints.length > 0 && (
                    <div
                      data-testid="wizard-setup-hints"
                      className="rounded-lg border border-theme-border bg-theme-card p-3 space-y-2.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-theme-text">
                          Read-Only Setup Hints
                        </span>
                        <span className="text-xs text-theme-muted">
                          Copy-paste commands only (no automatic cluster changes).
                        </span>
                      </div>
                      <div className="space-y-2">
                        {probeResult.setupHints.map((hint, idx) => {
                          const key = `${hint.component}-${idx}`;
                          const sev = hintSeverityMeta(hint.severity);
                          const isCopied = copiedHintKey === key;
                          return (
                            <div
                              key={key}
                              className="rounded-lg border border-theme-border bg-theme-bg p-3 space-y-2"
                            >
                              <div className="flex flex-wrap items-start justify-between gap-2">
                                <div className="min-w-0 space-y-0.5">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <StatusBadge
                                      status={sev.status}
                                      label={sev.label}
                                      size="xs"
                                    />
                                    <Badge tone="neutral" size="xs" className="font-mono">
                                      {hint.component}
                                    </Badge>
                                    <span className="text-xs font-semibold text-theme-text">
                                      {hint.title}
                                    </span>
                                  </div>
                                  <p className="text-xs text-theme-muted">{hint.summary}</p>
                                </div>
                                <div className="flex items-center gap-1.5 shrink-0">
                                  {hint.docsUrl && (
                                    <a
                                      href={hint.docsUrl}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="inline-flex items-center gap-1 rounded-lg border border-control-line bg-theme-card px-2 py-1 text-xs font-semibold text-theme-text hover:bg-theme-bg transition-colors duration-[120ms]"
                                    >
                                      <span>Docs</span>
                                      <ExternalLink className="h-3 w-3" aria-hidden="true" />
                                    </a>
                                  )}
                                  <Button
                                    type="button"
                                    variant="secondary"
                                    size="xs"
                                    onClick={() => void handleCopyHint(hint, key)}
                                  >
                                    {isCopied ? (
                                      <Check className="h-3 w-3" aria-hidden="true" />
                                    ) : (
                                      <Copy className="h-3 w-3" aria-hidden="true" />
                                    )}
                                    <span>{isCopied ? 'Copied' : 'Copy'}</span>
                                  </Button>
                                </div>
                              </div>
                              <pre className="overflow-x-auto rounded-lg border border-theme-border bg-theme-card px-3 py-2 text-xs font-mono text-theme-text">
                                {hint.command}
                              </pre>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {probeResult.warnings.length > 0 && (
                    <div
                      role="status"
                      className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning flex items-start gap-2"
                    >
                      <TriangleAlert className="h-3.5 w-3.5 mt-0.5 shrink-0" aria-hidden="true" />
                      <div className="space-y-0.5">
                        {probeResult.warnings.map((w, idx) => (
                          <p key={idx}>{w}</p>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </>
          )}

          {state.mode === 'basic' && state.step === 'review' && (
            <div
              data-testid="wizard-review-summary"
              className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-sm font-semibold text-theme-text">
                  Registration Summary
                </h4>
                {probeResult && (
                  <StatusBadge status={probeResult.inventoryLevel} size="xs" />
                )}
              </div>

              <dl className="grid gap-3 sm:grid-cols-2 text-xs">
                <div>
                  <dt className="text-theme-muted font-semibold">Cluster Name</dt>
                  <dd className="mt-0.5 font-mono text-theme-text">{state.name.trim()}</dd>
                </div>
                <div>
                  <dt className="text-theme-muted font-semibold">Connection Source</dt>
                  <dd className="mt-0.5 text-theme-text">
                    {state.kubeconfig.trim() ? 'Inline Kubeconfig' : 'In-Cluster / Local Stub'}
                  </dd>
                </div>
                {state.description.trim() && (
                  <div className="sm:col-span-2">
                    <dt className="text-theme-muted font-semibold">Description</dt>
                    <dd className="mt-0.5 text-theme-text">{state.description.trim()}</dd>
                  </div>
                )}
                {probeResult && (
                  <>
                    <div>
                      <dt className="text-theme-muted font-semibold">Readiness Probe</dt>
                      <dd className="mt-0.5 text-theme-text tabular-nums">
                        {probeResult.k8sVersion || 'Unknown version'} · {allocatableGpuCount}/
                        {totalGpuCount} GPUs allocatable
                      </dd>
                    </div>
                    <div>
                      <dt className="text-theme-muted font-semibold">Dynamo & HF Token</dt>
                      <dd className="mt-0.5 text-theme-text">
                        Dynamo {probeResult.dynamo.installed ? probeResult.dynamo.version : 'not installed'} · HF token{' '}
                        {probeResult.storageReuse.hfTokenSecretPresent === true
                          ? 'present'
                          : probeResult.storageReuse.hfTokenSecretPresent === false
                            ? 'missing'
                            : 'unverified'}
                      </dd>
                    </div>
                  </>
                )}
                <div className="sm:col-span-2">
                  <dt className="text-theme-muted font-semibold">Adopted Storage Volumes</dt>
                  <dd className="mt-1 space-y-1">
                    {state.adoptVolumes.length === 0 ? (
                      <span className="text-theme-muted">None selected</span>
                    ) : (
                      <>
                        <div className="flex flex-wrap gap-1.5">
                          {state.adoptVolumes.map((vol) => (
                            <Badge key={vol.name} tone="brand" size="xs" className="font-mono tabular-nums">
                              {vol.name} ({vol.capacity || 'pvc'})
                            </Badge>
                          ))}
                        </div>
                        <p className="text-theme-muted">
                          {state.scanAdoptedVolumes ? 'Auto-scan enabled' : 'Auto-scan disabled'}
                        </p>
                      </>
                    )}
                  </dd>
                </div>
                {advancedDiffs.length > 0 && (
                  <div className="sm:col-span-2">
                    <dt className="text-theme-muted font-semibold">Preserved Advanced Overrides</dt>
                    <dd className="mt-0.5 font-mono text-theme-text">
                      {advancedDiffs.map((d) => `${d.label}=${d.currentValue}`).join(', ')}
                    </dd>
                  </div>
                )}
              </dl>

              {probeResult && probeResult.warnings.length > 0 && (
                <div
                  role="status"
                  className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-0.5"
                >
                  {probeResult.warnings.map((w, idx) => (
                    <p key={idx}>{w}</p>
                  ))}
                </div>
              )}
            </div>
          )}

          <FormError message={submitError} />

          <div className="flex flex-wrap items-center justify-end gap-2">
            {state.mode === 'basic' && state.step === 'setup' && (
              <Button
                type="button"
                variant="secondary"
                size="md"
                data-testid="wizard-step-review-btn"
                disabled={submitting}
                onClick={handleGoToReview}
              >
                Review Summary
              </Button>
            )}
            {state.mode === 'basic' && state.step === 'review' && (
              <Button
                type="button"
                variant="secondary"
                size="md"
                disabled={submitting}
                onClick={() => dispatch({ type: 'set_step', step: 'setup' })}
              >
                Back to Setup
              </Button>
            )}
            <Button
              type="submit"
              variant="primary"
              size="md"
              data-testid="wizard-register-btn"
              isLoading={submitting}
            >
              Register Cluster
            </Button>
          </div>
        </form>
      </div>
    </Panel>
  );
}

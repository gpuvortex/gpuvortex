// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useState } from 'react';
import { CircleCheck, Eye, Lock, SlidersHorizontal, TriangleAlert, X } from 'lucide-react';
import {
  api,
  type ComponentRuntimePatch,
  type DeploymentRecord,
  type RuntimeConfigPatchResponse,
  type RuntimeConfigResponse,
} from '../../api/client';
import { Badge, Button, FieldLabel, FormError, TextArea, TextInput } from '../../ui';
import { cx } from '../../ui/cx';

const COMPONENT_ORDER = ['worker', 'prefill', 'decode', 'frontend'];

interface ComponentDraft {
  replicas: string;
  maxModelLen: string;
  gpuMemoryUtilization: string;
  argsText: string;
  envText: string;
}

function formatEnvMap(env: Record<string, string> | undefined): string {
  if (!env) return '';
  return Object.keys(env)
    .sort()
    .map((k) => `${k}=${env[k]}`)
    .join('\n');
}

function parseEnvText(text: string): { map: Record<string, string>; error?: string } {
  const map: Record<string, string> = {};
  const lines = text.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf('=');
    if (eq <= 0) {
      return { map: {}, error: `Invalid env entry on line ${i + 1}: expected KEY=VALUE` };
    }
    const key = trimmed.slice(0, eq).trim();
    const val = trimmed.slice(eq + 1);
    if (!key) {
      return { map: {}, error: `Empty env key on line ${i + 1}` };
    }
    map[key] = val;
  }
  return { map };
}

function parseArgsText(text: string): string[] {
  return text
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

function diffLineClass(line: string): string {
  if (line.startsWith('@@')) return 'bg-progress-bg text-progress font-semibold';
  if (line.startsWith('+++') || line.startsWith('---')) return 'text-theme-muted font-semibold';
  if (line.startsWith('+')) return 'bg-ready-bg text-ready';
  if (line.startsWith('-')) return 'bg-danger-bg text-danger';
  return 'text-theme-text';
}

export function RuntimeConfigDrawer({
  deployment,
  onClose,
  onUpdated,
}: {
  deployment: DeploymentRecord;
  onClose: () => void;
  onUpdated: () => Promise<void>;
}) {
  const [config, setConfig] = useState<RuntimeConfigResponse | null>(null);
  const [drafts, setDrafts] = useState<Record<string, ComponentDraft>>({});
  const [routerEnvText, setRouterEnvText] = useState('');
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState<'dry' | 'apply' | null>(null);
  const [error, setError] = useState('');
  const [successMessage, setSuccessMessage] = useState('');
  const [patchResult, setPatchResult] = useState<RuntimeConfigPatchResponse | null>(null);

  const hydrateFromConfig = useCallback((res: RuntimeConfigResponse) => {
    setConfig(res);
    const nextDrafts: Record<string, ComponentDraft> = {};
    for (const [key, comp] of Object.entries(res.components)) {
      nextDrafts[key] = {
        replicas: String(comp.replicas || 1),
        maxModelLen: comp.maxModelLen ? String(comp.maxModelLen) : '',
        gpuMemoryUtilization: comp.gpuMemoryUtilization ? String(comp.gpuMemoryUtilization) : '',
        argsText: (comp.engineArgs || []).join('\n'),
        envText: formatEnvMap(comp.env),
      };
    }
    setDrafts(nextDrafts);
    setRouterEnvText(formatEnvMap(res.routerEnv));
  }, []);

  const loadConfig = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.getDeploymentRuntimeConfig(deployment.id);
      hydrateFromConfig(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load runtime config');
    } finally {
      setLoading(false);
    }
  }, [deployment.id, hydrateFromConfig]);

  useEffect(() => {
    loadConfig().catch(() => {});
  }, [loadConfig]);

  const orderedComponentKeys = useMemo(() => {
    if (!config) return [];
    const keys = Object.keys(config.components);
    return keys.sort((a, b) => {
      const ia = COMPONENT_ORDER.indexOf(a);
      const ib = COMPONENT_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b);
    });
  }, [config]);

  function updateDraft(compKey: string, patch: Partial<ComponentDraft>) {
    setDrafts((prev) => ({
      ...prev,
      [compKey]: { ...prev[compKey], ...patch },
    }));
  }

  function buildPatchPayload(dryRun: boolean) {
    if (!config) return { error: 'Runtime configuration is not loaded yet' };
    const components: Record<string, ComponentRuntimePatch> = {};

    for (const key of orderedComponentKeys) {
      const orig = config.components[key];
      const draft = drafts[key];
      if (!draft) continue;

      const patch: ComponentRuntimePatch = {};
      let hasChange = false;

      const parsedReplicas = Number(draft.replicas);
      if (!Number.isInteger(parsedReplicas) || parsedReplicas < 1) {
        return { error: `Component "${key}" replicas must be an integer >= 1` };
      }
      if (parsedReplicas !== orig.replicas) {
        patch.replicas = parsedReplicas;
        hasChange = true;
      }

      if (key !== 'frontend') {
        const origArgs = orig.engineArgs || [];
        const nextArgs = parseArgsText(draft.argsText);
        if (JSON.stringify(nextArgs) !== JSON.stringify(origArgs)) {
          patch.engineArgs = nextArgs;
          hasChange = true;
        }

        const origMaxLen = orig.maxModelLen || 0;
        const nextMaxLen = draft.maxModelLen.trim() === '' ? 0 : Number(draft.maxModelLen);
        if (!Number.isInteger(nextMaxLen) || nextMaxLen < 0) {
          return { error: `Component "${key}" max model length must be an integer >= 0` };
        }
        if (nextMaxLen !== origMaxLen) {
          patch.maxModelLen = nextMaxLen;
          hasChange = true;
        }

        const origUtil = orig.gpuMemoryUtilization || 0;
        const nextUtil = draft.gpuMemoryUtilization.trim() === '' ? 0 : Number(draft.gpuMemoryUtilization);
        if (Number.isNaN(nextUtil) || (nextUtil !== 0 && (nextUtil <= 0 || nextUtil > 1))) {
          return { error: `Component "${key}" GPU memory utilization must be in (0, 1]` };
        }
        if (nextUtil !== origUtil) {
          patch.gpuMemoryUtilization = nextUtil;
          hasChange = true;
        }
      }

      const parsedEnv = parseEnvText(draft.envText);
      if (parsedEnv.error) {
        return { error: `Component "${key}": ${parsedEnv.error}` };
      }
      const origEnv = orig.env || {};
      const envUpdates: Record<string, string> = {};
      const unsetEnv: string[] = [];

      for (const [envKey, envVal] of Object.entries(parsedEnv.map)) {
        if (origEnv[envKey] !== envVal) {
          envUpdates[envKey] = envVal;
        }
      }
      for (const origKey of Object.keys(origEnv)) {
        if (!(origKey in parsedEnv.map)) {
          unsetEnv.push(origKey);
        }
      }
      if (Object.keys(envUpdates).length > 0) {
        patch.env = envUpdates;
        hasChange = true;
      }
      if (unsetEnv.length > 0) {
        patch.unsetEnv = unsetEnv;
        hasChange = true;
      }

      if (hasChange) {
        components[key] = patch;
      }
    }

    const parsedRouter = parseEnvText(routerEnvText);
    if (parsedRouter.error) {
      return { error: `Router Env: ${parsedRouter.error}` };
    }
    const origRouter = config.routerEnv || {};
    const routerUpdates: Record<string, string> = {};
    for (const [k, v] of Object.entries(parsedRouter.map)) {
      if (origRouter[k] !== v) {
        routerUpdates[k] = v;
      }
    }
    for (const origKey of Object.keys(origRouter)) {
      if (!(origKey in parsedRouter.map)) {
        routerUpdates[origKey] = '';
      }
    }

    return {
      payload: {
        dryRun,
        ...(Object.keys(components).length > 0 ? { components } : {}),
        ...(Object.keys(routerUpdates).length > 0 ? { routerEnv: routerUpdates } : {}),
      },
    };
  }

  async function handleSubmit(dryRun: boolean) {
    setError('');
    setSuccessMessage('');
    const built = buildPatchPayload(dryRun);
    if (built.error || !built.payload) {
      setError(built.error || 'Unable to build patch request');
      return;
    }

    setSubmitting(dryRun ? 'dry' : 'apply');
    try {
      const res = await api.patchDeploymentRuntimeConfig(deployment.id, built.payload);
      setPatchResult(res);
      if (!dryRun) {
        if (res.applied) {
          setSuccessMessage('Live update applied to DynamoGraphDeployment.');
        } else {
          setSuccessMessage('No runtime changes detected.');
        }
        await onUpdated();
        await loadConfig();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Runtime config patch failed');
    } finally {
      setSubmitting(null);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`Runtime Config — ${deployment.name}`}
        className="w-full max-w-3xl h-full bg-theme-card border-l border-theme-border shadow-xl flex flex-col"
      >
        <div className="px-5 py-4 border-b border-theme-border flex items-start justify-between gap-4 shrink-0">
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-accent shrink-0" aria-hidden="true" />
              <h2 className="text-base font-semibold text-theme-text">Runtime Config</h2>
              <span className="text-xs font-mono text-theme-muted">{deployment.name}</span>
              {config && (
                <Badge tone={config.source === 'live' ? 'success' : 'warning'} size="xs">
                  {config.source === 'live' ? (
                    <CircleCheck className="h-3 w-3" aria-hidden="true" />
                  ) : (
                    <TriangleAlert className="h-3 w-3" aria-hidden="true" />
                  )}
                  <span>{config.source === 'live' ? 'Live' : 'Stored'}</span>
                </Badge>
              )}
            </div>
            <p className="text-xs font-mono text-theme-muted truncate">{deployment.namespace}</p>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label="Close runtime config drawer"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {loading && !config ? (
            <p className="text-sm text-theme-muted">Loading runtime configuration...</p>
          ) : config ? (
            <>
              {config.warnings && config.warnings.length > 0 && (
                <div
                  role="status"
                  className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning space-y-1"
                >
                  {config.warnings.map((w, idx) => (
                    <div key={idx} className="flex items-start gap-1.5">
                      <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}

              {config.protectedEnvKeys.length > 0 && (
                <div className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    {config.protectedEnvKeys.map((key) => (
                      <Badge key={key} tone="brand" size="xs" className="font-mono">
                        <Lock className="h-3 w-3" aria-hidden="true" />
                        <span>Protected Env: {key}</span>
                      </Badge>
                    ))}
                  </div>
                  <p className="text-xs text-theme-muted">
                    Secret-backed valueFrom environment variables are preserved verbatim and cannot be read, overwritten, or unset here.
                  </p>
                </div>
              )}

              <div className="space-y-4">
                {orderedComponentKeys.map((key) => {
                  const comp = config.components[key];
                  const draft = drafts[key];
                  if (!draft) return null;

                  return (
                    <div
                      key={key}
                      className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold uppercase tracking-wide text-theme-text">
                          {key}
                        </span>
                        <span className="text-xs font-mono text-theme-muted">{comp.name}</span>
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                        <div>
                          <FieldLabel htmlFor={`rc-${key}-replicas`}>Replicas</FieldLabel>
                          <TextInput
                            id={`rc-${key}-replicas`}
                            type="number"
                            min={1}
                            value={draft.replicas}
                            onChange={(e) => updateDraft(key, { replicas: e.target.value })}
                          />
                        </div>
                        {key !== 'frontend' && (
                          <>
                            <div>
                              <FieldLabel htmlFor={`rc-${key}-max-model-len`}>Max Model Len</FieldLabel>
                              <TextInput
                                id={`rc-${key}-max-model-len`}
                                type="number"
                                min={0}
                                value={draft.maxModelLen}
                                placeholder="Default"
                                onChange={(e) => updateDraft(key, { maxModelLen: e.target.value })}
                              />
                            </div>
                            <div>
                              <FieldLabel htmlFor={`rc-${key}-gpu-util`}>GPU Memory Util</FieldLabel>
                              <TextInput
                                id={`rc-${key}-gpu-util`}
                                type="number"
                                min={0.1}
                                max={1}
                                step={0.05}
                                value={draft.gpuMemoryUtilization}
                                placeholder="Default"
                                onChange={(e) =>
                                  updateDraft(key, { gpuMemoryUtilization: e.target.value })
                                }
                              />
                            </div>
                          </>
                        )}
                      </div>

                      {key !== 'frontend' && (
                        <div>
                          <FieldLabel htmlFor={`rc-${key}-args`}>
                            Engine Args (one token per line)
                          </FieldLabel>
                          <TextArea
                            id={`rc-${key}-args`}
                            rows={4}
                            value={draft.argsText}
                            onChange={(e) => updateDraft(key, { argsText: e.target.value })}
                          />
                        </div>
                      )}

                      <div>
                        <FieldLabel htmlFor={`rc-${key}-env`}>
                          Plain Env Vars (KEY=VALUE per line)
                        </FieldLabel>
                        <TextArea
                          id={`rc-${key}-env`}
                          rows={3}
                          value={draft.envText}
                          placeholder="VLLM_LOGGING_LEVEL=DEBUG"
                          onChange={(e) => updateDraft(key, { envText: e.target.value })}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-2">
                <FieldLabel htmlFor="rc-router-env">
                  Router Env (DYN_ROUTER_* KEY=VALUE per line)
                </FieldLabel>
                <TextArea
                  id="rc-router-env"
                  rows={3}
                  value={routerEnvText}
                  placeholder="DYN_ROUTER_MODE=kv"
                  onChange={(e) => setRouterEnvText(e.target.value)}
                />
              </div>

              <FormError message={error} />

              {successMessage && (
                <div
                  role="status"
                  className="flex items-center gap-2 rounded-lg border border-ready/30 bg-ready-bg px-3 py-2 text-xs font-medium text-ready"
                >
                  <CircleCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{successMessage}</span>
                </div>
              )}

              {patchResult && (
                <div className="rounded-lg border border-theme-border bg-theme-bg p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-theme-text">
                      {patchResult.dryRun ? 'Dry-Run Unified Diff' : 'Applied Manifest Diff'}
                    </span>
                    <Badge tone={patchResult.changed ? 'info' : 'neutral'} size="xs">
                      <Eye className="h-3 w-3" aria-hidden="true" />
                      <span>{patchResult.changed ? 'Changes Detected' : 'No Changes'}</span>
                    </Badge>
                  </div>

                  {patchResult.changedFields.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5">
                      {patchResult.changedFields.map((field) => (
                        <Badge key={field} tone="neutral" size="xs" className="font-mono">
                          {field}
                        </Badge>
                      ))}
                    </div>
                  )}

                  {patchResult.diff ? (
                    <pre
                      data-testid="runtime-config-diff"
                      className="rounded-lg border border-theme-border bg-theme-card p-3 text-xs font-mono overflow-x-auto leading-relaxed"
                    >
                      {patchResult.diff
                        .replace(/\n$/, '')
                        .split('\n')
                        .map((line, idx) => (
                          <div key={idx} className={cx('px-1.5 -mx-1.5', diffLineClass(line))}>
                            {line}
                          </div>
                        ))}
                    </pre>
                  ) : (
                    <p
                      data-testid="runtime-config-diff"
                      className="text-xs font-mono text-theme-muted"
                    >
                      No diff — live manifest matches requested configuration.
                    </p>
                  )}
                </div>
              )}
            </>
          ) : (
            <FormError message={error} />
          )}
        </div>

        <div className="px-5 py-4 border-t border-theme-border flex flex-wrap items-center justify-between gap-3 shrink-0 bg-theme-card">
          <Button variant="secondary" size="sm" onClick={onClose}>
            Close
          </Button>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={() => handleSubmit(true)}
              disabled={loading || !config || submitting !== null}
              isLoading={submitting === 'dry'}
            >
              Preview Diff (Dry Run)
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => handleSubmit(false)}
              disabled={loading || !config || submitting !== null}
              isLoading={submitting === 'apply'}
            >
              Apply Live Update
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState } from 'react';
import { ClipboardList, RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import {
  api,
  type DeploymentPlanDetail,
  type DeploymentPlanSummary,
  type DeploymentRecord,
} from '../../api/client';
import { Button, EmptyState, FormError, Panel, StatusBadge } from '../../ui';

const ACTIVE_PLAN_STATUSES = new Set(['deploying', 'deleting']);
const ACTIVE_DEPLOYMENT_STATUSES = new Set(['deploying', 'pending', 'starting', 'progressing', 'deleting']);

function expectedProjectedStatusForDeployment(depStatus: string): string {
  const normalized = depStatus.trim().toLowerCase();
  if (normalized === 'ready' || normalized === 'running') return 'succeeded';
  if (normalized === 'failed') return 'failed';
  if (normalized === 'deleting') return 'deleting';
  if (normalized === 'delete_failed') return 'delete_failed';
  return 'deploying';
}

export function shouldPollSavedPlans(
  plans: DeploymentPlanSummary[],
  deployments: DeploymentRecord[],
  deploymentsLoaded = true,
): boolean {
  for (const dep of deployments) {
    if (ACTIVE_DEPLOYMENT_STATUSES.has(dep.status.trim().toLowerCase())) {
      return true;
    }
  }
  const depMap = new Map<string, DeploymentRecord>();
  for (const dep of deployments) depMap.set(dep.id, dep);

  for (const plan of plans) {
    const planStatus = plan.status.trim().toLowerCase();
    if (ACTIVE_PLAN_STATUSES.has(planStatus)) {
      return true;
    }
    if (plan.deploymentId && deploymentsLoaded) {
      const linked = depMap.get(plan.deploymentId);
      if (!linked) {
        if (planStatus !== 'deleted') return true;
      } else {
        const expected = expectedProjectedStatusForDeployment(linked.status);
        if (planStatus !== expected) return true;
      }
    }
  }
  return false;
}

export interface SavedPlansPanelProps {
  deployments: DeploymentRecord[];
  deploymentsLoaded?: boolean;
  refreshSignal?: number;
  onSyncDeployments?: () => void;
  onRestorePlan: (detail: DeploymentPlanDetail) => void;
  onReplanExpired: (detail: DeploymentPlanDetail) => void;
}

export function SavedPlansPanel({
  deployments,
  deploymentsLoaded = true,
  refreshSignal = 0,
  onSyncDeployments,
  onRestorePlan,
  onReplanExpired,
}: SavedPlansPanelProps) {
  const [plans, setPlans] = useState<DeploymentPlanSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [busyPlanId, setBusyPlanId] = useState<string | null>(null);

  const loadPlans = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.listDeploymentPlans({ limit: 25 });
      setPlans(res.items || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load saved deployment plans');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadPlans();
  }, [loadPlans, refreshSignal]);

  const pollingActive = shouldPollSavedPlans(plans, deployments, deploymentsLoaded);

  useEffect(() => {
    if (!pollingActive) return;
    const timer = window.setInterval(() => {
      void loadPlans();
      onSyncDeployments?.();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [pollingActive, loadPlans, onSyncDeployments]);

  async function handleRestore(planId: string) {
    setBusyPlanId(planId);
    setError('');
    try {
      const detail = await api.getDeploymentPlan(planId);
      onRestorePlan(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to restore saved plan');
    } finally {
      setBusyPlanId(null);
    }
  }

  async function handleReplan(planId: string) {
    setBusyPlanId(planId);
    setError('');
    try {
      const detail = await api.getDeploymentPlan(planId);
      onReplanExpired(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to re-plan expired snapshot');
    } finally {
      setBusyPlanId(null);
    }
  }

  return (
    <Panel
      title="Saved Deployment Plans"
      subtitle="Persisted frozen deployment plans with read-time projected lifecycle status."
      padding="none"
      data-testid="saved-plans-panel"
      actions={
        <div className="flex flex-wrap items-center gap-2">
          {pollingActive && (
            <span className="text-xs font-mono text-progress">Polling active...</span>
          )}
          <Button
            type="button"
            variant="secondary"
            size="xs"
            onClick={() => void loadPlans()}
            isLoading={loading}
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh Plans</span>
          </Button>
        </div>
      }
    >
      {error && (
        <div className="p-4 border-b border-theme-border">
          <FormError message={error} />
        </div>
      )}

      {plans.length === 0 ? (
        <EmptyState
          icon={<ClipboardList className="h-5 w-5" aria-hidden="true" />}
          title="No saved deployment plans yet"
          description="Generate a deployment plan above to persist its frozen snapshot, workload context, and projected lifecycle status."
        />
      ) : (
        <div className="divide-y divide-theme-border">
          {plans.map((plan) => {
            const isExpired = plan.status.trim().toLowerCase() === 'expired';
            const isBusy = busyPlanId === plan.id;
            const titleLabel = plan.name ? `${plan.name} · ${plan.id}` : plan.id;
            const topologySummary = [
              plan.model,
              plan.preset && plan.engine ? `${plan.preset}/${plan.engine}` : plan.preset || plan.engine,
            ]
              .filter(Boolean)
              .join(' · ');

            return (
              <div
                key={plan.id}
                data-testid={`saved-plan-row-${plan.id}`}
                data-plan-status={plan.status}
                className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-theme-text font-mono">
                      {titleLabel}
                    </span>
                    <StatusBadge
                      status={plan.status}
                      size="xs"
                      data-testid={`saved-plan-status-${plan.id}`}
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-theme-muted font-mono">
                    {topologySummary && <span className="text-theme-text">{topologySummary}</span>}
                    <span title={plan.digest}>{plan.digest.slice(0, 18)}...</span>
                    {plan.deploymentId && (
                      <span>
                        deployment={plan.deploymentId}
                        {plan.deploymentStatus ? ` (${plan.deploymentStatus})` : ''}
                      </span>
                    )}
                    {plan.estimateRunId && <span>estimate={plan.estimateRunId}</span>}
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-theme-muted">
                    Created {new Date(plan.createdAt).toLocaleString()} · Expires{' '}
                    {new Date(plan.expiresAt).toLocaleString()}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <Button
                    type="button"
                    variant="secondary"
                    size="xs"
                    isLoading={isBusy}
                    aria-label={`Restore plan ${plan.id}`}
                    onClick={() => void handleRestore(plan.id)}
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Restore</span>
                  </Button>
                  {isExpired && (
                    <Button
                      type="button"
                      variant="primary"
                      size="xs"
                      isLoading={isBusy}
                      aria-label={`Re-plan expired plan ${plan.id}`}
                      onClick={() => void handleReplan(plan.id)}
                    >
                      <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Re-plan</span>
                    </Button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </Panel>
  );
}

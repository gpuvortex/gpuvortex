// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, CircleCheck, Gauge, Rocket } from 'lucide-react';
import {
  api,
  type CreateSimulationRequest,
  type DeploymentRecord,
  type SimulationRun,
  type TraceDataset,
} from '../../api/client';
import type { SimulationWorkloadPrefill } from '../../lib/simulationWorkloadDefaults';
import { Button, FormError, StatCard } from '../../ui';
import { LiveMonitorPanel } from './LiveMonitorPanel';
import { PostRunWorkspace } from './PostRunWorkspace';
import { RunCompareDrawer } from './RunCompareDrawer';
import { SimulationLaunchPanel } from './SimulationLaunchPanel';
import {
  EMPTY_SLO_FORM,
  isActiveSimulationStatus,
  parseSLOTargetsFromForm,
  type SLOFormState,
} from './sloUtils';

const ACTIVE_RUN_POLL_MS = 2000;

export interface SimulationsViewProps {
  workloadPrefill?: SimulationWorkloadPrefill | null;
  onWorkloadPrefillConsumed?: () => void;
}

export function SimulationsView({
  workloadPrefill,
  onWorkloadPrefillConsumed,
}: SimulationsViewProps = {}) {
  const [deployments, setDeployments] = useState<DeploymentRecord[]>([]);
  const [traces, setTraces] = useState<TraceDataset[]>([]);
  const [runs, setRuns] = useState<SimulationRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedCompareIds, setSelectedCompareIds] = useState<string[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const [sloForm, setSloForm] = useState<SLOFormState>({ ...EMPTY_SLO_FORM });
  const [showLiveSnapshot, setShowLiveSnapshot] = useState(false);

  const followUpTimerRef = useRef<number | null>(null);

  const refreshRuns = useCallback(async () => {
    const res = await api.listSimulations();
    setRuns(res.items || []);
  }, []);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [depRes, traceRes, simRes] = await Promise.all([
        api.listDeployments(),
        api.listTraces(),
        api.listSimulations(),
      ]);
      setDeployments(depRes.items || []);
      setTraces(traceRes.items || []);
      setRuns(simRes.items || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load evaluations workspace');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
    return () => {
      if (followUpTimerRef.current !== null) {
        window.clearTimeout(followUpTimerRef.current);
      }
    };
  }, [loadAll]);

  const activeRunCount = useMemo(
    () => runs.filter((r) => isActiveSimulationStatus(r.status)).length,
    [runs],
  );
  const completedRunCount = useMemo(
    () => runs.filter((r) => r.status.toLowerCase() === 'succeeded').length,
    [runs],
  );
  const eligibleDeploymentCount = useMemo(
    () => deployments.filter((d) => !d.autoscaling?.enabled).length,
    [deployments],
  );

  useEffect(() => {
    if (activeRunCount === 0) return;
    const timer = window.setInterval(() => {
      refreshRuns().catch(() => {});
    }, ACTIVE_RUN_POLL_MS);
    return () => window.clearInterval(timer);
  }, [activeRunCount, refreshRuns]);

  useEffect(() => {
    if (selectedRunId && !runs.some((r) => r.id === selectedRunId)) {
      setSelectedRunId(null);
    }
    setSelectedCompareIds((prev) => prev.filter((id) => runs.some((r) => r.id === id)));
  }, [runs, selectedRunId]);

  const selectedRun = useMemo(
    () => runs.find((r) => r.id === selectedRunId) || null,
    [runs, selectedRunId],
  );
  const selectedDeployment = useMemo(
    () => (selectedRun ? deployments.find((d) => d.id === selectedRun.deploymentId) : undefined),
    [deployments, selectedRun],
  );

  const parsedSloTargets = useMemo(() => parseSLOTargetsFromForm(sloForm).targets, [sloForm]);

  async function handleLaunch(payload: CreateSimulationRequest) {
    const created = await api.createSimulation(payload);
    setRuns((prev) => [created, ...prev.filter((r) => r.id !== created.id)]);
    setSelectedRunId(created.id);
    setShowLiveSnapshot(false);
    if (followUpTimerRef.current !== null) {
      window.clearTimeout(followUpTimerRef.current);
    }
    followUpTimerRef.current = window.setTimeout(() => {
      refreshRuns().catch(() => {});
    }, 150);
  }

  async function handleStopRun(runId: string) {
    setError('');
    try {
      const updated = await api.stopSimulation(runId);
      setRuns((prev) => prev.map((r) => (r.id === runId ? updated : r)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to stop simulation');
    }
  }

  async function handleDeleteRun(runId: string) {
    setError('');
    try {
      await api.deleteSimulation(runId);
      setRuns((prev) => prev.filter((r) => r.id !== runId));
      setSelectedCompareIds((prev) => prev.filter((id) => id !== runId));
      if (selectedRunId === runId) setSelectedRunId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete simulation');
    }
  }

  function handleToggleCompareId(runId: string) {
    setSelectedCompareIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId].slice(0, 20),
    );
  }

  function handleSelectRun(runId: string) {
    setSelectedRunId(runId);
    setShowLiveSnapshot(false);
  }

  const selectedIsActive = selectedRun ? isActiveSimulationStatus(selectedRun.status) : false;

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="Simulation Runs"
          value={runs.length}
          tone="brand"
          hint="Persisted AIPerf evaluations"
          icon={<Gauge className="h-5 w-5" aria-hidden="true" />}
        />
        <StatCard
          title="Active Runs"
          value={activeRunCount}
          tone={activeRunCount > 0 ? 'info' : 'neutral'}
          hint="Pending, starting, or running"
          icon={<Activity className="h-5 w-5" aria-hidden="true" />}
        />
        <StatCard
          title="Succeeded Runs"
          value={completedRunCount}
          tone="success"
          hint="Ready for forensics & compare"
          icon={<CircleCheck className="h-5 w-5" aria-hidden="true" />}
        />
        <StatCard
          title="Eligible Deployments"
          value={eligibleDeploymentCount}
          tone="info"
          hint="Fixed-replica Dynamo graphs"
          icon={<Rocket className="h-5 w-5" aria-hidden="true" />}
        />
      </div>

      {error && <FormError message={error} />}

      <SimulationLaunchPanel
        deployments={deployments}
        traces={traces}
        runs={runs}
        loading={loading}
        selectedRunId={selectedRunId}
        selectedCompareIds={selectedCompareIds}
        sloForm={sloForm}
        onSloFormChange={setSloForm}
        workloadPrefill={workloadPrefill}
        onWorkloadPrefillConsumed={onWorkloadPrefillConsumed}
        onLaunch={handleLaunch}
        onStopRun={handleStopRun}
        onDeleteRun={handleDeleteRun}
        onSelectRun={handleSelectRun}
        onToggleCompareId={handleToggleCompareId}
        onOpenCompare={() => setCompareOpen(true)}
        onRefresh={() => void loadAll()}
      />

      {selectedRun && (
        <div className="space-y-6">
          {selectedIsActive ? (
            <LiveMonitorPanel run={selectedRun} onStopRun={handleStopRun} />
          ) : (
            <>
              <div className="flex items-center justify-end">
                <Button
                  variant="secondary"
                  size="xs"
                  onClick={() => setShowLiveSnapshot((prev) => !prev)}
                >
                  {showLiveSnapshot ? 'Hide Live Telemetry Snapshot' : 'Show Live Telemetry Snapshot'}
                </Button>
              </div>
              {showLiveSnapshot && <LiveMonitorPanel run={selectedRun} onStopRun={handleStopRun} />}
              <PostRunWorkspace
                run={selectedRun}
                deployment={selectedDeployment}
                sloTargets={parsedSloTargets}
              />
            </>
          )}
        </div>
      )}

      {compareOpen && selectedCompareIds.length > 0 && (
        <RunCompareDrawer
          simulationIds={selectedCompareIds}
          sloForm={sloForm}
          onSloFormChange={setSloForm}
          onClose={() => setCompareOpen(false)}
        />
      )}
    </div>
  );
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';
import { api, getToken, setToken, type CatalogModelPrefill, type EstimateDeployPrefill } from './api/client';
import { AdminShell, type AdminView, type ThemeMode } from './components/AdminShell';
import { LoginView } from './features/auth/LoginView';
import { ModelCatalogView } from './features/catalog/ModelCatalogView';
import { ClustersView } from './features/clusters/ClustersView';
import { DeploymentsView } from './features/deployments/DeploymentsView';
import { EstimateView } from './features/estimate/EstimateView';
import { SimulationsView } from './features/simulation/SimulationsView';
import { StorageView } from './features/storage/StorageView';
import { TelemetryView } from './features/telemetry/TelemetryView';
import type { ReestimatePrefill, SimulationWorkloadPrefill } from './lib/simulationWorkloadDefaults';

const THEME_STORAGE_KEY = 'gpuvortex-theme';

function readInitialTheme(): ThemeMode {
  return localStorage.getItem(THEME_STORAGE_KEY) === 'dark' ? 'dark' : 'light';
}

export function App() {
  const [username, setUsername] = useState<string | null>(null);
  const [checking, setChecking] = useState(() => Boolean(getToken()));
  const [view, setView] = useState<AdminView>('telemetry');
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);
  const [deployPrefill, setDeployPrefill] = useState<EstimateDeployPrefill | null>(null);
  const [estimatePrefill, setEstimatePrefill] = useState<CatalogModelPrefill | null>(null);
  const [storagePrefill, setStoragePrefill] = useState<CatalogModelPrefill | null>(null);
  const [reestimatePrefill, setReestimatePrefill] = useState<ReestimatePrefill | null>(null);
  const [simulationPrefill, setSimulationPrefill] = useState<SimulationWorkloadPrefill | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    document.documentElement.style.colorScheme = theme;
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  useEffect(() => {
    if (!getToken()) return;
    api
      .session()
      .then((res) => setUsername(res.username))
      .catch(() => setToken(null))
      .finally(() => setChecking(false));
  }, []);

  function handleToggleTheme() {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }

  function handleLogout() {
    setToken(null);
    setUsername(null);
    setDeployPrefill(null);
    setEstimatePrefill(null);
    setStoragePrefill(null);
    setReestimatePrefill(null);
    setSimulationPrefill(null);
  }

  function handleApplyEstimateToDeploy(prefill: EstimateDeployPrefill) {
    setDeployPrefill(prefill);
    setView('deployments');
  }

  function handleEstimateFromCatalog(prefill: CatalogModelPrefill) {
    setEstimatePrefill(prefill);
    setView('estimate');
  }

  function handleDeployFromCatalog(prefill: CatalogModelPrefill) {
    const quant =
      prefill.dtype === 'bf16' ||
      prefill.dtype === 'fp16' ||
      prefill.dtype === 'fp8' ||
      prefill.dtype === 'int8' ||
      prefill.dtype === 'int4'
        ? prefill.dtype
        : undefined;
    setDeployPrefill({
      id: prefill.id,
      sourceKind: 'catalog',
      model: prefill.repoId,
      preset: prefill.defaultPreset || 'dynamo-agg',
      engine: prefill.defaultEngine || 'vllm',
      quantization: quant,
      roles: {},
      summary: prefill.name,
    });
    setView('deployments');
  }

  function handlePrewarmFromCatalog(prefill: CatalogModelPrefill) {
    setStoragePrefill(prefill);
    setView('storage');
  }

  function handleReestimateFromDeploy(prefill: ReestimatePrefill) {
    setReestimatePrefill(prefill);
    setView('estimate');
  }

  function handleApplyWorkloadToSimulation(prefill: SimulationWorkloadPrefill) {
    setSimulationPrefill(prefill);
    setView('simulations');
  }

  if (checking) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-theme-bg text-sm text-theme-muted">
        Verifying admin session...
      </div>
    );
  }

  if (!username) {
    return <LoginView onSuccess={setUsername} theme={theme} onToggleTheme={handleToggleTheme} />;
  }

  return (
    <AdminShell
      currentView={view}
      username={username}
      theme={theme}
      onToggleTheme={handleToggleTheme}
      onSelectView={setView}
      onLogout={handleLogout}
    >
      {view === 'telemetry' && <TelemetryView />}
      {view === 'clusters' && <ClustersView />}
      {view === 'catalog' && (
        <ModelCatalogView
          onEstimateModel={handleEstimateFromCatalog}
          onDeployModel={handleDeployFromCatalog}
          onPrewarmModel={handlePrewarmFromCatalog}
        />
      )}
      {view === 'estimate' && (
        <EstimateView
          onApplyToDeploy={handleApplyEstimateToDeploy}
          prefill={estimatePrefill}
          onPrefillConsumed={() => setEstimatePrefill(null)}
          reestimatePrefill={reestimatePrefill}
          onReestimatePrefillConsumed={() => setReestimatePrefill(null)}
          onApplyWorkloadToSimulation={handleApplyWorkloadToSimulation}
        />
      )}
      {view === 'deployments' && (
        <DeploymentsView
          prefill={deployPrefill}
          onPrefillConsumed={() => setDeployPrefill(null)}
          onReestimate={handleReestimateFromDeploy}
          onApplyWorkloadToSimulation={handleApplyWorkloadToSimulation}
        />
      )}
      {view === 'simulations' && (
        <SimulationsView
          workloadPrefill={simulationPrefill}
          onWorkloadPrefillConsumed={() => setSimulationPrefill(null)}
        />
      )}
      {view === 'storage' && (
        <StorageView
          prefill={storagePrefill}
          onPrefillConsumed={() => setStoragePrefill(null)}
        />
      )}
    </AdminShell>
  );
}

export default App;

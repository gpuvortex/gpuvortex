// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';
import { api, getToken, setToken, type EstimateDeployPrefill } from './api/client';
import { AdminShell, type AdminView, type ThemeMode } from './components/AdminShell';
import { LoginView } from './features/auth/LoginView';
import { ClustersView } from './features/clusters/ClustersView';
import { DeploymentsView } from './features/deployments/DeploymentsView';
import { EstimateView } from './features/estimate/EstimateView';
import { SimulationsView } from './features/simulation/SimulationsView';
import { StorageView } from './features/storage/StorageView';
import { TelemetryView } from './features/telemetry/TelemetryView';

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
  }

  function handleApplyEstimateToDeploy(prefill: EstimateDeployPrefill) {
    setDeployPrefill(prefill);
    setView('deployments');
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
      {view === 'estimate' && <EstimateView onApplyToDeploy={handleApplyEstimateToDeploy} />}
      {view === 'deployments' && (
        <DeploymentsView
          prefill={deployPrefill}
          onPrefillConsumed={() => setDeployPrefill(null)}
        />
      )}
      {view === 'simulations' && <SimulationsView />}
      {view === 'storage' && <StorageView />}
    </AdminShell>
  );
}

export default App;

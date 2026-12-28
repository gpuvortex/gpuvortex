// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useState, type ReactNode } from 'react';
import {
  Activity,
  Boxes,
  Gauge,
  HardDrive,
  LogOut,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Rocket,
  Server,
  Sun,
  X,
} from 'lucide-react';
import { Badge, Button, VortexMark, cx } from '../ui';

export type AdminView = 'telemetry' | 'clusters' | 'catalog' | 'estimate' | 'deployments' | 'simulations' | 'storage';
export type ThemeMode = 'light' | 'dark';

interface AdminShellProps {
  currentView: AdminView;
  username: string;
  theme: ThemeMode;
  onToggleTheme: () => void;
  onSelectView: (view: AdminView) => void;
  onLogout: () => void;
  children: ReactNode;
}

const SIDEBAR_STORAGE_KEY = 'gpuvortex-sidebar-expanded';

const NAV_ITEMS: Array<{
  id: AdminView;
  label: string;
  title: string;
  subtitle: string;
  icon: typeof Activity;
}> = [
  {
    id: 'telemetry',
    label: 'Telemetry',
    title: 'Telemetry Overview',
    subtitle: 'Fleet capacity, Dynamo workloads, and observability stack',
    icon: Activity,
  },
  {
    id: 'clusters',
    label: 'Clusters',
    title: 'Clusters',
    subtitle: 'Register Kubernetes clusters and verify NVIDIA Dynamo readiness',
    icon: Server,
  },
  {
    id: 'catalog',
    label: 'Model Catalog',
    title: 'Model Catalog',
    subtitle: 'Browse curated open-source models and manage custom model definitions',
    icon: Boxes,
  },
  {
    id: 'estimate',
    label: 'Estimator',
    title: 'AISimulate Estimator & Topology Advisor',
    subtitle: 'Simulated NVIDIA Dynamo performance replay and topology recommendations',
    icon: Gauge,
  },
  {
    id: 'deployments',
    label: 'Dynamo Deployments',
    title: 'NVIDIA Dynamo Deployments',
    subtitle: 'Render and deploy DynamoGraphDeployment workloads in gpuvortex-run-*',
    icon: Rocket,
  },
  {
    id: 'simulations',
    label: 'Evaluations',
    title: 'Evaluations & Simulations',
    subtitle: 'Launch AIPerf workloads, inspect Dynamo & DCGM telemetry, and compare SLO knees',
    icon: Gauge,
  },
  {
    id: 'storage',
    label: 'Storage & Cache',
    title: 'Storage & Model Cache',
    subtitle: 'Manage storage volumes in gpuvortex-storage and pre-warm model weights',
    icon: HardDrive,
  },
];

export function AdminShell({
  currentView,
  username,
  theme,
  onToggleTheme,
  onSelectView,
  onLogout,
  children,
}: AdminShellProps) {
  const [expanded, setExpanded] = useState(() => {
    const saved = localStorage.getItem(SIDEBAR_STORAGE_KEY);
    return saved !== null ? saved === 'true' : true;
  });
  const [mobileOpen, setMobileOpen] = useState(false);

  const activeMeta = NAV_ITEMS.find((item) => item.id === currentView) || NAV_ITEMS[0];

  function toggleExpanded() {
    setExpanded((prev) => {
      const next = !prev;
      localStorage.setItem(SIDEBAR_STORAGE_KEY, String(next));
      return next;
    });
  }

  function handleSelect(view: AdminView) {
    onSelectView(view);
    setMobileOpen(false);
  }

  return (
    <div className="min-h-dvh flex bg-theme-bg text-theme-text">
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/40 md:hidden"
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside
        className={cx(
          'fixed top-0 left-0 z-50 h-dvh border-r border-theme-border bg-theme-card flex flex-col transition-[width,transform] duration-[120ms]',
          expanded ? 'w-56' : 'w-16',
          mobileOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0',
        )}
      >
        <div
          className={cx(
            'flex h-16 shrink-0 items-center border-b border-theme-border',
            expanded ? 'justify-between px-4' : 'flex-col justify-center gap-1 px-2',
          )}
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <VortexMark size={24} />
            {expanded && (
              <span className="select-none truncate text-xl font-bold tracking-tight text-theme-text">
                GPUVortex
              </span>
            )}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={toggleExpanded}
              aria-label={expanded ? 'Collapse sidebar' : 'Expand sidebar'}
              title={expanded ? 'Collapse sidebar' : 'Expand sidebar'}
              className="hidden md:flex h-8 w-8 items-center justify-center rounded-lg text-theme-muted hover:bg-theme-bg hover:text-theme-text transition-colors duration-[120ms]"
            >
              {expanded ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeftOpen className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation"
              className="flex md:hidden h-8 w-8 items-center justify-center rounded-lg text-theme-muted hover:bg-theme-bg hover:text-theme-text"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = item.id === currentView;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                aria-current={active ? 'page' : undefined}
                title={!expanded ? item.label : undefined}
                className={cx(
                  'w-full min-h-11 flex items-center gap-3 rounded-lg px-3 text-left text-sm transition-colors duration-[120ms]',
                  !expanded && 'justify-center px-0',
                  active
                    ? 'bg-accent-tint text-accent font-semibold'
                    : 'text-theme-muted font-medium hover:bg-theme-bg hover:text-theme-text',
                )}
              >
                <Icon className="h-[18px] w-[18px] shrink-0" aria-hidden="true" />
                {expanded && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-theme-border flex items-center justify-between gap-2">
          {expanded && (
            <div className="min-w-0">
              <div className="truncate text-xs font-semibold text-theme-text">{username}</div>
              <div className="text-[11px] text-theme-muted">Administrator</div>
            </div>
          )}
          <Button
            variant="ghost"
            size="icon"
            onClick={onLogout}
            title="Sign out"
            aria-label="Sign out"
            className={cx('hover:text-danger hover:bg-danger-bg', !expanded && 'mx-auto')}
          >
            <LogOut className="h-4 w-4" />
          </Button>
        </div>
      </aside>

      <div
        className={cx(
          'flex-1 min-w-0 flex flex-col transition-[margin] duration-[120ms]',
          expanded ? 'md:ml-56' : 'md:ml-16',
        )}
      >
        <header className="sticky top-0 z-30 h-16 shrink-0 border-b border-theme-border bg-theme-card px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex min-w-0 items-center gap-3">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
              className="md:hidden"
            >
              <Menu className="h-5 w-5" />
            </Button>
            <div className="min-w-0">
              <h1 className="truncate text-base sm:text-lg font-semibold text-theme-text">{activeMeta.title}</h1>
              <p className="hidden sm:block truncate text-xs text-theme-muted">{activeMeta.subtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <Badge tone="brand" size="sm" className="hidden sm:inline-flex">
              NVIDIA Dynamo
            </Badge>
            <Button
              variant="ghost"
              size="icon"
              onClick={onToggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              title={theme === 'dark' ? 'Light mode' : 'Dark mode'}
            >
              {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </Button>
          </div>
        </header>

        <main className="flex-1 min-w-0 p-6 lg:p-8">
          <div className="max-w-7xl mx-auto">{children}</div>
        </main>
      </div>
    </div>
  );
}

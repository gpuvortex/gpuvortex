// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { expect, test, type Page } from '@playwright/test';

const ADMIN_PASSWORD = process.env.E2E_ADMIN_PASSWORD || 'e2e-admin-pass';

interface RuntimeTracker {
  pageErrors: string[];
  consoleErrors: string[];
  serverErrors: string[];
}

function attachRuntimeTracker(page: Page, { allow401Console = false } = {}): RuntimeTracker {
  const tracker: RuntimeTracker = {
    pageErrors: [],
    consoleErrors: [],
    serverErrors: [],
  };
  page.on('pageerror', (err) => {
    tracker.pageErrors.push(err.message);
  });
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const text = msg.text();
    if (allow401Console && text.includes('401')) return;
    tracker.consoleErrors.push(text);
  });
  page.on('response', (res) => {
    if (res.status() >= 500) {
      tracker.serverErrors.push(`${res.status()} ${res.url()}`);
    }
  });
  return tracker;
}

function assertCleanRuntime(tracker: RuntimeTracker) {
  expect(tracker.pageErrors, 'unexpected uncaught page errors').toEqual([]);
  expect(tracker.consoleErrors, 'unexpected browser console errors').toEqual([]);
  expect(tracker.serverErrors, 'unexpected HTTP 5xx responses').toEqual([]);
}

async function signIn(page: Page, password = ADMIN_PASSWORD) {
  await page.goto('/');
  await expect(page.locator('#login-username')).toHaveValue('admin');
  await page.locator('#login-password').fill(password);
  await page.getByRole('button', { name: 'Sign in as Admin' }).click();
  await expect(page.getByRole('heading', { name: 'Telemetry Overview' })).toBeVisible();
}

async function expectKpi(page: Page, label: string, expected: string) {
  const card = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.locator('div.text-xs', { hasText: new RegExp(`^${label}$`) }) })
    .first();
  await expect(card.locator('div.tabular-nums')).toHaveText(expected);
}

test('auth, Signal UI theme persistence, and sidebar navigation', async ({ page }) => {
  const tracker = attachRuntimeTracker(page, { allow401Console: true });

  await page.goto('/');
  await expect(page.getByText('GPUVortex', { exact: true })).toBeVisible();
  await expect(page.locator('html')).not.toHaveClass(/\bdark\b/);

  const lightBg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  expect(lightBg).toBe('rgb(247, 247, 242)');

  // Wrong password stays on login screen and displays an alert.
  await page.locator('#login-password').fill('wrong-password');
  await page.getByRole('button', { name: 'Sign in as Admin' }).click();
  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page.locator('#login-password')).toBeVisible();

  // Theme toggle persists across reload via pre-paint script.
  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(page.locator('html')).toHaveClass(/\bdark\b/);
  expect(await page.evaluate(() => localStorage.getItem('gpuvortex-theme'))).toBe('dark');

  await page.reload();
  await expect(page.locator('html')).toHaveClass(/\bdark\b/);
  await page.getByRole('button', { name: 'Switch to light mode' }).click();
  await expect(page.locator('html')).not.toHaveClass(/\bdark\b/);

  // Sign in cleanly as admin.
  await page.locator('#login-password').fill(ADMIN_PASSWORD);
  await page.getByRole('button', { name: 'Sign in as Admin' }).click();
  await expect(page.getByRole('heading', { name: 'Telemetry Overview' })).toBeVisible();
  await expect(page.getByText('NVIDIA Dynamo', { exact: true })).toBeVisible();

  // Session survives reload.
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Telemetry Overview' })).toBeVisible();

  // Sidebar collapse state persists across reload.
  await page.getByRole('button', { name: 'Collapse sidebar' }).click();
  await expect(page.getByRole('button', { name: 'Expand sidebar' })).toBeVisible();
  await page.reload();
  await expect(page.getByRole('button', { name: 'Expand sidebar' })).toBeVisible();
  await page.getByRole('button', { name: 'Expand sidebar' }).click();
  await expect(page.getByRole('button', { name: 'Collapse sidebar' })).toBeVisible();

  // Sign out clears stored admin token and returns to login.
  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('button', { name: 'Sign in as Admin' })).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem('gpuvortex_admin_token'))).toBeNull();

  assertCleanRuntime(tracker);
});

test('end-to-end cluster, Dynamo deployment, storage, model cache, telemetry, and teardown', async ({ page }) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // 1. Register a Kubernetes cluster and verify stub GPU + Dynamo readiness.
  await page.getByRole('button', { name: 'Clusters' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  await page.locator('#cluster-name').fill('e2e-h100');
  await page.locator('#cluster-desc').fill('Local E2E cluster');
  await page.getByRole('button', { name: 'Register Cluster' }).click();

  await expect(page.getByText('e2e-h100', { exact: true })).toBeVisible();
  await expect(page.getByText('Ready', { exact: true })).toBeVisible();
  await expect(page.getByText('Verified', { exact: true })).toBeVisible();
  await expect(page.getByText('8/8 allocatable · 8x nvidia (2 nodes)')).toBeVisible();
  await expect(page.getByText('2/2 schedulable')).toBeVisible();
  await expect(page.getByText('Pressured: 0')).toBeVisible();
  await expect(page.getByText('Tainted: 2')).toBeVisible();
  await expect(page.getByText('stub-gpu-node-0', { exact: true })).toBeVisible();
  await expect(page.getByText('stub-gpu-node-1', { exact: true })).toBeVisible();
  await expect(page.getByText('NVIDIA-H100-80GB-HBM3').first()).toBeVisible();
  await expect(page.getByText('4/4 GPUs').first()).toBeVisible();
  await expect(page.getByText('Static: nvidia.com/gpu=present:NoSchedule').first()).toBeVisible();
  await expect(page.getByText(/Dynamo v0\.3\.2 · dynamo-system/)).toBeVisible();

  // 2. Preview manifest and create a DynamoGraphDeployment.
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();

  await page.locator('#dep-preset').selectOption('dynamo-kv-router');
  await page.locator('#dep-engine').selectOption('vllm');
  await page.getByRole('button', { name: 'Preview Manifest' }).click();

  const manifestPre = page.locator('main pre');
  await expect(manifestPre).toBeVisible();
  await expect(manifestPre).toContainText('"kind": "DynamoGraphDeployment"');
  await expect(manifestPre).toContainText('Qwen/Qwen3-8B');

  await page.getByRole('button', { name: 'Deploy Dynamo Graph' }).click();
  await expect(page.getByText('qwen3-8b', { exact: true })).toBeVisible();
  await expect(page.getByText('gpuvortex-run-qwen3-8b', { exact: true })).toBeVisible();
  await expect(page.getByText('dynamo-kv-router', { exact: true })).toBeVisible();

  // 3. Create storage volume in gpuvortex-storage and cache a model.
  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await expect(page.getByText('No storage volumes yet')).toBeVisible();
  await expect(page.getByText('No cached models yet')).toBeVisible();

  await page.locator('#vol-name').fill('e2e-models');
  await page.getByRole('button', { name: 'Create Volume' }).click();
  const volumesPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Storage Volumes' }) });
  await expect(volumesPanel.getByText('e2e-models', { exact: true })).toBeVisible();
  await expect(volumesPanel.getByText('gpuvortex-storage', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Download to Cache' }).click();
  await expect(page.getByText('Qwen/Qwen3-8B@main')).toBeVisible();

  // 4. Verify live KPI counts and monitoring stack on Telemetry Overview.
  await page.getByRole('button', { name: 'Telemetry' }).click();
  await expectKpi(page, 'Clusters', '1');
  await expectKpi(page, 'Total GPUs', '8');
  await expectKpi(page, 'Dynamo Deployments', '1');
  await expectKpi(page, 'Storage Volumes', '1');
  await expectKpi(page, 'Cached Models', '1');
  await expect(page.getByRole('heading', { name: 'Monitoring Stack Components' })).toBeVisible();

  // 5. Clean teardown across deployment, volume, and cluster.
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await page.getByRole('button', { name: 'Delete deployment qwen3-8b' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();

  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.getByRole('button', { name: 'Delete volume e2e-models' }).click();
  await expect(page.getByText('No storage volumes yet')).toBeVisible();

  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster e2e-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  await page.getByRole('button', { name: 'Telemetry' }).click();
  await expectKpi(page, 'Clusters', '0');
  await expectKpi(page, 'Total GPUs', '0');
  await expectKpi(page, 'Dynamo Deployments', '0');
  await expectKpi(page, 'Storage Volumes', '0');

  assertCleanRuntime(tracker);
});

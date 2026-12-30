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

  // Canonical gpuvortex.ai favicon and VortexMark light-mode color.
  await expect(page.locator('head link[rel="icon"][type="image/svg+xml"]')).toHaveAttribute('href', '/favicon.svg');
  const faviconRes = await page.request.get('/favicon.svg');
  expect(faviconRes.status()).toBe(200);
  expect(faviconRes.headers()['content-type'] || '').toContain('image/svg+xml');
  const faviconSvg = await faviconRes.text();
  expect(faviconSvg).toContain('#1E8E8E');
  expect(faviconSvg).toContain('cx="16.2" cy="16.2" r="2"');
  await expect(page.locator('svg[viewBox="0 0 32 32"]').first()).toHaveCSS('color', 'rgb(30, 142, 142)');

  // Wrong password stays on login screen and displays an alert.
  await page.locator('#login-password').fill('wrong-password');
  await page.getByRole('button', { name: 'Sign in as Admin' }).click();
  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page.locator('#login-password')).toBeVisible();

  // Theme toggle persists across reload via pre-paint script.
  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(page.locator('html')).toHaveClass(/\bdark\b/);
  expect(await page.evaluate(() => localStorage.getItem('gpuvortex-theme'))).toBe('dark');
  await expect(page.locator('svg[viewBox="0 0 32 32"]').first()).toHaveCSS('color', 'rgb(86, 194, 199)');

  await page.reload();
  await expect(page.locator('html')).toHaveClass(/\bdark\b/);
  await page.getByRole('button', { name: 'Switch to light mode' }).click();
  await expect(page.locator('html')).not.toHaveClass(/\bdark\b/);

  // Sign in cleanly as admin.
  await page.locator('#login-password').fill(ADMIN_PASSWORD);
  await page.getByRole('button', { name: 'Sign in as Admin' }).click();
  await expect(page.getByRole('heading', { name: 'Telemetry Overview' })).toBeVisible();
  await expect(page.getByText('NVIDIA Dynamo', { exact: true })).toBeVisible();
  await expect(page.locator('aside svg[viewBox="0 0 32 32"]').first()).toHaveCSS('color', 'rgb(30, 142, 142)');

  // AdminShell dark-mode VortexMark contrast color.
  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(page.locator('html')).toHaveClass(/\bdark\b/);
  await expect(page.locator('aside svg[viewBox="0 0 32 32"]').first()).toHaveCSS('color', 'rgb(86, 194, 199)');
  await page.getByRole('button', { name: 'Switch to light mode' }).click();
  await expect(page.locator('html')).not.toHaveClass(/\bdark\b/);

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

  // 4. Verify live KPI counts and real probed monitoring stack on Telemetry Overview.
  await page.getByRole('button', { name: 'Telemetry' }).click();
  await expectKpi(page, 'Clusters', '1');
  await expectKpi(page, 'Total GPUs', '8');
  await expectKpi(page, 'Dynamo Deployments', '1');
  await expectKpi(page, 'Storage Volumes', '1');
  await expectKpi(page, 'Cached Models', '1');
  const monitoringPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Monitoring Stack Components' }) });
  await expect(monitoringPanel).toBeVisible();
  await expect(monitoringPanel.getByText('monitoring/prometheus-operated', { exact: true })).toBeVisible();
  await expect(monitoringPanel.getByText('gpu-operator/nvidia-dcgm-exporter', { exact: true })).toBeVisible();
  await expect(monitoringPanel.getByText('monitoring/grafana', { exact: true })).toBeVisible();
  await expect(monitoringPanel.getByText('Ready', { exact: true })).toHaveCount(3);
  await expect(page.getByRole('heading', { name: 'Prometheus Metrics Probe' })).toBeVisible();
  await expect(page.getByText('Not Configured', { exact: true })).toBeVisible();

  // 5. Inspect orphan namespaces (must report 0 while protecting active deployment & gpuvortex-storage), then tear down.
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  const orphansPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Orphan Namespaces' }) });
  await expect(orphansPanel).toBeVisible();
  await orphansPanel.getByRole('button', { name: 'Inspect Orphans' }).click();
  await expect(orphansPanel.getByText(/No orphan namespaces detected/)).toBeVisible();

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
  const monitoringPanelAfter = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Monitoring Stack Components' }) });
  await expect(monitoringPanelAfter.getByText('Not Found', { exact: true })).toHaveCount(3);

  assertCleanRuntime(tracker);
});

test('disaggregated P/D roles, live capacity validation, autoscaling default-off, and frozen plan deploy', async ({ page }) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // Register a cluster and cached model volume.
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.locator('#cluster-name').fill('pd-h100');
  await page.getByRole('button', { name: 'Register Cluster' }).click();
  await expect(page.getByText('pd-h100', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.locator('#vol-name').fill('pd-cache-vol');
  await page.getByRole('button', { name: 'Create Volume' }).click();
  const volumesPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Storage Volumes' }) });
  await expect(volumesPanel.getByText('pd-cache-vol', { exact: true })).toBeVisible();

  // Navigate to Dynamo Deployments and select disaggregated preset.
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await page.locator('#dep-name').fill('qwen-pd-plan');
  await page.locator('#dep-preset').selectOption('dynamo-disagg');

  // Independent Prefill / Decode controls appear.
  await expect(page.locator('#dep-prefill-replicas')).toBeVisible();
  await expect(page.locator('#dep-decode-replicas')).toBeVisible();

  // Autoscaling defaults to OFF with min/max hidden; toggling ON reveals min/max.
  const autoscaleToggle = page.locator('#dep-autoscaling-enabled');
  await expect(autoscaleToggle).not.toBeChecked();
  await expect(page.getByText('Autoscaling: Off', { exact: true })).toBeVisible();
  await expect(page.locator('#dep-autoscale-min')).toHaveCount(0);
  await autoscaleToggle.check();
  await expect(page.locator('#dep-autoscale-min')).toBeVisible();
  await expect(page.locator('#dep-autoscale-max')).toBeVisible();
  await autoscaleToggle.uncheck();
  await expect(page.locator('#dep-autoscale-min')).toHaveCount(0);

  // Oversized model triggers live capacity validation error and disables deploy button.
  await page.locator('#dep-model').fill('meta-llama/Llama-3.1-70B');
  await expect(page.getByText('Capacity Exceeded', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Deploy Dynamo Graph' })).toBeDisabled();

  // Configure valid independent P/D topology (Prefill 2xTP2 + Decode 1xTP4 = 8 GPUs) and select cached volume.
  await page.locator('#dep-model').fill('Qwen/Qwen3-8B');
  await page.locator('#dep-prefill-replicas').fill('2');
  await page.locator('#dep-prefill-tp').fill('2');
  await page.locator('#dep-decode-replicas').fill('1');
  await page.locator('#dep-decode-tp').fill('4');
  await page.locator('#dep-volume').selectOption({ label: 'pd-cache-vol (200Gi · local-disk)' });

  await expect(page.getByText('Capacity Valid', { exact: true })).toBeVisible();
  await expect(page.getByText('8 GPUs total · ~8B params')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Deploy Dynamo Graph' })).toBeEnabled();

  // Generate frozen deployment plan and verify digest, preflight status, and P/D manifest.
  await page.getByRole('button', { name: 'Generate Deployment Plan' }).click();
  await expect(page.getByText('Frozen Deployment Plan', { exact: true })).toBeVisible();
  await expect(page.getByText(/^pln-/).first()).toBeVisible();
  await expect(page.getByText(/^sha256:/).first()).toBeVisible();
  await expect(page.getByText('Fits Now', { exact: true })).toBeVisible();

  const manifestPre = page.locator('main pre');
  await expect(manifestPre).toContainText('"type": "prefill"');
  await expect(manifestPre).toContainText('"replicas": 2');
  await expect(manifestPre).toContainText('"type": "decode"');
  await expect(manifestPre).toContainText('"nvidia.com/gpu": "4"');

  // Deploy using the frozen plan and verify P/D summary and plan badge appear.
  await page.getByRole('button', { name: 'Deploy Dynamo Graph' }).click();
  await expect(page.getByText('qwen-pd-plan', { exact: true })).toBeVisible();
  await expect(page.getByText('Prefill: 2xTP2 · Decode: 1xTP4')).toBeVisible();
  await expect(page.getByText(/^Plan: pln-/)).toBeVisible();

  // Clean teardown.
  await page.getByRole('button', { name: 'Delete deployment qwen-pd-plan' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();
  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.getByRole('button', { name: 'Delete volume pd-cache-vol' }).click();
  await expect(page.getByText('No storage volumes yet')).toBeVisible();
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster pd-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

test('runtime config dry-run diff, live patch, and pod/event/log diagnostics drawers', async ({ page }) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // Register cluster and deploy a KV-router workload.
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.locator('#cluster-name').fill('diag-h100');
  await page.getByRole('button', { name: 'Register Cluster' }).click();
  await expect(page.getByText('diag-h100', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await page.locator('#dep-name').fill('qwen-live-ops');
  await page.locator('#dep-preset').selectOption('dynamo-kv-router');
  await page.getByRole('button', { name: 'Deploy Dynamo Graph' }).click();
  await expect(page.getByText('qwen-live-ops', { exact: true })).toBeVisible();

  // Open Runtime Config drawer, preview unified diff, and apply live update.
  await page.getByRole('button', { name: 'Runtime Config for qwen-live-ops' }).click();
  const rcDialog = page.getByRole('dialog', { name: 'Runtime Config — qwen-live-ops' });
  await expect(rcDialog).toBeVisible();
  await expect(rcDialog.getByText('Protected Env: HF_TOKEN')).toBeVisible();

  await rcDialog.locator('#rc-worker-replicas').fill('2');
  await rcDialog.locator('#rc-worker-env').fill('VLLM_LOGGING_LEVEL=DEBUG');
  await rcDialog.getByRole('button', { name: 'Preview Diff (Dry Run)' }).click();

  const diffPre = rcDialog.getByTestId('runtime-config-diff');
  await expect(diffPre).toBeVisible();
  await expect(diffPre).toContainText('@@');
  await expect(diffPre).toContainText('-      "replicas": 1');
  await expect(diffPre).toContainText('+      "replicas": 2');
  await expect(diffPre).toContainText('VLLM_LOGGING_LEVEL');

  await rcDialog.getByRole('button', { name: 'Apply Live Update' }).click();
  await expect(rcDialog.getByText('Live update applied to DynamoGraphDeployment.')).toBeVisible();
  await rcDialog.getByRole('button', { name: 'Close runtime config drawer' }).click();
  await expect(rcDialog).toHaveCount(0);
  await expect(page.getByText('replicas=2, TP=1')).toBeVisible();

  // Open Diagnostics & Logs drawer and verify untrusted banner, pods, warning highlights, and redacted logs.
  await page.getByRole('button', { name: 'Diagnostics & Logs for qwen-live-ops' }).click();
  const diagDialog = page.getByRole('dialog', { name: 'Diagnostics & Logs — qwen-live-ops' });
  await expect(diagDialog).toBeVisible();
  await expect(diagDialog.getByText('Untrusted Cluster Output')).toBeVisible();
  await expect(diagDialog.getByText('dynamo-frontend-0').first()).toBeVisible();
  await expect(diagDialog.getByText('dynamo-worker-0').first()).toBeVisible();
  await expect(diagDialog.getByText('Crash / BackOff').first()).toBeVisible();
  await expect(diagDialog.getByText('BackOff').first()).toBeVisible();
  await expect(diagDialog.getByText('https://[REDACTED]@models.internal/cache').first()).toBeVisible();

  const logPre = diagDialog.getByTestId('diagnostics-log-output');
  await expect(logPre).toContainText('[REDACTED_HF_TOKEN]');
  await expect(logPre).toContainText('Bearer [REDACTED]');
  await expect(logPre).not.toContainText('hf_stub');

  await diagDialog.locator('#diag-log-tail').selectOption('50');
  await diagDialog.getByRole('button', { name: 'Refresh Logs' }).click();
  await expect(logPre).toContainText('[REDACTED_HF_TOKEN]');

  await diagDialog.getByRole('button', { name: 'Close diagnostics drawer' }).click();
  await expect(diagDialog).toHaveCount(0);

  // Clean teardown.
  await page.getByRole('button', { name: 'Delete deployment qwen-live-ops' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster diag-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

test('storage volume scan, model cache job status, model delete, and volume teardown', async ({ page }) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.locator('#cluster-name').fill('cache-h100');
  await page.getByRole('button', { name: 'Register Cluster' }).click();
  await expect(page.getByText('cache-h100', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await expect(page.getByText('No storage volumes yet')).toBeVisible();

  await page.locator('#vol-name').fill('nfs-cache-e2e');
  await page.locator('#vol-kind').selectOption('nfs');
  await page.locator('#vol-path').fill('/mnt/nfs-cache');
  await page.getByRole('button', { name: 'Create Volume' }).click();

  const volumesPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Storage Volumes' }) });
  await expect(volumesPanel.getByText('nfs-cache-e2e', { exact: true })).toBeVisible();
  await expect(volumesPanel.getByText('Not scanned yet')).toBeVisible();

  await page.locator('#cache-repo').fill('Qwen/Qwen3-8B');
  await page.getByRole('button', { name: 'Download to Cache' }).click();

  const modelsPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Cached Models' }) });
  await expect(modelsPanel.getByText('Qwen/Qwen3-8B@main')).toBeVisible();
  await expect(modelsPanel.getByText('Ready', { exact: true })).toBeVisible();
  await expect(modelsPanel.getByText(/job: gv-cache-dl-/)).toBeVisible();

  // Scan volume updates feedback banner and lastScanAt timestamp.
  await volumesPanel.getByRole('button', { name: 'Scan volume nfs-cache-e2e' }).click();
  await expect(page.getByRole('status')).toContainText('Scanned nfs-cache-e2e:');
  await expect(volumesPanel.getByText('Not scanned yet')).toHaveCount(0);
  await expect(volumesPanel.getByText(/Last scan: \d{4}-\d{2}-\d{2}/)).toBeVisible();

  // Delete model cache entry without removing the volume.
  await modelsPanel.getByRole('button', { name: 'Delete cached model Qwen/Qwen3-8B@main' }).click();
  await expect(modelsPanel.getByText('No cached models yet')).toBeVisible();
  await expect(volumesPanel.getByText('nfs-cache-e2e', { exact: true })).toBeVisible();

  // Delete volume and cluster cleanly.
  await volumesPanel.getByRole('button', { name: 'Delete volume nfs-cache-e2e' }).click();
  await expect(volumesPanel.getByText('No storage volumes yet')).toBeVisible();
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster cache-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

test('AISimulate estimator support, gated offload replay, recommend, run history, and apply to Dynamo deploy', async ({ page }) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // 1. Navigate to Estimator tab via AdminShell.
  await page.getByRole('button', { name: 'Estimator' }).click();
  await expect(page.getByRole('heading', { name: 'AISimulate Estimator & Topology Advisor' })).toBeVisible();

  // 2. Assert status bar shows stub / available and simulated-estimate disclaimer.
  await expect(page.getByTestId('estimate-status-mode')).toHaveText('stub');
  await expect(page.getByTestId('estimate-status-availability')).toHaveText('Available');
  await expect(page.getByTestId('estimate-status-profile')).toHaveText('aisimulate-engine-replay-v1');
  await expect(page.getByTestId('estimate-disclaimer')).toContainText(
    'AISimulate Simulated Estimates — Not Live Cluster Telemetry',
  );

  // 3. Run Support Check and verify supported result renders.
  await page.locator('#est-support-model').fill('Qwen/Qwen3-8B');
  await page.locator('#est-support-engine').selectOption('vllm');
  await page.locator('#est-support-preset').selectOption('dynamo-agg');
  await page.getByRole('button', { name: 'Check Support' }).click();

  const supportResult = page.getByTestId('estimate-support-result');
  await expect(supportResult).toBeVisible();
  await expect(supportResult.getByText('Supported', { exact: true })).toBeVisible();
  await expect(supportResult.getByText('vllm', { exact: true })).toBeVisible();
  await expect(supportResult.getByText('dynamo-agg', { exact: true })).toBeVisible();

  // 4. Switch to Fixed Replay and verify strict CPU KV offload gating.
  await page.getByRole('tab', { name: 'Fixed Replay' }).click();
  const prefixCachingBox = page.locator('#est-replay-prefix-caching');
  const offloadBox = page.locator('#est-replay-offload-enabled');
  const offloadGiB = page.locator('#est-replay-offload-gib');

  await expect(prefixCachingBox).not.toBeChecked();
  await expect(offloadBox).toBeDisabled();
  await expect(page.getByText('CPU KV offload requires prefix caching enabled.')).toBeVisible();

  // Non-vllm engine stays gated even with prefix caching enabled.
  await page.locator('#est-replay-engine').selectOption('sglang');
  await prefixCachingBox.check();
  await expect(offloadBox).toBeDisabled();
  await expect(page.getByText('CPU KV offload requires engine vllm.')).toBeVisible();

  // Switching back to vllm with prefix caching unlocks CPU KV offload.
  await page.locator('#est-replay-engine').selectOption('vllm');
  await expect(offloadBox).toBeEnabled();
  await offloadBox.check();
  await expect(offloadGiB).toBeEnabled();
  await offloadGiB.fill('32');

  // Verify mutually exclusive load selector (request rate XOR concurrency).
  await page.locator('#est-replay-load-rate').check();
  await expect(page.locator('#est-replay-request-rate')).toBeVisible();
  await expect(page.locator('#est-replay-concurrency')).toHaveCount(0);
  await page.locator('#est-replay-load-concurrency').check();
  await expect(page.locator('#est-replay-concurrency')).toBeVisible();
  await expect(page.locator('#est-replay-request-rate')).toHaveCount(0);
  await page.locator('#est-replay-concurrency').fill('16');

  await page.getByRole('button', { name: 'Run Fixed Replay' }).click();
  const replayResult = page.getByTestId('estimate-replay-result');
  await expect(replayResult).toBeVisible();
  await expect(replayResult.getByRole('button', { name: 'Apply to Dynamo Deploy' })).toBeVisible();
  await expect(replayResult.getByText('TTFT (ms)', { exact: true })).toBeVisible();
  await expect(replayResult.getByText('TPOT (ms)', { exact: true })).toBeVisible();
  await expect(replayResult.getByText('ITL (ms)', { exact: true })).toBeVisible();
  await expect(replayResult.getByText('E2E Latency (ms)', { exact: true })).toBeVisible();
  await expect(replayResult.getByText('Throughput (tok/s)', { exact: true })).toBeVisible();

  const cacheReuseCard = replayResult
    .locator('div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.locator('div.text-xs', { hasText: /^Prefix Cache Reuse$/ }) })
    .first();
  const cacheReuseText = await cacheReuseCard.locator('div.tabular-nums').innerText();
  expect(parseFloat(cacheReuseText)).toBeGreaterThan(0);

  // 5. Switch to Topology Recommend and run recommendation.
  await page.getByRole('tab', { name: 'Topology Recommend' }).click();
  await page.locator('#est-rec-model').fill('Qwen/Qwen3-14B');
  await page.locator('#est-rec-engine').selectOption('sglang');
  await page.getByRole('button', { name: 'Recommend Topologies' }).click();

  const recResult = page.getByTestId('estimate-recommend-result');
  await expect(recResult).toBeVisible();
  await expect(recResult.getByText('SLA Met').first()).toBeVisible();
  const disaggRow = recResult.locator('tr[data-preset="dynamo-disagg"]').first();
  await expect(disaggRow).toBeVisible();
  await expect(disaggRow.getByRole('button', { name: 'Apply to Dynamo Deploy' })).toBeVisible();

  const disaggText = await disaggRow.innerText();
  const roleMatch = disaggText.match(/Prefill:\s*(\d+)xTP(\d+).*Decode:\s*(\d+)xTP(\d+)/);
  expect(roleMatch, `expected P/D role summary in "${disaggText}"`).not.toBeNull();
  const [, expectedPrefillRep, expectedPrefillTP, expectedDecodeRep, expectedDecodeTP] = roleMatch!;

  // 6. Verify persisted Run History displays all three kinds and row click loads detail drawer.
  const historyPanel = page.getByTestId('estimate-run-history');
  await expect(historyPanel).toBeVisible();
  await expect(historyPanel.getByText('support', { exact: true }).first()).toBeVisible();
  await expect(historyPanel.getByText('replay', { exact: true }).first()).toBeVisible();
  await expect(historyPanel.getByText('recommend', { exact: true }).first()).toBeVisible();

  await historyPanel.locator('button').first().click();
  const detailDialog = page.getByRole('dialog');
  await expect(detailDialog).toBeVisible();
  await expect(detailDialog.getByTestId('estimate-run-request-json')).toContainText('Qwen/Qwen3-14B');
  await expect(detailDialog.getByTestId('estimate-run-result-json')).toContainText('candidates');
  await detailDialog.getByRole('button', { name: 'Close run detail drawer' }).click();
  await expect(detailDialog).toHaveCount(0);

  // 7. Click Apply to Dynamo Deploy on the recommended dynamo-disagg candidate.
  await disaggRow.getByRole('button', { name: 'Apply to Dynamo Deploy' }).click();
  await expect(page.getByRole('heading', { name: 'NVIDIA Dynamo Deployments' })).toBeVisible();
  await expect(page.getByTestId('deploy-estimate-prefill-banner')).toBeVisible();
  await expect(page.locator('#dep-model')).toHaveValue('Qwen/Qwen3-14B');
  await expect(page.locator('#dep-preset')).toHaveValue('dynamo-disagg');
  await expect(page.locator('#dep-engine')).toHaveValue('sglang');
  await expect(page.locator('#dep-prefill-replicas')).toHaveValue(expectedPrefillRep);
  await expect(page.locator('#dep-prefill-tp')).toHaveValue(expectedPrefillTP);
  await expect(page.locator('#dep-decode-replicas')).toHaveValue(expectedDecodeRep);
  await expect(page.locator('#dep-decode-tp')).toHaveValue(expectedDecodeTP);

  // Verify prefill is consumed once and does not leak onto subsequent manual visits.
  await page.getByRole('button', { name: 'Telemetry' }).click();
  await expect(page.getByRole('heading', { name: 'Telemetry Overview' })).toBeVisible();
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await expect(page.getByRole('heading', { name: 'NVIDIA Dynamo Deployments' })).toBeVisible();
  await expect(page.getByTestId('deploy-estimate-prefill-banner')).toHaveCount(0);
  await expect(page.locator('#dep-model')).toHaveValue('Qwen/Qwen3-8B');

  assertCleanRuntime(tracker);
});

test('evaluations stub simulation lifecycle, post-run role scope lock, run compare, and offline HTML report download', async ({
  page,
}) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // 1. Register a cluster and deploy a fixed-replica disaggregated DynamoGraphDeployment (autoscaling OFF).
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.locator('#cluster-name').fill('eval-h100');
  await page.getByRole('button', { name: 'Register Cluster' }).click();
  await expect(page.getByText('eval-h100', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await page.locator('#dep-name').fill('qwen-eval-pd');
  await page.locator('#dep-preset').selectOption('dynamo-disagg');
  await expect(page.locator('#dep-autoscaling-enabled')).not.toBeChecked();
  await page.getByRole('button', { name: 'Deploy Dynamo Graph' }).click();
  await expect(page.getByText('qwen-eval-pd', { exact: true })).toBeVisible();

  // 2. Navigate to Evaluations workspace via AdminShell.
  await page.getByRole('button', { name: 'Evaluations' }).click();
  await expect(page.getByRole('heading', { name: 'Evaluations & Simulations' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Launch Evaluation Simulation' })).toBeVisible();
  await expect(page.getByText('No simulation runs yet')).toBeVisible();

  // 3. Launch two stub simulations against qwen-eval-pd and wait for both to succeed.
  await page.locator('#sim-trace').selectOption('chat-short-1k');
  await page.locator('#sim-concurrency').fill('4');
  await page.locator('#sim-request-count').fill('16');
  await page.getByRole('button', { name: 'Launch Simulation' }).click();

  const simRows = page.locator('tbody tr[data-testid^="simulation-row-"]');
  await expect(simRows).toHaveCount(1);
  await expect(simRows.first().getByText('Succeeded', { exact: true })).toBeVisible();
  const run1RowTestId = await simRows.first().getAttribute('data-testid');
  expect(run1RowTestId).toBeTruthy();
  const run1Id = run1RowTestId!.replace('simulation-row-', '');

  await page.locator('#sim-trace').selectOption('rag-shared-prefix-4k');
  await page.locator('#sim-concurrency').fill('16');
  await page.locator('#sim-request-count').fill('32');
  await page.getByRole('button', { name: 'Launch Simulation' }).click();

  await expect(simRows).toHaveCount(2);
  await expect(page.locator(`[data-testid="simulation-row-${run1Id}"]`).getByText('Succeeded', { exact: true })).toBeVisible();
  const allRowTestIds = await simRows.evaluateAll((els) => els.map((el) => el.getAttribute('data-testid') || ''));
  const run2Id = allRowTestIds.map((id) => id.replace('simulation-row-', '')).find((id) => id !== run1Id)!;
  expect(run2Id).toBeTruthy();
  await expect(page.locator(`[data-testid="simulation-row-${run2Id}"]`).getByText('Succeeded', { exact: true })).toBeVisible();

  // 4. Open Post-Run Workspace on Overview tab and verify mandatory whole-graph scope lock.
  await page.getByRole('button', { name: `Analyze simulation ${run2Id}` }).click();
  await expect(page.getByRole('heading', { name: 'Post-Run Analysis Workspace' })).toBeVisible();

  const roleScopeSelect = page.locator('#post-run-role-scope');
  await expect(roleScopeSelect).toBeDisabled();
  await expect(roleScopeSelect).toHaveValue('graph');
  await expect(page.locator('#overview-scope-note')).toContainText('non-additive');
  await expect(page.locator('#post-run-panel-overview')).toContainText('TTFT (Avg / P95 / P99)');
  await expect(page.locator('#post-run-panel-overview')).toContainText('TPOT (Avg / P95 / P99)');
  await expect(page.getByTestId('overview-latency-breakdown').locator('svg')).toBeVisible();

  // 5. Switch to Serving tab: role scope becomes enabled, switch roles and verify SVG charts.
  await page.getByRole('tab', { name: 'Serving' }).click();
  await expect(roleScopeSelect).toBeEnabled();
  await roleScopeSelect.selectOption('prefill');
  await expect(page.locator('#post-run-panel-serving')).toContainText('Serving Telemetry — Prefill');
  await expect(page.getByTestId('serving-chart-throughput').locator('svg')).toBeVisible();
  await expect(page.getByTestId('serving-chart-cache').locator('svg')).toBeVisible();
  await roleScopeSelect.selectOption('decode');
  await expect(page.locator('#post-run-panel-serving')).toContainText('Serving Telemetry — Decode');

  // 6. Switch to Hardware tab: verify per-role isolated allocations, DRA badge, DCGM metrics, and SVG charts.
  await page.getByRole('tab', { name: 'Hardware' }).click();
  await expect(roleScopeSelect).toBeEnabled();
  await roleScopeSelect.selectOption('prefill');
  await expect(page.getByTestId('hardware-alloc-prefill')).toBeVisible();
  await expect(page.getByTestId('hardware-alloc-prefill')).toContainText('stub-gpu-node-0');
  await expect(page.getByTestId('hardware-alloc-prefill')).toContainText('NVIDIA-H100-80GB-HBM3');
  await expect(page.getByTestId('hardware-alloc-prefill')).toContainText('No DRA');
  await expect(page.getByTestId('hardware-chart-util').locator('svg')).toBeVisible();
  await roleScopeSelect.selectOption('decode');
  await expect(page.getByTestId('hardware-alloc-decode')).toBeVisible();
  await expect(page.getByTestId('hardware-alloc-decode')).toContainText('stub-gpu-node-1');

  // 7. Switch to Bottlenecks tab: verify deterministic latency breakdown SVG and ranked findings.
  await page.getByRole('tab', { name: 'Bottlenecks' }).click();
  await expect(roleScopeSelect).toBeEnabled();
  await expect(page.getByTestId('bottlenecks-latency-breakdown').locator('svg')).toBeVisible();
  await expect(page.locator('#post-run-panel-bottlenecks')).toContainText('Pod Skew Ratio');
  await expect(page.locator('#post-run-panel-bottlenecks')).toContainText('KV Transfer Saturation');
  await expect(page.getByTestId('bottleneck-finding-1')).toBeVisible();
  await expect(page.getByTestId('bottleneck-finding-1')).toContainText('Evidence');
  await expect(page.getByTestId('bottleneck-finding-1')).toContainText('Recommendation');

  // Returning to Overview re-locks role scope to whole-graph and disables dropdown.
  await page.getByRole('tab', { name: 'Overview' }).click();
  await expect(roleScopeSelect).toBeDisabled();
  await expect(roleScopeSelect).toHaveValue('graph');

  // 8. Verify authenticated offline HTML report download (no auth token in URL).
  const [reportResponse, reportDownload] = await Promise.all([
    page.waitForResponse(
      (res) =>
        res.url().includes(`/api/v1/simulations/${run2Id}/report.html`) && res.url().includes('download=1'),
    ),
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Download HTML Report' }).click(),
  ]);
  expect(reportResponse.status()).toBe(200);
  expect(reportResponse.headers()['content-type'] || '').toContain('text/html');
  expect(reportResponse.url()).not.toContain('token=');
  expect(reportResponse.url()).not.toContain('Bearer');
  expect(reportDownload.suggestedFilename()).toMatch(/^gpuvortex-simulation-.*\.html$/);

  // 9. Select both runs and open Run Compare drawer; verify deltas, SLO checks, and operating points.
  await page.getByRole('checkbox', { name: `Select simulation ${run1Id} for comparison` }).check();
  await page.getByRole('checkbox', { name: `Select simulation ${run2Id} for comparison` }).check();
  await expect(page.getByTestId('compare-selected-btn')).toContainText('Compare Selected (2)');
  await page.getByTestId('compare-selected-btn').click();

  const compareDialog = page.getByRole('dialog', { name: 'Run Comparison' });
  await expect(compareDialog).toBeVisible();
  await expect(compareDialog.getByTestId(`compare-row-${run1Id}`)).toBeVisible();
  await expect(compareDialog.getByTestId(`compare-row-${run2Id}`)).toBeVisible();
  await expect(compareDialog.getByText('Baseline', { exact: true })).toBeVisible();
  await expect(compareDialog.getByTestId('operating-points-summary')).toBeVisible();
  await expect(compareDialog.getByText('Recommended Dynamo Preset')).toBeVisible();

  await compareDialog.locator('#compare-slo-p95TtftMs').fill('100');
  await compareDialog.getByRole('button', { name: 'Apply & Compare' }).click();
  await expect(compareDialog.getByTestId('operating-points-summary')).not.toContainText('No SLO Configured');
  await expect(compareDialog.getByTestId(`compare-row-${run2Id}`)).toContainText('%');
  await compareDialog.getByRole('button', { name: 'Close run comparison drawer' }).click();
  await expect(compareDialog).toHaveCount(0);

  // 10. Clean teardown.
  await page.getByRole('button', { name: `Delete simulation ${run2Id}` }).click();
  await expect(simRows).toHaveCount(1);
  await page.getByRole('button', { name: `Delete simulation ${run1Id}` }).click();
  await expect(page.getByText('No simulation runs yet')).toBeVisible();

  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await page.getByRole('button', { name: 'Delete deployment qwen-eval-pd' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();

  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster eval-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

test('dynamo-wide-ep preset options, EP divisibility capacity feedback, frozen plan, and read-only cache hardening manifest', async ({
  page,
}) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // 1. Register cluster and create a PVC storage volume for read-only model cache mounting.
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.locator('#cluster-name').fill('wideep-h100');
  await page.getByRole('button', { name: 'Register Cluster' }).click();
  await expect(page.getByText('wideep-h100', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.locator('#vol-name').fill('wideep-cache-vol');
  await page.locator('#vol-kind').selectOption('pvc');
  await page.getByRole('button', { name: 'Create Volume' }).click();
  const volumesPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Storage Volumes' }) });
  await expect(volumesPanel.getByText('wideep-cache-vol', { exact: true })).toBeVisible();

  // 2. Wide-EP options stay hidden under default dynamo-agg preset.
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  await expect(page.locator('#dep-preset')).toHaveValue('dynamo-agg');
  await expect(page.getByTestId('wide-ep-options')).toHaveCount(0);

  // 3. Selecting dynamo-wide-ep reveals compact DP Attention, Backend, and Expert Slots inputs.
  await page.locator('#dep-preset').selectOption('dynamo-wide-ep');
  await expect(page.getByTestId('wide-ep-options')).toBeVisible();
  await expect(page.locator('#dep-wide-ep-dp-attention')).toBeVisible();
  await expect(page.locator('#dep-wide-ep-backend')).toBeVisible();
  await expect(page.locator('#dep-wide-ep-num-slots')).toBeVisible();

  // 4. Invalid EP divisibility triggers Capacity Exceeded and disables deploy.
  await page.locator('#dep-name').fill('mixtral-wide-ep');
  await page.locator('#dep-model').fill('mistralai/Mixtral-8x7B-Instruct-v0.1');
  await page.locator('#dep-engine').selectOption('vllm');
  await page.locator('#dep-quantization').selectOption('bf16');
  await page.locator('#dep-replicas').fill('1');
  await page.locator('#dep-tp').fill('2');
  await page.locator('#dep-wide-ep-dp').fill('2');
  await page.locator('#dep-wide-ep-ep').fill('3');

  await expect(page.getByText('Capacity Exceeded', { exact: true })).toBeVisible();
  await expect(page.getByRole('alert')).toContainText('expertParallelSize');
  await expect(page.getByRole('button', { name: 'Deploy Dynamo Graph' })).toBeDisabled();

  // 5. Valid EP configuration with DP Attention, deepep backend, expert slots, and PVC cache passes.
  await page.locator('#dep-wide-ep-ep').fill('4');
  await page.locator('#dep-wide-ep-dp-attention').check();
  await page.locator('#dep-wide-ep-backend').selectOption('deepep');
  await page.locator('#dep-wide-ep-num-slots').fill('16');
  await page.locator('#dep-volume').selectOption({ label: 'wideep-cache-vol (200Gi · pvc)' });

  await expect(page.getByText('Capacity Valid', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Deploy Dynamo Graph' })).toBeEnabled();

  // 6. Verify non-Hopper/Blackwell GPU SKU returns a non-blocking warning advisory via API.
  const token = await page.evaluate(() => localStorage.getItem('gpuvortex_admin_token') || '');
  const advisoryRes = await page.request.post('/api/v1/capacity/estimate', {
    headers: { Authorization: `Bearer ${token}` },
    data: {
      model: 'mistralai/Mixtral-8x7B-Instruct-v0.1',
      preset: 'dynamo-wide-ep',
      engine: 'vllm',
      quantization: 'bf16',
      gpuSku: 'NVIDIA-A100-SXM4-80GB',
      roles: {
        worker: {
          replicas: 1,
          tensorParallelSize: 2,
          dataParallelSize: 2,
          expertParallelSize: 4,
          dpAttention: true,
          wideEpBackend: 'deepep',
          wideEpNumSlots: 16,
        },
      },
    },
  });
  expect(advisoryRes.status()).toBe(200);
  const advisoryBody = (await advisoryRes.json()) as { valid: boolean; warnings?: string[] };
  expect(advisoryBody.valid).toBe(true);
  expect(advisoryBody.warnings && advisoryBody.warnings.length).toBeGreaterThan(0);

  // 7. Generate frozen deployment plan and verify Wide-EP + read-only cache hardening manifest.
  await page.getByRole('button', { name: 'Generate Deployment Plan' }).click();
  await expect(page.getByText('Frozen Deployment Plan', { exact: true })).toBeVisible();
  await expect(page.getByText(/^pln-/).first()).toBeVisible();
  await expect(page.getByText(/^sha256:/).first()).toBeVisible();
  await expect(page.getByText('Fits Now', { exact: true })).toBeVisible();

  const manifestPre = page.locator('main pre');
  await expect(manifestPre).toContainText('"gpuvortex.ai/preset": "dynamo-wide-ep"');
  await expect(manifestPre).toContainText('"--enable-expert-parallel"');
  await expect(manifestPre).toContainText('"--data-parallel-size"');
  await expect(manifestPre).toContainText('"--enable-dp-attention"');
  await expect(manifestPre).toContainText('"DYN_EXPERT_PARALLEL_SIZE"');
  await expect(manifestPre).toContainText('"HF_HOME"');
  await expect(manifestPre).toContainText('"HF_HUB_CACHE"');
  await expect(manifestPre).toContainText('"HF_HUB_OFFLINE"');
  await expect(manifestPre).toContainText('"TRANSFORMERS_OFFLINE"');
  await expect(manifestPre).toContainText('"HF_MODULES_CACHE"');
  await expect(manifestPre).toContainText('"hf-modules-scratch"');

  // 8. Deploy using frozen plan and verify active deployment summary.
  await page.getByRole('button', { name: 'Deploy Dynamo Graph' }).click();
  await expect(page.getByText('mixtral-wide-ep', { exact: true })).toBeVisible();
  await expect(page.getByText('dynamo-wide-ep', { exact: true })).toBeVisible();
  await expect(page.getByText(/^Plan: pln-/)).toBeVisible();

  // 9. Clean teardown.
  await page.getByRole('button', { name: 'Delete deployment mixtral-wide-ep' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();
  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.getByRole('button', { name: 'Delete volume wideep-cache-vol' }).click();
  await expect(page.getByText('No storage volumes yet')).toBeVisible();
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster wideep-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

test('cluster registration wizard basic/advanced mode switching, auto-probe, PVC adoption, and auto-scan', async ({
  page,
}) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // 1. Open Clusters and verify Basic (Quick Setup) mode and stepper are active by default.
  await page.getByRole('button', { name: 'Clusters' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();
  await expect(page.getByTestId('wizard-mode-basic')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByTestId('wizard-stepper')).toBeVisible();

  // 2. Enter cluster details and assert auto-triggered stateless POST /api/v1/clusters/probe.
  const [probeRes] = await Promise.all([
    page.waitForResponse(
      (res) => res.url().endsWith('/api/v1/clusters/probe') && res.request().method() === 'POST',
    ),
    (async () => {
      await page.locator('#cluster-name').fill('wizard-h100');
      await page.locator('#cluster-desc').fill('Basic-to-Advanced E2E cluster');
    })(),
  ]);
  expect(probeRes.status()).toBe(200);

  const probePanel = page.getByTestId('wizard-probe-results');
  await expect(probePanel).toBeVisible();
  await expect(probePanel.getByText('v1.31.0-stub', { exact: true })).toBeVisible();
  await expect(probePanel.getByText('Verified', { exact: true }).first()).toBeVisible();
  await expect(probePanel.getByText('8/8 allocatable · 8x nvidia (2 nodes)')).toBeVisible();
  await expect(probePanel.getByText(/Dynamo v0\.3\.2 · dynamo-system/)).toBeVisible();

  const hfTokenBadge = probePanel.getByTestId('probe-hf-token-status');
  await expect(hfTokenBadge.getByText('gpuvortex-hf-token', { exact: true })).toBeVisible();
  await expect(hfTokenBadge.getByText('Present', { exact: true })).toBeVisible();
  await expect(probePanel).not.toContainText('hf_');

  await expect(probePanel.getByText('monitoring/prometheus-operated', { exact: true })).toBeVisible();
  await expect(probePanel.getByText('gpu-operator/nvidia-dcgm-exporter', { exact: true })).toBeVisible();
  await expect(probePanel.getByText('monitoring/grafana', { exact: true })).toBeVisible();

  const pvcCheckbox = probePanel.locator('#adopt-pvc-gpuvortex-model-cache');
  await expect(pvcCheckbox).toBeVisible();
  await expect(pvcCheckbox).not.toBeChecked();
  await expect(probePanel.getByText('500Gi · standard-rwx · ReadWriteMany')).toBeVisible();
  await expect(probePanel.locator('#cluster-scan-adopted')).toBeDisabled();

  // 3. Switch Basic -> Advanced, enter non-default override, confirm preservation across Basic <-> Advanced.
  await page.getByTestId('wizard-mode-advanced').click();
  await expect(page.getByTestId('wizard-advanced-overrides')).toBeVisible();
  await expect(page.locator('#cluster-name')).toHaveValue('wizard-h100');
  await expect(page.locator('#cluster-desc')).toHaveValue('Basic-to-Advanced E2E cluster');

  await page.locator('#cluster-prometheus-url').fill('http://127.0.0.1:1');
  await page.getByTestId('wizard-mode-basic').click();
  const confirmBanner = page.getByTestId('wizard-mode-switch-confirm');
  await expect(confirmBanner).toBeVisible();
  await expect(confirmBanner).toContainText('Prometheus URL');
  await expect(confirmBanner).toContainText('http://127.0.0.1:1');

  const [overrideProbeRes] = await Promise.all([
    page.waitForResponse(
      (res) => res.url().endsWith('/api/v1/clusters/probe') && res.request().method() === 'POST',
    ),
    confirmBanner.getByRole('button', { name: 'Switch to Basic (Preserve Values)' }).click(),
  ]);
  expect(overrideProbeRes.status()).toBe(200);
  expect(overrideProbeRes.request().postDataJSON()).toMatchObject({
    prometheusUrl: 'http://127.0.0.1:1',
  });
  await expect(page.getByTestId('wizard-mode-basic')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('#cluster-name')).toHaveValue('wizard-h100');
  await expect(page.locator('#cluster-desc')).toHaveValue('Basic-to-Advanced E2E cluster');
  await expect(page.getByTestId('wizard-preserved-advanced-note')).toContainText('http://127.0.0.1:1');

  await page.getByTestId('wizard-mode-advanced').click();
  await expect(page.locator('#cluster-prometheus-url')).toHaveValue('http://127.0.0.1:1');
  await page.locator('#cluster-prometheus-url').fill('');

  const [restoredProbeRes] = await Promise.all([
    page.waitForResponse(
      (res) => res.url().endsWith('/api/v1/clusters/probe') && res.request().method() === 'POST',
    ),
    page.getByTestId('wizard-mode-basic').click(),
  ]);
  expect(restoredProbeRes.status()).toBe(200);
  await expect(page.getByTestId('wizard-mode-switch-confirm')).toHaveCount(0);
  await expect(page.getByTestId('wizard-preserved-advanced-note')).toHaveCount(0);

  // 4. Select reusable PVC (auto-scan defaults ON), review summary, and register cluster.
  await page.locator('#adopt-pvc-gpuvortex-model-cache').check();
  await expect(page.locator('#cluster-scan-adopted')).toBeEnabled();
  await expect(page.locator('#cluster-scan-adopted')).toBeChecked();

  await page.getByTestId('wizard-step-review-btn').click();
  const review = page.getByTestId('wizard-review-summary');
  await expect(review).toBeVisible();
  await expect(review).toContainText('wizard-h100');
  await expect(review).toContainText('gpuvortex-model-cache');
  await expect(review).toContainText('Auto-scan enabled');

  const [createRes] = await Promise.all([
    page.waitForResponse(
      (res) => res.url().endsWith('/api/v1/clusters') && res.request().method() === 'POST',
    ),
    page.getByTestId('wizard-register-btn').click(),
  ]);
  expect(createRes.status()).toBe(201);
  await expect(page.getByTestId('wizard-register-result')).toContainText('gpuvortex-model-cache');
  await expect(page.getByText('wizard-h100', { exact: true })).toBeVisible();

  // 5. Verify adopted volume and post-registration scan timestamp under Storage & Cache.
  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  const volumesPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Storage Volumes' }) });
  await expect(volumesPanel.getByText('gpuvortex-model-cache', { exact: true })).toBeVisible();
  await expect(volumesPanel.getByText('gpuvortex-storage', { exact: true })).toBeVisible();
  await expect(volumesPanel.getByText('pvc', { exact: true })).toBeVisible();
  await expect(volumesPanel.getByText(/500Gi.*Last scan: \d{4}-\d{2}-\d{2}/)).toBeVisible();

  // 6. Clean teardown.
  await volumesPanel.getByRole('button', { name: 'Delete volume gpuvortex-model-cache' }).click();
  await expect(volumesPanel.getByText('No storage volumes yet')).toBeVisible();
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster wizard-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

test('model catalog browse, filters drawer, custom model CRUD validation, capacity lookup, and cross-view handoffs', async ({
  page,
}) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);
  // 1. Open Model Catalog and verify built-in cards render with inline SVG logos (zero external img URLs).
  await page.getByRole('button', { name: 'Model Catalog' }).click();
  await expect(page.getByRole('heading', { name: 'Model Catalog' })).toBeVisible();
  const qwenCard = page.locator('[data-repo-id="Qwen/Qwen3-8B"]');
  const r1Card = page.locator('[data-repo-id="deepseek-ai/DeepSeek-R1"]');
  await expect(qwenCard).toBeVisible();
  await expect(r1Card).toBeVisible();
  await expect(qwenCard.getByText('Built-in', { exact: true })).toBeVisible();
  await expect(qwenCard.locator('svg').first()).toBeVisible();
  expect(await page.locator('[data-testid^="catalog-card-"] img').count()).toBe(0);

  // 2. Filter via top search input.
  await page.locator('#catalog-search').fill('DeepSeek-R1');
  await expect(r1Card).toBeVisible();
  await expect(qwenCard).toHaveCount(0);
  await page.locator('#catalog-search').fill('');
  await expect(qwenCard).toBeVisible();

  // 3. Open All Filters drawer, verify live counts, filter by publisher + image modality, adjust DualRangeSlider, and reset.
  await page.getByTestId('catalog-all-filters-btn').click();
  const drawer = page.getByRole('dialog', { name: 'All Catalog Filters' });
  await expect(drawer).toBeVisible();
  await drawer.getByRole('button', { name: /Mistral AI/ }).click();
  await drawer.getByTestId('filter-input-image').click();
  await expect(drawer.getByText('Showing 1 of')).toBeVisible();
  await drawer.getByRole('button', { name: /Done \(1\)/ }).click();
  await expect(drawer).toHaveCount(0);
  await expect(page.locator('[data-repo-id="mistralai/Mistral-Small-3.1-24B-Instruct-2503"]')).toBeVisible();
  await expect(qwenCard).toHaveCount(0);

  await page.getByTestId('catalog-all-filters-btn').click();
  const drawer2 = page.getByRole('dialog', { name: 'All Catalog Filters' });
  await drawer2.getByRole('button', { name: 'Reset All Filters' }).click();
  await drawer2.locator('#catalog-filter-params-min').fill('100');
  await expect(drawer2.getByTestId('catalog-filter-params-range-label')).toContainText('100B');
  await drawer2.getByRole('button', { name: 'Reset All Filters' }).click();
  await drawer2.getByRole('button', { name: /Done \(/ }).click();
  await expect(qwenCard).toBeVisible();

  // 4. Open Add Custom Model modal and verify inline rejection of maxOutputTokens > contextLength.
  await page.getByTestId('catalog-add-custom-btn').click();
  const modal = page.getByRole('dialog', { name: 'Add Custom Model' });
  await expect(modal).toBeVisible();
  await modal.locator('#custom-model-name').fill('Acme Custom 24B');
  await modal.locator('#custom-model-repo-id').fill('acme/custom-titan');
  await modal.locator('#custom-model-publisher').fill('Acme AI');
  await modal.locator('#custom-model-task').fill('Text Generation');
  await modal.locator('#custom-model-dtype').selectOption('bf16');
  await modal.locator('#custom-model-parameters-b').fill('24');
  await modal.locator('#custom-model-weight-gib').fill('48');
  await modal.locator('#custom-model-context-length').fill('8192');
  await modal.locator('#custom-model-max-output-tokens').fill('16384');
  await modal.locator('#custom-model-default-engine').selectOption('sglang');
  await modal.locator('#custom-model-default-preset').selectOption('dynamo-disagg');
  await modal.getByRole('button', { name: 'Create Model' }).click();
  await expect(modal.getByRole('alert')).toContainText('Max output tokens cannot exceed context length.');

  // 5. Fix maxOutputTokens and create the custom entry (POST 201).
  await modal.locator('#custom-model-context-length').fill('32768');
  await modal.locator('#custom-model-max-output-tokens').fill('4096');
  const [createRes] = await Promise.all([
    page.waitForResponse(
      (res) => res.url().endsWith('/api/v1/catalog/models') && res.request().method() === 'POST',
    ),
    modal.getByRole('button', { name: 'Create Model' }).click(),
  ]);
  expect(createRes.status()).toBe(201);
  await expect(modal).toHaveCount(0);

  const customCard = page.locator('[data-repo-id="acme/custom-titan"]');
  await expect(customCard).toBeVisible();
  await expect(customCard.getByText('Custom', { exact: true })).toBeVisible();
  await expect(customCard.getByText('Acme Custom 24B', { exact: true })).toBeVisible();

  // Verify backend validation (400), duplicate repoId (409), and capacity estimate lookup via page.request.
  const token = await page.evaluate(() => localStorage.getItem('gpuvortex_admin_token') || '');
  const capRes = await page.request.post('/api/v1/capacity/estimate', {
    headers: { Authorization: `Bearer ${token}` },
    data: { model: 'acme/custom-titan', quantization: 'bf16', gpuMemoryGiB: 80 },
  });
  expect(capRes.status()).toBe(200);
  expect(((await capRes.json()) as { inferredParamsBillions: number }).inferredParamsBillions).toBe(24);

  const badOutRes = await page.request.post('/api/v1/catalog/models', {
    headers: { Authorization: `Bearer ${token}` },
    data: {
      name: 'Invalid Out',
      repoId: 'acme/invalid-out',
      contextLength: 4096,
      maxOutputTokens: 8192,
      parametersB: 8,
      inputTypes: ['text'],
      outputTypes: ['text'],
    },
  });
  expect(badOutRes.status()).toBe(400);

  const dupRes = await page.request.post('/api/v1/catalog/models', {
    headers: { Authorization: `Bearer ${token}` },
    data: {
      name: 'Dup Titan',
      repoId: 'acme/custom-titan',
      contextLength: 8192,
      maxOutputTokens: 2048,
      parametersB: 24,
      inputTypes: ['text'],
      outputTypes: ['text'],
    },
  });
  expect(dupRes.status()).toBe(409);

  // 6. Edit the custom model (PUT 200) and verify updated card values.
  await customCard.getByRole('button', { name: 'Edit custom model Acme Custom 24B' }).click();
  const editModal = page.getByRole('dialog', { name: 'Edit Custom Model' });
  await expect(editModal).toBeVisible();
  await editModal.locator('#custom-model-name').fill('Acme Custom 30B');
  await editModal.locator('#custom-model-parameters-b').fill('30');
  const [updateRes] = await Promise.all([
    page.waitForResponse(
      (res) => res.url().includes('/api/v1/catalog/models/') && res.request().method() === 'PUT',
    ),
    editModal.getByRole('button', { name: 'Save Changes' }).click(),
  ]);
  expect(updateRes.status()).toBe(200);
  await expect(editModal).toHaveCount(0);
  await expect(customCard.getByText('Acme Custom 30B', { exact: true })).toBeVisible();
  await expect(customCard.getByText('30B', { exact: true })).toBeVisible();

  // 7. Quick action: Estimate -> prefilled Estimator + Browse Catalog picker swap.
  await customCard.getByRole('button', { name: 'Estimate' }).click();
  await expect(page.getByRole('heading', { name: 'AISimulate Estimator & Topology Advisor' })).toBeVisible();
  await expect(page.locator('#est-support-model')).toHaveValue('acme/custom-titan');
  await page.getByRole('button', { name: 'Browse Catalog' }).click();
  const estPicker = page.getByRole('dialog', { name: 'Browse Model Catalog' });
  await expect(estPicker).toBeVisible();
  await estPicker.getByTestId('picker-select-Qwen/Qwen3-14B').click();
  await expect(estPicker).toHaveCount(0);
  await expect(page.locator('#est-support-model')).toHaveValue('Qwen/Qwen3-14B');

  // 8. Quick action: Deploy -> prefilled Dynamo Deployments + Browse Catalog picker open/close.
  await page.getByRole('button', { name: 'Model Catalog' }).click();
  await customCard.getByRole('button', { name: 'Deploy' }).click();
  await expect(page.getByRole('heading', { name: 'NVIDIA Dynamo Deployments' })).toBeVisible();
  await expect(page.locator('#dep-model')).toHaveValue('acme/custom-titan');
  await expect(page.locator('#dep-engine')).toHaveValue('sglang');
  await expect(page.locator('#dep-preset')).toHaveValue('dynamo-disagg');
  await page.getByRole('button', { name: 'Browse Catalog' }).click();
  const depPicker = page.getByRole('dialog', { name: 'Browse Model Catalog' });
  await expect(depPicker).toBeVisible();
  await depPicker.getByRole('button', { name: 'Close model picker' }).click();
  await expect(depPicker).toHaveCount(0);

  // 9. Quick action: Pre-warm Cache -> prefilled Storage & Cache repoId.
  await page.getByRole('button', { name: 'Model Catalog' }).click();
  await customCard.getByRole('button', { name: 'Pre-warm Cache' }).click();
  await expect(page.getByRole('heading', { name: 'Storage & Model Cache' })).toBeVisible();
  await expect(page.locator('#cache-repo')).toHaveValue('acme/custom-titan');

  // 10. Clean up custom entry.
  await page.getByRole('button', { name: 'Model Catalog' }).click();
  await customCard.getByRole('button', { name: 'Delete custom model Acme Custom 30B' }).click();
  await expect(customCard).toHaveCount(0);

  assertCleanRuntime(tracker);
});

test('joint candidate cards, parent-child KV optimization grouping, estimateOrigin protection, and saved plans reload', async ({
  page,
}) => {
  const tracker = attachRuntimeTracker(page);

  await signIn(page);

  // 1. Register a cluster (8 healthy GPUs) and create a storage volume.
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.locator('#cluster-name').fill('plan-ui-h100');
  await page.getByRole('button', { name: 'Register Cluster' }).click();
  await expect(page.getByText('plan-ui-h100', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.locator('#vol-name').fill('plan-cache-vol');
  await page.getByRole('button', { name: 'Create Volume' }).click();
  const volumesPanel = page
    .locator('main div.rounded-lg.border.bg-theme-card')
    .filter({ has: page.getByRole('heading', { name: 'Storage Volumes' }) });
  await expect(volumesPanel.getByText('plan-cache-vol', { exact: true })).toBeVisible();

  // 2. Open Estimator -> Topology Recommend and verify canonical synthetic defaults & capped GPU placeholder.
  await page.getByRole('button', { name: 'Estimator' }).click();
  await page.getByRole('tab', { name: 'Topology Recommend' }).click();

  await expect(page.locator('#est-rec-input-tokens')).toHaveValue('1024');
  await expect(page.locator('#est-rec-output-tokens')).toHaveValue('128');
  await expect(page.locator('#est-rec-cached-prefix')).toHaveValue('0');
  await expect(page.locator('#est-rec-concurrency')).toHaveValue('10');
  await expect(page.getByTestId('est-rec-synthetic-defaults-notice')).toContainText(
    'Synthetic defaults — not measured traffic',
  );

  await page.locator('#est-rec-cluster').selectOption({ label: 'plan-ui-h100' });
  await expect(page.locator('#est-rec-max-gpus')).toHaveAttribute('placeholder', '8');
  await expect(page.locator('#est-rec-joint-search')).toBeChecked();

  await page.getByRole('button', { name: 'Recommend Topologies' }).click();
  const recResult = page.getByTestId('estimate-recommend-result');
  await expect(recResult).toBeVisible();
  await expect(recResult.getByTestId('synthetic-defaults-notice')).toContainText(
    'Synthetic defaults — not measured traffic',
  );
  await expect(recResult.getByTestId('candidate-card-1')).toBeVisible();
  await expect(recResult.getByTestId('candidate-card-2')).toBeVisible();
  await expect(recResult.getByTestId('candidate-score-1')).toHaveText(/^Score \d+\.\d$/);
  await expect(recResult.getByTestId('candidate-selection-reason-1')).toBeVisible();
  await expect(recResult.getByTestId('candidate-alternative-reason-2')).toBeVisible();

  // Verify parent-child KV grouping on a dynamo-disagg card and single-parent count badge.
  const disaggCard = recResult
    .locator('[data-testid^="candidate-card-"][data-preset="dynamo-disagg"]')
    .first();
  await expect(disaggCard).toBeVisible();
  await expect(
    disaggCard.locator('tr[data-optimization-id="disaggregated_prefill_decode"][data-optimization-level="parent"]'),
  ).toContainText('P/D Disaggregation (dynamo-disagg)');
  await expect(
    disaggCard.locator(
      'tr[data-optimization-id="nixl_kv_transport"][data-parent-id="disaggregated_prefill_decode"][data-optimization-level="child"]',
    ),
  ).toContainText('NIXL KV Transport');

  const disaggBadge = disaggCard.locator('[data-testid$="-opt-count-badge"]');
  const disaggEnabledParents = Number(await disaggBadge.getAttribute('data-enabled-parent-count'));
  const disaggParentRows = await disaggCard
    .locator('tr[data-optimization-level="parent"][data-optimization-state="enabled"]')
    .count();
  const disaggAllEnabledRows = await disaggCard
    .locator('tr[data-optimization-state="enabled"]')
    .count();
  expect(disaggEnabledParents).toBe(disaggParentRows);
  expect(disaggEnabledParents).toBeLessThan(disaggAllEnabledRows);

  // Verify parent-child KV grouping on a CPU KV Cache Offload candidate card.
  const offloadCard = recResult
    .locator('[data-testid^="candidate-card-"]')
    .filter({ has: page.locator('tr[data-optimization-id="cpu_kv_offload"]') })
    .first();
  await expect(offloadCard).toBeVisible();
  await expect(
    offloadCard.locator('tr[data-optimization-id="cpu_kv_offload"][data-optimization-level="parent"]'),
  ).toContainText('CPU KV Cache Offload');
  await expect(
    offloadCard.locator(
      'tr[data-optimization-id="cpu_kv_offload_connector"][data-parent-id="cpu_kv_offload"][data-optimization-level="child"]',
    ),
  ).toContainText('CPU KV Offload Connector');

  const offloadBadge = offloadCard.locator('[data-testid$="-opt-count-badge"]');
  const offloadEnabledParents = Number(await offloadBadge.getAttribute('data-enabled-parent-count'));
  const offloadParentRows = await offloadCard
    .locator('tr[data-optimization-level="parent"][data-optimization-state="enabled"]')
    .count();
  const offloadAllEnabledRows = await offloadCard
    .locator('tr[data-optimization-state="enabled"]')
    .count();
  expect(offloadEnabledParents).toBe(offloadParentRows);
  expect(offloadEnabledParents).toBeLessThan(offloadAllEnabledRows);

  // 3. Select a dynamo-agg candidate via radio button and carry it + workload into DeploymentsView.
  const aggCard = recResult
    .locator('[data-testid^="candidate-card-"][data-preset="dynamo-agg"]')
    .first();
  await expect(aggCard).toBeVisible();
  await aggCard.locator('input[type="radio"]').check();
  await expect(aggCard).toHaveAttribute('data-selected', 'true');
  await recResult.getByTestId('apply-selected-candidate-btn').click();

  await expect(page.getByRole('heading', { name: 'NVIDIA Dynamo Deployments' })).toBeVisible();
  await expect(page.getByTestId('deploy-estimate-origin-card')).toBeVisible();
  await expect(page.getByTestId('deploy-inherited-workload')).toContainText('1024 in / 128 out');
  await expect(page.getByTestId('deploy-inherited-workload')).toContainText('C=10');

  // 4. Customize non-topology fields and switch topology dynamo-agg -> dynamo-disagg.
  await page.locator('#dep-name').fill('origin-guard-demo');
  await page.locator('#dep-volume').selectOption({ label: 'plan-cache-vol (200Gi · local-disk)' });
  await page.locator('#dep-tp').fill('2');
  await page.locator('#dep-preset').selectOption('dynamo-disagg');

  await expect(page.locator('#dep-name')).toHaveValue('origin-guard-demo');
  const selectedVolumeText = await page.locator('#dep-volume option:checked').innerText();
  expect(selectedVolumeText).toContain('plan-cache-vol');
  await expect(page.locator('#dep-prefill-tp')).toHaveValue('2');
  await expect(page.locator('#dep-decode-tp')).toHaveValue('2');
  await page.locator('#dep-prefill-replicas').fill('1');
  await page.locator('#dep-decode-replicas').fill('2');

  const staleOrigin = page.getByTestId('deploy-estimate-origin-stale');
  await expect(staleOrigin).toBeVisible();
  await expect(staleOrigin).toContainText('Stale — Re-estimate Required');
  await expect(staleOrigin).toContainText('preset dynamo-agg → dynamo-disagg');

  // Jump back to Estimator via Re-estimate and confirm bidirectional handoff.
  await page.getByTestId('deploy-reestimate-btn').click();
  await expect(page.getByTestId('estimate-reestimate-banner')).toBeVisible();
  await expect(page.locator('#est-replay-preset')).toHaveValue('dynamo-disagg');
  await expect(page.locator('#est-replay-input-tokens')).toHaveValue('1024');
  await expect(page.locator('#est-replay-output-tokens')).toHaveValue('128');
  await expect(page.locator('#est-replay-concurrency')).toHaveValue('10');
  await expect(page.locator('#est-replay-prefill-tp')).toHaveValue('2');
  await expect(page.locator('#est-replay-decode-tp')).toHaveValue('2');

  await page.getByRole('button', { name: 'Run Fixed Replay' }).click();
  const replayResult = page.getByTestId('estimate-replay-result');
  await expect(replayResult).toBeVisible();
  await replayResult.getByRole('button', { name: 'Apply to Dynamo Deploy' }).click();

  // 5. Generate a saved plan, reload the page, restore it, deploy it, and verify projected terminal states.
  await expect(page.getByTestId('deploy-estimate-origin-card')).toBeVisible();
  await page.locator('#dep-name').fill('saved-plan-demo');
  await page.locator('#dep-volume').selectOption({ label: 'plan-cache-vol (200Gi · local-disk)' });
  await page.getByRole('button', { name: 'Generate Deployment Plan' }).click();
  await expect(page.getByText('Frozen Deployment Plan', { exact: true })).toBeVisible();
  const planIdText = (await page.getByText(/^pln-[a-f0-9]+$/).first().innerText()).trim();
  expect(planIdText).toMatch(/^pln-[a-f0-9]+$/);

  const savedPlansPanel = page.getByTestId('saved-plans-panel');
  await expect(savedPlansPanel.getByTestId(`saved-plan-row-${planIdText}`)).toBeVisible();
  await expect(savedPlansPanel.getByTestId(`saved-plan-status-${planIdText}`)).toHaveText('Planned');

  // Reload and confirm saved plan persistence.
  await page.reload();
  await page.getByRole('button', { name: 'Dynamo Deployments' }).click();
  const savedPlansAfterReload = page.getByTestId('saved-plans-panel');
  await expect(savedPlansAfterReload.getByTestId(`saved-plan-row-${planIdText}`)).toBeVisible();
  await expect(savedPlansAfterReload.getByTestId(`saved-plan-status-${planIdText}`)).toHaveText('Planned');

  // Restore saved plan into the workbench and deploy it.
  await savedPlansAfterReload.getByRole('button', { name: `Restore plan ${planIdText}` }).click();
  await expect(page.locator('#dep-name')).toHaveValue('saved-plan-demo');
  await expect(page.locator('#dep-preset')).toHaveValue('dynamo-disagg');
  await expect(page.getByText('Frozen Deployment Plan', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: 'Deploy Dynamo Graph' }).click();
  await expect(page.getByText('saved-plan-demo', { exact: true })).toBeVisible();
  await expect(savedPlansAfterReload.getByTestId(`saved-plan-status-${planIdText}`)).toHaveText('Succeeded');

  // Delete deployment and confirm projected terminal state updates to Deleted.
  await page.getByRole('button', { name: 'Delete deployment saved-plan-demo' }).click();
  await expect(page.getByText('No deployments running yet')).toBeVisible();
  await expect(savedPlansAfterReload.getByTestId(`saved-plan-status-${planIdText}`)).toHaveText('Deleted');

  // 6. Clean teardown.
  await page.getByRole('button', { name: 'Storage & Cache' }).click();
  await page.getByRole('button', { name: 'Delete volume plan-cache-vol' }).click();
  await expect(volumesPanel.getByText('No storage volumes yet')).toBeVisible();
  await page.getByRole('button', { name: 'Clusters' }).click();
  await page.getByRole('button', { name: 'Delete cluster plan-ui-h100' }).click();
  await expect(page.getByText('No clusters registered yet')).toBeVisible();

  assertCleanRuntime(tracker);
});

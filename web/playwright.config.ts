// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { existsSync } from 'node:fs';
import { defineConfig, devices } from '@playwright/test';

const E2E_PORT = 18099;
const BASE_URL = process.env.E2E_BASE_URL || `http://127.0.0.1:${E2E_PORT}`;
const ADMIN_PASSWORD = process.env.E2E_ADMIN_PASSWORD || 'e2e-admin-pass';
const SYSTEM_CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const USE_SYSTEM_CHROME = !process.env.PLAYWRIGHT_EXECUTABLE_PATH && existsSync(SYSTEM_CHROME);

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  timeout: 30_000,
  expect: {
    timeout: 5_000,
  },
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: BASE_URL,
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        ...(USE_SYSTEM_CHROME ? { channel: 'chrome' } : {}),
        ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH
          ? { launchOptions: { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } }
          : {}),
      },
    },
  ],
  ...(process.env.E2E_BASE_URL
    ? {}
    : {
        webServer: {
          command: './bin/gpuvortex',
          cwd: '..',
          url: `http://127.0.0.1:${E2E_PORT}/api/v1/health`,
          reuseExistingServer: false,
          timeout: 15_000,
          env: {
            ...process.env,
            GPUVORTEX_ADDR: `127.0.0.1:${E2E_PORT}`,
            GPUVORTEX_ADMIN_USERNAME: 'admin',
            GPUVORTEX_ADMIN_PASSWORD: ADMIN_PASSWORD,
            GPUVORTEX_STATIC_DIR: 'web/dist',
          },
        },
      }),
});

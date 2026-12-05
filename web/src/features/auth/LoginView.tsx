// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useState, type FormEvent } from 'react';
import { KeyRound, Moon, Sun, User } from 'lucide-react';
import { api, setToken } from '../../api/client';
import type { ThemeMode } from '../../components/AdminShell';
import { Button, FieldLabel, FormError, TextInput, VortexMark } from '../../ui';

interface LoginViewProps {
  onSuccess: (username: string) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

export function LoginView({ onSuccess, theme, onToggleTheme }: LoginViewProps) {
  const [username, setUsername] = useState('admin');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setError('');
    setBusy(true);
    try {
      const res = await api.login(username.trim(), password);
      setToken(res.token);
      onSuccess(res.username);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="relative min-h-screen flex items-center justify-center bg-theme-bg p-6 text-theme-text">
      <Button
        variant="ghost"
        size="icon"
        onClick={onToggleTheme}
        aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        title={theme === 'dark' ? 'Light mode' : 'Dark mode'}
        className="absolute right-4 top-4"
      >
        {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
      </Button>

      <div className="w-full max-w-sm rounded-lg border border-theme-border bg-theme-card p-6 sm:p-8">
        <div className="mb-8 flex flex-col items-center text-center gap-2">
          <div className="flex items-center gap-2.5">
            <VortexMark size={36} />
            <span className="select-none text-[28px] leading-none font-bold tracking-tight text-theme-text">
              GPUVortex
            </span>
          </div>
          <p className="text-xs text-theme-muted">NVIDIA Dynamo Control Plane</p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <FieldLabel htmlFor="login-username">Admin Username</FieldLabel>
            <TextInput
              id="login-username"
              icon={User}
              autoComplete="username"
              autoFocus
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="admin"
              required
            />
          </div>

          <div>
            <FieldLabel htmlFor="login-password">Password</FieldLabel>
            <TextInput
              id="login-password"
              icon={KeyRound}
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter admin password"
              required
            />
          </div>

          <FormError message={error} />

          <Button type="submit" variant="primary" size="md" isLoading={busy} className="w-full mt-2">
            {busy ? 'Signing in...' : 'Sign in as Admin'}
          </Button>
        </form>
      </div>
    </div>
  );
}

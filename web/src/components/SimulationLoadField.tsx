// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { TextInput } from '../ui';
import {
  SIMULATION_WORKLOAD_DEFAULTS,
  validateSimulationLoadValue,
  type SimulationLoadMode,
} from '../lib/simulationWorkloadDefaults';

export interface SimulationLoadFieldProps {
  idPrefix: string;
  loadMode: SimulationLoadMode;
  targetConcurrency: string;
  targetRequestRate: string;
  onChange: (next: {
    loadMode: SimulationLoadMode;
    targetConcurrency: string;
    targetRequestRate: string;
  }) => void;
  disabled?: boolean;
  error?: string | null;
}

export function SimulationLoadField({
  idPrefix,
  loadMode,
  targetConcurrency,
  targetRequestRate,
  onChange,
  disabled = false,
  error,
}: SimulationLoadFieldProps) {
  const activeValue = loadMode === 'concurrency' ? targetConcurrency : targetRequestRate;
  const validationError = error ?? validateSimulationLoadValue(loadMode, activeValue);

  function switchMode(nextMode: SimulationLoadMode) {
    if (nextMode === loadMode) return;
    if (nextMode === 'concurrency') {
      onChange({
        loadMode: 'concurrency',
        targetConcurrency:
          targetConcurrency.trim() !== ''
            ? targetConcurrency
            : String(SIMULATION_WORKLOAD_DEFAULTS.targetConcurrency),
        targetRequestRate: '',
      });
      return;
    }
    onChange({
      loadMode: 'rate',
      targetConcurrency: '',
      targetRequestRate:
        targetRequestRate.trim() !== ''
          ? targetRequestRate
          : String(SIMULATION_WORKLOAD_DEFAULTS.defaultRequestRate),
    });
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-4 text-xs font-semibold text-theme-text">
        <label htmlFor={`${idPrefix}-load-concurrency`} className="flex items-center gap-1.5 cursor-pointer">
          <input
            id={`${idPrefix}-load-concurrency`}
            type="radio"
            name={`${idPrefix}-load-mode`}
            checked={loadMode === 'concurrency'}
            disabled={disabled}
            onChange={() => switchMode('concurrency')}
            className="accent-[var(--brand-accent)]"
          />
          <span>Target Concurrency</span>
        </label>
        <label htmlFor={`${idPrefix}-load-rate`} className="flex items-center gap-1.5 cursor-pointer">
          <input
            id={`${idPrefix}-load-rate`}
            type="radio"
            name={`${idPrefix}-load-mode`}
            checked={loadMode === 'rate'}
            disabled={disabled}
            onChange={() => switchMode('rate')}
            className="accent-[var(--brand-accent)]"
          />
          <span>Target Request Rate (QPS)</span>
        </label>
      </div>

      {loadMode === 'concurrency' ? (
        <TextInput
          id={`${idPrefix}-concurrency`}
          type="number"
          min={1}
          step={1}
          disabled={disabled}
          hasError={Boolean(validationError)}
          value={targetConcurrency}
          onChange={(e) =>
            onChange({
              loadMode: 'concurrency',
              targetConcurrency: e.target.value,
              targetRequestRate: '',
            })
          }
          aria-label="Target concurrency"
          aria-describedby={validationError ? `${idPrefix}-load-error` : undefined}
        />
      ) : (
        <TextInput
          id={`${idPrefix}-request-rate`}
          type="number"
          min={0.1}
          step="any"
          disabled={disabled}
          hasError={Boolean(validationError)}
          value={targetRequestRate}
          onChange={(e) =>
            onChange({
              loadMode: 'rate',
              targetConcurrency: '',
              targetRequestRate: e.target.value,
            })
          }
          aria-label="Target request rate"
          aria-describedby={validationError ? `${idPrefix}-load-error` : undefined}
        />
      )}

      {validationError && (
        <p
          id={`${idPrefix}-load-error`}
          role="alert"
          data-testid={`${idPrefix}-load-error`}
          className="text-xs font-medium text-danger"
        >
          {validationError}
        </p>
      )}
    </div>
  );
}

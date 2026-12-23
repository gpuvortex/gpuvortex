<!-- Copyright 2026 GPUVortex Authors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GPUVortex Signal UI

Signal is the GPUVortex control-plane design system. It defaults to a warm light canvas on first visit, honors an explicit saved theme (`gpuvortex-theme` in `localStorage`), and keeps semantic roles consistent across navigation, panels, forms, tables, and charts.

## Color Tokens

| Role | Light | Dark |
| --- | --- | --- |
| Canvas / surface (`--bg-primary` / `--bg-card`) | `#F7F7F2` / `#FFFFFF` | `#16151A` / `#201F25` |
| Primary / secondary text (`--text-primary` / `--text-muted`) | `#202022` / `#5E5F64` | `#F5F2F7` / `#B2AFBA` |
| Accent / selection tint (`--brand-accent` / `--brand-accent-bg`) | `#593582` / `#EDE4F8` | `#C8A8F1` / `#392A48` |
| Border / control outline (`--border-color` / `--control-outline`) | `#D7D6D1` / `#85838A` | `#45424D` / `#827D8B` |
| Focus ring (`--focus-color`) | `#66438D` | `#D4B5F3` |
| Ready (`--status-ready` / `--status-ready-bg`) | `#176448` / `#E3F2EA` | `#92D8B7` / `#1C382E` |
| Progressing (`--status-progress` / `--status-progress-bg`) | `#245A85` / `#E3EEF8` | `#A3CCF1` / `#233748` |
| Warning (`--status-warning` / `--status-warning-bg`) | `#855100` / `#FBEDD5` | `#E8C17F` / `#403320` |
| Danger (`--status-danger` / `--status-danger-bg`) | `#A12F3F` / `#F9E4E5` | `#FFABAE` / `#46282F` |

Preserve the canonical `gpuvortex.ai` teal vortex mark (`VortexMark`: `#1E8E8E` light / `#56C2C7` dark, `web/public/favicon.svg`, `docs/assets/logo-mark.svg`, `docs/assets/logo-light.svg`, `docs/assets/logo-dark.svg`) alongside the Signal accent palette.

## Typography, Layout, and Motion

- **Font stack**: `"Helvetica Neue", Helvetica, Arial, "PingFang SC", "Microsoft YaHei", sans-serif` for UI copy; system monospace for namespaces, IDs, manifests, endpoints, and mount paths; `tabular-nums` enabled globally for metrics.
- **Scale**: 28 px KPI metrics, 20 px panel titles, 14 px body/control text, 12 px labels/badges.
- **Geometry & Spacing**: 4 px spacing unit; `rounded-lg` (8 px) corners on panels, inputs, and buttons; `rounded` (4 px) corners on badges and status pills; minimum `52 px` row height for fleet register rows.
- **Accessibility & Motion**: Every `StatusBadge` pairs its semantic color with a distinct icon and explicit capitalized label so state is never conveyed by color alone. Transitions are kept to `120 ms` and disabled under `prefers-reduced-motion: reduce`.

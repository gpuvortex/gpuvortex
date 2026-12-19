#!/usr/bin/env python3
# Copyright 2026 GPUVortex Authors
# SPDX-License-Identifier: Apache-2.0
"""Standalone AISimulate native SDK bridge for GPUVortex.

Supports two execution modes using only the Python standard library at import time:
  - HTTP sidecar: `aisimulate-bridge serve --host 127.0.0.1 --port 8090`
  - Single-shot stdio: `aisimulate-bridge --stdio`
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import inspect
import json
import math
import os
import re
import sys
from typing import Any, BinaryIO, TextIO
from urllib.parse import urlparse

RUNTIME_PROFILE = "aisimulate-engine-replay-v1"
DEFAULT_DETERMINISM = "canonical_v1"
DEFAULT_GPU_SKU = "H100-80GB"
DEFAULT_ENGINE = "vllm"
DEFAULT_PRESET = "dynamo-agg"
DEFAULT_QUANTIZATION = "bf16"
DEFAULT_BLOCK_SIZE_TOKENS = 16
DEFAULT_MAX_CANDIDATES = 8
MAX_ALLOWED_CANDIDATES = 32
MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB
GIB_BYTES = 1024 * 1024 * 1024

VALID_PRESETS = ("dynamo-agg", "dynamo-kv-router", "dynamo-disagg")
VALID_ENGINES = ("vllm", "sglang", "trtllm")
VALID_QUANTIZATIONS = ("fp32", "bf16", "fp16", "fp8", "int8", "int4")
VALID_OBJECTIVES = ("find_configuration", "find_capacity")
VALID_STRATEGIES = ("pareto", "min_gpus")

_REDACTED = "[REDACTED]"
_REDACTED_HF_TOKEN = "[REDACTED_HF_TOKEN]"
_REDACTED_PRIVATE_KEY = "[REDACTED_PRIVATE_KEY]"

_PEM_FULL_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_PEM_TRUNCATED_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*", re.DOTALL)
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+:[^/\s@]+)@")
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(Authorization\s*:\s*)(?:(Bearer|Basic|Token)\s+)?([^\s\"',;}\]]+)"
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([^\s\"',;}\]]+)")
_CLOUD_PREFIX_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(hf_token|huggingface_hub_token|hugging_face_hub_token|"
    r"api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
    r"secret[_-]?key|client[_-]?secret|private[_-]?key|password|passwd|"
    r"token|secret)([\"']?\s*[:=]\s*)"
    r"(?:\"([^\"\r\n]*)\"|'([^'\r\n]*)'|([^\s\"',;}\]]+))"
)


class SDKUnavailableError(RuntimeError):
    """Raised when the native aisimulate SDK cannot be imported or resolved."""


class BridgeValidationError(ValueError):
    """Raised when a bridge request fails validation."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class SDKBundle:
    """Lazy-resolved references to native aisimulate==0.13.0 SDK symbols."""

    check_support: Callable[..., Any]
    get_model_config_from_model_path: Callable[..., Any]
    EngineReplayRunner: Any
    EngineReplayRunnerFactory: Any
    ReplaySpec: Any
    HostOffloadConfig: Any
    estimate_kv_bytes_per_token: Callable[..., Any]
    Sweeper: Any
    SmartSearchConfig: Any
    version: str = "0.13.0"


def sanitize_error(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Idempotently redact credentials and tokens from error strings."""
    if not text:
        return ""
    out = str(text)
    for secret in extra_secrets:
        if secret:
            out = out.replace(secret, _REDACTED)
    out = _PEM_FULL_RE.sub(_REDACTED_PRIVATE_KEY, out)
    out = _PEM_TRUNCATED_RE.sub(_REDACTED_PRIVATE_KEY, out)
    out = _HF_TOKEN_RE.sub(_REDACTED_HF_TOKEN, out)
    out = _URL_CREDS_RE.sub(rf"\1{_REDACTED}@", out)

    def _mask_auth(match: re.Match[str]) -> str:
        prefix, scheme, val = match.group(1), match.group(2), match.group(3)
        if val.startswith("[REDACTED"):
            return match.group(0)
        if scheme:
            return f"{prefix}{scheme} {_REDACTED}"
        return f"{prefix}{_REDACTED}"

    out = _AUTH_HEADER_RE.sub(_mask_auth, out)

    def _mask_bearer(match: re.Match[str]) -> str:
        prefix, val = match.group(1), match.group(2)
        if val.startswith("[REDACTED"):
            return match.group(0)
        return f"{prefix}{_REDACTED}"

    out = _BEARER_RE.sub(_mask_bearer, out)
    out = _CLOUD_PREFIX_RE.sub(_REDACTED, out)

    def _mask_kv(match: re.Match[str]) -> str:
        group_idx = 3 if match.group(3) is not None else (4 if match.group(4) is not None else 5)
        val = match.group(group_idx)
        if not val or val.startswith("[REDACTED"):
            return match.group(0)
        start, end = match.span(group_idx)
        origin = match.start(0)
        raw = match.group(0)
        return raw[: start - origin] + _REDACTED + raw[end - origin :]

    return _KV_SECRET_RE.sub(_mask_kv, out)


def _import_attr(module_names: tuple[str, ...], attr_name: str) -> Any:
    """Resolve an attribute by probing candidate module paths lazily."""
    last_exc: Exception | None = None
    for module_name in module_names:
        try:
            mod = importlib.import_module(module_name)
        except Exception as exc:
            last_exc = exc
            continue
        if hasattr(mod, attr_name):
            return getattr(mod, attr_name)
    detail = f": {last_exc}" if last_exc is not None else ""
    raise SDKUnavailableError(
        f"AISimulate SDK symbol {attr_name!r} not found in {module_names}{detail}"
    )


def load_sdk() -> SDKBundle:
    """Lazily import required native aisimulate==0.13.0 SDK modules and symbols."""
    try:
        aisimulate_mod = importlib.import_module("aisimulate")
    except Exception as exc:
        raise SDKUnavailableError(f"aisimulate SDK is unavailable: {exc}") from exc

    version = str(getattr(aisimulate_mod, "__version__", "0.13.0"))
    return SDKBundle(
        check_support=_import_attr(("aisimulate.sdk.common",), "check_support"),
        get_model_config_from_model_path=_import_attr(
            ("aisimulate.sdk.utils",),
            "get_model_config_from_model_path",
        ),
        EngineReplayRunner=_import_attr(
            ("aisimulate.replay", "aisimulate.runner", "aisimulate.sdk.replay", "aisimulate"),
            "EngineReplayRunner",
        ),
        EngineReplayRunnerFactory=_import_attr(
            ("aisimulate.replay", "aisimulate.runner", "aisimulate"),
            "EngineReplayRunnerFactory",
        ),
        ReplaySpec=_import_attr(
            ("aisimulate.replay", "aisimulate.runner", "aisimulate.sdk.replay", "aisimulate"),
            "ReplaySpec",
        ),
        HostOffloadConfig=_import_attr(
            (
                "aisimulate.replay",
                "aisimulate.config",
                "aisimulate.sdk.config",
                "aisimulate.capacity",
                "aisimulate",
            ),
            "HostOffloadConfig",
        ),
        estimate_kv_bytes_per_token=_import_attr(
            ("aisimulate.capacity",),
            "estimate_kv_bytes_per_token",
        ),
        Sweeper=_import_attr(("aisimulate.sweeper", "aisimulate"), "Sweeper"),
        SmartSearchConfig=_import_attr(
            ("aisimulate.sweeper", "aisimulate.config", "aisimulate"),
            "SmartSearchConfig",
        ),
        version=version,
    )


def _call_compatible(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> Any:
    """Invoke a callable passing only non-None kwargs accepted by its signature."""
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**filtered)

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**filtered)

    accepted = {
        k: v
        for k, v in filtered.items()
        if k in params and params[k].kind != inspect.Parameter.POSITIONAL_ONLY
    }
    return fn(**accepted)


def _invoke_with_optional_arg(fn: Callable[..., Any], arg: Any) -> Any:
    """Call a single-argument or zero-argument method cleanly."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(arg)

    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if positional or has_varargs:
        return fn(arg)
    return fn()


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first matching key or attribute from a mapping or object."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    raise BridgeValidationError("invalid_request", "request payload must be a JSON object")


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise BridgeValidationError("invalid_request", "expected string field")
    return value.strip()


def _as_finite_float(value: Any, field_name: str, status: int = 400, code: str = "invalid_request") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BridgeValidationError(code, f"{field_name} must be a finite number", status=status)
    parsed = float(value)
    if math.isnan(parsed) or math.isinf(parsed):
        raise BridgeValidationError(code, f"{field_name} must be a finite number", status=status)
    return parsed


def _as_non_negative_int(value: Any, field_name: str, code: str = "invalid_request") -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise BridgeValidationError(code, f"{field_name} must be an integer")
    if value < 0:
        raise BridgeValidationError(code, f"{field_name} must be >= 0")
    return value


def _role_gpus(role: Mapping[str, Any] | None) -> int:
    if not role:
        return 1
    tp = max(int(role.get("tensorParallelSize") or 1), 1)
    pp = max(int(role.get("pipelineParallelSize") or 1), 1)
    dp = max(int(role.get("dataParallelSize") or 1), 1)
    return tp * pp * dp


def _total_gpus_for_roles(roles: Mapping[str, Any]) -> int:
    prefill = roles.get("prefill")
    decode = roles.get("decode")
    if prefill or decode:
        total = 0
        if prefill:
            total += max(int(prefill.get("replicas") or 1), 1) * _role_gpus(prefill)
        if decode:
            total += max(int(decode.get("replicas") or 1), 1) * _role_gpus(decode)
        return max(total, 1)
    worker = roles.get("worker") or {}
    return max(int(worker.get("replicas") or 1), 1) * _role_gpus(worker)


def _first_tp_size(roles: Mapping[str, Any]) -> int:
    for key in ("worker", "prefill", "decode"):
        role = roles.get(key)
        if isinstance(role, Mapping) and int(role.get("tensorParallelSize") or 0) > 0:
            return int(role["tensorParallelSize"])
    return 1


def _normalize_role(role_name: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise BridgeValidationError("invalid_roles", f"{role_name} must be an object")
    replicas = raw.get("replicas")
    tp = raw.get("tensorParallelSize")
    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas <= 0:
        raise BridgeValidationError("invalid_roles", f"{role_name} replicas must be >= 1")
    if isinstance(tp, bool) or not isinstance(tp, int) or tp <= 0:
        raise BridgeValidationError("invalid_roles", f"{role_name} tensorParallelSize must be >= 1")
    pp = _as_non_negative_int(raw.get("pipelineParallelSize"), f"{role_name}.pipelineParallelSize", "invalid_roles") or 1
    dp = _as_non_negative_int(raw.get("dataParallelSize"), f"{role_name}.dataParallelSize", "invalid_roles") or 1
    ep = _as_non_negative_int(raw.get("expertParallelSize"), f"{role_name}.expertParallelSize", "invalid_roles")
    max_model_len = _as_non_negative_int(raw.get("maxModelLen"), f"{role_name}.maxModelLen", "invalid_roles")

    out: dict[str, Any] = {
        "replicas": replicas,
        "tensorParallelSize": tp,
        "pipelineParallelSize": pp,
        "dataParallelSize": dp,
    }
    if ep > 0:
        out["expertParallelSize"] = ep
    if max_model_len > 0:
        out["maxModelLen"] = max_model_len
    if raw.get("gpuMemoryUtilization") is not None:
        gmu = _as_finite_float(raw["gpuMemoryUtilization"], f"{role_name}.gpuMemoryUtilization", code="invalid_roles")
        if gmu != 0 and (gmu <= 0 or gmu > 1):
            raise BridgeValidationError("invalid_roles", f"{role_name} gpuMemoryUtilization must be in (0, 1]")
        if gmu > 0:
            out["gpuMemoryUtilization"] = gmu
    if isinstance(raw.get("engineArgs"), list):
        args = [str(a).strip() for a in raw["engineArgs"] if str(a).strip()]
        if args:
            out["engineArgs"] = args
    return out


def _normalize_roles(preset: str, flat_replicas: int, flat_tp: int, raw_roles: Any) -> dict[str, Any]:
    replicas = flat_replicas if flat_replicas > 0 else 1
    tp = flat_tp if flat_tp > 0 else 1
    if not raw_roles or (
        isinstance(raw_roles, Mapping)
        and raw_roles.get("worker") is None
        and raw_roles.get("prefill") is None
        and raw_roles.get("decode") is None
    ):
        if preset == "dynamo-disagg":
            return {
                "prefill": {"replicas": 1, "tensorParallelSize": tp, "pipelineParallelSize": 1, "dataParallelSize": 1},
                "decode": {"replicas": replicas, "tensorParallelSize": tp, "pipelineParallelSize": 1, "dataParallelSize": 1},
            }
        return {
            "worker": {"replicas": replicas, "tensorParallelSize": tp, "pipelineParallelSize": 1, "dataParallelSize": 1},
        }
    if not isinstance(raw_roles, Mapping):
        raise BridgeValidationError("invalid_roles", "roles must be an object")

    if preset == "dynamo-disagg":
        if raw_roles.get("worker") is not None:
            raise BridgeValidationError(
                "invalid_roles",
                f'roles.worker is not valid for preset "{preset}"; use roles.prefill and roles.decode',
            )
        prefill = (
            _normalize_role("roles.prefill", raw_roles["prefill"])
            if raw_roles.get("prefill") is not None
            else {"replicas": 1, "tensorParallelSize": tp, "pipelineParallelSize": 1, "dataParallelSize": 1}
        )
        decode = (
            _normalize_role("roles.decode", raw_roles["decode"])
            if raw_roles.get("decode") is not None
            else {"replicas": replicas, "tensorParallelSize": tp, "pipelineParallelSize": 1, "dataParallelSize": 1}
        )
        return {"prefill": prefill, "decode": decode}

    if raw_roles.get("prefill") is not None or raw_roles.get("decode") is not None:
        raise BridgeValidationError(
            "invalid_roles",
            'roles.prefill and roles.decode are only valid for preset "dynamo-disagg"; use roles.worker',
        )
    worker = (
        _normalize_role("roles.worker", raw_roles["worker"])
        if raw_roles.get("worker") is not None
        else {"replicas": replicas, "tensorParallelSize": tp, "pipelineParallelSize": 1, "dataParallelSize": 1}
    )
    return {"worker": worker}


def _validate_workload(raw: Any, default_concurrency: bool) -> dict[str, Any]:
    if raw is None:
        wl: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        wl = dict(raw)
    else:
        raise BridgeValidationError("invalid_workload", "workload must be an object")

    tc = wl.get("targetConcurrency")
    tr = wl.get("targetRequestRate")
    if tc is not None and tr is not None:
        raise BridgeValidationError(
            "invalid_workload",
            "targetConcurrency and targetRequestRate are mutually exclusive",
        )

    input_tokens = _as_non_negative_int(wl.get("inputTokens"), "workload.inputTokens", "invalid_workload") or 512
    output_tokens = _as_non_negative_int(wl.get("outputTokens"), "workload.outputTokens", "invalid_workload") or 128
    cached_prefix = _as_non_negative_int(wl.get("cachedPrefixTokens"), "workload.cachedPrefixTokens", "invalid_workload")
    if cached_prefix > input_tokens:
        raise BridgeValidationError("invalid_workload", "cachedPrefixTokens cannot exceed inputTokens")

    random_range_ratio = 0.0
    if wl.get("randomRangeRatio") is not None:
        random_range_ratio = _as_finite_float(
            wl["randomRangeRatio"],
            "workload.randomRangeRatio",
            code="invalid_workload",
        )
        if random_range_ratio < 0 or random_range_ratio > 1:
            raise BridgeValidationError("invalid_workload", "randomRangeRatio must be a finite number in [0, 1]")

    out: dict[str, Any] = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
    }
    if cached_prefix > 0:
        out["cachedPrefixTokens"] = cached_prefix
    if random_range_ratio > 0:
        out["randomRangeRatio"] = random_range_ratio
    if wl.get("seed") is not None:
        if isinstance(wl["seed"], bool) or not isinstance(wl["seed"], int):
            raise BridgeValidationError("invalid_workload", "workload.seed must be an integer")
        out["seed"] = wl["seed"]

    if tc is not None:
        if isinstance(tc, bool) or not isinstance(tc, int) or tc <= 0:
            raise BridgeValidationError("invalid_workload", "targetConcurrency must be >= 1")
        out["targetConcurrency"] = tc
    elif tr is not None:
        rate = _as_finite_float(tr, "workload.targetRequestRate", code="invalid_workload")
        if rate <= 0:
            raise BridgeValidationError("invalid_workload", "targetRequestRate must be a finite number > 0")
        out["targetRequestRate"] = rate
    elif default_concurrency:
        out["targetConcurrency"] = 16
    return out


def _validate_sla(raw: Any) -> dict[str, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise BridgeValidationError("invalid_sla", "sla must be an object")
    out: dict[str, float] = {}
    for field in ("ttftTargetMs", "tpotTargetMs", "itlTargetMs", "e2eTargetMs"):
        val = raw.get(field)
        if val is None:
            continue
        parsed = _as_finite_float(val, f"sla.{field}", code="invalid_sla")
        if parsed <= 0:
            raise BridgeValidationError("invalid_sla", f"sla.{field} must be a finite number > 0")
        out[field] = parsed
    return out or None


def _evaluate_sla(metrics: Mapping[str, Any], sla: Mapping[str, float] | None) -> bool:
    if not sla:
        return True
    checks = (
        ("ttftTargetMs", "ttftMs"),
        ("tpotTargetMs", "tpotMs"),
        ("itlTargetMs", "itlMs"),
        ("e2eTargetMs", "e2eMs"),
    )
    for target_key, metric_key in checks:
        target = sla.get(target_key)
        if target is not None and float(metrics.get(metric_key, 0.0)) > target:
            return False
    return True


def _extract_metrics(raw: Any) -> dict[str, Any]:
    nested = _get_field(raw, "predictedMetrics", "predicted_metrics", "metrics")
    source = nested if nested is not None else raw
    acct_src = _get_field(source, "requestAccounting", "request_accounting", "accounting") or {}
    acct = {
        "completedRequests": int(_get_field(acct_src, "completedRequests", "completed_requests", default=0)),
        "totalInputTokens": int(_get_field(acct_src, "totalInputTokens", "total_input_tokens", default=0)),
        "totalOutputTokens": int(_get_field(acct_src, "totalOutputTokens", "total_output_tokens", default=0)),
        "cachedInputTokens": int(_get_field(acct_src, "cachedInputTokens", "cached_input_tokens", default=0)),
        "offloadedTokens": int(_get_field(acct_src, "offloadedTokens", "offloaded_tokens", default=0)),
        "simulatedWindowSec": float(_get_field(acct_src, "simulatedWindowSec", "simulated_window_sec", default=0.0)),
    }

    return {
        "ttftMs": float(_get_field(source, "ttftMs", "ttft_ms", default=0.0)),
        "tpotMs": float(_get_field(source, "tpotMs", "tpot_ms", default=0.0)),
        "itlMs": float(_get_field(source, "itlMs", "itl_ms", default=0.0)),
        "e2eMs": float(_get_field(source, "e2eMs", "e2e_ms", default=0.0)),
        "throughputTokensPerSec": float(
            _get_field(source, "throughputTokensPerSec", "throughput_tokens_per_sec", "output_throughput_tps", default=0.0)
        ),
        "requestRateRps": float(_get_field(source, "requestRateRps", "request_rate_rps", "throughput_rps", default=0.0)),
        "prefixCacheReusedRatio": float(
            _get_field(source, "prefixCacheReusedRatio", "prefix_cache_reused_ratio", "prefix_cache_hit_rate", default=0.0)
        ),
        "requestAccounting": acct,
    }


def _extract_warnings(raw: Any) -> list[str]:
    warnings = _get_field(raw, "warnings", default=[])
    if not warnings:
        return []
    return [str(w) for w in warnings]


class AISimulateBridge:
    """Adapter mapping GPUVortex estimate contracts onto the native aisimulate SDK."""

    def __init__(
        self,
        sdk_loader: Callable[[], SDKBundle] | None = None,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        self._sdk_loader = sdk_loader or load_sdk
        self._sdk_cache: SDKBundle | None = None
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def _get_sdk(self) -> SDKBundle:
        if self._sdk_cache is None:
            self._sdk_cache = self._sdk_loader()
        return self._sdk_cache

    def _sanitize(self, text: str) -> str:
        return sanitize_error(text, self._extra_secrets)

    def _load_model_config(self, sdk: SDKBundle, model: str, *, allow_fallback_none: bool) -> Any:
        try:
            return _call_compatible(
                sdk.get_model_config_from_model_path,
                {"model_path": model, "model": model},
            )
        except Exception:
            if allow_fallback_none:
                return None
            raise

    def _build_host_offload(
        self,
        sdk: SDKBundle,
        *,
        model: str,
        model_config: Any,
        engines: list[str],
        quantization: str,
        tp_size: int,
        offload: Any,
    ) -> tuple[Any, dict[str, Any] | None, int]:
        if offload is None:
            return None, None, 0
        if not isinstance(offload, Mapping):
            raise BridgeValidationError("invalid_offload_config", "offload must be an object", status=422)

        cpu_gib_raw = offload.get("cpuKvCacheGiB", 0.0)
        cpu_gib = _as_finite_float(
            cpu_gib_raw if cpu_gib_raw is not None else 0.0,
            "offload.cpuKvCacheGiB",
            status=422,
            code="invalid_offload_config",
        )
        if cpu_gib < 0:
            raise BridgeValidationError(
                "invalid_offload_config",
                "offload.cpuKvCacheGiB must be a finite number >= 0",
                status=422,
            )

        kv_bpt_raw = offload.get("kvCacheBytesPerToken")
        kv_bpt = 0
        if kv_bpt_raw is not None:
            if isinstance(kv_bpt_raw, bool) or not isinstance(kv_bpt_raw, int) or kv_bpt_raw < 0:
                raise BridgeValidationError(
                    "invalid_offload_config",
                    "offload.kvCacheBytesPerToken must be >= 0",
                    status=422,
                )
            kv_bpt = kv_bpt_raw

        enabled = bool(offload.get("enabled"))
        prefix_caching_enabled = bool(offload.get("prefixCachingEnabled"))
        normalized_offload: dict[str, Any] = {
            "enabled": enabled,
            "prefixCachingEnabled": prefix_caching_enabled,
        }
        if cpu_gib > 0:
            normalized_offload["cpuKvCacheGiB"] = cpu_gib
        if kv_bpt > 0:
            normalized_offload["kvCacheBytesPerToken"] = kv_bpt

        if not enabled:
            return None, normalized_offload, 0

        for eng in engines:
            if eng != "vllm":
                raise BridgeValidationError(
                    "invalid_offload_config",
                    f'CPU KV-cache offload requires engine "vllm", got "{eng}"',
                    status=422,
                )
        if not prefix_caching_enabled:
            raise BridgeValidationError(
                "invalid_offload_config",
                "offload.prefixCachingEnabled must be true when offload is enabled",
                status=422,
            )
        if cpu_gib <= 0:
            raise BridgeValidationError(
                "invalid_offload_config",
                "offload.cpuKvCacheGiB must be > 0 when offload is enabled",
                status=422,
            )

        if kv_bpt <= 0:
            estimated = _call_compatible(
                sdk.estimate_kv_bytes_per_token,
                {
                    "model_config": model_config,
                    "model": model,
                    "quantization": quantization,
                    "kv_cache_dtype": quantization,
                    "tensor_parallel_size": tp_size,
                    "tp_size": tp_size,
                },
            )
            est_float = _as_finite_float(
                estimated,
                "estimate_kv_bytes_per_token result",
                status=500,
                code="bridge_error",
            )
            kv_bpt = int(round(est_float))
            if kv_bpt <= 0:
                raise RuntimeError("estimate_kv_bytes_per_token returned a non-positive value")

        block_size = DEFAULT_BLOCK_SIZE_TOKENS
        total_cpu_bytes = int(cpu_gib * GIB_BYTES)
        num_host_blocks = max(1, total_cpu_bytes // (kv_bpt * block_size))
        normalized_offload["kvCacheBytesPerToken"] = kv_bpt

        host_offload_cfg = _call_compatible(
            sdk.HostOffloadConfig,
            {
                "enabled": True,
                "num_host_blocks": num_host_blocks,
                "block_size": block_size,
                "bytes_per_token": kv_bpt,
                "cpu_kv_cache_gib": cpu_gib,
                "prefix_caching_enabled": True,
            },
        )
        return host_offload_cfg, normalized_offload, num_host_blocks

    def health(self) -> tuple[int, dict[str, Any]]:
        try:
            sdk = self._get_sdk()
        except SDKUnavailableError as exc:
            msg = self._sanitize(str(exc))
            return (
                503,
                {
                    "status": "unavailable",
                    "available": False,
                    "provider": "aisimulate-bridge",
                    "runtimeProfile": RUNTIME_PROFILE,
                    "error": msg,
                    "detail": msg,
                },
            )
        return (
            200,
            {
                "status": "ok",
                "available": True,
                "provider": "aisimulate-bridge",
                "runtimeProfile": RUNTIME_PROFILE,
                "sdkVersion": sdk.version,
                "detail": f"AISimulate native SDK {sdk.version} ready",
            },
        )

    def support(self, raw_payload: Any) -> dict[str, Any]:
        payload = _as_dict(raw_payload)
        model = _as_str(payload.get("model"))
        if not model:
            raise BridgeValidationError("invalid_request", "model is required")
        gpu_sku = _as_str(payload.get("gpuSku")) or DEFAULT_GPU_SKU
        engine = _as_str(payload.get("engine")).lower() or DEFAULT_ENGINE
        engine_version = _as_str(payload.get("engineVersion"))
        quantization = _as_str(payload.get("quantization")).lower() or DEFAULT_QUANTIZATION
        preset = _as_str(payload.get("preset")).lower()
        if preset and preset not in VALID_PRESETS:
            raise BridgeValidationError(
                "invalid_preset",
                f'unsupported preset "{preset}" (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router)',
            )

        sdk = self._get_sdk()
        model_config = self._load_model_config(sdk, model, allow_fallback_none=True)
        result = _call_compatible(
            sdk.check_support,
            {
                "model": model,
                "model_path": model,
                "model_config": model_config,
                "gpu_sku": gpu_sku,
                "system": gpu_sku,
                "engine": engine,
                "backend": engine,
                "engine_version": engine_version or None,
                "backend_version": engine_version or None,
                "quantization": quantization,
                "preset": preset or None,
                "topology": preset or None,
            },
        )

        if isinstance(result, bool):
            supported = result
            reason = ""
            supported_engines = list(VALID_ENGINES)
            supported_topologies = list(VALID_PRESETS)
            resolved_sku = gpu_sku
            resolved_version = engine_version
        else:
            supported = bool(_get_field(result, "supported", "is_supported", default=False))
            reason = str(_get_field(result, "reason", "message", default=""))
            supported_engines = [
                str(e)
                for e in (_get_field(result, "supportedEngines", "supported_engines", default=VALID_ENGINES) or [])
            ]
            supported_topologies = [
                str(t)
                for t in (
                    _get_field(result, "supportedTopologies", "supported_topologies", default=VALID_PRESETS) or []
                )
            ]
            resolved_sku = str(_get_field(result, "gpuSku", "gpu_sku", "system", default=gpu_sku))
            resolved_version = str(_get_field(result, "engineVersion", "engine_version", default=engine_version))

        out: dict[str, Any] = {
            "supported": supported,
            "supportedEngines": supported_engines,
            "supportedTopologies": supported_topologies,
            "gpuSku": resolved_sku,
            "runtimeProfile": RUNTIME_PROFILE,
        }
        if reason:
            out["reason"] = reason
        if resolved_version:
            out["engineVersion"] = resolved_version
        return out

    def replay(self, raw_payload: Any) -> dict[str, Any]:
        payload = _as_dict(raw_payload)
        model = _as_str(payload.get("model"))
        if not model:
            raise BridgeValidationError("invalid_request", "model is required")
        gpu_sku = _as_str(payload.get("gpuSku")) or DEFAULT_GPU_SKU
        gpu_mem = 0.0
        if payload.get("gpuMemoryGiB") is not None:
            gpu_mem = _as_finite_float(payload["gpuMemoryGiB"], "gpuMemoryGiB")
            if gpu_mem < 0:
                raise BridgeValidationError("invalid_request", "gpuMemoryGiB must be a finite number >= 0")

        preset = _as_str(payload.get("preset")).lower() or DEFAULT_PRESET
        if preset not in VALID_PRESETS:
            raise BridgeValidationError(
                "invalid_preset",
                f'unsupported preset "{preset}" (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router)',
            )
        engine = _as_str(payload.get("engine")).lower() or DEFAULT_ENGINE
        if engine not in VALID_ENGINES:
            raise BridgeValidationError(
                "invalid_engine",
                f'unsupported engine "{engine}" (supported: vllm, sglang, trtllm)',
            )
        engine_version = _as_str(payload.get("engineVersion"))
        quantization = _as_str(payload.get("quantization")).lower() or DEFAULT_QUANTIZATION
        if quantization not in VALID_QUANTIZATIONS:
            raise BridgeValidationError(
                "invalid_request",
                f'unsupported quantization "{quantization}" (supported: fp32, bf16, fp16, fp8, int8, int4)',
            )

        workload = _validate_workload(payload.get("workload"), default_concurrency=True)
        flat_replicas = _as_non_negative_int(payload.get("replicas"), "replicas")
        flat_tp = _as_non_negative_int(payload.get("tensorParallelSize"), "tensorParallelSize")
        roles = _normalize_roles(preset, flat_replicas, flat_tp, payload.get("roles"))
        total_gpus = _total_gpus_for_roles(roles)

        sdk = self._get_sdk()
        model_config = self._load_model_config(sdk, model, allow_fallback_none=False)
        host_offload_cfg, resolved_offload, num_host_blocks = self._build_host_offload(
            sdk,
            model=model,
            model_config=model_config,
            engines=[engine],
            quantization=quantization,
            tp_size=_first_tp_size(roles),
            offload=payload.get("offload"),
        )

        spec = _call_compatible(
            sdk.ReplaySpec,
            {
                "model": model,
                "model_path": model,
                "model_config": model_config,
                "gpu_sku": gpu_sku,
                "system": gpu_sku,
                "gpu_memory_gib": gpu_mem if gpu_mem > 0 else None,
                "preset": preset,
                "topology": preset,
                "engine": engine,
                "backend": engine,
                "engine_version": engine_version or None,
                "quantization": quantization,
                "roles": roles,
                "workload": workload,
                "host_offload": host_offload_cfg,
                "num_host_blocks": num_host_blocks if num_host_blocks > 0 else None,
                "prefix_caching_enabled": bool(resolved_offload and resolved_offload.get("prefixCachingEnabled")),
                "determinism": DEFAULT_DETERMINISM,
            },
        )

        runner_factory = _call_compatible(
            sdk.EngineReplayRunnerFactory,
            {"determinism": DEFAULT_DETERMINISM},
        )
        runner = None
        if runner_factory is not None:
            if hasattr(runner_factory, "create") and callable(runner_factory.create):
                runner = runner_factory.create(spec)
            elif hasattr(runner_factory, "build") and callable(runner_factory.build):
                runner = runner_factory.build(spec)
            elif callable(runner_factory):
                runner = runner_factory(spec)
        if runner is None:
            runner = _call_compatible(sdk.EngineReplayRunner, {"spec": spec})

        if not hasattr(runner, "run") or not callable(runner.run):
            raise RuntimeError("EngineReplayRunner instance does not expose a callable run() method")
        report = _invoke_with_optional_arg(runner.run, spec)

        metrics = _extract_metrics(report)
        resolved_version = str(_get_field(report, "engineVersion", "engine_version", default=engine_version))
        resolved_sku = str(_get_field(report, "gpuSku", "gpu_sku", default=gpu_sku))
        out: dict[str, Any] = {
            "runtimeProfile": RUNTIME_PROFILE,
            "model": model,
            "gpuSku": resolved_sku,
            "preset": preset,
            "roles": roles,
            "totalGpus": int(_get_field(report, "totalGpus", "total_gpus", default=total_gpus)),
            "engine": engine,
            "engineVersion": resolved_version,
            "quantization": quantization,
            "workload": workload,
            "ttftMs": metrics["ttftMs"],
            "tpotMs": metrics["tpotMs"],
            "itlMs": metrics["itlMs"],
            "e2eMs": metrics["e2eMs"],
            "throughputTokensPerSec": metrics["throughputTokensPerSec"],
            "requestRateRps": metrics["requestRateRps"],
            "prefixCacheReusedRatio": metrics["prefixCacheReusedRatio"],
            "requestAccounting": metrics["requestAccounting"],
            "warnings": _extract_warnings(report),
        }
        if resolved_offload is not None:
            out["offload"] = resolved_offload
        return out

    def recommend(self, raw_payload: Any) -> dict[str, Any]:
        payload = _as_dict(raw_payload)
        model = _as_str(payload.get("model"))
        if not model:
            raise BridgeValidationError("invalid_request", "model is required")
        gpu_sku = _as_str(payload.get("gpuSku")) or DEFAULT_GPU_SKU
        gpu_mem = 0.0
        if payload.get("gpuMemoryGiB") is not None:
            gpu_mem = _as_finite_float(payload["gpuMemoryGiB"], "gpuMemoryGiB")
            if gpu_mem < 0:
                raise BridgeValidationError("invalid_request", "gpuMemoryGiB must be a finite number >= 0")

        objective = _as_str(payload.get("objective")).lower() or "find_configuration"
        if objective not in VALID_OBJECTIVES:
            raise BridgeValidationError(
                "invalid_objective",
                f'unsupported objective "{objective}" (supported: find_configuration, find_capacity)',
            )
        strategy = _as_str(payload.get("strategy")).lower() or "pareto"
        if strategy not in VALID_STRATEGIES:
            raise BridgeValidationError(
                "invalid_strategy",
                f'unsupported strategy "{strategy}" (supported: pareto, min_gpus)',
            )

        preset = _as_str(payload.get("preset")).lower()
        if preset and preset not in VALID_PRESETS:
            raise BridgeValidationError(
                "invalid_preset",
                f'unsupported preset "{preset}" (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router)',
            )
        engine = _as_str(payload.get("engine")).lower()
        if engine and engine not in VALID_ENGINES:
            raise BridgeValidationError(
                "invalid_engine",
                f'unsupported engine "{engine}" (supported: vllm, sglang, trtllm)',
            )
        engine_version = _as_str(payload.get("engineVersion"))
        quantization = _as_str(payload.get("quantization")).lower()
        if quantization and quantization not in VALID_QUANTIZATIONS:
            raise BridgeValidationError(
                "invalid_request",
                f'unsupported quantization "{quantization}" (supported: fp32, bf16, fp16, fp8, int8, int4)',
            )

        workload = _validate_workload(
            payload.get("workload"),
            default_concurrency=(objective == "find_configuration"),
        )
        sla = _validate_sla(payload.get("sla"))

        search_space = payload.get("searchSpace")
        if search_space is not None and not isinstance(search_space, Mapping):
            raise BridgeValidationError("invalid_search_space", "searchSpace must be an object")

        if search_space and search_space.get("engines"):
            engines = [str(e).strip().lower() for e in search_space["engines"] if str(e).strip()]
            for eng in engines:
                if eng not in VALID_ENGINES:
                    raise BridgeValidationError("invalid_engine", f'unsupported engine "{eng}" in searchSpace')
        elif engine:
            engines = [engine]
        else:
            engines = [DEFAULT_ENGINE]

        if search_space and search_space.get("presets"):
            presets = [str(p).strip().lower() for p in search_space["presets"] if str(p).strip()]
            for p in presets:
                if p not in VALID_PRESETS:
                    raise BridgeValidationError("invalid_preset", f'unsupported preset "{p}" in searchSpace')
        elif preset:
            presets = [preset]
        else:
            presets = list(VALID_PRESETS)

        if search_space and search_space.get("quantizations"):
            quantizations = [str(q).strip().lower() for q in search_space["quantizations"] if str(q).strip()]
            for q in quantizations:
                if q not in VALID_QUANTIZATIONS:
                    raise BridgeValidationError(
                        "invalid_search_space",
                        f'unsupported quantization "{q}" in searchSpace',
                    )
        elif quantization:
            quantizations = [quantization]
        else:
            quantizations = [DEFAULT_QUANTIZATION]

        raw_max_candidates = payload.get("maxCandidates")
        if raw_max_candidates is None:
            max_candidates = DEFAULT_MAX_CANDIDATES
        else:
            max_candidates = _as_non_negative_int(raw_max_candidates, "maxCandidates") or DEFAULT_MAX_CANDIDATES
        max_candidates = min(max_candidates, MAX_ALLOWED_CANDIDATES)

        sdk = self._get_sdk()
        model_config = self._load_model_config(sdk, model, allow_fallback_none=False)
        host_offload_cfg, resolved_offload, _ = self._build_host_offload(
            sdk,
            model=model,
            model_config=model_config,
            engines=engines,
            quantization=quantizations[0],
            tp_size=1,
            offload=payload.get("offload"),
        )

        search_cfg = _call_compatible(
            sdk.SmartSearchConfig,
            {
                "model": model,
                "model_path": model,
                "model_config": model_config,
                "gpu_sku": gpu_sku,
                "system": gpu_sku,
                "gpu_memory_gib": gpu_mem if gpu_mem > 0 else None,
                "objective": objective,
                "strategy": strategy,
                "presets": presets,
                "engines": engines,
                "engine_version": engine_version or None,
                "quantizations": quantizations,
                "search_space": dict(search_space) if search_space else None,
                "workload": workload,
                "sla": sla,
                "ttft_target_ms": sla.get("ttftTargetMs") if sla else None,
                "tpot_target_ms": sla.get("tpotTargetMs") if sla else None,
                "itl_target_ms": sla.get("itlTargetMs") if sla else None,
                "e2e_target_ms": sla.get("e2eTargetMs") if sla else None,
                "host_offload": host_offload_cfg,
                "max_candidates": max_candidates,
            },
        )

        runner_factory = _call_compatible(
            sdk.EngineReplayRunnerFactory,
            {"determinism": DEFAULT_DETERMINISM},
        )
        sweeper = _call_compatible(
            sdk.Sweeper,
            {"runner_factory": runner_factory, "config": search_cfg},
        )
        if hasattr(sweeper, "run") and callable(sweeper.run):
            raw_result = _invoke_with_optional_arg(sweeper.run, search_cfg)
        elif hasattr(sweeper, "search") and callable(sweeper.search):
            raw_result = _invoke_with_optional_arg(sweeper.search, search_cfg)
        else:
            raise RuntimeError("Sweeper instance does not expose a callable run() or search() method")

        if isinstance(raw_result, Mapping):
            raw_candidates = list(_get_field(raw_result, "candidates", default=[]) or [])
            warnings = _extract_warnings(raw_result)
        elif hasattr(raw_result, "candidates"):
            raw_candidates = list(getattr(raw_result, "candidates") or [])
            warnings = _extract_warnings(raw_result)
        elif isinstance(raw_result, list):
            raw_candidates = raw_result
            warnings = []
        else:
            raw_candidates = []
            warnings = []

        candidates: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_candidates[:max_candidates], start=1):
            c_preset = str(_get_field(item, "preset", "topology", default=presets[0])).lower()
            if c_preset not in VALID_PRESETS:
                c_preset = "dynamo-disagg" if _get_field(item, "prefill", default=None) else "dynamo-agg"
            c_engine = str(_get_field(item, "engine", "backend", default=engines[0])).lower()
            c_version = str(_get_field(item, "engineVersion", "engine_version", default=engine_version))
            c_quant = str(_get_field(item, "quantization", default=quantizations[0])).lower()

            raw_roles = _get_field(item, "roles", default=None)
            c_cfg = _get_field(item, "config", default=None)
            if raw_roles is None and isinstance(c_cfg, Mapping):
                raw_roles = c_cfg.get("roles")
            c_replicas = int(_get_field(item, "replicas", default=_get_field(c_cfg, "replicas", default=1)))
            c_tp = int(
                _get_field(
                    item,
                    "tensorParallelSize",
                    "tensor_parallel_size",
                    default=_get_field(c_cfg, "tensorParallelSize", "tensor_parallel_size", default=1),
                )
            )
            roles = _normalize_roles(c_preset, c_replicas, c_tp, raw_roles)
            total_gpus = int(
                _get_field(item, "totalGpus", "total_gpus", "used_gpus", default=_total_gpus_for_roles(roles))
            )
            metrics = _extract_metrics(item)
            raw_sla_met = _get_field(item, "slaMet", "sla_met", default=None)
            sla_met = bool(raw_sla_met) if raw_sla_met is not None else _evaluate_sla(metrics, sla)

            cap_src = _get_field(item, "feasibleCapacity", "feasible_capacity", default={}) or {}
            feasible_cap = {
                "maxConcurrency": int(
                    _get_field(cap_src, "maxConcurrency", "max_concurrency", default=workload.get("targetConcurrency", 1))
                ),
                "maxRequestRateRps": float(
                    _get_field(cap_src, "maxRequestRateRps", "max_request_rate_rps", default=metrics["requestRateRps"])
                ),
                "maxThroughputTokensPerSec": float(
                    _get_field(
                        cap_src,
                        "maxThroughputTokensPerSec",
                        "max_throughput_tokens_per_sec",
                        default=metrics["throughputTokensPerSec"],
                    )
                ),
                "limitingMetric": str(_get_field(cap_src, "limitingMetric", "limiting_metric", default="none")),
            }

            notes_raw = _get_field(item, "notes", default=[])
            notes = [str(n) for n in notes_raw] if notes_raw else []
            if resolved_offload and resolved_offload.get("enabled"):
                note = f"CPU KV-cache offload enabled ({resolved_offload.get('cpuKvCacheGiB', 0)} GiB)"
                if note not in notes:
                    notes.append(note)

            candidate_out: dict[str, Any] = {
                "rank": idx,
                "preset": c_preset,
                "engine": c_engine,
                "engineVersion": c_version,
                "quantization": c_quant,
                "roles": roles,
                "totalGpus": total_gpus,
                "predictedMetrics": metrics,
                "slaMet": sla_met,
                "feasibleCapacity": feasible_cap,
            }
            if notes:
                candidate_out["notes"] = notes
            candidates.append(candidate_out)

        return {
            "runtimeProfile": RUNTIME_PROFILE,
            "model": model,
            "gpuSku": gpu_sku,
            "objective": objective,
            "strategy": strategy,
            "candidates": candidates,
            "warnings": warnings,
        }


def make_http_server(
    host: str,
    port: int,
    bridge: AISimulateBridge,
    auth_token: str = "",
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer exposing /health and /v1/* endpoints."""
    expected_token = auth_token.strip()
    extra_secrets = (expected_token,) if expected_token else ()

    class _BridgeHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence default stderr access logs to prevent leaking payloads or headers.
            return

        def _send_json(self, status: int, payload: Mapping[str, Any], *, close: bool = False) -> None:
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(encoded)

        def _authorized(self) -> bool:
            if not expected_token:
                return True
            header = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not header.startswith(prefix):
                return False
            supplied = header[len(prefix) :].strip()
            return hmac.compare_digest(supplied, expected_token)

        def _read_json_body(self) -> dict[str, Any]:
            content_len_hdr = self.headers.get("Content-Length")
            if content_len_hdr is not None:
                try:
                    content_len = int(content_len_hdr)
                except ValueError as exc:
                    raise BridgeValidationError("invalid_request", "invalid Content-Length header") from exc
                if content_len < 0:
                    raise BridgeValidationError("invalid_request", "invalid Content-Length header")
                if content_len > MAX_REQUEST_BYTES:
                    raise BridgeValidationError(
                        "request_too_large",
                        f"request body exceeds {MAX_REQUEST_BYTES} byte limit",
                        status=413,
                    )
                raw = self.rfile.read(content_len)
            else:
                raw = self.rfile.read(MAX_REQUEST_BYTES + 1)
                if len(raw) > MAX_REQUEST_BYTES:
                    raise BridgeValidationError(
                        "request_too_large",
                        f"request body exceeds {MAX_REQUEST_BYTES} byte limit",
                        status=413,
                    )
            if not raw:
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BridgeValidationError("invalid_json", f"invalid JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise BridgeValidationError("invalid_json", "JSON payload must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                status, body = bridge.health()
                self._send_json(status, body)
                return
            self._send_json(404, {"status": "error", "code": "not_found", "error": "endpoint not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path not in ("/v1/support", "/v1/replay", "/v1/recommend"):
                self._send_json(404, {"status": "error", "code": "not_found", "error": "endpoint not found"})
                return
            if not self._authorized():
                self._send_json(
                    401,
                    {"status": "error", "code": "unauthorized", "error": "missing or invalid bearer token"},
                )
                return
            try:
                payload = self._read_json_body()
                if path == "/v1/support":
                    result = bridge.support(payload)
                elif path == "/v1/replay":
                    result = bridge.replay(payload)
                else:
                    result = bridge.recommend(payload)
                self._send_json(200, result)
            except SDKUnavailableError as exc:
                self._send_json(
                    503,
                    {
                        "status": "unavailable",
                        "code": "sdk_unavailable",
                        "error": sanitize_error(str(exc), extra_secrets),
                    },
                )
            except BridgeValidationError as exc:
                self._send_json(
                    exc.status,
                    {
                        "status": "error",
                        "code": exc.code,
                        "error": sanitize_error(str(exc), extra_secrets),
                    },
                    close=(exc.status == 413),
                )
            except Exception as exc:
                self._send_json(
                    500,
                    {
                        "status": "error",
                        "code": "bridge_error",
                        "error": sanitize_error(str(exc), extra_secrets),
                    },
                )

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableThreadingHTTPServer((host, port), _BridgeHTTPHandler)


def run_stdio(
    bridge: AISimulateBridge,
    stdin_stream: BinaryIO | None = None,
    stdout_stream: TextIO | None = None,
) -> int:
    """Process one {action, payload} JSON envelope from stdin and write {ok, data, error, code}."""
    in_stream = stdin_stream if stdin_stream is not None else sys.stdin.buffer
    out_stream = stdout_stream if stdout_stream is not None else sys.stdout

    def _emit(ok: bool, data: Any = None, error: str = "", code: str = "") -> None:
        envelope = {
            "ok": ok,
            "data": data,
            "error": bridge._sanitize(error) if error else "",
            "code": code,
        }
        out_stream.write(json.dumps(envelope, separators=(",", ":")) + "\n")
        out_stream.flush()

    raw = in_stream.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        _emit(
            False,
            None,
            f"request body exceeds {MAX_REQUEST_BYTES} byte limit",
            "request_too_large",
        )
        return 1

    try:
        envelope = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _emit(False, None, f"invalid JSON envelope: {exc}", "invalid_json")
        return 1

    if not isinstance(envelope, Mapping):
        _emit(False, None, "JSON envelope must be an object", "invalid_request")
        return 1

    action = str(envelope.get("action") or "").strip().lower()
    payload = envelope.get("payload")
    if payload is None:
        payload = {}

    try:
        if action == "health":
            status, body = bridge.health()
            _emit(True, body, "", "" if status == 200 else "sdk_unavailable")
            return 0
        if action == "support":
            _emit(True, bridge.support(payload), "", "")
            return 0
        if action == "replay":
            _emit(True, bridge.replay(payload), "", "")
            return 0
        if action == "recommend":
            _emit(True, bridge.recommend(payload), "", "")
            return 0
        _emit(False, None, f"unsupported action {action!r}", "invalid_action")
        return 1
    except SDKUnavailableError as exc:
        _emit(False, None, str(exc), "sdk_unavailable")
        return 1
    except BridgeValidationError as exc:
        _emit(False, None, str(exc), exc.code)
        return 1
    except Exception as exc:
        _emit(False, None, str(exc), "bridge_error")
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone AISimulate native SDK bridge for GPUVortex")
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="Read one {action, payload} JSON envelope from stdin and write one {ok, data, error, code} envelope to stdout",
    )
    subparsers = parser.add_subparsers(dest="command")
    serve = subparsers.add_parser("serve", help="Run the HTTP sidecar server")
    serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8090, help="Bind port (default: 8090)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    auth_token = os.environ.get("AISIMULATE_BRIDGE_TOKEN", "").strip()
    bridge = AISimulateBridge(extra_secrets=(auth_token,) if auth_token else ())

    if args.stdio:
        return run_stdio(bridge)

    if args.command == "serve":
        server = make_http_server(args.host, args.port, bridge, auth_token=auth_token)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

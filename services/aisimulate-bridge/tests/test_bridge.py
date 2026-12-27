# Copyright 2026 GPUVortex Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the standalone AISimulate bridge (stdlib unittest, pytest-compatible)."""

from __future__ import annotations

import http.client
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BRIDGE_DIR = Path(__file__).resolve().parent.parent
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import bridge  # noqa: E402


class _FakeRecordingSDK:
    """In-memory mock of the native aisimulate==0.13.0 SDK surface."""

    def __init__(self, *, raise_secret_on_replay: bool = False) -> None:
        self.calls: dict[str, list[dict]] = {
            "get_model_config_from_model_path": [],
            "check_support": [],
            "estimate_kv_bytes_per_token": [],
            "HostOffloadConfig": [],
            "ReplaySpec": [],
            "EngineReplayRunnerFactory": [],
            "SmartSearchConfig": [],
            "Sweeper": [],
        }
        self.raise_secret_on_replay = raise_secret_on_replay

    def make_bundle(self) -> bridge.SDKBundle:
        outer = self

        def get_model_config_from_model_path(model_path: str):
            outer.calls["get_model_config_from_model_path"].append({"model_path": model_path})
            return {"model_path": model_path, "num_hidden_layers": 32, "hidden_size": 4096}

        def check_support(model: str, gpu_sku: str, engine: str, preset: str | None = None, quantization: str = "bf16"):
            outer.calls["check_support"].append(
                {
                    "model": model,
                    "gpu_sku": gpu_sku,
                    "engine": engine,
                    "preset": preset,
                    "quantization": quantization,
                }
            )
            if engine not in ("vllm", "sglang", "trtllm"):
                return {
                    "supported": False,
                    "reason": f"unsupported engine {engine}",
                    "supported_engines": ["vllm", "sglang", "trtllm"],
                    "supported_topologies": ["dynamo-agg", "dynamo-disagg", "dynamo-kv-router"],
                    "gpu_sku": gpu_sku,
                }
            return {
                "supported": True,
                "reason": "supported by native SDK",
                "supported_engines": ["vllm", "sglang", "trtllm"],
                "supported_topologies": ["dynamo-agg", "dynamo-disagg", "dynamo-kv-router"],
                "gpu_sku": gpu_sku,
                "engine_version": "0.8.4",
            }

        def estimate_kv_bytes_per_token(model_config: dict, quantization: str, tensor_parallel_size: int = 1):
            outer.calls["estimate_kv_bytes_per_token"].append(
                {
                    "model_config": model_config,
                    "quantization": quantization,
                    "tensor_parallel_size": tensor_parallel_size,
                }
            )
            return 131072  # 128 KiB per token

        class HostOffloadConfig:
            def __init__(
                self,
                *,
                enabled: bool,
                num_host_blocks: int,
                block_size: int,
                bytes_per_token: int,
                cpu_kv_cache_gib: float,
                prefix_caching_enabled: bool,
            ) -> None:
                record = {
                    "enabled": enabled,
                    "num_host_blocks": num_host_blocks,
                    "block_size": block_size,
                    "bytes_per_token": bytes_per_token,
                    "cpu_kv_cache_gib": cpu_kv_cache_gib,
                    "prefix_caching_enabled": prefix_caching_enabled,
                }
                outer.calls["HostOffloadConfig"].append(record)
                self.__dict__.update(record)

        class ReplaySpec:
            def __init__(self, **kwargs) -> None:
                outer.calls["ReplaySpec"].append(dict(kwargs))
                self.__dict__.update(kwargs)

        class EngineReplayRunner:
            def __init__(self, spec: ReplaySpec) -> None:
                self.spec = spec

            def run(self, spec: ReplaySpec | None = None):
                if outer.raise_secret_on_replay:
                    raise RuntimeError(
                        "upstream failed token=hf_1234567890abcdef "
                        "url=https://admin:topsecret@sim.local/api Bearer supersecrettoken"
                    )
                active = spec or self.spec
                offload = getattr(active, "host_offload", None)
                reused_ratio = 0.65 if offload is not None else 0.15
                offloaded_tokens = 24576 if offload is not None else 0
                return {
                    "engine_version": "0.8.4",
                    "gpu_sku": getattr(active, "gpu_sku", "H100-80GB"),
                    "ttft_ms": 42.5,
                    "tpot_ms": 11.2,
                    "itl_ms": 11.6,
                    "e2e_ms": 1465.0,
                    "throughput_tokens_per_sec": 1820.4,
                    "request_rate_rps": 14.2,
                    "prefix_cache_reused_ratio": reused_ratio,
                    "request_accounting": {
                        "completed_requests": 852,
                        "total_input_tokens": 436224,
                        "total_output_tokens": 109056,
                        "cached_input_tokens": 65433,
                        "offloaded_tokens": offloaded_tokens,
                        "simulated_window_sec": 60.0,
                    },
                    "warnings": [],
                }

        class EngineReplayRunnerFactory:
            def __init__(self, determinism: str = "canonical_v1") -> None:
                outer.calls["EngineReplayRunnerFactory"].append({"determinism": determinism})
                self.determinism = determinism

            def create(self, spec: ReplaySpec) -> EngineReplayRunner:
                return EngineReplayRunner(spec)

        class SmartSearchConfig:
            def __init__(self, **kwargs) -> None:
                outer.calls["SmartSearchConfig"].append(dict(kwargs))
                self.__dict__.update(kwargs)

        class Sweeper:
            def __init__(self, runner_factory: EngineReplayRunnerFactory, config: SmartSearchConfig | None = None) -> None:
                outer.calls["Sweeper"].append(
                    {
                        "determinism": runner_factory.determinism,
                        "has_config": config is not None,
                    }
                )
                self.runner_factory = runner_factory
                self.config = config

            def run(self, config: SmartSearchConfig):
                return {
                    "candidates": [
                        {
                            "preset": "dynamo-agg",
                            "engine": "vllm",
                            "engine_version": "0.8.4",
                            "quantization": "bf16",
                            "roles": {
                                "worker": {
                                    "replicas": 2,
                                    "tensorParallelSize": 1,
                                    "pipelineParallelSize": 1,
                                    "dataParallelSize": 1,
                                }
                            },
                            "total_gpus": 2,
                            "predicted_metrics": {
                                "ttft_ms": 48.0,
                                "tpot_ms": 13.5,
                                "itl_ms": 14.0,
                                "e2e_ms": 1762.5,
                                "throughput_tokens_per_sec": 1280.0,
                                "request_rate_rps": 10.0,
                                "prefix_cache_reused_ratio": 0.25,
                                "request_accounting": {
                                    "completed_requests": 600,
                                    "total_input_tokens": 307200,
                                    "total_output_tokens": 76800,
                                    "cached_input_tokens": 76800,
                                    "offloaded_tokens": 0,
                                    "simulated_window_sec": 60.0,
                                },
                            },
                            "feasible_capacity": {
                                "max_concurrency": 32,
                                "max_request_rate_rps": 12.5,
                                "max_throughput_tokens_per_sec": 1600.0,
                                "limiting_metric": "ttft",
                            },
                            "notes": ["aggregated baseline"],
                        },
                        {
                            "preset": "dynamo-disagg",
                            "engine": "vllm",
                            "engine_version": "0.8.4",
                            "quantization": "bf16",
                            "roles": {
                                "prefill": {
                                    "replicas": 1,
                                    "tensorParallelSize": 2,
                                    "pipelineParallelSize": 1,
                                    "dataParallelSize": 1,
                                },
                                "decode": {
                                    "replicas": 1,
                                    "tensorParallelSize": 2,
                                    "pipelineParallelSize": 1,
                                    "dataParallelSize": 1,
                                },
                            },
                            "total_gpus": 4,
                            "predicted_metrics": {
                                "ttft_ms": 31.0,
                                "tpot_ms": 9.8,
                                "itl_ms": 10.2,
                                "e2e_ms": 1275.6,
                                "throughput_tokens_per_sec": 2150.0,
                                "request_rate_rps": 16.8,
                                "prefix_cache_reused_ratio": 0.45,
                                "request_accounting": {
                                    "completed_requests": 1008,
                                    "total_input_tokens": 516096,
                                    "total_output_tokens": 129024,
                                    "cached_input_tokens": 232243,
                                    "offloaded_tokens": 0,
                                    "simulated_window_sec": 60.0,
                                },
                            },
                            "feasible_capacity": {
                                "max_concurrency": 48,
                                "max_request_rate_rps": 20.0,
                                "max_throughput_tokens_per_sec": 2560.0,
                                "limiting_metric": "tpot",
                            },
                            "notes": ["disaggregated P/D pool"],
                        },
                    ],
                    "warnings": [],
                }

        return bridge.SDKBundle(
            check_support=check_support,
            get_model_config_from_model_path=get_model_config_from_model_path,
            EngineReplayRunner=EngineReplayRunner,
            EngineReplayRunnerFactory=EngineReplayRunnerFactory,
            ReplaySpec=ReplaySpec,
            HostOffloadConfig=HostOffloadConfig,
            estimate_kv_bytes_per_token=estimate_kv_bytes_per_token,
            Sweeper=Sweeper,
            SmartSearchConfig=SmartSearchConfig,
            version="0.13.0",
        )


def _unavailable_loader() -> bridge.SDKBundle:
    raise bridge.SDKUnavailableError("aisimulate SDK is unavailable: No module named 'aisimulate'")


def _http_call(url: str, *, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None):
    req = Request(url, data=body, method=method, headers=headers or {})
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class AISimulateBridgeTest(unittest.TestCase):
    def test_unavailable_sdk_returns_clean_json_without_crash(self) -> None:
        b = bridge.AISimulateBridge(sdk_loader=_unavailable_loader)
        status, body = b.health()
        self.assertEqual(status, 503)
        self.assertEqual(body["status"], "unavailable")
        self.assertFalse(body["available"])
        self.assertIn("aisimulate", body["error"])

        out = io.StringIO()
        rc = bridge.run_stdio(b, io.BytesIO(json.dumps({"action": "replay", "payload": {"model": "Qwen/Qwen3-8B"}}).encode()), out)
        self.assertEqual(rc, 1)
        env = json.loads(out.getvalue())
        self.assertFalse(env["ok"])
        self.assertEqual(env["code"], "sdk_unavailable")
        self.assertIn("aisimulate", env["error"])

    def test_support_replay_and_offload_num_host_blocks_derivation(self) -> None:
        fake = _FakeRecordingSDK()
        b = bridge.AISimulateBridge(sdk_loader=fake.make_bundle)

        sup = b.support({"model": "Qwen/Qwen3-8B", "gpuSku": "H100-80GB", "engine": "vllm", "preset": "dynamo-disagg"})
        self.assertTrue(sup["supported"])
        self.assertEqual(sup["runtimeProfile"], bridge.RUNTIME_PROFILE)
        self.assertEqual(sup["engineVersion"], "0.8.4")

        # Omitted kvCacheBytesPerToken triggers estimate_kv_bytes_per_token and computes num_host_blocks.
        rep = b.replay(
            {
                "model": "Qwen/Qwen3-8B",
                "gpuSku": "H100-80GB",
                "preset": "dynamo-disagg",
                "engine": "vllm",
                "quantization": "bf16",
                "roles": {
                    "prefill": {"replicas": 1, "tensorParallelSize": 2},
                    "decode": {"replicas": 1, "tensorParallelSize": 2},
                },
                "workload": {"inputTokens": 1024, "outputTokens": 256, "targetConcurrency": 16},
                "offload": {"enabled": True, "cpuKvCacheGiB": 16, "prefixCachingEnabled": True},
            }
        )
        expected_blocks = (16 * 1024 * 1024 * 1024) // (131072 * 16)
        self.assertEqual(len(fake.calls["estimate_kv_bytes_per_token"]), 1)
        self.assertEqual(fake.calls["HostOffloadConfig"][-1]["num_host_blocks"], expected_blocks)
        self.assertEqual(fake.calls["EngineReplayRunnerFactory"][-1]["determinism"], "canonical_v1")
        self.assertEqual(rep["totalGpus"], 4)
        self.assertEqual(rep["offload"]["kvCacheBytesPerToken"], 131072)
        self.assertAlmostEqual(rep["prefixCacheReusedRatio"], 0.65)
        self.assertEqual(rep["requestAccounting"]["offloadedTokens"], 24576)

        # Explicit kvCacheBytesPerToken skips estimate_kv_bytes_per_token.
        b.replay(
            {
                "model": "Qwen/Qwen3-8B",
                "engine": "vllm",
                "workload": {"inputTokens": 512, "outputTokens": 128, "targetConcurrency": 8},
                "offload": {
                    "enabled": True,
                    "cpuKvCacheGiB": 8,
                    "kvCacheBytesPerToken": 65536,
                    "prefixCachingEnabled": True,
                },
            }
        )
        self.assertEqual(len(fake.calls["estimate_kv_bytes_per_token"]), 1)
        self.assertEqual(
            fake.calls["HostOffloadConfig"][-1]["num_host_blocks"],
            (8 * 1024 * 1024 * 1024) // (65536 * 16),
        )

    def test_offload_validation_rejects_non_vllm_and_missing_prefix_cache(self) -> None:
        fake = _FakeRecordingSDK()
        b = bridge.AISimulateBridge(sdk_loader=fake.make_bundle)

        for eng in ("sglang", "trtllm"):
            with self.assertRaises(bridge.BridgeValidationError) as ctx:
                b.replay(
                    {
                        "model": "Qwen/Qwen3-8B",
                        "engine": eng,
                        "offload": {"enabled": True, "cpuKvCacheGiB": 16, "prefixCachingEnabled": True},
                    }
                )
            self.assertEqual(ctx.exception.status, 422)
            self.assertEqual(ctx.exception.code, "invalid_offload_config")

        with self.assertRaises(bridge.BridgeValidationError) as ctx:
            b.recommend(
                {
                    "model": "Qwen/Qwen3-8B",
                    "searchSpace": {"engines": ["vllm", "sglang"]},
                    "offload": {"enabled": True, "cpuKvCacheGiB": 16, "prefixCachingEnabled": True},
                }
            )
        self.assertEqual(ctx.exception.status, 422)
        self.assertEqual(ctx.exception.code, "invalid_offload_config")

        with self.assertRaises(bridge.BridgeValidationError) as ctx:
            b.replay(
                {
                    "model": "Qwen/Qwen3-8B",
                    "engine": "vllm",
                    "offload": {"enabled": True, "cpuKvCacheGiB": 16, "prefixCachingEnabled": False},
                }
            )
        self.assertEqual(ctx.exception.status, 422)
        self.assertEqual(ctx.exception.code, "invalid_offload_config")

        with self.assertRaises(bridge.BridgeValidationError) as ctx:
            b.replay(
                {
                    "model": "Qwen/Qwen3-8B",
                    "engine": "vllm",
                    "offload": {"enabled": True, "cpuKvCacheGiB": 0, "prefixCachingEnabled": True},
                }
            )
        self.assertEqual(ctx.exception.status, 422)
        self.assertEqual(ctx.exception.code, "invalid_offload_config")

    def test_recommend_passes_sla_to_sweeper_and_returns_dynamo_candidates(self) -> None:
        fake = _FakeRecordingSDK()
        b = bridge.AISimulateBridge(sdk_loader=fake.make_bundle)

        rec = b.recommend(
            {
                "model": "Qwen/Qwen3-8B",
                "gpuSku": "H100-80GB",
                "objective": "find_configuration",
                "strategy": "pareto",
                "workload": {"inputTokens": 512, "outputTokens": 128, "targetConcurrency": 16},
                "sla": {
                    "ttftTargetMs": 40.0,
                    "tpotTargetMs": 12.0,
                    "itlTargetMs": 15.0,
                    "e2eTargetMs": 1500.0,
                },
                "maxCandidates": 4,
            }
        )
        sc = fake.calls["SmartSearchConfig"][-1]
        self.assertEqual(sc["ttft_target_ms"], 40.0)
        self.assertEqual(sc["tpot_target_ms"], 12.0)
        self.assertEqual(sc["itl_target_ms"], 15.0)
        self.assertEqual(sc["e2e_target_ms"], 1500.0)
        self.assertEqual(fake.calls["Sweeper"][-1]["determinism"], "canonical_v1")

        self.assertEqual(len(rec["candidates"]), 2)
        disagg, agg = rec["candidates"]
        self.assertEqual(disagg["rank"], 1)
        self.assertEqual(disagg["preset"], "dynamo-disagg")
        self.assertIn("prefill", disagg["roles"])
        self.assertIn("decode", disagg["roles"])
        self.assertTrue(disagg["slaMet"])
        self.assertEqual(disagg["scoreSource"], "aisimulate")
        self.assertIn("disaggregated_prefill_decode", disagg["establishedOptimizations"])
        self.assertTrue(disagg.get("selectionReason"))
        self.assertNotIn("alternativeReason", disagg)

        self.assertEqual(agg["rank"], 2)
        self.assertEqual(agg["preset"], "dynamo-agg")
        self.assertIn("worker", agg["roles"])
        self.assertFalse(agg["slaMet"])
        self.assertEqual(agg["scoreSource"], "aisimulate")
        self.assertTrue(agg.get("alternativeReason"))
        self.assertNotIn("selectionReason", agg)

    def test_joint_search_defaults_tie_break_exclusion_and_adaptation_replay(self) -> None:
        # 1. Joint search across all 3 presets + optional vLLM CPU KV offload.
        class _JointSDK(_FakeRecordingSDK):
            def __init__(self, *, return_candidates=None, replay_override=None):
                super().__init__()
                self.return_candidates = return_candidates
                self.replay_override = replay_override
                self.replay_calls = []

            def make_bundle(self) -> bridge.SDKBundle:
                base = super().make_bundle()
                outer = self

                class _CustomRunner:
                    def __init__(self, spec):
                        self.spec = spec

                    def run(self, spec=None):
                        active = spec or self.spec
                        outer.replay_calls.append(active)
                        if outer.replay_override is not None:
                            return outer.replay_override(active)
                        return {
                            "engine_version": "0.8.4",
                            "gpu_sku": getattr(active, "gpu_sku", "H100-80GB"),
                            "total_gpus": 2,
                            "ttft_ms": 20.0,
                            "tpot_ms": 8.0,
                            "itl_ms": 8.4,
                            "e2e_ms": 1036.0,
                            "throughput_tokens_per_sec": 2200.0,
                            "request_rate_rps": 17.2,
                            "prefix_cache_reused_ratio": 0.4,
                            "warnings": [],
                        }

                class _CustomFactory:
                    def __init__(self, determinism="canonical_v1"):
                        self.determinism = determinism

                    def create(self, spec):
                        return _CustomRunner(spec)

                class _CustomSweeper:
                    def __init__(self, runner_factory, config=None):
                        self.config = config

                    def run(self, config):
                        if outer.return_candidates is not None:
                            return {"candidates": outer.return_candidates(config), "warnings": []}
                        offload_active = getattr(config, "host_offload", None) is not None
                        return {
                            "candidates": [
                                {
                                    "preset": "dynamo-agg",
                                    "engine": config.engines[0],
                                    "quantization": "bf16",
                                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                                    "total_gpus": 2,
                                    "predicted_metrics": {
                                        "ttft_ms": 40.0,
                                        "tpot_ms": 11.0,
                                        "itl_ms": 11.4,
                                        "e2e_ms": 1440.0,
                                        "throughput_tokens_per_sec": 1600.0 if not offload_active else 1850.0,
                                        "request_rate_rps": 12.5,
                                    },
                                },
                                {
                                    "preset": "dynamo-kv-router",
                                    "engine": config.engines[0],
                                    "quantization": "bf16",
                                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                                    "total_gpus": 2,
                                    "predicted_metrics": {
                                        "ttft_ms": 34.0,
                                        "tpot_ms": 10.5,
                                        "itl_ms": 10.9,
                                        "e2e_ms": 1368.0,
                                        "throughput_tokens_per_sec": 1750.0 if not offload_active else 2050.0,
                                        "request_rate_rps": 13.7,
                                    },
                                },
                                {
                                    "preset": "dynamo-disagg",
                                    "engine": config.engines[0],
                                    "quantization": "bf16",
                                    "roles": {
                                        "prefill": {"replicas": 1, "tensorParallelSize": 2},
                                        "decode": {"replicas": 1, "tensorParallelSize": 2},
                                    },
                                    "total_gpus": 4,
                                    "predicted_metrics": {
                                        "ttft_ms": 28.0,
                                        "tpot_ms": 9.0,
                                        "itl_ms": 9.4,
                                        "e2e_ms": 1171.0,
                                        "throughput_tokens_per_sec": 2400.0 if not offload_active else 2600.0,
                                        "request_rate_rps": 18.8,
                                    },
                                },
                            ],
                            "warnings": [],
                        }

                return bridge.SDKBundle(
                    check_support=base.check_support,
                    get_model_config_from_model_path=base.get_model_config_from_model_path,
                    EngineReplayRunner=_CustomRunner,
                    EngineReplayRunnerFactory=_CustomFactory,
                    ReplaySpec=base.ReplaySpec,
                    HostOffloadConfig=base.HostOffloadConfig,
                    estimate_kv_bytes_per_token=base.estimate_kv_bytes_per_token,
                    Sweeper=_CustomSweeper,
                    SmartSearchConfig=base.SmartSearchConfig,
                    version=base.version,
                )

        joint_sdk = _JointSDK()
        jb = bridge.AISimulateBridge(sdk_loader=joint_sdk.make_bundle)
        res = jb.recommend({"model": "Qwen/Qwen3-8B", "jointSearch": True, "maxCandidates": 8})
        presets_seen = {c["preset"] for c in res["candidates"]}
        self.assertEqual(presets_seen, {"dynamo-agg", "dynamo-kv-router", "dynamo-disagg"})
        self.assertTrue(any(c.get("offload", {}).get("enabled") for c in res["candidates"]))
        self.assertEqual(len(joint_sdk.calls["SmartSearchConfig"]), 2)
        self.assertEqual(joint_sdk.calls["SmartSearchConfig"][0]["workload"]["inputTokens"], 1024)
        self.assertEqual(joint_sdk.calls["SmartSearchConfig"][0]["workload"]["outputTokens"], 128)
        self.assertEqual(joint_sdk.calls["SmartSearchConfig"][0]["workload"]["cachedPrefixTokens"], 0)
        self.assertEqual(joint_sdk.calls["SmartSearchConfig"][0]["workload"]["targetConcurrency"], 10)
        self.assertEqual(joint_sdk.calls["SmartSearchConfig"][0]["search_space"]["maxTotalGpus"], 32)
        joined_defaults = "\n".join(res.get("defaultsApplied", []))
        self.assertIn("inputTokens=1024", joined_defaults)
        self.assertIn("outputTokens=128", joined_defaults)
        self.assertIn("cachedPrefixTokens=0", joined_defaults)
        self.assertIn("targetConcurrency=10", joined_defaults)
        self.assertIn("maxTotalGpus=32", joined_defaults)
        self.assertIn("not observed", joined_defaults)

        # sglang jointSearch must not create an offload pass.
        sglang_sdk = _JointSDK()
        sb = bridge.AISimulateBridge(sdk_loader=sglang_sdk.make_bundle)
        sglang_res = sb.recommend({"model": "Qwen/Qwen3-8B", "engine": "sglang", "jointSearch": True})
        self.assertEqual(len(sglang_sdk.calls["SmartSearchConfig"]), 1)
        self.assertFalse(any(c.get("offload", {}).get("enabled") for c in sglang_res["candidates"]))

        # QPS-only leaves targetConcurrency unset; both set returns 400 invalid_workload.
        qps_sdk = _JointSDK()
        qb = bridge.AISimulateBridge(sdk_loader=qps_sdk.make_bundle)
        qb.recommend({"model": "Qwen/Qwen3-8B", "workload": {"targetRequestRate": 5.5}})
        wl_sent = qps_sdk.calls["SmartSearchConfig"][-1]["workload"]
        self.assertNotIn("targetConcurrency", wl_sent)
        self.assertEqual(wl_sent["targetRequestRate"], 5.5)
        with self.assertRaises(bridge.BridgeValidationError) as wl_err:
            qb.recommend({"model": "Qwen/Qwen3-8B", "workload": {"targetConcurrency": 4, "targetRequestRate": 2.0}})
        self.assertEqual(wl_err.exception.status, 400)
        self.assertEqual(wl_err.exception.code, "invalid_workload")

        # 2. 1-decimal score tie-break favors more establishedOptimizations.
        tie_sdk = _JointSDK(
            return_candidates=lambda _cfg: [
                {
                    "preset": "dynamo-agg",
                    "engine": "vllm",
                    "quantization": "bf16",
                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                    "total_gpus": 2,
                    "score": 99.44,
                    "established_optimizations": ["cpu_kv_offload"],  # must be stripped because offload is absent
                    "predicted_metrics": {
                        "ttft_ms": 20.0,
                        "tpot_ms": 8.0,
                        "itl_ms": 8.4,
                        "e2e_ms": 1036.0,
                        "throughput_tokens_per_sec": 2000.0,
                        "request_rate_rps": 15.6,
                    },
                },
                {
                    "preset": "dynamo-kv-router",
                    "engine": "vllm",
                    "quantization": "bf16",
                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                    "total_gpus": 2,
                    "score": 99.41,
                    "offload": {"enabled": True, "cpuKvCacheGiB": 64, "prefixCachingEnabled": True},
                    "predicted_metrics": {
                        "ttft_ms": 21.0,
                        "tpot_ms": 8.1,
                        "itl_ms": 8.5,
                        "e2e_ms": 1050.0,
                        "throughput_tokens_per_sec": 1950.0,
                        "request_rate_rps": 15.2,
                    },
                },
            ]
        )
        tb = bridge.AISimulateBridge(sdk_loader=tie_sdk.make_bundle)
        tie_res = tb.recommend({"model": "Qwen/Qwen3-8B", "jointSearch": False})
        self.assertEqual(tie_res["candidates"][0]["preset"], "dynamo-kv-router")
        self.assertEqual(tie_res["candidates"][0]["score"], 99.41)
        self.assertIn("cpu_kv_offload", tie_res["candidates"][0]["establishedOptimizations"])
        self.assertIn("kv_aware_routing", tie_res["candidates"][0]["establishedOptimizations"])
        self.assertIn("1-decimal tie-break", tie_res["candidates"][0]["selectionReason"])
        self.assertEqual(tie_res["candidates"][1]["preset"], "dynamo-agg")
        self.assertNotIn("establishedOptimizations", tie_res["candidates"][1])
        self.assertIn("fewer established optimizations", tie_res["candidates"][1]["alternativeReason"])

        # 3. Out-of-bounds candidates excluded cleanly; zero survivors returns [] + warnings (no fabrication).
        oob_sdk = _JointSDK(
            return_candidates=lambda _cfg: [
                {
                    "preset": "bogus-preset",
                    "engine": "vllm",
                    "total_gpus": 2,
                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                    "predicted_metrics": {"ttft_ms": 10, "tpot_ms": 5, "itl_ms": 5, "e2e_ms": 600, "throughput_tokens_per_sec": 1000, "request_rate_rps": 8},
                },
                {
                    "preset": "dynamo-agg",
                    "engine": "vllm",
                    "total_gpus": 8,
                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 4}},
                    "predicted_metrics": {"ttft_ms": 10, "tpot_ms": 5, "itl_ms": 5, "e2e_ms": 600, "throughput_tokens_per_sec": 1000, "request_rate_rps": 8},
                },
                {
                    "preset": "dynamo-agg",
                    "engine": "sglang",
                    "total_gpus": 2,
                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                    "offload": {"enabled": True, "cpuKvCacheGiB": 32, "prefixCachingEnabled": True},
                    "predicted_metrics": {"ttft_ms": 10, "tpot_ms": 5, "itl_ms": 5, "e2e_ms": 600, "throughput_tokens_per_sec": 1000, "request_rate_rps": 8},
                },
            ]
        )
        ob = bridge.AISimulateBridge(sdk_loader=oob_sdk.make_bundle)
        oob_res = ob.recommend(
            {
                "model": "Qwen/Qwen3-8B",
                "searchSpace": {
                    "engines": ["vllm", "sglang"],
                    "maxTotalGpus": 4,
                    "worker": {"tensorParallelSize": {"min": 1, "max": 2}},
                },
            }
        )
        self.assertEqual(oob_res["candidates"], [])
        self.assertEqual(len(oob_res["excludedCandidates"]), 3)
        self.assertTrue(any("zero candidates satisfied" in w for w in oob_res["warnings"]))

        # 4. Expanded strategies accepted and unknown strategy rejected with 400.
        for strat in ("throughput_per_gpu", "e2e_latency", "throughput"):
            sr = jb.recommend({"model": "Qwen/Qwen3-8B", "strategy": strat})
            self.assertEqual(sr["strategy"], strat)
        with self.assertRaises(bridge.BridgeValidationError) as strat_err:
            jb.recommend({"model": "Qwen/Qwen3-8B", "strategy": "not_a_strategy"})
        self.assertEqual(strat_err.exception.status, 400)
        self.assertEqual(strat_err.exception.code, "invalid_strategy")

        # 5. validateAdaptations replays capacity-adapted candidates and excludes SLA violators.
        def _replay_override(active):
            if active.preset == "dynamo-disagg":
                return {
                    "total_gpus": 4,
                    "ttft_ms": 999.0,  # violates SLA
                    "tpot_ms": 50.0,
                    "itl_ms": 52.0,
                    "e2e_ms": 7000.0,
                    "throughput_tokens_per_sec": 500.0,
                    "request_rate_rps": 3.0,
                }
            return {
                "total_gpus": 2,
                "ttft_ms": 20.0,
                "tpot_ms": 8.0,
                "itl_ms": 8.4,
                "e2e_ms": 1036.0,
                "throughput_tokens_per_sec": 2200.0,
                "request_rate_rps": 17.2,
            }

        adapt_sdk = _JointSDK(
            return_candidates=lambda _cfg: [
                {
                    "preset": "dynamo-agg",
                    "engine": "vllm",
                    "quantization": "bf16",
                    "capacityAdapted": True,
                    "roles": {"worker": {"replicas": 2, "tensorParallelSize": 1}},
                    "total_gpus": 2,
                    "predicted_metrics": {"ttft_ms": 25, "tpot_ms": 9, "itl_ms": 9.4, "e2e_ms": 1170, "throughput_tokens_per_sec": 1900, "request_rate_rps": 14.8},
                },
                {
                    "preset": "dynamo-disagg",
                    "engine": "vllm",
                    "quantization": "bf16",
                    "capacityAdapted": True,
                    "roles": {
                        "prefill": {"replicas": 1, "tensorParallelSize": 2},
                        "decode": {"replicas": 1, "tensorParallelSize": 2},
                    },
                    "total_gpus": 4,
                    "predicted_metrics": {"ttft_ms": 25, "tpot_ms": 9, "itl_ms": 9.4, "e2e_ms": 1170, "throughput_tokens_per_sec": 2500, "request_rate_rps": 19.5},
                },
            ],
            replay_override=_replay_override,
        )
        ab = bridge.AISimulateBridge(sdk_loader=adapt_sdk.make_bundle)
        adapt_res = ab.recommend(
            {
                "model": "Qwen/Qwen3-8B",
                "validateAdaptations": True,
                "sla": {"ttftTargetMs": 100.0},
            }
        )
        self.assertEqual(len(adapt_sdk.replay_calls), 2)
        self.assertEqual([c["preset"] for c in adapt_res["candidates"]], ["dynamo-agg"])
        self.assertIn("replay-verified adapted topology", adapt_res["candidates"][0]["notes"])
        self.assertEqual(len(adapt_res["excludedCandidates"]), 1)
        self.assertIn("violated SLA", adapt_res["excludedCandidates"][0]["reason"])

    def test_http_server_routes_optional_auth_body_cap_and_redaction(self) -> None:
        fake = _FakeRecordingSDK()
        b = bridge.AISimulateBridge(sdk_loader=fake.make_bundle, extra_secrets=("bridge-secret-token",))
        srv = bridge.make_http_server("127.0.0.1", 0, b, auth_token="bridge-secret-token")
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{srv.server_port}"
        try:
            # /health stays accessible without auth token.
            st, body = _http_call(f"{base_url}/health")
            self.assertEqual(st, 200)
            self.assertTrue(body["available"])

            # /v1/* rejects missing and wrong Bearer token with 401.
            payload = json.dumps({"model": "Qwen/Qwen3-8B"}).encode("utf-8")
            st, _ = _http_call(f"{base_url}/v1/support", method="POST", body=payload, headers={"Content-Type": "application/json"})
            self.assertEqual(st, 401)
            st, _ = _http_call(
                f"{base_url}/v1/support",
                method="POST",
                body=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
            )
            self.assertEqual(st, 401)

            auth_headers = {
                "Content-Type": "application/json",
                "Authorization": "Bearer bridge-secret-token",
            }
            st, sup = _http_call(f"{base_url}/v1/support", method="POST", body=payload, headers=auth_headers)
            self.assertEqual(st, 200)
            self.assertTrue(sup["supported"])

            st, rep = _http_call(f"{base_url}/v1/replay", method="POST", body=payload, headers=auth_headers)
            self.assertEqual(st, 200)
            self.assertEqual(rep["runtimeProfile"], bridge.RUNTIME_PROFILE)

            st, rec = _http_call(f"{base_url}/v1/recommend", method="POST", body=payload, headers=auth_headers)
            self.assertEqual(st, 200)
            self.assertEqual(len(rec["candidates"]), 2)

            # Request body larger than 1 MiB returns 413 with Connection: close.
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            try:
                conn.putrequest("POST", "/v1/replay")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Authorization", "Bearer bridge-secret-token")
                conn.putheader("Content-Length", str(bridge.MAX_REQUEST_BYTES + 16))
                conn.endheaders()
                resp = conn.getresponse()
                err = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 413)
                self.assertEqual(err["code"], "request_too_large")
                self.assertEqual(resp.getheader("Connection"), "close")
            finally:
                conn.close()
        finally:
            srv.shutdown()
            srv.server_close()

        # HTTP 500 redacts upstream secrets and the configured bridge token.
        leaky_http = _FakeRecordingSDK(raise_secret_on_replay=True)
        leaky_srv = bridge.make_http_server(
            "127.0.0.1",
            0,
            bridge.AISimulateBridge(sdk_loader=leaky_http.make_bundle, extra_secrets=("bridge-secret-token",)),
            auth_token="bridge-secret-token",
        )
        t_leak = threading.Thread(target=leaky_srv.serve_forever, daemon=True)
        t_leak.start()
        try:
            st, err = _http_call(
                f"http://127.0.0.1:{leaky_srv.server_port}/v1/replay",
                method="POST",
                body=json.dumps({"model": "Qwen/Qwen3-8B"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer bridge-secret-token",
                },
            )
            self.assertEqual(st, 500)
            self.assertEqual(err["code"], "bridge_error")
            self.assertNotIn("hf_1234567890abcdef", err["error"])
            self.assertNotIn("topsecret", err["error"])
            self.assertNotIn("supersecrettoken", err["error"])
            self.assertNotIn("bridge-secret-token", err["error"])
            self.assertIn("[REDACTED", err["error"])
        finally:
            leaky_srv.shutdown()
            leaky_srv.server_close()

        # Unavailable SDK returns 503 JSON on /health and /v1/replay.
        unavail_srv = bridge.make_http_server("127.0.0.1", 0, bridge.AISimulateBridge(sdk_loader=_unavailable_loader))
        t2 = threading.Thread(target=unavail_srv.serve_forever, daemon=True)
        t2.start()
        try:
            u_base = f"http://127.0.0.1:{unavail_srv.server_port}"
            st, body = _http_call(f"{u_base}/health")
            self.assertEqual(st, 503)
            self.assertEqual(body["status"], "unavailable")
            st, body = _http_call(
                f"{u_base}/v1/replay",
                method="POST",
                body=json.dumps({"model": "Qwen/Qwen3-8B"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st, 503)
            self.assertEqual(body["status"], "unavailable")
        finally:
            unavail_srv.shutdown()
            unavail_srv.server_close()

    def test_stdio_roundtrip_size_limit_redaction_and_real_cli(self) -> None:
        fake = _FakeRecordingSDK()
        b = bridge.AISimulateBridge(sdk_loader=fake.make_bundle)

        for action, payload in (
            ("health", {}),
            ("support", {"model": "Qwen/Qwen3-8B"}),
            ("replay", {"model": "Qwen/Qwen3-8B", "workload": {"inputTokens": 256, "outputTokens": 64}}),
            ("recommend", {"model": "Qwen/Qwen3-8B"}),
        ):
            out = io.StringIO()
            rc = bridge.run_stdio(b, io.BytesIO(json.dumps({"action": action, "payload": payload}).encode()), out)
            self.assertEqual(rc, 0)
            env = json.loads(out.getvalue())
            self.assertTrue(env["ok"])
            self.assertIsNotNone(env["data"])
            self.assertEqual(env["error"], "")

        # Oversized stdin envelope rejected cleanly.
        out = io.StringIO()
        oversized = b'{"action":"replay","payload":{"model":"' + (b"x" * (bridge.MAX_REQUEST_BYTES + 10)) + b'"}}'
        rc = bridge.run_stdio(b, io.BytesIO(oversized), out)
        self.assertEqual(rc, 1)
        env = json.loads(out.getvalue())
        self.assertFalse(env["ok"])
        self.assertEqual(env["code"], "request_too_large")

        # Secrets in upstream exceptions are redacted in stdio error envelope.
        leaky = _FakeRecordingSDK(raise_secret_on_replay=True)
        out = io.StringIO()
        rc = bridge.run_stdio(
            bridge.AISimulateBridge(sdk_loader=leaky.make_bundle),
            io.BytesIO(json.dumps({"action": "replay", "payload": {"model": "Qwen/Qwen3-8B"}}).encode()),
            out,
        )
        self.assertEqual(rc, 1)
        env = json.loads(out.getvalue())
        self.assertFalse(env["ok"])
        self.assertNotIn("hf_1234567890abcdef", env["error"])
        self.assertNotIn("topsecret", env["error"])
        self.assertNotIn("supersecrettoken", env["error"])
        self.assertIn("[REDACTED", env["error"])

        # Real CLI invocation without aisimulate installed returns clean JSON.
        proc = subprocess.run(
            [sys.executable, str(BRIDGE_DIR / "bridge.py"), "--stdio"],
            input=json.dumps({"action": "health", "payload": {}}).encode("utf-8"),
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        cli_env = json.loads(proc.stdout.decode("utf-8"))
        self.assertTrue(cli_env["ok"])
        self.assertEqual(cli_env["data"]["status"], "unavailable")
        self.assertFalse(cli_env["data"]["available"])
        self.assertEqual(cli_env["code"], "sdk_unavailable")

    def test_wide_ep_honest_unsupported_and_opt_in_behavior(self) -> None:
        fake = _FakeRecordingSDK()
        b = bridge.AISimulateBridge(sdk_loader=fake.make_bundle)

        # 1. support() accepts dynamo-wide-ep cleanly and returns honest supported=False when SDK lacks it.
        sup = b.support(
            {
                "model": "deepseek-ai/DeepSeek-R1",
                "gpuSku": "H100-80GB",
                "engine": "vllm",
                "preset": "dynamo-wide-ep",
            }
        )
        self.assertFalse(sup["supported"])
        self.assertIn("dynamo-wide-ep", sup["reason"])
        self.assertNotIn("dynamo-wide-ep", sup["supportedTopologies"])

        # 2. replay() refuses to fabricate Wide-EP metrics when SDK lacks support.
        with self.assertRaises(bridge.BridgeValidationError) as ctx:
            b.replay(
                {
                    "model": "deepseek-ai/DeepSeek-R1",
                    "preset": "dynamo-wide-ep",
                    "engine": "vllm",
                    "roles": {
                        "worker": {
                            "replicas": 1,
                            "tensorParallelSize": 2,
                            "dataParallelSize": 2,
                            "expertParallelSize": 4,
                            "dpAttention": True,
                            "wideEpBackend": "deepep",
                            "wideEpNumSlots": 16,
                        }
                    },
                }
            )
        self.assertEqual(ctx.exception.status, 422)
        self.assertEqual(ctx.exception.code, "unsupported_topology")

        # 3. recommend() with explicit dynamo-wide-ep returns empty candidates + warning reason.
        rec_wide = b.recommend({"model": "deepseek-ai/DeepSeek-R1", "preset": "dynamo-wide-ep"})
        self.assertEqual(rec_wide["candidates"], [])
        self.assertTrue(any("dynamo-wide-ep" in w for w in rec_wide["warnings"]))

        # 4. Default recommend() never auto-selects dynamo-wide-ep.
        b.recommend({"model": "Qwen/Qwen3-8B"})
        self.assertNotIn("dynamo-wide-ep", fake.calls["SmartSearchConfig"][-1]["presets"])

        # 5. Unknown wideEpBackend fails validation cleanly with 422 invalid_roles.
        with self.assertRaises(bridge.BridgeValidationError) as ctx_bad:
            b.replay(
                {
                    "model": "Qwen/Qwen3-8B",
                    "preset": "dynamo-wide-ep",
                    "roles": {"worker": {"replicas": 1, "tensorParallelSize": 2, "wideEpBackend": "invalid"}},
                }
            )
        self.assertEqual(ctx_bad.exception.status, 422)
        self.assertEqual(ctx_bad.exception.code, "invalid_roles")

        # 6. Boolean check_support without preset/topology parameter returns honest supported=False.
        bool_bundle = fake.make_bundle()
        bool_only = bridge.SDKBundle(
            check_support=lambda model, gpu_sku: True,
            get_model_config_from_model_path=bool_bundle.get_model_config_from_model_path,
            EngineReplayRunner=bool_bundle.EngineReplayRunner,
            EngineReplayRunnerFactory=bool_bundle.EngineReplayRunnerFactory,
            ReplaySpec=bool_bundle.ReplaySpec,
            HostOffloadConfig=bool_bundle.HostOffloadConfig,
            estimate_kv_bytes_per_token=bool_bundle.estimate_kv_bytes_per_token,
            Sweeper=bool_bundle.Sweeper,
            SmartSearchConfig=bool_bundle.SmartSearchConfig,
            version="0.13.0",
        )
        sup_bool = bridge.AISimulateBridge(sdk_loader=lambda: bool_only).support(
            {"model": "deepseek-ai/DeepSeek-R1", "preset": "dynamo-wide-ep"}
        )
        self.assertFalse(sup_bool["supported"])
        self.assertIn("0.13.0", sup_bool["reason"])

        # 7. When an SDK explicitly advertises dynamo-wide-ep, support() returns supported=True.
        wide_bundle = fake.make_bundle()
        wide_sdk = bridge.SDKBundle(
            check_support=lambda **kwargs: {
                "supported": True,
                "supported_topologies": ["dynamo-agg", "dynamo-wide-ep"],
                "gpu_sku": kwargs.get("gpu_sku", "H100-80GB"),
            },
            get_model_config_from_model_path=wide_bundle.get_model_config_from_model_path,
            EngineReplayRunner=wide_bundle.EngineReplayRunner,
            EngineReplayRunnerFactory=wide_bundle.EngineReplayRunnerFactory,
            ReplaySpec=wide_bundle.ReplaySpec,
            HostOffloadConfig=wide_bundle.HostOffloadConfig,
            estimate_kv_bytes_per_token=wide_bundle.estimate_kv_bytes_per_token,
            Sweeper=wide_bundle.Sweeper,
            SmartSearchConfig=wide_bundle.SmartSearchConfig,
            version="0.14.0",
        )
        sup_ok = bridge.AISimulateBridge(sdk_loader=lambda: wide_sdk).support(
            {"model": "deepseek-ai/DeepSeek-R1", "preset": "dynamo-wide-ep"}
        )
        self.assertTrue(sup_ok["supported"])
        self.assertIn("dynamo-wide-ep", sup_ok["supportedTopologies"])


if __name__ == "__main__":
    unittest.main()

<div align="center">

<a href="https://gpuvortex.ai/zh/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
    <img src="docs/assets/logo-light.svg" alt="GPUVortex" width="258" />
  </picture>
</a>

**原生面向 NVIDIA Dynamo 分布式推理的云原生 Go 控制面**

[English](README.md) | [简体中文](README_CN.md) · [官方网站](https://gpuvortex.ai/zh/) · [技术文档](https://gpuvortex.ai/zh/docs/) · [MCP 指南](docs/mcp.md) · [Helm Chart](charts/gpuvortex/README.md) · [企业服务](https://gpuvortex.ai/zh/enterprise/)

[![Release v0.3.0](https://img.shields.io/badge/Release-v0.3.0-593582.svg)](https://github.com/gpuvortex/gpuvortex/releases/tag/v0.3.0)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-593582.svg)](LICENSE)
[![Go 1.25](https://img.shields.io/badge/Go-1.25-00ADD8.svg)](go.mod)
[![React 19](https://img.shields.io/badge/UI-React_19_+_Signal_UI-1E8E8E.svg)](docs/design/signal-ui.md)
[![MCP Server](https://img.shields.io/badge/MCP-30_tools_/_4_profiles-176448.svg)](docs/mcp.md)

</div>

---

**GPUVortex** 是一个使用 **Go 1.25**（标准库 `net/http`，安全基线包含 `golang.org/x/oauth2 v0.27.0` 与 `golang.org/x/net v0.55.0`）与 **React 19 + TypeScript**（`web/`）从零打造的开源 Kubernetes 控制面，原生面向 **NVIDIA Dynamo**（`nvidia.com/v1beta1` `DynamoGraphDeployment`）分布式大模型推理工作负载。

它摒弃了臃肿的多租户消费门户、重型 Python 守护进程和外部包装 CLI，最终编译为**单一静态 Go 二进制**（约 `45.6–48.5 MiB`，严格 `< 50 MiB`，内置完整 `k8s.io/client-go`、纯 Go SQLite schema **v9**、确定性根因诊断引擎与无状态 **30 工具 MCP Server**）并搭配浅色优先的 **Signal UI** 管理员控制台——覆盖无状态集群预探测与 PVC 纳管、内置 + 自定义模型目录、**AISimulate `0.13.0`** 拓扑感知联合搜索、**vLLM / SGLang / TensorRT-LLM** P/D 分离与显式 `dynamo-wide-ep` MoE 编排、**AIPerf `0.14.0`** 压测评估与 SLO 拐点分析，以及真实 `batch/v1` 模型缓存 Job。

| Signal UI — 浅色模式（`#F7F7F2`）· 遥测概览 | Signal UI — 暗黑模式（`#16151A`）· 集群与节点诊断 |
| :---: | :---: |
| ![GPUVortex Signal UI 浅色模式 — 遥测概览](docs/assets/console-light.png) | ![GPUVortex Signal UI 暗黑模式 — 集群与节点诊断](docs/assets/console-dark.png) |

| Signal UI — Estimator · AISimulate 拓扑推荐 | Signal UI — Evaluations · 运行后取证与时延拆解 |
| :---: | :---: |
| ![GPUVortex Signal UI — AISimulate 拓扑推荐](docs/assets/estimator-light.png) | ![GPUVortex Signal UI — Evaluations 运行后分析工作台](docs/assets/evaluations-light.png) |

---

## 目录

- [核心特性（`v0.3.0`）](#核心特性v030)
- [适用范围与诚实边界](#适用范围与诚实边界)
- [系统架构与领域边界](#系统架构与领域边界)
- [支持的 Dynamo 拓扑与运行镜像](#支持的-dynamo-拓扑与运行镜像)
- [快速上手（`v0.3.0`）](#快速上手v030)
- [内置 MCP Server](#内置-mcp-server)
- [部署方式（本地热更新 / Docker / Compose / Helm / Kubernetes）](#部署方式本地热更新--docker--compose--helm--kubernetes)
- [环境变量与 CLI 参数参考（`GPUVORTEX_*`）](#环境变量与-cli-参数参考gpuvortex_)
- [REST API 接口参考](#rest-api-接口参考)
- [Signal UI 设计系统](#signal-ui-设计系统)
- [测试与端到端验证](#测试与端到端验证)
- [目录结构](#目录结构)
- [路线图、企业支持与开源协议](#路线图企业支持与开源协议)

---

## 核心特性（`v0.3.0`）

- **拓扑感知 AISimulate `0.13.0` 联合搜索与诚实报错契约**
  - 独立的 Python 标准库桥接服务（`services/aisimulate-bridge/`，Python `>=3.10,<3.14`，`aisimulate==0.13.0`），支持 `http` sidecar（`127.0.0.1:8090`）、`subprocess`（`--stdio`）与本地 `stub` 模式。
  - 支持跨越 `dynamo-agg` / `dynamo-kv-router` / `dynamo-disagg` 与可选 `vllm` CPU KV Offload 的联合搜索（并支持显式 `dynamo-wide-ep` 选项），提供 1 位小数平局决胜、合成默认值（`1024/128/0/10/32`：`inputTokens`/`outputTokens`/`cachedPrefixTokens`/`targetConcurrency`/`maxTotalGpus`）、`ValidateAdaptations` 回放复核，以及结构化 `score`、`scoreSource`、`establishedOptimizations`、`selectionReason`、`alternativeReason`、`excludedCandidates`、`defaultsApplied` 输出。
  - **零启发式兜底**：外部 AISimulate 未配置或不可达时诚实返回 `503 estimate_provider_unavailable`（MCP `unavailable`），绝不伪造估算数值。
- **SQLite v8 持久化部署计划与规划体验升级**
  - 持久化保存 `name`、`status`、`deploymentId`、`estimateRunId`、`workload`、`candidates` 与 `selectedCandidateId`，支持重启恢复与读时终态投影（`GET /api/v1/deployments/plans{,/{id}}`、MCP `deployment_plan_list` / `deployment_plan_get` 以及自动停止轮询的 `SavedPlansPanel`）。
  - 统一 `SimulationLoadField`（Concurrency / QPS 互斥）、KV 父子分组 `OptimizationBreakdown`（NIXL KV / CPU KV Offload）、`CandidateComparisonCards`、`estimateOrigin` 拓扑漂移保护以及 Estimator / Deployments / Evaluations 双向负载继承。
- **显式 `dynamo-wide-ep` MoE 预设与只读模型缓存挂载加固**
  - 新增显式 `dynamo-wide-ep` MoE 预设（`dpAttention`、`wideEpBackend` `deepep`/`nccl`、`wideEpNumSlots`），内置 NVIDIA Hopper/Blackwell SKU 告警、EP 整除（`ep | (tp * dp)`）与显存校验，并强制要求 30 分钟冻结计划（`planId` / `planDigest`）。
  - 加固只读模型缓存挂载：注入 `HF_HOME`、`HF_HUB_CACHE`、`HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`，同时挂载可写 `/tmp/hf-modules` `emptyDir` 临时目录（`HF_MODULES_CACHE`）。
- **无状态只读集群预探测、双模式纳管向导与 PVC 复用**
  - 新增 `POST /api/v1/clusters/probe`，在不持久化 kubeconfig 的前提下执行只读连通性、GPU 盘点、Dynamo 就绪度、`gpuvortex-storage` 既有 PVC 发现、`gpuvortex-hf-token` Secret 存在性检查（绝不返回值）与监控栈探测。
  - 前端 `ClusterRegisterWizard` 提供 Basic/Advanced 双模式切换、自动预探测、既有 PVC 复用与纳管后自动扫描；MCP 新增 `cluster_readiness_probe`。
- **SQLite v9 自定义模型目录与 100% 前端内置模型目录**
  - 新增 `internal/catalog` 包与 SQLite v9 `model_catalog_entries` 表，提供 CRUD REST API（`/api/v1/catalog/models`）、MCP `catalog_model_list`，并接入 `EstimateCapacityWithCatalog` 的 `parameters_b` 参数量查询。
  - 内置 100% 前端静态模型目录，配套内联 SVG 厂商标识（`PublisherLogo`）、`AllFiltersDrawer`、`CustomModelModal` 与跨视图 `ModelPickerModal`。
- **生产级 Kubernetes、真实 `batch/v1` 缓存 Job 与 AIPerf `0.14.0` 评估**
  - 节点预检区分静态/条件污点并自动注入安全容忍；独立 P/D 角色、重名锁、评估态自动扩缩容门禁（默认关闭）、运行时 diff 补丁（默认 `dry_run: true`，保护 `valueFrom` Secret 环境变量）、脱敏诊断（`internal/redact`）、真实 `batch/v1` 下载/删除 Job（`nfs` 自愈，`local-disk` 绝不自愈）、`Lease` 命名空间池（`gpuvortex-run-pool-*`）、孤儿保护及超时异步删除（`202 deleting`）。
  - 支持 `incluster` 临时 AIPerf `0.14.0` runner Pod 与本地 `stub` 模式（4 组内置轨迹）、Prometheus/DCGM 遥测（含时钟偏移守卫与 DRA 归因）、纯 Go 零 LLM 四阶段确定性取证（严格隔离全图非可加尾延迟百分位）、1–20 次运行 SLO 拐点对比与严格 CSP 离线 HTML 报告。
- **内置纯 Go 无状态 MCP Server（30 工具 / 4 Profile）**
  - 通过 Streamable HTTP（`POST /api/mcp`）与本地 stdio（`gpuvortex mcp`）暴露 **4 个 Profile 共 30 个工具**（`core=16`、`storage=6`、`estimate=3`、`simulation=5`），支持管理员会话或可吊销 `gv-tok-*` API Token 鉴权及 7 层安全护栏。详见 [`docs/mcp.md`](docs/mcp.md)。
- **Go 1.25.0 安全基线、Helm v3 Chart 与 7-Job CI**
  - 升级至 Go `1.25.0`（`x/oauth2 v0.27.0`、`x/net v0.55.0`），新增可复用 [`charts/gpuvortex/`](charts/gpuvortex/README.md) Helm v3 Chart，配置 7-Job GitHub Actions CI（含 `helm-lint` 与 3 平台 `< 50 MiB` 体积门禁）以及多架构 GHCR 发布工作流。

---

## 适用范围与诚实边界

| 维度 | `v0.3.0` 实际能力边界 |
| --- | --- |
| **认证模型** | 单管理员控制面（24 小时 HMAC-SHA256 会话 Token + 仅限交互会话管理的可吊销 `gv-tok-*` API Token）。暂不支持多租户 RBAC、OIDC 或 SSO。 |
| **持久化与高可用** | `MemoryStore`（默认）或纯 Go `SQLiteStore`（`modernc.org/sqlite`，WAL 模式，`MaxOpenConns(1)`，**schema v9**）。仅支持单节点控制面（`replicas: 1`、`Recreate`、`ReadWriteOnce` PVC），暂不含 PostgreSQL（`pgx`）或多副本 HA。 |
| **跨命名空间存储** | `gpuvortex-storage` 承载存储卷记录与 `batch/v1` 模型缓存 Job。指定 `modelCacheVolumeId` 时，`RenderDynamoGraph` 以只读方式挂载缓存，设置 `HF_HOME`、`HF_HUB_CACHE`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，并附加可写 `/tmp/hf-modules` `emptyDir` 临时卷（`HF_MODULES_CACHE`），同时写入 `gpuvortex.ai/model-cache-volume` / `gpuvortex.ai/model-cache-namespace: gpuvortex-storage` 注解；`local-disk` 挂载 `hostPath`（`DirectoryOrCreate`），`pvc`/`nfs` 在 `gpuvortex-run-*` Worker PodSpec 中渲染 `persistentVolumeClaim: { claimName: <vol.Name>, readOnly: true }`。`KubeClient.ApplyManifest` **不会**自动跨命名空间镜像/创建 PVC；使用 `pvc`/`nfs` 挂载时需确保工作负载命名空间存在同名 PVC（或使用 `local-disk`）。 |
| **AISimulate（`0.13.0`）** | 外部真实估算需 Python `>=3.10,<3.14` 与 `aisimulate==0.13.0`（`services/aisimulate-bridge/` 的 `http` 或 `subprocess` 模式）。未配置/不可达时返回 `unavailable`（零启发式兜底）；本地默认 `stub` 模式。 |
| **AIPerf（`0.14.0`）** | `incluster` 模式会在目标命名空间拉起 `nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0` Pod，需真实集群与镜像拉取权限；分角色 DCGM 硬件指标与时钟偏移检查需配置 `GPUVORTEX_PROMETHEUS_URL`。本地默认 `stub` 模式。 |
| **打包与 GHCR 标签** | 提供可复用 Helm v3 Chart（[`charts/gpuvortex/`](charts/gpuvortex/README.md)）、`deploy/k8s/` 下 6 份原生 YAML 清单（含可选 `05-aisimulate-sidecar.yaml`），以及多架构（`linux/amd64`、`linux/arm64`）GHCR 发布工作流（`.github/workflows/release-images.yml`），覆盖 `ghcr.io/gpuvortex/gpuvortex` 与 `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge`。`:v0.3.0` GHCR 镜像标签将在推送 `v0.3.0` 标签后由工作流构建发布（请组织管理员在 GitHub Packages 中确认包可见性为 **Public**）。 |
| **前端资源嵌入** | 独立 Go 二进制默认**不内嵌** `web/dist`（仅离线 HTML 报告模板使用 `//go:embed`）。使用预编译二进制时需搭配 `gpuvortex-v0.3.0-web-dist.tar.gz` 与 `GPUVORTEX_STATIC_DIR=web/dist`，或直接使用内置 `/srv/web` 的多阶段 `Dockerfile`。 |

---

## 系统架构与领域边界

```mermaid
flowchart LR
    UI["Signal UI 控制台\n(React 19 + Tailwind v4)"] -->|REST JSON + Bearer Token| API["Go 控制面 (:8080)\ncmd/gpuvortex + internal/server"]
    AGENT["MCP 客户端\n(Claude Code / Codex / Cursor / opencode)"] -->|POST /api/mcp\n(gv-tok-* / Session)| MCP["internal/mcp\n30 tools · 4 profiles"]
    AGENT -->|stdio: gpuvortex mcp| MCP
    API --> MCP
    API --> AUTH["internal/auth\nHMAC 会话 + gv-tok-*"]
    API --> CAT["internal/catalog\n自定义模型目录"]
    API --> CLS["internal/cluster\n预探测、节点与预检"]
    API --> DEP["internal/deployment\nP/D、wide-ep、计划与诊断"]
    API --> STG["internal/storage\nbatch/v1 缓存 Job 与扫描"]
    API --> EST["internal/estimate\nAISimulate 0.13.0 联合搜索"]
    API --> SIM["internal/simulation & evaluation\nAIPerf 0.14.0、取证与 SLO"]
    API --> TEL["internal/telemetry\n概览、监控发现与 Prometheus/DCGM"]
    EST -->|HTTP sidecar / stdio| BRIDGE["services/aisimulate-bridge\nPython stdlib + aisimulate==0.13.0"]
    CLS & DEP & STG & CAT & EST & SIM & AUTH --> STORE["internal/store\nMemoryStore / SQLiteStore v9"]
    CLS & DEP & STG & SIM & TEL --> K8S["internal/k8s\nStubClient / KubeClient + Lease 池"]
    K8S -->|gpuvortex-run-* & gpuvortex-storage| CLUSTER["Kubernetes + NVIDIA Dynamo"]
```

### Go 核心包职责（17 个包）

| 包路径 | 核心职责 |
| --- | --- |
| `cmd/gpuvortex` | HTTP 服务与 `gpuvortex mcp` stdio 入口、`slog` 日志及优雅退出 |
| `internal/config` | `GPUVORTEX_*` 环境变量与 CLI 参数加载与校验 |
| `internal/auth` | 单管理员 HMAC-SHA256 会话 Token 与可吊销 SHA-256 哈希 `gv-tok-*` API Token |
| `internal/catalog` | 自定义模型目录 CRUD 校验与 HTTP 接口（SQLite v9 独立条目） |
| `internal/cluster` | 集群纳管、无状态只读预探测、PVC 复用、GPU 发现、节点诊断、`403` 降级与调度预检 |
| `internal/deployment` | 分角色 P/D 与 `dynamo-wide-ep` `DynamoGraphDeployment` 渲染、缓存挂载加固、`EstimateCapacityWithCatalog`、30m 冻结计划与读时投影、运行时 diff 补丁、诊断与孤儿清理 |
| `internal/storage` | `gpuvortex-storage` 存储卷、`batch/v1` 模型缓存 Job、共享源引用计数与扫描对账 |
| `internal/estimate` | AISimulate `0.13.0` 提供方契约（`stub` / `http` / `subprocess` / `unavailable`）、拓扑感知联合搜索、适应性回放复核与并发/超时准入 |
| `internal/simulation` | AIPerf `0.14.0` 运行编排（`stub`/`incluster`）、4 组轨迹、实时/运行后遥测、纯 Go 取证与离线 HTML 报告 |
| `internal/evaluation` | 全图 1–20 次运行对比、SLO 检查、Goodput 与拐点定位 |
| `internal/telemetry` | 集群概览 KPI、监控组件探测、Prometheus PromQL 客户端与 DRA 归因 |
| `internal/mcp` | 纯 Go 无状态 MCP JSON-RPC 2.0 服务端（4 个 Profile、**30 个工具**、HTTP/stdio 与安全护栏） |
| `internal/redact` | 日志、事件、错误、预探测与 MCP 输出的幂等凭据脱敏 |
| `internal/k8s` | `ClusterClient` 接口（`StubClient` 与真实 `client-go` `KubeClient`）、Lease 命名空间池、PVC/Secret 复用探测与产物解包 |
| `internal/store` | `Store` 持久化接口，`MemoryStore` 与纯 Go `SQLiteStore`（`modernc.org/sqlite`，**schema v9**） |
| `internal/httpx` | 统一 JSON 解码、响应与错误返回工具 |
| `internal/server` | `http.NewServeMux()` 组合根（含独立 `planMux`）、精确 Origin CORS、`/api/mcp` 与可选 SPA 静态托管 |

### 命名空间与 Secret 约定

| 资源类型 | 命名约定 | 设计目的 |
| --- | --- | --- |
| 动态推理命名空间 | `gpuvortex-run-<slug>` | 每个部署独占隔离命名空间（最长 63 字符），删除时回收 |
| 池化推理命名空间 | `gpuvortex-run-pool-*` | 通过 Kubernetes `Lease` 认领与归还的复用命名空间 |
| 存储与缓存命名空间 | `gpuvortex-storage` | 存储卷记录、PVC 与 `batch/v1` 下载/删除 Job 专属域 |
| 模型拉取密钥 | `gpuvortex-hf-token` | Worker Pod 与缓存 Job 通过 `valueFrom` 引用的可选 Secret（`key: HF_TOKEN`） |
| 受管资源标签 | `app.kubernetes.io/managed-by: gpuvortex` | 配合 `gpuvortex.ai/preset`、`gpuvortex.ai/engine` 与可选 `gpuvortex.ai/autoscaling` |
| 集群内服务地址 | `http://dynamo-frontend.<ns>.svc.cluster.local:8000` | Dynamo Frontend 暴露的集群内 HTTP 入口 |

---

## 支持的 Dynamo 拓扑与运行镜像

### 推理拓扑预设（`internal/deployment/render.go`）

| 预设标识 | 渲染组件 | 路由 / 并行特性 | 适用场景 |
| --- | --- | --- | --- |
| `dynamo-agg` | `Frontend` + `worker`（副本数 × TP×PP×DP） | 标准前端转发 | 8B–32B 常规模型，配置简洁 |
| `dynamo-kv-router` | `Frontend` + `worker`（副本数 × TP×PP×DP） | 注入 `DYN_ROUTER_MODE=kv` | 多轮 Agent、RAG 与共享前缀场景 |
| `dynamo-disagg` | `Frontend` + `prefill` + `decode`（独立角色） | Prefill / Decode 分离池（强制冻结计划） | 70B+ 长上下文高并发，严控 TTFT 与 ITL 尾延迟 |
| `dynamo-wide-ep` | `Frontend` + `worker`（显式 MoE EP） | `dpAttention`、`wideEpBackend`（`deepep`/`nccl`）、`wideEpNumSlots`；强制校验 `ep \| (tp * dp)` 与冻结计划；Hopper/Blackwell SKU 告警 | Hopper/Blackwell 集群上的大规模 MoE 模型（如 DeepSeek-R1/V3） |

### 默认运行镜像

| 组件 / 引擎 | 默认镜像地址 |
| --- | --- |
| Frontend (`frontend`) | `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:0.3.2` |
| `vllm` | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2` |
| `sglang` | `nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2` |
| `trtllm` | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2` |
| AIPerf Runner (`--aiperf-image`) | `nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0` |

---

## 快速上手（`v0.3.0`）

### 方式一：一行 `docker run` 快速启动（GHCR 多架构镜像，内置 Signal UI）

```bash
docker run -d --name gpuvortex -p 8080:8080 -v gpuvortex-data:/var/lib/gpuvortex -e GPUVORTEX_ADMIN_PASSWORD='<strong-password>' -e GPUVORTEX_SQLITE_PATH=/var/lib/gpuvortex/gpuvortex.db ghcr.io/gpuvortex/gpuvortex:v0.3.0
```

镜像已将 `web/dist` 预置在 `/srv/web`（`ENV GPUVORTEX_STATIC_DIR=/srv/web`），通过挂载卷 `gpuvortex-data` 持久化纯 Go SQLite 状态（设置 `GPUVORTEX_SQLITE_PATH` 会按 [`internal/config/config.go`](internal/config/config.go) 自动启用 `sqlite` 模式），默认以本地 `--k8s-mode=stub` 启动。如需在容器重启后保持登录会话有效，可额外传入 `-e GPUVORTEX_SESSION_SECRET="$(openssl rand -hex 32)"`。

- **固定版本标签与可选 sidecar**：生产环境建议使用固定版本标签 `ghcr.io/gpuvortex/gpuvortex:v0.3.0`（或 `:latest` 追踪最新稳定版）。可选的 AISimulate `0.13.0` sidecar 镜像为 `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:v0.3.0`（或 `:latest`），监听 `127.0.0.1:8090`，配合 `GPUVORTEX_AISIMULATE_MODE=http` 与 `GPUVORTEX_AISIMULATE_URL=http://127.0.0.1:8090` 使用。
- **镜像发布状态**：多架构镜像（`linux/amd64`、`linux/arm64`）由 [`.github/workflows/release-images.yml`](.github/workflows/release-images.yml) 在推送 `v*` 标签或手动触发 `workflow_dispatch` 时构建发布。**`:v0.3.0` GHCR 镜像标签将在推送 `v0.3.0` 标签后发布**，届时请组织管理员在 GitHub Packages 中确认包可见性为 **Public**。也可随时使用根目录 [`Dockerfile`](Dockerfile) 本地构建：`docker build -t gpuvortex:v0.3.0 .`。
- **中国大陆 / 受限网络拉取建议**：如遇 `ghcr.io` 拉取缓慢或不可达，可按需选择：
  - 为 Docker 守护进程配置自有代理（`HTTP_PROXY` / `HTTPS_PROXY`）或自有镜像加速配置；
  - 在可直连 `ghcr.io` 的跳板机拉取一次后，通过 `docker tag` / `docker push` 转存至企业内部 Harbor 或私有镜像仓库；
  - 离线或无法访问镜像仓库时，可直接使用 GitHub Releases 的预编译静态单二进制 + `web-dist` 前端压缩包（见下方方式二）。

### 方式二：下载 `v0.3.0` 预编译静态二进制 + Signal UI 资源包（`< 50 MiB`）

在推送 `v0.3.0` 标签并创建 [`v0.3.0` Release](https://github.com/gpuvortex/gpuvortex/releases/tag/v0.3.0) 后，将提供 `linux/amd64`、`linux/arm64`、`darwin/arm64` 的 `CGO_ENABLED=0` 静态单二进制（约 `45.6–48.5 MiB`，严格 `< 50 MiB`），以及 `gpuvortex-v0.3.0-web-dist.tar.gz` 与 `SHA256SUMS`：

```bash
# 以 linux/amd64 为例（可按需替换为 linux-arm64 或 darwin-arm64）
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.3.0/gpuvortex-v0.3.0-linux-amd64
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.3.0/gpuvortex-v0.3.0-web-dist.tar.gz
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.3.0/SHA256SUMS

# 校验哈希（macOS 请使用 shasum -a 256 -c SHA256SUMS）
grep -E 'linux-amd64|web-dist' SHA256SUMS | sha256sum -c -

chmod +x gpuvortex-v0.3.0-linux-amd64
tar -xzf gpuvortex-v0.3.0-web-dist.tar.gz

# 启动完整 Signal UI + 默认本地 stub 后端（无需 GPU、Go 或 Node）
GPUVORTEX_ADMIN_PASSWORD=admin GPUVORTEX_STATIC_DIR=web/dist \
  ./gpuvortex-v0.3.0-linux-amd64 --k8s-mode=stub
```

> **提示**：不传入 `GPUVORTEX_STATIC_DIR`（或 `--static-dir`）时，二进制仅提供无头 REST API（`/api/v1/*`）与 MCP 端点（`POST /api/mcp`）。

### 方式三：从源码编译（`Go 1.25+` & `Node.js 20+`）

```bash
git clone https://github.com/gpuvortex/gpuvortex.git
cd gpuvortex

npm --prefix web ci
make build

GPUVORTEX_ADMIN_PASSWORD=admin GPUVORTEX_STATIC_DIR=web/dist ./bin/gpuvortex --k8s-mode=stub
```

浏览器访问 **`http://localhost:8080/`**，使用 `admin` / 你设置的 `GPUVORTEX_ADMIN_PASSWORD`（未设置时默认为 `admin`）登录，或校验健康探针：

```bash
curl -s http://localhost:8080/api/v1/health
# {"product":"gpuvortex","status":"ok"}
```

---

## 内置 MCP Server

GPUVortex 内置无状态、进程内直连领域服务的 **MCP Server**，共提供 **4 个 Profile、30 个工具**（默认 `core` 16 个、`storage` 6 个、`estimate` 3 个、`simulation` 5 个），支持协议版本协商：`2025-06-18`、`2025-03-26`（默认）与 `2024-11-05`。

**本地 stdio 快速测试**（日志严格输出至 `stderr`，`stdout` 保持纯净 JSON-RPC 2.0）：

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| GPUVORTEX_MCP_PROFILES=core,storage,estimate,simulation \
  ./gpuvortex-v0.3.0-linux-amd64 mcp --k8s-mode=stub --store-mode=sqlite --sqlite-path=./gpuvortex.db
```

**Streamable HTTP 快速测试**（`POST /api/mcp`）：

```bash
# 1. 使用交互管理员会话 Token 签发可吊销的 gv-tok-* API Token
SESSION_TOKEN=$(curl -fsS -X POST http://127.0.0.1:8080/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"admin"}' | jq -r '.token')
API_TOKEN=$(curl -fsS -X POST http://127.0.0.1:8080/api/v1/auth/tokens \
  -H "Authorization: Bearer ${SESSION_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"name":"mcp-operator","expiresInDays":30}' | jq -r '.token')

# 2. 调用 server_info 工具
curl -fsS -X POST http://127.0.0.1:8080/api/mcp \
  -H "Authorization: Bearer ${API_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"server_info","arguments":{}}}'
```

完整 30 个工具清单、7 层安全护栏与 **Claude Code / Codex CLI / Cursor / opencode / MCP Inspector** 配置示例请参见 [`docs/mcp.md`](docs/mcp.md)。

---

## 部署方式（本地热更新 / Docker / Compose / Helm / Kubernetes）

### 1. 本地热更新开发

`web/vite.config.ts` 默认将 `/api` 代理至 `http://localhost:8080`：

```bash
# 终端 1：Go 控制面 (:8080)
GPUVORTEX_ADMIN_PASSWORD=admin make dev-api

# 终端 2：Vite React 前端 (:5173)
make dev-web
```

### 2. 多阶段 Docker 镜像（`Dockerfile` 与 GHCR）

可运行多架构 GHCR 镜像（`ghcr.io/gpuvortex/gpuvortex:v0.3.0` / `:latest`，以及可选 `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:v0.3.0` / `:latest`，将在推送 `v0.3.0` 标签后发布），或基于 [`Dockerfile`](Dockerfile) 本地构建：

```bash
# 方式一：从 GHCR 拉取运行（需待 v0.3.0 标签推送并设为 Public）
docker run --rm -p 8080:8080 \
  -e GPUVORTEX_ADMIN_PASSWORD="change-me" \
  -e GPUVORTEX_SESSION_SECRET="$(openssl rand -hex 32)" \
  -e GPUVORTEX_STORE_MODE=sqlite \
  -e GPUVORTEX_SQLITE_PATH=/var/lib/gpuvortex/gpuvortex.db \
  -v gpuvortex-data:/var/lib/gpuvortex \
  ghcr.io/gpuvortex/gpuvortex:v0.3.0

# 方式二：本地从源码构建
docker build -t gpuvortex:v0.3.0 .
```

### 3. Docker Compose（`docker-compose.yaml`）

启动 GPUVortex（`:8080`）并使用挂载卷 `gpuvortex-data` 持久化 **SQLite** 状态（`/var/lib/gpuvortex/gpuvortex.db`）：

```bash
export GPUVORTEX_ADMIN_PASSWORD="strong-operator-password"
docker compose up -d --build
```

### 4. Helm v3 Chart（`charts/gpuvortex/`）

推荐用于可重复的 Kubernetes 生产与 GitOps 部署。Chart 自动渲染 `ServiceAccount`、`ClusterRole`、`ClusterRoleBinding`、`Secret`（设置 `auth.existingSecret` 时跳过创建）、`PersistentVolumeClaim`、`Deployment`（`ReadWriteOnce` 使用 `Recreate` 策略）与 `Service`。镜像标签默认取 `v<Chart.AppVersion>`（`v0.3.0`，将在推送 `v0.3.0` 标签后发布至 GHCR）。完整参数表见 [`charts/gpuvortex/README.md`](charts/gpuvortex/README.md)。

```bash
# 快速安装：显式指定管理员密码（留空则自动生成并在升级时通过 lookup 保留）
helm upgrade --install gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --create-namespace \
  --set auth.adminPassword='replace-with-strong-password' \
  --set persistence.size=1Gi

# 生产 / GitOps 推荐：引用既有 Secret + 启用可选 AISimulate 0.13.0 sidecar
kubectl create secret generic my-admin \
  --namespace gpuvortex-system \
  --from-literal=admin-password='replace-with-strong-password' \
  --from-literal=session-secret="$(openssl rand -hex 32)"

helm upgrade --install gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --create-namespace \
  --set auth.existingSecret=my-admin \
  --set persistence.storageClassName=<your-storage-class> \
  --set aisimulateSidecar.enabled=true
```

### 5. Kubernetes 原生清单（`deploy/k8s/`）

可作为 [`charts/gpuvortex/`](charts/gpuvortex/README.md) 的原生清单替代方案：部署 6 份 YAML 至 `gpuvortex-system` 与 `gpuvortex-storage` 命名空间，包含最小权限 RBAC、`1Gi` `ReadWriteOnce` PVC（`gpuvortex-state`）、`GPUVORTEX_K8S_MODE=kube` 及 `/api/v1/health` 探针。`03-deployment.yaml` 与 `05-aisimulate-sidecar.yaml` 引用 `ghcr.io/gpuvortex/gpuvortex:v0.3.0` 与 `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:v0.3.0`（推送 `v0.3.0` 标签并将 GHCR 包设为 **Public** 后可直接拉取，也可转存或本地构建至企业私有仓库并调整 `image:` 字段）：

```bash
kubectl apply -f deploy/k8s/00-namespace.yaml
kubectl -n gpuvortex-system create secret generic gpuvortex-admin \
  --from-literal=password='replace-with-strong-password' \
  --from-literal=session-secret="$(openssl rand -hex 32)"
kubectl apply -f deploy/k8s/01-rbac.yaml -f deploy/k8s/02-pvc.yaml -f deploy/k8s/03-deployment.yaml -f deploy/k8s/04-service.yaml

# 可选：挂载 AISimulate 0.13.0 回环 sidecar（127.0.0.1:8090）
kubectl patch deployment gpuvortex -n gpuvortex-system \
  --patch-file deploy/k8s/05-aisimulate-sidecar.yaml
```

> **跨命名空间 PVC 提示**：`deploy/k8s/` 将 PVC 与模型缓存 Job 作用域限定在 `gpuvortex-storage`。`RenderDynamoGraph` 会针对 `pvc`/`nfs` 卷在 `gpuvortex-run-*` Worker 模板中渲染只读 `persistentVolumeClaim` 引用（并挂载可写 `/tmp/hf-modules` `emptyDir` 临时卷），但不会自动跨命名空间镜像创建 PVC；生产环境请确保工作负载命名空间内存在同名 PVC，或改用 `local-disk`。

---

## 环境变量与 CLI 参数参考（`GPUVORTEX_*`）

定义位于 [`internal/config/config.go`](internal/config/config.go)，命令行参数优先级高于环境变量：

| 环境变量 | CLI 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `GPUVORTEX_ADDR` | `--addr` | `:8080` | HTTP 监听地址与端口 |
| `GPUVORTEX_ADMIN_USERNAME` | `--admin-username` | `admin` | 管理员用户名 |
| `GPUVORTEX_ADMIN_PASSWORD` | `--admin-password` | `admin` | 管理员密码（使用默认值时启动会输出警告） |
| `GPUVORTEX_SESSION_SECRET` | *(仅环境变量)* | 随机 32 字节 hex | 24h 会话 Token HMAC 签名密钥 |
| `GPUVORTEX_K8S_MODE` | `--k8s-mode` | `stub` | Kubernetes 客户端模式：`stub` 或 `kube`（`client-go`） |
| `GPUVORTEX_KUBECONFIG` / `KUBECONFIG` | `--kubeconfig` | *(空)* | `kube` 模式 kubeconfig 路径 |
| `GPUVORTEX_STORE_MODE` | `--store-mode` | `memory` | 持久化后端：`memory` 或 `sqlite`（设置路径时自动启用） |
| `GPUVORTEX_SQLITE_PATH` | `--sqlite-path` | `gpuvortex.db` *(sqlite)* | 纯 Go SQLite 数据库文件路径（`CGO_ENABLED=0`，schema v9） |
| `GPUVORTEX_NAMESPACE_PREFIX` | `--namespace-prefix` | `gpuvortex-run-` | 动态推理命名空间前缀 |
| `GPUVORTEX_NAMESPACE_POOL_MODE` | `--namespace-pool-mode` | `dynamic` | 命名空间模式：`dynamic` 或 `pool`（`Lease` 池） |
| `GPUVORTEX_NAMESPACE_POOL_PREFIX` | `--namespace-pool-prefix` | `gpuvortex-run-pool-` | 预置池化命名空间前缀 |
| `GPUVORTEX_INSTANCE_ID` | `--instance-id` | Hostname / `gpuvortex-local` | 命名空间 `Lease` 持有者实例标识 |
| `GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS` | `--delete-sync-timeout-seconds` | `45` | `DELETE` 同步等待超时时间（超时返回 `202 deleting`） |
| `GPUVORTEX_STORAGE_NAMESPACE` | `--storage-namespace` | `gpuvortex-storage` | 存储卷、PVC 与模型缓存 Job 命名空间 |
| `GPUVORTEX_PROMETHEUS_URL` | `--prometheus-url` | *(空)* | 可选 Prometheus 地址，用于实时遥测、DCGM 与时钟偏移检查 |
| `GPUVORTEX_STATIC_DIR` | `--static-dir` | *(空)* | Signal UI 静态产物目录（如 `web/dist` 或 `/srv/web`） |
| `GPUVORTEX_AISIMULATE_MODE` | `--aisimulate-mode` | `stub` | AISimulate 模式：`stub`、`http` 或 `subprocess` |
| `GPUVORTEX_AISIMULATE_URL` | `--aisimulate-url` | *(空)* | AISimulate HTTP 桥接地址（如 `http://127.0.0.1:8090`） |
| `GPUVORTEX_AISIMULATE_TOKEN` | `--aisimulate-token` | *(空)* | AISimulate HTTP 桥接可选 Bearer Token |
| `GPUVORTEX_AISIMULATE_BIN` | `--aisimulate-bin` | *(空)* | AISimulate subprocess 可执行路径 |
| `GPUVORTEX_AISIMULATE_MAX_CONCURRENCY` | `--aisimulate-max-concurrency` | `2` | AISimulate 最大并发数 |
| `GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS` | `--aisimulate-timeout-seconds` | `120` | AISimulate 硬超时秒数（最小 `5`） |
| `GPUVORTEX_SIMULATION_MODE` | `--simulation-mode` | `stub` | 评估运行器模式：`stub` 或 `incluster` |
| `GPUVORTEX_SIMULATION_STARTUP_TIMEOUT_SECONDS` | `--simulation-startup-timeout-seconds` | `600` | AIPerf runner 容器进入 `Running` 等待超时（最小 `5`） |
| `GPUVORTEX_AIPERF_IMAGE` | `--aiperf-image` | `nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0` | `incluster` 评估使用的 AIPerf 镜像 |
| `GPUVORTEX_SIMULATION_DATA_DIR` | `--simulation-data-dir` | `./data/simulations` | AIPerf 产物复制受限本地目录 |
| `GPUVORTEX_MCP_PROFILES` | `--mcp-profiles` | `core` | 逗号分隔的 MCP Profile：`core`、`storage`、`estimate`、`simulation` |
| `GPUVORTEX_MCP_STORAGE_PATH_PREFIXES` | `--mcp-storage-path-prefixes` | *(空)* | MCP 允许创建 `local-disk` 卷的绝对路径前缀白名单 |
| `GPUVORTEX_CORS_ORIGINS` | `--cors-origins` | *(空)* | 精确 `http://`/`https://` Origin 白名单（拒绝通配符 `*`） |

---

## REST API 接口参考

路由定义位于 [`internal/server/router.go`](internal/server/router.go)：

| 领域 | 方法与路径 | 鉴权 | 说明 |
| --- | --- | --- | --- |
| **系统** | `GET /api/v1/health` | Public | 存活/就绪探针（`{"status":"ok","product":"gpuvortex"}`） |
| **认证** | `POST /api/v1/auth/login` | Public | 管理员凭据登录换取 24h HMAC Bearer Token |
| | `GET /api/v1/auth/session` | Admin Bearer | 查看当前会话或 API Token 主体信息 |
| | `GET / POST /api/v1/auth/tokens`, `DELETE /api/v1/auth/tokens/{id}` | Session Only | 列表、签发或吊销 `gv-tok-*` 管理员 API Token |
| **集群** | `GET / POST /api/v1/clusters`, `GET / DELETE /api/v1/clusters/{id}` | Admin Bearer | 集群纳管（支持可选 PVC 复用与自动扫描）、列表、详情与移除 |
| | `POST /api/v1/clusters/probe` | Admin Bearer | 无状态只读纳管前预探测（不持久化 kubeconfig） |
| | `GET /api/v1/clusters/{id}/dynamo` | Admin Bearer | 探测 NVIDIA Dynamo 平台就绪状态 |
| | `GET /api/v1/clusters/{id}/nodes` | Admin Bearer | 节点健康、压力、静态/条件污点、`RuntimeClass` 与 RBAC 降级状态 |
| | `POST /api/v1/clusters/{id}/placement-probe` | Admin Bearer | 三态调度预检（`fits_now`、`auto_tolerations`） |
| **部署** | `POST /api/v1/capacity/estimate` | Admin Bearer | 服务端分角色显存/KV 容量估算（支持自定义模型目录 `parameters_b` 查询） |
| | `GET / POST /api/v1/deployments`, `DELETE /api/v1/deployments/{id}` | Admin Bearer | 列表、创建（含容量/预检/计划门禁）或异步删除部署 |
| | `POST /api/v1/deployments/preview`, `POST /api/v1/deployments/plan` | Admin Bearer | 清单预览或生成 30m 冻结部署计划（`planId`/`planDigest`） |
| | `GET /api/v1/deployments/plans`, `GET /api/v1/deployments/plans/{id}` | Admin Bearer | 查询已保存部署计划（含读时终态状态投影） |
| | `GET /api/v1/deployments/orphans`, `POST /api/v1/deployments/orphans/clean` | Admin Bearer | 检查并安全清理孤儿命名空间 |
| | `GET /api/v1/deployments/{id}/status` | Admin Bearer | 读取 `DynamoGraphDeployment` 实时阶段 |
| | `GET / PATCH /api/v1/deployments/{id}/runtime-config` | Admin Bearer | 查询或在线 diff/补丁运行时配置（默认 `dry_run`，保护 Secret env） |
| | `GET /api/v1/deployments/{id}/diagnose`, `GET /api/v1/deployments/{id}/logs` | Admin Bearer | 分类 Pod/Event 诊断与受限脱敏 Pod 日志 |
| **存储** | `GET / POST /api/v1/storage/volumes`, `DELETE /api/v1/storage/volumes/{id}` | Admin Bearer | 管理 `gpuvortex-storage` 存储卷 |
| | `POST /api/v1/storage/volumes/{id}/scan` | Admin Bearer | 扫描卷并对账模型缓存状态 |
| | `GET / POST /api/v1/storage/models`, `DELETE /api/v1/storage/models/{id}` | Admin Bearer | 列表、下发 `batch/v1` 下载 Job 或安全删除缓存记录 |
| **模型目录** | `GET / POST /api/v1/catalog/models` | Admin Bearer | 列表或创建自定义模型目录条目（SQLite v9） |
| | `PUT / DELETE /api/v1/catalog/models/{id}` | Admin Bearer | 更新或删除自定义模型目录条目 |
| **预估** | `GET /api/v1/estimate/status` | Admin Bearer | AISimulate 运行模式、可用性、并发与超时状态 |
| | `POST /api/v1/estimate/support`, `replay`, `recommend` | Admin Bearer | 支持性检查、固定配置回放与联合 SLA 拓扑推荐 |
| | `GET /api/v1/estimate/runs`, `GET /api/v1/estimate/runs/{id}` | Admin Bearer | 查询已持久化的预估历史记录 |
| **评估** | `GET /api/v1/traces` | Admin Bearer | 列出 4 组内置确定性负载轨迹 |
| | `POST / GET /api/v1/simulations`, `GET / DELETE /api/v1/simulations/{id}` | Admin Bearer | 发起、列表、详情与删除 AIPerf 评估任务 |
| | `POST /api/v1/simulations/{id}/stop` | Admin Bearer | 停止运行中的评估任务 |
| | `GET /api/v1/simulations/{id}/telemetry/live`, `telemetry/post` | Admin Bearer | 实时/运行后 Prometheus 与 DCGM 指标（含时钟偏移检查） |
| | `GET /api/v1/simulations/{id}/forensics` | Admin Bearer | 纯 Go 确定性四阶段时延拆解与排序瓶颈诊断 |
| | `GET /api/v1/simulations/{id}/report.html` | Admin Bearer | 导出带严格 CSP 的自包含离线 HTML 报告 |
| | `POST /api/v1/evaluations/compare` | Admin Bearer | 1–20 次运行全图 SLO 拐点对比 |
| **遥测** | `GET /api/v1/telemetry/overview` | Admin Bearer | 集群概览 KPI、监控栈发现与 Prometheus 探针 |
| **MCP** | `POST /api/mcp` | Admin Bearer / `gv-tok-*` | 无状态 Streamable HTTP MCP JSON-RPC 2.0 端点（[`docs/mcp.md`](docs/mcp.md)） |

---

## Signal UI 设计系统

控制台采用 **Signal UI** 设计规范（详见 [`docs/design/signal-ui.md`](docs/design/signal-ui.md)）：

| 角色 | Light（默认） | Dark（`html.dark`） |
| --- | --- | --- |
| 画布 / 卡片表面 | `#F7F7F2` / `#FFFFFF` | `#16151A` / `#201F25` |
| 主文字 / 次文字 | `#202022` / `#5E5F64` | `#F5F2F7` / `#B2AFBA` |
| 品牌主色 / 选中底色 | `#593582` / `#EDE4F8` | `#C8A8F1` / `#392A48` |
| 就绪 / 进行中 | `#176448` / `#245A85` | `#92D8B7` / `#A3CCF1` |
| 警告 / 错误 | `#855100` / `#A12F3F` | `#E8C17F` / `#FFABAE` |

- 首次访问默认呈现暖纸白浅色画布，切换偏好保存在 `localStorage['gpuvortex-theme']`，通过首屏内联脚本消除闪烁。
- 全部 `StatusBadge` 同时结合语义色、图标与明确文本标签。

---

## 测试与端到端验证

| 命令 | 验证范围 |
| --- | --- |
| `make vet` | 对全部 17 个 Go 包运行 `go vet ./...` |
| `GOFLAGS=-p=1 make test` | 运行 Go 单元测试与 HTTP 集成测试（17 个包，15 个含测试包共 `292` 项通过含子测试 / `173` 个顶层测试，另 2 个包无测试文件）+ 前端 `tsc --noEmit` |
| `go test -p 1 -race -count=1 -timeout 90s ./...` | 开启竞态检测器运行全部 Go 测试 |
| `python3 -m unittest discover -s services/aisimulate-bridge/tests -v` | 验证 Python 标准库 AISimulate 桥接 HTTP/stdio 契约、联合搜索、`dynamo-wide-ep`、参数校验与凭据脱敏（8/8 项测试） |
| `make test-e2e` | 构建 `web/dist` 与 `bin/gpuvortex`，在 `127.0.0.1:18099` 拉起隔离实例并运行全部 **11 项 Playwright Chromium E2E 测试**（`web/e2e/control-plane.spec.ts`），覆盖登录、主题持久化、集群与节点诊断、P/D 容量与冻结计划、运行时 diff 与诊断抽屉、存储 Job 与扫描、AISimulate 估算与部署跳转、AIPerf 评估/取证/对比/离线 HTML 报告、`dynamo-wide-ep` 与缓存挂载加固、双模式集群向导与 PVC 复用、模型目录筛选与 CRUD，以及联合候选卡片 / KV 分组 / `estimateOrigin` / 已保存计划回载 |
| `make build && make check-mcp-stdio` | 构建 `web/dist` 与静态 `bin/gpuvortex`（`CGO_ENABLED=0`），验证 MCP stdio JSON-RPC 2.0 门控（`core=16` / `all=30`） |
| `make release-build check-size` | 交叉编译 `linux/amd64`（`48.50 MiB`）、`linux/arm64`（`45.63 MiB`）、`darwin/arm64`（`46.95 MiB`），强制校验严格 `< 50 MiB`（`MAX_BINARY_MB=50`） |
| `helm lint charts/gpuvortex --strict` | 严格校验 Helm v3 Chart（在 CI `helm-lint` 任务中同步验证默认与全特性模板输出） |

---

## 目录结构

```text
gpuvortex/
├── .github/workflows/           # 7-Job ci.yml 与多架构 GHCR release-images.yml
├── charts/gpuvortex/            # 可复用 Helm v3 Chart（模板、values、README）
├── cmd/gpuvortex/               # HTTP 服务与 `gpuvortex mcp` stdio 入口及测试
├── internal/
│   ├── auth/                    # 单管理员 HMAC 会话与可吊销 gv-tok-* API Token
│   ├── catalog/                 # 自定义模型目录 CRUD 校验与处理器（SQLite v9）
│   ├── cluster/                 # 预探测、PVC 复用、节点诊断与调度预检
│   ├── config/                  # GPUVORTEX_* 环境变量与 CLI 参数
│   ├── deployment/              # P/D 与 wide-ep 渲染、缓存加固、容量、计划、diff 与孤儿清理
│   ├── estimate/                # AISimulate 0.13.0 联合搜索与 stub/http/subprocess 契约
│   ├── evaluation/              # 1–20 次运行 SLO 拐点对比与 Goodput 计算
│   ├── httpx/                   # HTTP JSON 响应与错误封装
│   ├── k8s/                     # ClusterClient、StubClient、client-go KubeClient、Lease 池与 PVC 探测
│   ├── mcp/                     # 纯 Go 无状态 MCP Server（30 个工具、4 个 Profile、安全护栏）
│   ├── redact/                  # 幂等凭据脱敏
│   ├── server/                  # HTTP ServeMux 组合根、planMux、CORS、/api/mcp 与 SPA 托管
│   ├── simulation/              # AIPerf 0.14.0 运行器、轨迹、确定性取证与内嵌 HTML 报告
│   ├── storage/                 # gpuvortex-storage 存储卷、batch/v1 缓存 Job 与扫描
│   ├── store/                   # Store 接口、MemoryStore 与纯 Go SQLiteStore（schema v9）
│   └── telemetry/               # 遥测概览、监控栈探测、Prometheus 与 DRA
├── services/aisimulate-bridge/  # 独立 Python 标准库桥接（aisimulate==0.13.0）与 8 项测试
├── web/
│   ├── public/favicon.svg       # gpuvortex.ai 标准 SVG 图标
│   ├── src/
│   │   ├── api/client.ts        # 强类型 API 客户端
│   │   ├── components/          # AdminShell 与统一 SimulationLoadField
│   │   ├── features/            # Auth、Catalog、Clusters、Deployments、Estimate、Simulation、Storage、Telemetry
│   │   ├── lib/                 # 双向评估负载默认值
│   │   ├── styles/index.css     # Tailwind CSS v4 + Signal UI Token
│   │   └── ui/                  # Signal UI 基础组件库（含 DualRangeSlider）
│   └── e2e/control-plane.spec.ts# Playwright 全栈浏览器 E2E 测试（11 组用例）
├── deploy/k8s/                  # 原生 K8s 清单（00-namespace..04-service + 05-aisimulate-sidecar）
├── docs/
│   ├── assets/                  # 品牌标识与 console/estimator/evaluations 截图
│   ├── architecture.md          # 完整架构、17 个包、schema v9 与 REST/CI 参考
│   ├── design/signal-ui.md      # Signal UI 视觉规范
│   └── mcp.md                   # MCP Server 完整文档、30 工具清单与多客户端配置
├── Dockerfile                   # 多阶段 Alpine 镜像（内置 /srv/web）
├── docker-compose.yaml          # GPUVortex + SQLite 持久化本地栈
├── Makefile                     # dev-api / dev-web / build / test / test-e2e / vet / check-mcp-stdio / release / clean
└── LICENSE                      # Apache License 2.0
```

---

## 路线图、企业支持与开源协议

### 路线图
- ~~真实 `client-go` K8s 客户端与纯 Go SQLite 持久化~~（已在 `v0.1.0` 实现）
- ~~分角色 P/D 编排、容量/计划门禁、运行时 diff、脱敏诊断、真实 `batch/v1` 缓存 Job、Lease 命名空间池、AISimulate `0.13.0` Estimator、AIPerf `0.14.0` Evaluations 与零 LLM 取证、内置 26 工具 MCP Server~~（已在 `v0.2.0` 实现）
- ~~拓扑感知 AISimulate 联合搜索、SQLite v8 持久化部署计划与读时投影、显式 `dynamo-wide-ep` MoE 预设与只读缓存挂载加固、无状态集群预探测 + 双模式向导 + PVC 复用、SQLite v9 自定义与内置模型目录、统一规划 UX（`SimulationLoadField`、KV 分组、`CandidateComparisonCards`、`estimateOrigin`、`SavedPlansPanel`）、**30 工具 MCP Server**、Go 1.25.0 安全基线、7-Job CI、多架构 GHCR 发布工作流及可复用 **Helm v3 Chart**（`charts/gpuvortex/`）~~（已在 `v0.3.0` 实现）
- 支持 `gpuvortex-storage` → `gpuvortex-run-*` 自动跨命名空间 PVC 镜像 / CSI 克隆
- 增加可选 PostgreSQL（`pgx`）持久化驱动与多副本控制面 HA

### 官网、文档与企业支持
- **官方网站**：[https://gpuvortex.ai/zh/](https://gpuvortex.ai/zh/)（[English](https://gpuvortex.ai/)）
- **在线文档**：[https://gpuvortex.ai/zh/docs/](https://gpuvortex.ai/zh/docs/)（[English Docs](https://gpuvortex.ai/docs/)）
- **MCP 指南**：[`docs/mcp.md`](docs/mcp.md) · **Helm Chart**：[`charts/gpuvortex/README.md`](charts/gpuvortex/README.md) · **架构文档**：[`docs/architecture.md`](docs/architecture.md)
- **企业版与技术支持**：[https://gpuvortex.ai/zh/enterprise/](https://gpuvortex.ai/zh/enterprise/) 或邮件联系 **support@gpuvortex.ai**

### 开源协议
GPUVortex 基于 [Apache License, Version 2.0](LICENSE) 协议开源。  
Copyright 2026 GPUVortex Authors.

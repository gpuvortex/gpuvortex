<div align="center">

<a href="https://gpuvortex.ai/zh/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
    <img src="docs/assets/logo-light.svg" alt="GPUVortex" width="258" />
  </picture>
</a>

**原生面向 NVIDIA Dynamo 分布式推理的云原生 Go 控制面**

[English](README.md) | [简体中文](README_CN.md) · [官方网站](https://gpuvortex.ai/zh/) · [技术文档](https://gpuvortex.ai/zh/docs/) · [企业服务](https://gpuvortex.ai/zh/enterprise/)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-593582.svg)](LICENSE)
[![Go 1.23](https://img.shields.io/badge/Go-1.23-00ADD8.svg)](go.mod)
[![React 19](https://img.shields.io/badge/UI-React_19_+_Signal_UI-1E8E8E.svg)](docs/design/signal-ui.md)
[![Website](https://img.shields.io/badge/Web-gpuvortex.ai-176448.svg)](https://gpuvortex.ai/zh/)
[![Docs](https://img.shields.io/badge/Docs-gpuvortex.ai%2Fzh%2Fdocs-245A85.svg)](https://gpuvortex.ai/zh/docs/)

</div>

---

**GPUVortex** 是一个使用 **Go 1.23**（标准库 `net/http`）与 **React 19 + TypeScript**（`web/`）从零打造的开源 Kubernetes 控制面，原生面向 **NVIDIA Dynamo**（`nvidia.com/v1beta1` `DynamoGraphDeployment`）分布式大模型推理工作负载。

它摒弃了臃肿的多租户消费门户、重型 Python 守护进程和外部包装 CLI，最终编译为**单一静态 Go 二进制**（`< 50 MB`，内置完整 `k8s.io/client-go` 与纯 Go SQLite 后约 `~45 MB`）并内置 **Signal UI** 管理员控制台——帮助基础设施团队在一处完成集群纳管、**vLLM / SGLang / TensorRT-LLM** 拓扑清单预览与下发、模型权重缓存管理以及集群遥测监控。

| Signal UI — 浅色模式（`#F7F7F2`）· Dynamo 推理部署 | Signal UI — 暗黑模式（`#16151A`）· 集群与 GPU 资产 |
| :---: | :---: |
| ![GPUVortex Signal UI 浅色模式 — NVIDIA Dynamo 推理部署](docs/assets/console-light.png) | ![GPUVortex Signal UI 暗黑模式 — Kubernetes 集群与 GPU 资产](docs/assets/console-dark.png) |

---

## 目录

- [核心特性](#核心特性)
- [系统架构与领域边界](#系统架构与领域边界)
- [支持的 Dynamo 拓扑与运行镜像](#支持的-dynamo-拓扑与运行镜像)
- [60 秒快速上手](#60-秒快速上手)
- [部署方式（本地热更新 / Docker / Kubernetes）](#部署方式本地热更新--docker--kubernetes)
- [环境变量配置参考（`GPUVORTEX_*`）](#环境变量配置参考gpuvortex_)
- [REST API 接口列表与调用示例](#rest-api-接口列表与调用示例)
- [Signal UI 设计系统](#signal-ui-设计系统)
- [测试与端到端验证（`make test` / `make test-e2e`）](#测试与端到端验证make-test--make-test-e2e)
- [目录结构](#目录结构)
- [路线图、企业支持与开源协议](#路线图企业支持与开源协议)

---

## 核心特性

- **聚焦管理员控制面**：全部操作员统一以管理员身份通过 HMAC-SHA256 Bearer Token 登录（`internal/auth`），结构清晰、零多租户冗余。
- **原生 NVIDIA Dynamo 拓扑编排**：服务端渲染器（`internal/deployment/render.go`）确定性生成 `nvidia.com/v1beta1` `DynamoGraphDeployment`，原生支持 `dynamo-agg`、`dynamo-kv-router` 与 `dynamo-disagg`。
- **三大推理引擎统一体验**：一套界面与 REST API 无缝支持 **vLLM**、**SGLang** 与 **TensorRT-LLM**，部署前可随时实时预览完整清单。
- **严格的命名空间与存储隔离**：推理部署运行在隔离的 `gpuvortex-run-*` 命名空间，持久化存储卷（`local-disk` / `nfs` / `pvc`）与 HuggingFace 缓存驻留在 `gpuvortex-storage`；删除或回收推理实例绝不误删模型权重。
- **零 GPU 本地开发与 Playwright 全栈 E2E**：内置确定性 `StubClient`（`internal/k8s/client.go`）和 Playwright 无头浏览器 E2E 套件（`make test-e2e`），在 macOS 或无卡 Linux 上即可完整验证前后端全链路。
- **Signal UI 工程控制台**：默认暖纸白浅色画布（`#F7F7F2`），顶栏一键切换深邃暗黑模式（`#16151A`），全指标等宽数字对齐，所有状态标签均采用“语义色 + 图标 + 明确文本”。

---

## 系统架构与领域边界

```mermaid
flowchart LR
    UI["Signal UI 控制台\n(React 19 + Tailwind v4)"] -->|REST JSON + Bearer Token| API["Go 控制面 (:8080)\ncmd/gpuvortex + internal/server"]
    API --> AUTH["internal/auth\nHMAC 管理员认证"]
    API --> CLS["internal/cluster\n集群纳管与 Dynamo 探测"]
    API --> DEP["internal/deployment\nDynamoGraphDeployment 渲染"]
    API --> STG["internal/storage\ngpuvortex-storage 与模型缓存"]
    API --> TEL["internal/telemetry\n集群概览与监控栈"]
    CLS --> STORE["internal/store\nStore 接口\n(MemoryStore / SQLiteStore)"]
    DEP --> STORE
    STG --> STORE
    TEL --> STORE
    CLS --> K8S["internal/k8s\nClusterClient 接口\n(StubClient / KubeClient)"]
    DEP --> K8S
    STG --> K8S
    K8S -->|gpuvortex-run-* & gpuvortex-storage| CLUSTER["Kubernetes + NVIDIA Dynamo"]
```

### Go 核心包职责

| 包路径 | 核心职责 |
| --- | --- |
| `cmd/gpuvortex` | 进程入口、`slog` 结构化日志以及优雅退出 |
| `internal/config` | 读取 `GPUVORTEX_*` 环境变量与 CLI 参数，提供安全默认值 |
| `internal/auth` | 管理员凭据校验与 HMAC Bearer Token 签发/鉴权中间件 |
| `internal/cluster` | 集群注册、GPU 分组发现与 Dynamo 平台就绪度查询 |
| `internal/deployment` | `DynamoGraphDeployment` 参数校验、清单渲染预览、状态查询与命名空间生命周期 |
| `internal/storage` | `gpuvortex-storage` 存储卷/PVC 管理及 HuggingFace 模型预热追踪 |
| `internal/telemetry` | 汇总集群、GPU、部署、存储卷数量及监控组件健康状态 |
| `internal/k8s` | `ClusterClient` 接口隔离 K8s 操作，支持 `StubClient` 与真实 `client-go` `KubeClient` |
| `internal/store` | `Store` 持久化接口，支持默认 `MemoryStore` 与纯 Go `SQLiteStore`（`modernc.org/sqlite`） |
| `internal/httpx` | 统一 JSON 响应与结构化错误返回工具 |
| `internal/server` | `http.NewServeMux()` 路由根、CORS 中间件与静态前端托管 |

### 命名空间与 Secret 约定

| 资源类型 | 命名约定 | 设计目的 |
| --- | --- | --- |
| 推理负载命名空间 | `gpuvortex-run-<slug>` | 每个部署独占隔离命名空间（最长 63 字符），删除时安全回收 |
| 存储与缓存命名空间 | `gpuvortex-storage` | 持久化 PVC、NFS 与模型权重独立保存域，与工作负载生命周期解耦 |
| 模型拉取密钥 | `gpuvortex-hf-token` | 负载命名空间中按约定向 Worker 注入的可选 Secret（`key: HF_TOKEN`） |
| 受管资源标签 | `app.kubernetes.io/managed-by: gpuvortex` | 配合 `gpuvortex.ai/preset` 与 `gpuvortex.ai/engine` 标识来源 |
| 集群内服务地址 | `http://dynamo-frontend.<ns>.svc.cluster.local:8000` | Dynamo Frontend 对外/集群内部暴露端口 |

---

## 支持的 Dynamo 拓扑与运行镜像

### 推理拓扑预设（`internal/deployment/render.go`）

| 预设标识 | 渲染组件 | 路由特性 | 适用场景 |
| --- | --- | --- | --- |
| `dynamo-agg` | `Frontend` + `worker`（副本数 × TP） | 标准前端转发 | 8B–32B 常规模型，配置简洁 |
| `dynamo-kv-router` | `Frontend` + `worker`（副本数 × TP） | 注入 `DYN_ROUTER_MODE=kv` | 多轮 Agent、RAG 与共享前缀场景，减少重复 Prefill |
| `dynamo-disagg` | `Frontend` + `prefill`（TP） + `decode`（副本数 × TP） | Prefill / Decode 分离池 | 70B+ 长上下文高并发，严控 TTFT 与 ITL 尾延迟 |

### 默认运行镜像（`v0.3.2`）

| 组件 / 引擎 | 默认镜像地址 |
| --- | --- |
| Frontend (`frontend`) | `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:0.3.2` |
| `vllm` | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2` |
| `sglang` | `nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2` |
| `trtllm` | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2` |

---

## 60 秒快速上手

### 方式一：下载 `v0.1.0` 预编译静态二进制（`< 50 MB`）

[`v0.1.0` Release](https://github.com/gpuvortex/gpuvortex/releases/tag/v0.1.0) 提供了 `linux/amd64`、`linux/arm64` 与 `darwin/arm64` 的 `CGO_ENABLED=0` 单静态二进制（约 `44–45 MiB`，`< 50 MB`，附 `SHA256SUMS`）：

```bash
# 以 linux/amd64 为例（可按需替换为 linux-arm64 或 darwin-arm64）
curl -fLO https://github.com/gpuvortex/gpuvortex/releases/download/v0.1.0/gpuvortex-v0.1.0-linux-amd64
chmod +x gpuvortex-v0.1.0-linux-amd64

# 以默认 StubClient 本地演示模式启动（--k8s-mode=stub）
GPUVORTEX_ADMIN_PASSWORD=admin ./gpuvortex-v0.1.0-linux-amd64 --k8s-mode=stub
```

> **关于独立二进制的 `GPUVORTEX_STATIC_DIR` 说明**：独立 Go 二进制默认**不内嵌**前端静态资源。不设置 `GPUVORTEX_STATIC_DIR`（或 `--static-dir`）时，二进制仅提供无头 REST API（`/api/v1/*`）。若需通过独立二进制直接托管 Signal UI 控制台，请先构建前端产物 `web/dist`（见方式三）并传入 `GPUVORTEX_STATIC_DIR=web/dist`，或直接使用已内置 `/srv/web` 的 Docker 镜像（见方式二）。

### 方式二：使用多阶段 `Dockerfile` 运行（内置 Signal UI）

多阶段 [`Dockerfile`](Dockerfile) 已自动编译前端产物至 `/srv/web` 并预置 `ENV GPUVORTEX_STATIC_DIR=/srv/web`，启动后访问 `http://localhost:8080/` 即可直接使用 Signal UI 控制台，无需手动指定 `GPUVORTEX_STATIC_DIR`：

```bash
docker build -t gpuvortex:v0.1.0 .
docker run --rm -p 8080:8080 \
  -e GPUVORTEX_ADMIN_PASSWORD=admin \
  gpuvortex:v0.1.0
```

### 方式三：从源码编译（`Go 1.23+` & `Node.js 20+`）

```bash
# 1. 克隆仓库
git clone https://github.com/gpuvortex/gpuvortex.git
cd gpuvortex

# 2. 安装前端依赖并编译前后端产物（web/dist + < 50 MB 的 bin/gpuvortex）
npm --prefix web ci
make build

# 3. 启动单二进制控制面并托管 Signal UI 控制台（:8080，默认 StubClient）
GPUVORTEX_ADMIN_PASSWORD=admin GPUVORTEX_STATIC_DIR=web/dist ./bin/gpuvortex --k8s-mode=stub
```

浏览器打开 **`http://localhost:8080/`**，使用管理员账号登录：
- **用户名**：`admin`
- **密码**：`admin`（或你设置的 `GPUVORTEX_ADMIN_PASSWORD`）

检查健康状态：

```bash
curl -s http://localhost:8080/api/v1/health
# {"product":"gpuvortex","status":"ok"}
```

---

## 部署方式（本地热更新 / Docker / Kubernetes）

### 1. 本地开发（Vite 热更新）

在两个终端中分别启动后端与前端（`web/vite.config.ts` 自动将 `/api` 代理至 `http://localhost:8080`）：

```bash
# 终端 1：Go API 服务 (:8080)
GPUVORTEX_ADMIN_PASSWORD=admin make dev-api

# 终端 2：Vite React 前端 (:5173)
make dev-web
```

### 2. 多阶段 Docker 镜像（`Dockerfile`）

```bash
docker build -t gpuvortex:dev .
docker run --rm -p 8080:8080 \
  -e GPUVORTEX_ADMIN_PASSWORD="change-me" \
  -e GPUVORTEX_SESSION_SECRET="$(openssl rand -hex 32)" \
  gpuvortex:dev
```

最终基于 `alpine:3.21` 的轻量镜像将静态二进制置于 `/usr/local/bin/gpuvortex`，并将前端资源打包到 `/srv/web`。

### 3. Docker Compose（`docker-compose.yaml`）

一键启动 GPUVortex（`:8080`）与 PostgreSQL 16（`:5432`）：

```bash
export GPUVORTEX_ADMIN_PASSWORD="strong-operator-password"
docker compose up -d --build
```

### 4. Kubernetes 原生部署（`deploy/k8s/`）

将控制面部署到集群的 `gpuvortex-system` 命名空间，包含最小权限 RBAC（`ServiceAccount`、`ClusterRole`、`ClusterRoleBinding`）、SQLite 状态 PVC（`gpuvortex-state`）、`GPUVORTEX_K8S_MODE=kube` 以及 `/api/v1/health` 探针：

```bash
kubectl apply -f deploy/k8s/00-namespace.yaml
kubectl -n gpuvortex-system create secret generic gpuvortex-admin \
  --from-literal=password='replace-with-strong-password' \
  --from-literal=session-secret="$(openssl rand -hex 32)"
kubectl apply -f deploy/k8s/
```

---

## 配置参考（`GPUVORTEX_*` 与命令行参数）

定义位于 [`internal/config/config.go`](internal/config/config.go)，命令行参数优先级高于环境变量：

| 环境变量 | CLI 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `GPUVORTEX_ADDR` | `--addr` | `:8080` | HTTP 监听地址与端口 |
| `GPUVORTEX_ADMIN_USERNAME` | `--admin-username` | `admin` | `POST /api/v1/auth/login` 管理员用户名 |
| `GPUVORTEX_ADMIN_PASSWORD` | `--admin-password` | `admin` | 管理员密码（使用开发默认值时启动日志会输出警告） |
| `GPUVORTEX_SESSION_SECRET` | *(仅环境变量)* | 随机 32 字节 hex | Bearer Token HMAC 签名密钥（生产环境建议固定设置以免重启失效） |
| `GPUVORTEX_K8S_MODE` | `--k8s-mode` | `stub` | Kubernetes 客户端模式：`stub`（本地演示）或 `kube`（真实 `client-go` typed + dynamic 客户端） |
| `GPUVORTEX_KUBECONFIG` / `KUBECONFIG` | `--kubeconfig` | *(空)* | `kube` 模式默认 kubeconfig 路径（留空时回退至 `~/.kube/config` 或 In-Cluster 配置） |
| `GPUVORTEX_STORE_MODE` | `--store-mode` | `memory` | 持久化后端：`memory` 或 `sqlite`（设置 `GPUVORTEX_SQLITE_PATH` 时自动启用 `sqlite`） |
| `GPUVORTEX_SQLITE_PATH` | `--sqlite-path` | `gpuvortex.db` *(sqlite 时)* | 纯 Go SQLite 数据库文件路径（兼容 `CGO_ENABLED=0`） |
| `GPUVORTEX_NAMESPACE_PREFIX` | `--namespace-prefix` | `gpuvortex-run-` | 推理工作负载隔离命名空间前缀 |
| `GPUVORTEX_STORAGE_NAMESPACE` | `--storage-namespace` | `gpuvortex-storage` | 存储卷、PVC 与模型权重缓存所在命名空间 |
| `GPUVORTEX_STATIC_DIR` | `--static-dir` | *(空)* | 托管 Signal UI 构建产物的路径（如 `web/dist` 或 `/srv/web`） |

---

## REST API 接口列表与调用示例

路由定义位于 [`internal/server/router.go`](internal/server/router.go)：

| 方法 | 路径 | 鉴权 | 说明 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Public | 存活/就绪探针（`{"status":"ok","product":"gpuvortex"}`） |
| `POST` | `/api/v1/auth/login` | Public | 管理员账号密码登录获取 HMAC Bearer Token |
| `GET` | `/api/v1/auth/session` | Admin Bearer | 校验当前会话并返回管理员主体 |
| `GET` | `/api/v1/clusters` | Admin Bearer | 列出纳管 Kubernetes 集群及 GPU 汇总 |
| `POST` | `/api/v1/clusters` | Admin Bearer | 注册新集群并执行连通性与 GPU 发现 |
| `GET` | `/api/v1/clusters/{id}` | Admin Bearer | 获取单个集群详情 |
| `DELETE` | `/api/v1/clusters/{id}` | Admin Bearer | 移除集群注册 |
| `GET` | `/api/v1/clusters/{id}/dynamo` | Admin Bearer | 探测集群内 NVIDIA Dynamo 平台就绪态（`dynamo-system`、Grove、Kai） |
| `GET` | `/api/v1/deployments` | Admin Bearer | 列出受管 `DynamoGraphDeployment` 实例 |
| `POST` | `/api/v1/deployments/preview` | Admin Bearer | 预览生成的 `DynamoGraphDeployment` JSON 清单（不下发） |
| `POST` | `/api/v1/deployments` | Admin Bearer | 渲染并在 `gpuvortex-run-*` 中部署推理图 |
| `GET` | `/api/v1/deployments/{id}/status` | Admin Bearer | 读取 `DynamoGraphDeployment` CR 实时阶段与就绪状态 |
| `DELETE` | `/api/v1/deployments/{id}` | Admin Bearer | 删除部署实例并安全回收对应 `gpuvortex-run-*` 命名空间 |
| `GET` | `/api/v1/storage/volumes` | Admin Bearer | 列出存储卷 |
| `POST` | `/api/v1/storage/volumes` | Admin Bearer | 在 `gpuvortex-storage` 注册 `local-disk` / `nfs` / `pvc` 卷 |
| `DELETE` | `/api/v1/storage/volumes/{id}` | Admin Bearer | 删除存储卷记录 |
| `GET` | `/api/v1/storage/models` | Admin Bearer | 列出已缓存的 HuggingFace 模型记录 |
| `POST` | `/api/v1/storage/models` | Admin Bearer | 创建指定 `repoId@revision` 的模型预热任务 |
| `GET` | `/api/v1/telemetry/overview` | Admin Bearer | 获取集群、GPU、部署、存储卷汇总及监控组件状态 |

### `curl` 快速调测示例

```bash
# 1. 登录获取管理员 Token
TOKEN=$(curl -fsS -X POST http://localhost:8080/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin"}' | node -e "const d=JSON.parse(require('fs').readFileSync(0,'utf8')); console.log(d.token)")

# 2. 注册集群（默认 StubClient）
curl -fsS -X POST http://localhost:8080/api/v1/clusters \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name":"prod-h100","description":"NVIDIA Dynamo cluster"}'

# 3. 预览 PD 分离 DynamoGraphDeployment 清单
curl -fsS -X POST http://localhost:8080/api/v1/deployments/preview \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name":"qwen3-32b","model":"Qwen/Qwen3-32B","preset":"dynamo-disagg","engine":"vllm","replicas":2,"tensorParallelSize":4}'
```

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
- 全部 `StatusBadge` 同时结合语义色、图标与清晰文字标签。

---

## 测试与端到端验证（`make test` / `make test-e2e`）

| 命令 | 验证范围 |
| --- | --- |
| `make vet` | 对全部 Go 包运行 `go vet ./...` |
| `make test` | 运行 Go 单元测试与 HTTP 集成测试（`internal/auth`、`internal/config`、`internal/deployment`、`internal/k8s`、`internal/server`、`internal/store`）+ 前端 `tsc --noEmit` |
| `make test-e2e` | 构建 `web/dist` 与 `bin/gpuvortex`，在隔离端口 `127.0.0.1:18099` 拉起服务并运行 Playwright Chromium 端到端测试（`web/e2e/control-plane.spec.ts`），覆盖登录、主题持久化、集群、预览、部署、存储缓存、Telemetry KPI 与删除清理 |
| `make build` | 构建前端产物 `web/dist` 与静态二进制 `bin/gpuvortex`（`CGO_ENABLED=0`，`< 50 MB` / 约 `~45 MB`） |
| `make release` | 执行 `vet`、`test`、`build`，交叉编译 `linux/amd64`、`linux/arm64`、`darwin/arm64` 静态二进制、生成 `dist/SHA256SUMS` 并校验 `< 50 MB` 体积预算 |

---

## 目录结构

```text
gpuvortex/
├── cmd/gpuvortex/
│   └── main.go                  # 服务入口、配置加载与优雅退出
├── internal/
│   ├── auth/                    # 管理员认证、HMAC Token 鉴权与测试
│   ├── cluster/                 # 集群纳管、GPU 发现与 Dynamo 状态接口
│   ├── config/                  # GPUVORTEX_* 环境变量配置
│   ├── deployment/              # DynamoGraphDeployment 渲染器与生命周期接口
│   ├── httpx/                   # HTTP JSON 响应与错误封装
│   ├── k8s/                     # ClusterClient 接口、StubClient 与真实 client-go KubeClient
│   ├── server/                  # HTTP ServeMux 组合根、CORS 与 SPA 静态托管
│   ├── storage/                 # gpuvortex-storage 存储卷、PVC 与模型缓存接口
│   ├── store/                   # Store 接口、MemoryStore 与纯 Go SQLiteStore
│   └── telemetry/               # 遥测概览与监控组件接口
├── web/
│   ├── public/
│   │   └── favicon.svg          # gpuvortex.ai 标准 SVG 图标
│   ├── src/
│   │   ├── api/client.ts        # 强类型 API 客户端
│   │   ├── components/          # 可折叠 AdminShell 与顶部应用栏
│   │   ├── features/            # Auth、Telemetry、Clusters、Deployments、Storage 视图
│   │   ├── styles/index.css     # Tailwind CSS v4 + Signal UI Token
│   │   └── ui/                  # Signal UI 基础组件库
│   ├── e2e/control-plane.spec.ts# Playwright 全栈浏览器 E2E 测试
│   ├── playwright.config.ts     # 隔离端口 E2E 配置
│   └── package.json             # React 19、Vite 6、Tailwind v4、TypeScript
├── deploy/k8s/                  # Kubernetes Namespace、RBAC、PVC、Deployment 与 Service 清单
├── docs/
│   ├── assets/
│   │   ├── logo-light.svg       # 标准品牌组合标识（浅色模式）
│   │   ├── logo-dark.svg        # 标准品牌组合标识（暗黑模式）
│   │   ├── logo-mark.svg        # 标准漩涡图形标识
│   │   ├── console-light.png    # Signal UI 浅色模式截图
│   │   └── console-dark.png     # Signal UI 暗黑模式截图
│   ├── architecture.md          # 核心架构说明
│   └── design/signal-ui.md      # Signal UI 视觉规范
├── Dockerfile                   # 多阶段 Alpine 镜像构建文件
├── docker-compose.yaml          # GPUVortex + PostgreSQL 16 编排
├── Makefile                     # dev-api / dev-web / build / test / test-e2e / vet / clean
└── LICENSE                      # Apache License 2.0
```

---

## 路线图、企业支持与开源协议

### 路线图
- ~~为 `k8s.ClusterClient` 提供基于真实 `client-go` 的生产实现（与 `StubClient` 并存）~~（已在 `v0.1.0` 实现）
- ~~基于纯 Go SQLite（`modernc.org/sqlite`）的单二进制零依赖持久化~~（已在 `v0.1.0` 实现）
- 为 `internal/store` 增加可选 PostgreSQL 持久化驱动（`pgx`）
- 在 Telemetry 与 Deployments 页面接入实时 Prometheus / DCGM 时序图表与日志流

### 官网、文档与企业支持
- **官方网站**：[https://gpuvortex.ai/zh/](https://gpuvortex.ai/zh/)（[English](https://gpuvortex.ai/)）
- **在线文档**：[https://gpuvortex.ai/zh/docs/](https://gpuvortex.ai/zh/docs/)（[English Docs](https://gpuvortex.ai/docs/)）
- **企业版与技术支持**：[https://gpuvortex.ai/zh/enterprise/](https://gpuvortex.ai/zh/enterprise/) 或邮件联系 **support@gpuvortex.ai**

### 开源协议
GPUVortex 基于 [Apache License, Version 2.0](LICENSE) 协议开源。  
Copyright 2026 GPUVortex Authors.

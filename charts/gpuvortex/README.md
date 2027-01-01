# GPUVortex Helm Chart

Reusable Helm v3 chart for deploying the GPUVortex control plane on Kubernetes. Derived from the raw manifests in `deploy/k8s/` while keeping those manifests unchanged.

## Prerequisites

- Kubernetes 1.26+
- Helm 3.12+
- A default `StorageClass` if `persistence.enabled=true` and `persistence.storageClassName` is unset

Image tags default to `v<appVersion>` (`v0.3.0`) to match the GHCR container tags (`ghcr.io/gpuvortex/gpuvortex:v0.3.0` and `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge:v0.3.0`). Note that `:v0.3.0` GHCR image tags are published by `.github/workflows/release-images.yml` when the `v0.3.0` git tag is pushed (organization owners should verify package visibility is set to **Public** in GitHub Packages).

## Install Examples

### Default install

Creates a `ServiceAccount`, `ClusterRole`, `ClusterRoleBinding`, `Secret` (with a random 24-character admin password and 48-character session secret preserved across upgrades via `lookup`), `PersistentVolumeClaim`, `Deployment` (`Recreate` strategy for `ReadWriteOnce`), and `Service`.

```bash
helm upgrade --install gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --create-namespace
```

### Existing admin Secret (recommended for production and GitOps)

When `auth.existingSecret` is set, the chart skips rendering a `Secret` resource and references your pre-created Secret.

```bash
kubectl create secret generic my-admin \
  --namespace gpuvortex-system \
  --from-literal=admin-password='<strong-password>' \
  --from-literal=session-secret='<random-hex-secret>'

helm upgrade --install gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --create-namespace \
  --set auth.existingSecret=my-admin
```

### Enable AISimulate sidecar

Adds the `aisimulate-bridge` container bound to pod loopback (`127.0.0.1:8090`) and automatically configures `GPUVORTEX_AISIMULATE_MODE=http` and `GPUVORTEX_AISIMULATE_URL=http://127.0.0.1:<port>`.

```bash
helm upgrade --install gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --create-namespace \
  --set auth.existingSecret=my-admin \
  --set aisimulateSidecar.enabled=true
```

### Full MCP profiles and Prometheus

Escape commas when passing `config.mcpProfiles` through `--set` so Helm treats the value as a single string.

```bash
helm upgrade --install gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --create-namespace \
  --set auth.existingSecret=my-admin \
  --set aisimulateSidecar.enabled=true \
  --set 'config.mcpProfiles=core\,storage\,estimate\,simulation' \
  --set config.prometheusUrl=http://prometheus.monitoring:9090
```

## Upgrade

```bash
helm upgrade gpuvortex ./charts/gpuvortex \
  --namespace gpuvortex-system \
  --reuse-values
```

## Uninstall

```bash
helm uninstall gpuvortex --namespace gpuvortex-system
```

Note: Kubernetes retains the `PersistentVolumeClaim` created by the chart unless deleted explicitly.

## Values

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `replicaCount` | int | `1` | Number of control-plane replicas. Keep at `1` when using SQLite with `ReadWriteOnce` storage. |
| `nameOverride` | string | `""` | Overrides the chart name in resource labels and names. |
| `fullnameOverride` | string | `""` | Overrides the full generated resource name. |
| `image.repository` | string | `ghcr.io/gpuvortex/gpuvortex` | Control-plane container image repository. |
| `image.tag` | string | `""` | Control-plane image tag. Defaults to `v<Chart.AppVersion>` (`v0.3.0`). |
| `image.pullPolicy` | string | `IfNotPresent` | Control-plane image pull policy. |
| `imagePullSecrets` | list | `[]` | Image pull secrets for private registries. |
| `serviceAccount.create` | bool | `true` | Create a dedicated `ServiceAccount`. |
| `serviceAccount.name` | string | `""` | Explicit `ServiceAccount` name. |
| `serviceAccount.annotations` | map | `{}` | Annotations added to the created `ServiceAccount`. |
| `rbac.create` | bool | `true` | Create the control-plane `ClusterRole` and `ClusterRoleBinding`. |
| `auth.adminUsername` | string | `"admin"` | Value for `GPUVORTEX_ADMIN_USERNAME`. |
| `auth.adminPassword` | string | `""` | Password written into the chart-managed Secret. Generates a random 24-character password on install if empty. Ignored when `auth.existingSecret` is set. |
| `auth.sessionSecret` | string | `""` | Optional session secret written into the chart-managed Secret. Generates a random 48-character secret on install if empty. |
| `auth.existingSecret` | string | `""` | Pre-existing Secret containing admin credentials. Disables chart Secret creation. |
| `auth.existingSecretKey` | string | `"admin-password"` | Key holding the admin password (`GPUVORTEX_ADMIN_PASSWORD`). |
| `auth.existingSessionSecretKey` | string | `"session-secret"` | Optional key holding the session secret (`GPUVORTEX_SESSION_SECRET`). |
| `persistence.enabled` | bool | `true` | Persist SQLite state on a `PersistentVolumeClaim`. Uses `emptyDir` when disabled. |
| `persistence.size` | string | `"1Gi"` | PVC storage request size. |
| `persistence.storageClassName` | string | `""` | StorageClass name. Set to `"-"` to emit `storageClassName: ""`; empty omits the field. |
| `persistence.accessModes` | list | `["ReadWriteOnce"]` | PVC access modes. `ReadWriteOnce` or `ReadWriteOncePod` sets Deployment strategy to `Recreate`. |
| `persistence.existingClaim` | string | `""` | Reuse an existing PVC instead of creating one. |
| `persistence.mountPath` | string | `"/var/lib/gpuvortex"` | Container mount path; `GPUVORTEX_SQLITE_PATH` is set to `<mountPath>/gpuvortex.db`. |
| `aisimulateSidecar.enabled` | bool | `false` | Run the `aisimulate-bridge` sidecar container on pod loopback. |
| `aisimulateSidecar.image.repository` | string | `ghcr.io/gpuvortex/gpuvortex-aisimulate-bridge` | Sidecar container image repository. |
| `aisimulateSidecar.image.tag` | string | `""` | Sidecar image tag. Defaults to `v<Chart.AppVersion>` (`v0.3.0`). |
| `aisimulateSidecar.image.pullPolicy` | string | `IfNotPresent` | Sidecar image pull policy. |
| `aisimulateSidecar.port` | int | `8090` | Loopback port for the sidecar HTTP server. |
| `aisimulateSidecar.tokenSecret.name` | string | `""` | Optional Secret name providing `GPUVORTEX_AISIMULATE_TOKEN` and `AISIMULATE_BRIDGE_TOKEN`. |
| `aisimulateSidecar.tokenSecret.key` | string | `"token"` | Key inside `aisimulateSidecar.tokenSecret.name`. |
| `aisimulateSidecar.resources` | map | `500m`/`1Gi` req, `2`/`4Gi` limit | Resource requests and limits for `aisimulate-bridge`. |
| `aisimulateSidecar.securityContext` | map | non-root `65532:65532`, drop `ALL` | Security context for `aisimulate-bridge`. |
| `config.k8sMode` | string | `"kube"` | Value for `GPUVORTEX_K8S_MODE` (`kube` or `stub`). |
| `config.namespacePrefix` | string | `"gpuvortex-run-"` | Value for `GPUVORTEX_NAMESPACE_PREFIX`. |
| `config.namespacePoolMode` | string | `"dynamic"` | Value for `GPUVORTEX_NAMESPACE_POOL_MODE` (`dynamic` or `pool`). |
| `config.namespacePoolPrefix` | string | `""` | Optional value for `GPUVORTEX_NAMESPACE_POOL_PREFIX`. |
| `config.storageNamespace` | string | `"gpuvortex-storage"` | Value for `GPUVORTEX_STORAGE_NAMESPACE`. |
| `config.mcpProfiles` | string | `"core"` | Comma-separated `GPUVORTEX_MCP_PROFILES` (`core,storage,estimate,simulation`). |
| `config.mcpStoragePathPrefixes` | string | `""` | Optional comma-separated `GPUVORTEX_MCP_STORAGE_PATH_PREFIXES`. |
| `config.prometheusUrl` | string | `""` | Optional `GPUVORTEX_PROMETHEUS_URL`. |
| `config.corsOrigins` | string | `""` | Optional comma-separated `GPUVORTEX_CORS_ORIGINS`. |
| `config.simulationMode` | string | `""` | Optional `GPUVORTEX_SIMULATION_MODE` (`stub` or `incluster`). |
| `config.aiperfImage` | string | `""` | Optional `GPUVORTEX_AIPERF_IMAGE`. |
| `config.aisimulateMode` | string | `"stub"` | Value for `GPUVORTEX_AISIMULATE_MODE` when sidecar is disabled. |
| `config.aisimulateUrl` | string | `""` | Optional `GPUVORTEX_AISIMULATE_URL` when sidecar is disabled. |
| `extraEnv` | list | `[]` | Additional env entries appended to the `gpuvortex` container. |
| `service.type` | string | `"ClusterIP"` | Kubernetes `Service` type. |
| `service.port` | int | `8080` | Kubernetes `Service` port targeting container port `http` (`8080`). |
| `service.nodePort` | int | unset | Optional `nodePort` when `service.type` is `NodePort`. |
| `service.annotations` | map | `{}` | Annotations added to the `Service`. |
| `resources` | map | `100m`/`128Mi` req, `1`/`512Mi` limit | Resource requests and limits for the `gpuvortex` container. |
| `podSecurityContext` | map | non-root `65532:65532`, `fsGroup: 65532` | Pod-level security context. |
| `securityContext` | map | non-root `65532:65532`, drop `ALL` | Container-level security context for `gpuvortex`. |
| `podAnnotations` | map | `{}` | Annotations added to pod template metadata. |
| `nodeSelector` | map | `{}` | Pod node selector constraints. |
| `tolerations` | list | `[]` | Pod tolerations. |
| `affinity` | map | `{}` | Pod affinity rules. |

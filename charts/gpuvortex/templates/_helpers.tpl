{{/*
Expand the name of the chart.
*/}}
{{- define "gpuvortex.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "gpuvortex.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "gpuvortex.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels.
*/}}
{{- define "gpuvortex.labels" -}}
helm.sh/chart: {{ include "gpuvortex.chart" . }}
{{ include "gpuvortex.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels.
*/}}
{{- define "gpuvortex.selectorLabels" -}}
app.kubernetes.io/name: {{ include "gpuvortex.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Create the name of the ServiceAccount to use.
*/}}
{{- define "gpuvortex.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "gpuvortex.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Create the name of the admin credentials Secret to use.
*/}}
{{- define "gpuvortex.secretName" -}}
{{- if .Values.auth.existingSecret }}
{{- .Values.auth.existingSecret }}
{{- else }}
{{- printf "%s-admin" (include "gpuvortex.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{/*
Create the name of the state PersistentVolumeClaim to use.
*/}}
{{- define "gpuvortex.pvcName" -}}
{{- if .Values.persistence.existingClaim }}
{{- .Values.persistence.existingClaim }}
{{- else }}
{{- printf "%s-state" (include "gpuvortex.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{/*
Create the name of the ClusterRole and ClusterRoleBinding.
*/}}
{{- define "gpuvortex.rbacName" -}}
{{- printf "%s-control-plane" (include "gpuvortex.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Default image tag prefixed with "v" to match container release tags.
*/}}
{{- define "gpuvortex.defaultImageTag" -}}
{{- $v := .Chart.AppVersion | toString }}
{{- if hasPrefix "v" $v }}
{{- $v }}
{{- else }}
{{- printf "v%s" $v }}
{{- end }}
{{- end }}

{{/*
Resolve the main control-plane image tag.
*/}}
{{- define "gpuvortex.imageTag" -}}
{{- default (include "gpuvortex.defaultImageTag" .) .Values.image.tag }}
{{- end }}

{{/*
Resolve the AISimulate bridge sidecar image tag.
*/}}
{{- define "gpuvortex.aisimulateImageTag" -}}
{{- default (include "gpuvortex.defaultImageTag" .) .Values.aisimulateSidecar.image.tag }}
{{- end }}

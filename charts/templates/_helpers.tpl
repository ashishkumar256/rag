{{- define "rag-server.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- define "rag-server.fullname" -}}
{{- if .Values.fullnameOverride -}}{{ .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}{{- else -}}{{ printf "%s-%s" .Release.Name (include "rag-server.name" .) | trunc 63 | trimSuffix "-" }}{{- end -}}
{{- end -}}
{{- define "rag-server.credentialsSecretName" -}}
{{- if .Values.credentials.groqApiKey -}}
{{- printf "%s-credentials" (include "rag-server.fullname" .) -}}
{{- else -}}
{{- .Values.groq.existingSecret | default "" -}}
{{- end -}}
{{- end -}}
{{- define "rag-server.labels" -}}
app.kubernetes.io/name: {{ include "rag-server.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version | replace "+" "_" }}
{{- end -}}

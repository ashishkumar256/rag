{{- define "rag-search.fullname" -}}
{{- default (printf "%s-%s" .Release.Name .Chart.Name) .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- define "rag-search.labels" -}}
app.kubernetes.io/name: rag-search
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version | replace "+" "_" }}
{{- end -}}
{{- define "rag-search.credentialsSecretName" -}}
{{- if .Values.credentials.groqApiKey -}}
{{- printf "%s-credentials" (include "rag-search.fullname" .) -}}
{{- else -}}
{{- .Values.groq.existingSecret | default "" -}}
{{- end -}}
{{- end -}}

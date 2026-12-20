#!/usr/bin/env bash
# Apply the Azure AI Foundry guardrail (RAI policy) to the chat deployment.
#
# Runs as a step of the manual deploy workflow, after "Azure Login". It:
#   1. finds the Azure OpenAI / Foundry account from the subdomain of
#      AZURE_OPENAI_ENDPOINT (so no extra secrets are needed),
#   2. creates or updates the RAI policy from guardrail-policy.json,
#   3. points the chat deployment at that policy, keeping every other
#      deployment setting as it is.
#
# Only generally available API versions and filters are used: no preview
# features (no Spotlighting, PII filter or groundedness detection).
#
# Required env: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_CHAT_DEPLOYMENT
# Optional env: GUARDRAIL_POLICY_NAME (default invint-guardrail)
set -euo pipefail

API_VERSION="2025-06-01"   # GA Microsoft.CognitiveServices API version
POLICY_NAME="${GUARDRAIL_POLICY_NAME:-invint-guardrail}"
POLICY_FILE="$(dirname "$0")/guardrail-policy.json"
: "${AZURE_OPENAI_ENDPOINT:?AZURE_OPENAI_ENDPOINT is not set}"
: "${AZURE_OPENAI_CHAT_DEPLOYMENT:?AZURE_OPENAI_CHAT_DEPLOYMENT is not set}"

# https://<subdomain>.openai.azure.com/ or https://<subdomain>.cognitiveservices.azure.com/
subdomain="$(sed -E 's#^https?://([^./]+)\..*$#\1#' <<<"$AZURE_OPENAI_ENDPOINT" | tr '[:upper:]' '[:lower:]')"
account_id="$(az cognitiveservices account list -o json \
  | jq -r --arg s "$subdomain" '[.[] | select(((.properties.customSubDomainName // .name) | ascii_downcase) == $s)][0].id // empty')"
if [ -z "$account_id" ]; then
  echo "No Azure OpenAI / Foundry account found for subdomain '$subdomain'" >&2
  exit 1
fi
echo "Account: $account_id"

policy_url="https://management.azure.com${account_id}/raiPolicies/${POLICY_NAME}?api-version=${API_VERSION}"
az rest --method put --url "$policy_url" --body @"$POLICY_FILE" -o none
echo "Guardrail policy '$POLICY_NAME' applied."

deployment_url="https://management.azure.com${account_id}/deployments/${AZURE_OPENAI_CHAT_DEPLOYMENT}?api-version=${API_VERSION}"
current="$(az rest --method get --url "$deployment_url" -o json)"
if [ "$(jq -r '.properties.raiPolicyName // ""' <<<"$current")" = "$POLICY_NAME" ]; then
  echo "Deployment '$AZURE_OPENAI_CHAT_DEPLOYMENT' already uses '$POLICY_NAME'."
  exit 0
fi

# PUT back what is there now, with only raiPolicyName changed.
body="$(mktemp)"
trap 'rm -f "$body"' EXIT
jq --arg p "$POLICY_NAME" '{
    sku: .sku,
    properties: (.properties
      | {model, versionUpgradeOption, raiPolicyName}
      | with_entries(select(.value != null))
      | .raiPolicyName = $p
      | .model |= {format, name, version})
  } | with_entries(select(.value != null))' <<<"$current" > "$body"
az rest --method put --url "$deployment_url" --body @"$body" -o none
echo "Deployment '$AZURE_OPENAI_CHAT_DEPLOYMENT' now uses '$POLICY_NAME'."

#!/usr/bin/env bash
# Make sure an Azure AI Language resource exists for the PII guardrail
# (guardrails/pii.py), and export its endpoint and key for the next steps.
#
# Runs as a step of the manual deploy workflow, after "Azure Login":
#   * reuses a Language (TextAnalytics) resource in the subscription, if any;
#   * otherwise creates one on the Free tier (F0: 5,000 text records a month)
#     in the same resource group and region as the Azure OpenAI account;
#   * writes AZURE_LANGUAGE_ENDPOINT and AZURE_LANGUAGE_KEY to $GITHUB_ENV
#     (the key is masked in the log) for the Kubernetes secret step.
#
# PII detection is generally available; no preview features are used.
#
# Required env: AZURE_OPENAI_ENDPOINT. Optional: LANGUAGE_SKU (default F0).
set -euo pipefail

# shellcheck source=../lib/azure.sh
source "$(dirname "$0")/../lib/azure.sh"
SKU="${LANGUAGE_SKU:-F0}"

language="$(az cognitiveservices account list -o json \
  | jq -c '[.[] | select(.kind == "TextAnalytics")][0] // empty')"

if [ -z "$language" ]; then
  openai="$(find_openai_account)"
  group="$(jq -r .resourceGroup <<<"$openai")"
  location="$(jq -r .location <<<"$openai")"
  # Globally unique, stable name derived from the OpenAI account.
  name="invint-language-$(jq -r .id <<<"$openai" | sha256sum | cut -c1-8)"
  echo "Creating Language resource '$name' ($SKU) in $group / $location"
  # --yes accepts the service terms non-interactively.
  az cognitiveservices account create \
    --name "$name" --resource-group "$group" --location "$location" \
    --kind TextAnalytics --sku "$SKU" --custom-domain "$name" --yes -o none
  language="$(az cognitiveservices account show --name "$name" --resource-group "$group" -o json)"
fi

name="$(jq -r .name <<<"$language")"
group="$(jq -r .resourceGroup <<<"$language")"
endpoint="$(jq -r .properties.endpoint <<<"$language")"
key="$(az cognitiveservices account keys list --name "$name" --resource-group "$group" --query key1 -o tsv)"
echo "Language resource: $name"

echo "::add-mask::$key"
{
  echo "AZURE_LANGUAGE_ENDPOINT=$endpoint"
  echo "AZURE_LANGUAGE_KEY=$key"
} >> "${GITHUB_ENV:-/dev/null}"

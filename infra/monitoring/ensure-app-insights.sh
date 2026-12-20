#!/usr/bin/env bash
# Make sure Application Insights exists for traces, metrics and logs
# (observability/), and export its connection string for the next steps.
#
# Runs as a step of the manual deploy workflow, after "Azure Login". It:
#   * creates, or reuses, a Log Analytics workspace and a workspace-based
#     Application Insights resource next to the Azure OpenAI account;
#   * caps the workspace's daily ingestion (default 0.15 GB/day, about
#     4.5 GB a month, within the 5 GB a month that Log Analytics does not
#     charge for), so telemetry cannot run up a bill;
#   * writes APPLICATIONINSIGHTS_CONNECTION_STRING to $GITHUB_ENV (masked).
#
# Application Insights and the Azure Monitor OpenTelemetry distro are
# generally available. Required env: AZURE_OPENAI_ENDPOINT.
# Optional: MONITORING_DAILY_CAP_GB (default 0.15), MONITORING_RETENTION_DAYS (default 30).
set -euo pipefail

# shellcheck source=../lib/azure.sh
source "$(dirname "$0")/../lib/azure.sh"
CAP_GB="${MONITORING_DAILY_CAP_GB:-0.15}"
RETENTION="${MONITORING_RETENTION_DAYS:-30}"

openai="$(find_openai_account)"
group="$(jq -r .resourceGroup <<<"$openai")"
location="$(jq -r .location <<<"$openai")"
suffix="$(jq -r .id <<<"$openai" | sha256sum | cut -c1-8)"
workspace="invint-logs-$suffix"
component="invint-appinsights-$suffix"

az extension add --name application-insights --upgrade --yes -o none 2>/dev/null || true

if ! az monitor log-analytics workspace show --resource-group "$group" --workspace-name "$workspace" -o none 2>/dev/null; then
  echo "Creating Log Analytics workspace '$workspace' in $group / $location"
  az monitor log-analytics workspace create \
    --resource-group "$group" --workspace-name "$workspace" --location "$location" \
    --retention-time "$RETENTION" -o none
fi
az monitor log-analytics workspace update \
  --resource-group "$group" --workspace-name "$workspace" --quota "$CAP_GB" -o none
workspace_id="$(az monitor log-analytics workspace show --resource-group "$group" --workspace-name "$workspace" --query id -o tsv)"
echo "Workspace: $workspace (daily cap ${CAP_GB} GB, retention ${RETENTION} days)"

if ! az monitor app-insights component show --app "$component" --resource-group "$group" -o none 2>/dev/null; then
  echo "Creating Application Insights '$component'"
  az monitor app-insights component create \
    --app "$component" --resource-group "$group" --location "$location" \
    --kind web --application-type web --workspace "$workspace_id" -o none
fi
connection="$(az monitor app-insights component show --app "$component" --resource-group "$group" --query connectionString -o tsv)"
echo "Application Insights: $component"

echo "::add-mask::$connection"
echo "APPLICATIONINSIGHTS_CONNECTION_STRING=$connection" >> "${GITHUB_ENV:-/dev/null}"

#!/usr/bin/env bash
# Shared helpers for the infra scripts. Source it; needs az and jq.

# Print the JSON of the Azure OpenAI / Foundry account whose subdomain
# matches AZURE_OPENAI_ENDPOINT, e.g. https://<subdomain>.openai.azure.com/
find_openai_account() {
  : "${AZURE_OPENAI_ENDPOINT:?AZURE_OPENAI_ENDPOINT is not set}"
  local subdomain account
  subdomain="$(sed -E 's#^https?://([^./]+)\..*$#\1#' <<<"$AZURE_OPENAI_ENDPOINT" | tr '[:upper:]' '[:lower:]')"
  account="$(az cognitiveservices account list -o json \
    | jq -c --arg s "$subdomain" '[.[] | select(((.properties.customSubDomainName // .name) | ascii_downcase) == $s)][0] // empty')"
  if [ -z "$account" ]; then
    echo "No Azure OpenAI / Foundry account found for subdomain '$subdomain'" >&2
    return 1
  fi
  printf '%s\n' "$account"
}

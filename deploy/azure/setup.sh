#!/usr/bin/env bash
# One-time Azure setup for the Atlas demo. Read docs/DEPLOY_AZURE.md first.
#
# Creates: a resource group, a Container Apps environment (with its Log
# Analytics workspace), the container app itself, and an Entra ID app
# registration that GitHub Actions signs in as through OIDC.
#
# Required environment variables:
#   ANTHROPIC_API_KEY     the key the demo uses to call Claude
# Optional:
#   LANGSMITH_API_KEY     turns on tracing of live demo requests
#   LOCATION              Azure region (default eastus)
#   PREFIX                name prefix (default atlas-demo)
#   GITHUB_REPO           owner/name (default jamesjxlin-git/atlas)
#   GENERATION_MODEL      default claude-sonnet-5-5 (switch after the bakeoff)
#   MIN_REPLICAS          1 keeps the demo warm; 0 scales to zero when idle
set -euo pipefail

: "${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY first}"
LOCATION="${LOCATION:-eastus}"
PREFIX="${PREFIX:-atlas-demo}"
GITHUB_REPO="${GITHUB_REPO:-jamesjxlin-git/atlas}"
GENERATION_MODEL="${GENERATION_MODEL:-claude-sonnet-5-5}"
MIN_REPLICAS="${MIN_REPLICAS:-1}"
RG="${PREFIX}-rg"
ENV_NAME="${PREFIX}-env"
APP="${PREFIX}-app"
IMAGE="ghcr.io/${GITHUB_REPO}:latest"

az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

echo "==> Resource group and Container Apps environment"
az group create --name "$RG" --location "$LOCATION" --output none
az containerapp env create --name "$ENV_NAME" --resource-group "$RG" \
  --location "$LOCATION" --output none

echo "==> Container app (1 vCPU, 2 GiB; models need about 1 GiB)"
secrets=("anthropic-key=${ANTHROPIC_API_KEY}")
env_vars=("ANTHROPIC_API_KEY=secretref:anthropic-key"
          "ATLAS_GENERATION_MODEL=${GENERATION_MODEL}"
          "ATLAS_ASKS_PER_VISITOR=20" "ATLAS_ASKS_PER_DAY=500"
          "ATLAS_VISITOR_SALT=$(openssl rand -hex 16)")
if [[ -n "${LANGSMITH_API_KEY:-}" ]]; then
  secrets+=("langsmith-key=${LANGSMITH_API_KEY}")
  env_vars+=("LANGSMITH_API_KEY=secretref:langsmith-key" "LANGSMITH_TRACING=true"
             "LANGSMITH_PROJECT=atlas-demo")
fi
az containerapp create --name "$APP" --resource-group "$RG" \
  --environment "$ENV_NAME" --image "$IMAGE" \
  --target-port 8000 --ingress external \
  --cpu 1.0 --memory 2.0Gi \
  --min-replicas "$MIN_REPLICAS" --max-replicas 1 \
  --secrets "${secrets[@]}" --env-vars "${env_vars[@]}" --output none

echo "==> Identity for GitHub Actions (OIDC, no stored passwords)"
SUB_ID=$(az account show --query id -o tsv)
TENANT_ID=$(az account show --query tenantId -o tsv)
CLIENT_ID=$(az ad app create --display-name "${PREFIX}-github" --query appId -o tsv)
az ad sp create --id "$CLIENT_ID" --output none
# Least privilege: only this resource group, not the whole subscription.
az role assignment create --assignee "$CLIENT_ID" --role Contributor \
  --scope "/subscriptions/${SUB_ID}/resourceGroups/${RG}" --output none
az ad app federated-credential create --id "$CLIENT_ID" --parameters "{
  \"name\": \"github-demo-environment\",
  \"issuer\": \"https://token.actions.githubusercontent.com\",
  \"subject\": \"repo:${GITHUB_REPO}:environment:demo\",
  \"audiences\": [\"api://AzureADTokenExchange\"]
}" --output none

FQDN=$(az containerapp show --name "$APP" --resource-group "$RG" \
  --query properties.configuration.ingress.fqdn -o tsv)
cat <<SUMMARY

Done. Add these in GitHub -> Settings -> Secrets and variables -> Actions:

  Secrets:   AZURE_CLIENT_ID=${CLIENT_ID}
             AZURE_TENANT_ID=${TENANT_ID}
             AZURE_SUBSCRIPTION_ID=${SUB_ID}
  Variables: AZURE_RESOURCE_GROUP=${RG}
             AZURE_CONTAINERAPP_NAME=${APP}
             AZURE_DEPLOY_ENABLED=true

Demo URL: https://${FQDN}
SUMMARY

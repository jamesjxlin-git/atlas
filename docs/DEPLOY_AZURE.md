# Deploying the Atlas demo to Azure

This is the part that needs your accounts. It takes about 30 minutes once, and after that every merge to `main` deploys by itself.

What you end up with:

```
push to main ──► GitHub Actions "Deploy demo"
                   ├─ image:   build Dockerfile ─► ghcr.io/jamesjxlin-git/atlas:<commit>
                   └─ rollout: azure/login (OIDC) ─► az containerapp update ─► smoke test /readyz
                                                          │
                                   Azure Container Apps: atlas-demo-app (1 replica, 1 vCPU, 2 GiB)
                                   https://atlas-demo-app.<random>.<region>.azurecontainerapps.io
```

## What it costs (check before you start)

Estimates from Azure's published consumption rates; check the [Container Apps pricing page](https://azure.microsoft.com/pricing/details/container-apps/) because rates change.

| Item | Setting | Rough monthly cost |
| --- | --- | --- |
| Container app, always warm | `MIN_REPLICAS=1`, 1 vCPU / 2 GiB, mostly idle | about $20 to $30 |
| Container app, scale to zero | `MIN_REPLICAS=0` | near $0, but the first visitor waits 20 to 60 s for models to load |
| Log Analytics | default retention | a few dollars at demo traffic |
| Image registry | GitHub Container Registry, public image | $0 |
| Claude API | Sonnet 5.5, 500 questions/day cap | at most about $6/day if the cap is hit every day; realistically cents |

Recommendation: run with `MIN_REPLICAS=0` while you build, switch to `1` for the weeks around the 2027-02-07 demo and interviews. Azure for Students credit ($100) covers that. **Set a budget alert** (step 6) either way.

## 1. Prerequisites on your machine

```bash
# Azure CLI: https://learn.microsoft.com/cli/azure/install-azure-cli
az login                      # opens a browser
az account show -o table      # confirm the subscription (e.g. "Azure for Students")
```

## 2. Publish the first image

The setup script points the app at `ghcr.io/jamesjxlin-git/atlas:latest`, so that image must exist first.

1. Merge the PR (or run **Actions → Deploy demo → Run workflow** on the branch). The `image` job pushes the image; `rollout` is skipped for now, which is expected.
2. Make the package public, so Azure can pull it without a registry password: GitHub → your profile → **Packages → atlas → Package settings → Change visibility → Public**. The code is already public, and the image holds only code, public model weights and the MIT-licensed PubMedQA abstracts. No keys are baked in.

## 3. Create the Azure resources

```bash
export ANTHROPIC_API_KEY=sk-ant-...          # the demo's own key; see step 6 for a spend limit
export LANGSMITH_API_KEY=lsv2_...            # optional: trace live demo questions
export MIN_REPLICAS=0                        # 1 to keep it warm
./deploy/azure/setup.sh
```

The script (read it first, it is short) creates a resource group `atlas-demo-rg`, a Container Apps environment, the container app with your keys stored as **Container Apps secrets** (not plain environment variables), and an Entra ID app registration that GitHub can sign in as. It prints the values for the next step and the demo URL.

## 4. Connect GitHub to Azure

In the repo: **Settings → Environments → New environment → `demo`** (the Azure identity only trusts jobs in this environment; you can add yourself as a required reviewer to approve each deploy).

Then **Settings → Secrets and variables → Actions**, and add what the script printed:

| Kind | Name |
| --- | --- |
| Secret | `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` |
| Variable | `AZURE_RESOURCE_GROUP`, `AZURE_CONTAINERAPP_NAME`, `AZURE_DEPLOY_ENABLED` = `true` |

None of these is a password. The deploy job asks GitHub for a short-lived OpenID Connect token and Azure exchanges it for access to that one resource group.

## 5. Deploy and check

Run **Actions → Deploy demo → Run workflow** on `main`. The `rollout` job updates the app and waits for `/readyz`; the run summary shows the URL. Open it, try a sample question, and check:

```bash
curl https://<fqdn>/readyz        # {"ready": true}
curl https://<fqdn>/api/info      # documents: 950, generation_enabled: true
```

Optional, better health checks: in the Azure portal, **Container App → Containers → Health probes**, set Readiness to HTTP `GET /readyz` on port 8000 and Liveness to `GET /healthz`. Without them Azure uses a TCP check, which passes before the index finishes loading.

## 6. Guard rails

* **Azure budget alert:** portal → **Cost Management → Budgets → Add**, scope `atlas-demo-rg`, e.g. $15/month with an email at 80%.
* **Anthropic spend limit:** create a separate API key (or workspace) for the demo in the Claude Console and set a monthly limit on it. The app's daily caps (`ATLAS_ASKS_PER_DAY`, `ATLAS_ASKS_PER_VISITOR`) are the second line of defence.
* **Change limits or model without a rebuild:**
  `az containerapp update -n atlas-demo-app -g atlas-demo-rg --set-env-vars ATLAS_GENERATION_MODEL=claude-haiku-5-5`

## Turning it off

```bash
az containerapp update -n atlas-demo-app -g atlas-demo-rg --min-replicas 0   # pause
az group delete -n atlas-demo-rg                                             # remove everything
```

## If something fails

| Symptom | Likely cause |
| --- | --- |
| `rollout` skipped | `AZURE_DEPLOY_ENABLED` variable not set to `true` |
| `AADSTS700213: No matching federated identity record` | The job didn't run in the `demo` environment, or the repo name differs from the federated credential subject |
| App stuck at "Activating", image pull error | The GHCR package is still private (step 2) |
| `/readyz` 503 with an error | Open **Log stream** in the portal; startup errors are logged there |
| `generation_enabled: false` | `ANTHROPIC_API_KEY` secret missing or misspelt |

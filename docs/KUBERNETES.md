# Optional: run the demo on local Kubernetes

This is a learning trial, not the production path (that is Azure Container Apps, which runs Kubernetes for you underneath). It shows the same container with explicit probes, resource limits and a Service, which is the vocabulary interviewers ask about.

Uses [kind](https://kind.sigs.k8s.io/) (Kubernetes in Docker). minikube or Docker Desktop's built-in Kubernetes work the same way.

```bash
# 1. Build the image locally (first build ~10 minutes: it downloads PyTorch and model weights)
docker build -t atlas-demo:local .

# 2. Create a cluster and load the image into it (no registry needed)
kind create cluster --name atlas
kind load docker-image atlas-demo:local --name atlas

# 3. Secrets (optional: without a key, retrieval works and /api/ask returns 503)
kubectl create secret generic atlas-secrets --from-literal=ANTHROPIC_API_KEY=sk-ant-...

# 4. Deploy and watch the probes turn the pod Ready
kubectl apply -f k8s/deployment.yaml
kubectl get pods -w            # READY 0/1 while models load, then 1/1

# 5. Open it
kubectl port-forward svc/atlas 8000:80
open http://localhost:8000
```

Things worth trying, and what they teach:

* `kubectl describe pod -l app=atlas`: watch the startup probe hold off the liveness probe while models load. Remove the startup probe and the pod can get killed mid-load (a classic crash loop).
* `kubectl scale deploy/atlas --replicas=2`: now each pod has its own rate-limit counters and answer cache, so a visitor gets twice the cap. That is why the demo runs one replica, and why a shared store (Redis) is the next step if it ever needs two.
* Set `limits.memory` to `512Mi` and apply: the pod is OOM-killed while loading models. The models need about 1 GiB.

Clean up: `kind delete cluster --name atlas`.

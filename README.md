# End-to-End MLOps Pipeline — Olivetti Faces

An automated MLOps pipeline that trains a `DecisionTreeClassifier` on the
**Olivetti faces** dataset, validates it through **GitHub Actions CI**,
serves predictions through a **Flask** web app, ships as a **Docker** image,
and deploys to **Kubernetes** with self-healing replicas.

> **Repository:** `https://github.com/<your-username>/<repo-name>`
> **Docker Hub:** `https://hub.docker.com/r/<your-username>/olivetti-faces-app`

---

## Verified environment

This pipeline was built and run on the following toolchain:

| Tool | Version |
|------|---------|
| OS | Windows 11 |
| Git | 2.54.0 |
| Conda | 23.1.0 |
| Python | 3.11 |
| Docker | 29.3.1 |
| kubectl | 1.34.1 |
| minikube | 1.38.1 |

Python package versions are pinned in `requirements.txt` for reproducibility.

---

## 1. Architecture

```
 Olivetti faces (sklearn)
          │
          ▼
   train.py ──► savedmodel.pth ──► test.py ──► test accuracy
          │                                        ▲
          │                                        │
          └──────── GitHub Actions CI (ci.yml) ────┘
                            │
                            ▼
              Flask app (app.py + templates/)
                            │
                            ▼
                   Dockerfile ──► Docker Hub
                            │
                            ▼
            Kubernetes (Deployment ×3 + NodePort Service)
```

## 2. Branch strategy

| Branch        | Purpose                                            | Key files added |
|---------------|----------------------------------------------------|-----------------|
| `main`        | Initial scaffold only                              | `README.md`, `.gitignore` |
| `dev`         | Model development + training/testing CI            | `train.py`, `test.py`, `requirements.txt`, `.github/workflows/ci.yml` |
| `docker_cicd` | Flask app, Docker image, Docker CI, K8s manifests  | `app.py`, `templates/`, `Dockerfile`, `.dockerignore`, `.github/workflows/docker-ci.yml`, `k8s/` |

`dev` and `docker_cicd` are **not** merged back into `main` (per the spec).
The exact git commands to reproduce this layout are in **`GIT_WORKFLOW.md`**.

## 3. Dataset & model

- **Dataset:** Olivetti faces — 400 images, 40 people × 10 images, 64×64 grayscale,
  loaded via `fetch_olivetti_faces()`. Features are pre-scaled to `[0, 1]`.
- **Split:** `train_test_split(test_size=0.30, random_state=42, stratify=y)`
  → 280 train / 120 test (7/3 per person).
- **Model:** `DecisionTreeClassifier(random_state=42)`, serialised with `joblib`
  to `savedmodel.pth`.

`random_state` is fixed in both scripts, so `test.py` reconstructs the identical
test split without needing it persisted.

## 4. Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py     # creates savedmodel.pth
python test.py      # prints test accuracy
python app.py       # serves the web app at http://localhost:5000
```

## 5. Docker

```bash
# Build (trains the model inside the image)
docker build -t <your-username>/olivetti-faces-app:latest .

# Run
docker run -p 5000:5000 <your-username>/olivetti-faces-app:latest
# open http://localhost:5000

# Push
docker login
docker push <your-username>/olivetti-faces-app:latest
```

## 6. Kubernetes (minikube)

```bash
minikube start

# point the image to your repo, then:
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

kubectl get pods            # 3 pods Running
minikube service olivetti-faces-service --url   # opens the NodePort URL

# Self-healing demo: delete one pod, watch it respawn back to 3
kubectl delete pod <pod-name>
kubectl get pods -w
```

## 7. CI/CD

- **`ci.yml`** (runs on push): checks out code, sets up Python 3.11, installs
  dependencies, runs `train.py`, then `test.py` — the `check_working_repo` job.
- **`docker-ci.yml`** (runs on push to `docker_cicd`): builds the image and
  pushes it to Docker Hub using repo secrets `DOCKERHUB_USERNAME` and
  `DOCKERHUB_TOKEN`.

## 8. Web app

`GET /` serves an upload form. On `POST`, the uploaded image is converted to
grayscale, resized to 64×64, scaled to `[0, 1]`, flattened to a 4096-D vector
and classified. The predicted subject ID (0–39) is shown. `GET /health` returns
`{"status":"ok"}` for the Kubernetes probes.

## 9. Notes on the spec

The brief's overview mentions "PyTorch" and "quantization", but the concrete
tasks specify a scikit-learn `DecisionTreeClassifier`. This repo follows the
concrete tasks. The `.pth` extension is kept as requested — it is a joblib
pickle, not a torch checkpoint. See **`REPORT_GUIDE.md`** for the analysis
section (including the sklearn-equivalent of "model optimisation").

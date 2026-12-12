# Workflow-CI — Telco Churn

Re-training otomatis model churn dengan **MLflow Project** + **GitHub Actions**, lalu membangun Docker image model (`mlflow models build-docker`) dan push ke Docker Hub.

```
Workflow-CI
├── .github/workflows/ci.yml
├── MLProject
│   ├── modelling.py
│   ├── conda.yaml
│   ├── MLProject
│   └── telco_churn_preprocessing/   # train.csv, test.csv
├── DockerHub.txt                     # tautan image di Docker Hub
└── mlruns/                           # artefak MLflow yang di-commit oleh CI
```

Trigger: push ke `MLProject/**` atau manual (Actions → Run workflow).

Secrets yang dibutuhkan (Settings → Secrets and variables → Actions):
- `DOCKER_HUB_USERNAME`
- `DOCKER_HUB_ACCESS_TOKEN`

Jalankan lokal:

```bash
mlflow run MLProject --env-manager=local
```

# Remote CI/CD and GHCR Verification Report

**Repository:** `https://github.com/adityahadagalle/Sentiment-mlops` (`C:\Users\adity\Downloads\Sentiment-mlops`)  
**Verification Date:** 2026-12-13  
**Policy:** Zero model training, zero checkpoint modifications, honest distinction between GHCR publishing and remote cloud deployment.

---

## 1. Executive Summary

End-to-end remote CI/CD and GitHub Container Registry (GHCR) verification **PASSED** on the latest pushed commit (`f7d87e36c3f9cdf96506580ccf4c49801c067a9c` on `main`). GitHub Actions `CI` (`49120108140`) passed all lint, Pytest, `pip-audit`, and Docker build/smoke steps, and `CD` (`49120161475`) built and published both `ghcr.io/adityahadagalle/sentiment-mlops/backend` and `ghcr.io/adityahadagalle/sentiment-mlops/frontend` (`sha-f7d87e3`, `v1.0.0`, `latest`). Both published images were pulled locally (`BACKEND_PULL_EXIT=0`, `FRONTEND_PULL_EXIT=0`), run together on an isolated Docker network, and verified end-to-end across `/health`, `/ready`, `/api/v1/predict`, Nginx proxying, and safe `degraded`/`503` missing-model handling. Remote cloud deployment remains **NOT TESTED (Skipped)** because `vars.DEPLOY_ENABLED` and `secrets.DEPLOY_HOST` are not configured.

---

## 2. Latest Commit Tested

- **Commit SHA:** `f7d87e36c3f9cdf96506580ccf4c49801c067a9c` (`f7d87e3`)
- **Branch:** `main`
- **Message:** `audit: fix ABSA v2.0.0 version detection and add final production audit MD/PDF + evidence`

---

## 3. CI Verification — PASS

- **Workflow Run:** `CI` (`id: 49120108140`) — `https://github.com/adityahadagalle/Sentiment-mlops/actions/runs/49120108140`
- **Status / Conclusion:** `completed` / **`success`**

| CI Job | What Was Tested | Exact Result | Status |
|---|---|---|---|
| `Lint, Pytest & Security Audit` | `ruff check src tests`, `pytest -v --junitxml=reports/junit-ci.xml`, JUnit artifact upload, `pip-audit -r requirements.txt` | `completed` / `success` | **PASS** |
| `Build Backend & Frontend Docker Images` | Build `sentiment-mlops-backend:ci-<sha>` & `frontend:ci-<sha>`, container `/health` & `/metrics` smoke test | `completed` / `success` | **PASS** |

---

## 4. Docker Build and Smoke Test (GitHub Actions)

- **Tested:** Remote `ubuntu-latest` Docker Buildx build of `Dockerfile` and `frontend/Dockerfile`, followed by `docker run` smoke test curling `/health` and `/metrics` (`sentiment_requests_total`).
- **Result:** **PASS** (Job `Build Backend & Frontend Docker Images` concluded `success` in run `49120108140`).

---

## 5. CD Workflow Verification

- **Workflow Run:** `CD` (`id: 49120161475`) — `https://github.com/adityahadagalle/Sentiment-mlops/actions/runs/49120161475`
- **Trigger:** `workflow_run` after `CI` (`49120108140`) completed with `success` on `main`.

| CD Job | What Was Tested | Exact Result | Status |
|---|---|---|---|
| `Build & Push Images to GHCR` | Login to `ghcr.io`, build & push `backend` and `frontend` (`sha-f7d87e3`, `v1.0.0`, `latest`), `imagetools inspect` | `completed` / `success` | **PASS** |
| `Post-Push Deployment (Requires Configured Hosting Secrets)` | Conditional deploy gated by `vars.DEPLOY_ENABLED == 'true'` | `completed` / `skipped` | **NOT TESTED** |

---

## 6. GHCR Backend Image Verification

- **Image:** `ghcr.io/adityahadagalle/sentiment-mlops/backend`
- **Tags Verified:** `latest` (pulled), `sha-f7d87e3` (inspected via `docker buildx imagetools inspect`)
- **Digest (`latest`):** `sha256:fa2ce805b23d59e2c2296beee65e195ebc524137f6120918f13cec47bb605ebf`
- **Manifest Index (`sha-f7d87e3`):** `sha256:69acfcdca924f3d2ea6967a5a138f53723ec51b0cb537a897cacabf00efb1be1`
- **Metadata (`docker image inspect`):** `Arch=amd64`, `OS=linux`, `Size=580780458` (~581 MB), `User=appuser`
- **Pull Status (`docker pull`):** `BACKEND_PULL_EXIT=0` (**PASS**)

---

## 7. GHCR Frontend Image Verification

- **Image:** `ghcr.io/adityahadagalle/sentiment-mlops/frontend`
- **Digest (`latest`):** `sha256:9c273e8d39fddd2eeea4c2bf7a6c5b696905629c60c688b6678d6eeb1b01f05b`
- **Metadata (`docker image inspect`):** `Arch=amd64`, `OS=linux`, `Size=20978940` (~21 MB)
- **Pull Status (`docker pull`):** `FRONTEND_PULL_EXIT=0` (**PASS**)

---

## 8. Published Image Pull and Runtime Test

Both pulled GHCR images were run locally on an isolated Docker bridge network (`ghcr-test-net`):

| Check | Exact Result | Status |
|---|---|---|
| GHCR Backend `/health` (`:8020`, mounted models) | `200 OK`, `status="healthy"`, `environment="production"`, all 4 engines `active` (`sentiment v3.0.0`, `absa v2.0.0`, `emotion v2.1.0-val-calibrated`, `topic v1.0.0`) | **PASS** |
| GHCR Backend `/ready` (`:8020`) | `200 OK`, `ready=true`, all 6 `startup_paths=true` | **PASS** |
| GHCR Backend `/api/v1/predict` (`:8020`) | `"Published GHCR container works great!"` -> `POSITIVE`, `confidence=0.8901`, `1127.049 ms` | **PASS** |
| GHCR Frontend (`:8090/`) & Proxy (`:8090/health`) | `200 OK` HTML served + `200 OK` proxied `healthy` JSON from `backend:8000` | **PASS** |
| GHCR Backend Missing-Model Safety (`:8021`, no `-v`) | `/health` returned `"degraded"`, `/ready` returned HTTP `503` | **PASS** |
| Container Logs (`ghcr_backend_logs.txt`, `ghcr_frontend_logs.txt`) | Clean startup, structured JSON logs, zero unhandled exceptions | **PASS** |

---

## 9. Remote Deployment Status

- **Remote Cloud Deployment Enabled?** **No** (`vars.DEPLOY_ENABLED` is not set to `'true'`).
- **Required Variables / Secrets Missing:** `vars.DEPLOY_ENABLED`, `secrets.DEPLOY_HOST`, `vars.DEPLOY_HEALTH_URL` (plus SSH user/key if deploying via SSH).
- **Did an actual remote cloud deployment occur?** **No** — the `deploy` job in CD run `49120161475` was `skipped`. Only GHCR image publishing occurred and was verified.

---

## 10. Issues Found and Fixes

- **Historical CD Failure (`49115389487` on `96311b8`):** Failed due to uppercase `Sentiment-mlops` in `BACKEND_IMAGE`/`FRONTEND_IMAGE` (already fixed in `608aa0f`).
- **Latest Commit (`f7d87e3`):** Zero new issues found in CI, CD, GHCR publishing, or pulled container runtime; no code modifications required.

---

## 11. Evidence File Locations (`reports/evidence/cicd_verification/`)

- `workflow_runs.json` — GitHub Actions CI & CD run list and URLs
- `ci_jobs.json` & `cd_jobs.json` — Job and step-level conclusions for runs `49120108140` & `49120161475`
- `ghcr_image_metadata.txt` — `docker image inspect` & `docker buildx imagetools inspect` outputs
- `ghcr_containers_ps.txt` — Running GHCR test container status
- `ghcr_backend_logs.txt` & `ghcr_frontend_logs.txt` — Container logs from pulled GHCR images

---

## 12. Final Readiness Verdict

- **CI Pipeline (`f7d87e3`):** **PASS** (green across Ruff, Pytest, `pip-audit`, Docker builds & smoke tests).
- **CD & GHCR Publishing (`f7d87e3`):** **PASS** (both `backend` and `frontend` images published, pulled, inspected, and verified at runtime).
- **Remote Cloud Deployment:** **NOT TESTED (Skipped)** — requires configuring `DEPLOY_ENABLED=true`, `DEPLOY_HOST`, and `DEPLOY_HEALTH_URL` in GitHub repository settings.

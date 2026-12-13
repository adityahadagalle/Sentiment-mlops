# Reproducible startup script for Windows PowerShell
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Error "Virtual environment not found. Run: uv venv .venv --python 3.11 && uv pip install -r requirements-dev.txt"
}

Write-Host "Validating configuration and starting SentimentAI MLOps API..."
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

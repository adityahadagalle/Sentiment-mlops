# Windows PowerShell setup & pre-flight validation script for pretrained models
param(
    [string]$SourceDir = ""
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

if ($SourceDir -ne "") {
    if (-not (Test-Path $SourceDir)) {
        Write-Error "Provided -SourceDir '$SourceDir' does not exist."
    }
    New-Item -ItemType Directory -Force -Path ".\models" | Out-Null
    $subdirs = @("sentiment_roberta_v3_amazon_sst", "sentiment_distilbert_v2_amazon_sst", "absa", "emotion", "topics")
    foreach ($d in $subdirs) {
        $src = Join-Path $SourceDir $d
        $dst = Join-Path ".\models" $d
        if ((Test-Path $src) -and (-not (Test-Path $dst))) {
            Write-Host "Copying $d to .\models\$d ..."
            Copy-Item -Recurse -Force $src $dst
        }
    }
}

$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
& $py scripts/validate_models.py
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "Model setup validated. Ready for local uvicorn or 'docker compose up --build -d'."

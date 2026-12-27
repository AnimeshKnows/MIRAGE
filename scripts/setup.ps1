$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv"

if (-not (Test-Path $venv)) {
    py -3 -m venv $venv
}

& (Join-Path $venv "Scripts\python.exe") -m pip install --upgrade pip
& (Join-Path $venv "Scripts\python.exe") -m pip install -r (Join-Path $root "requirements.txt") -r (Join-Path $root "requirements-train.txt") -r (Join-Path $root "requirements-dev.txt")
Write-Host "MIRAGE environment ready: $venv"

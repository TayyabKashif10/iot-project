# Creates .venv, installs pinned dependencies and checks the SUMO install.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".venv\Scripts\python.exe"
& $py -m pip install --disable-pip-version-check -r requirements.lock
if ($LASTEXITCODE) { throw "dependency install failed" }
& $py -m pip install --disable-pip-version-check --no-deps -e .
if ($LASTEXITCODE) { throw "package install failed" }
& $py scripts/check_sumo.py
if ($LASTEXITCODE) { throw "SUMO self-check failed" }
Write-Output "Ready. Try: .venv\Scripts\v2v demo intersection"

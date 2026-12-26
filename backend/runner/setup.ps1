<#
.SYNOPSIS
  Sets up the ML Engine runner on this computer: a Python virtual environment with the same
  library versions as the server, in %LOCALAPPDATA%\MLEngineRunner\venv.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup.ps1
#>
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$venv = Join-Path $env:LOCALAPPDATA "MLEngineRunner\venv"

$py = $null
foreach ($candidate in @(@("py", "-3.12"), @("python"))) {
    try {
        $version = & $candidate[0] @($candidate[1..9] | Where-Object { $_ }) -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $version) { $py = $candidate; break }
    } catch { }
}
if (-not $py) { throw "Python 3.12 was not found. Install it from https://www.python.org/downloads/ and run this again." }
if ($version -ne "3.12") { Write-Warning "Python $version found; the server uses 3.12, some libraries may not install." }

Write-Host "==> Creating the environment in $venv" -ForegroundColor Cyan
& $py[0] @($py[1..9] | Where-Object { $_ }) -m venv $venv
if ($LASTEXITCODE -ne 0) { throw "Creating the virtual environment failed." }
$python = Join-Path $venv "Scripts\python.exe"

Write-Host "==> Installing the libraries (a few minutes the first time)" -ForegroundColor Cyan
& $python -m pip install --disable-pip-version-check -q -r (Join-Path $here "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Installing the libraries failed." }

Set-Content -Path (Join-Path $here "run.cmd") -Encoding ascii -Value "@echo off`r`n`"$python`" `"%~dp0mlengine_runner.py`" %*"
Write-Host ""
Write-Host "Done. Next:" -ForegroundColor Green
Write-Host "  .\run.cmd connect     (paste the runner token from the Compute page)"
Write-Host "  .\run.cmd run         (keep this window open while it works)"

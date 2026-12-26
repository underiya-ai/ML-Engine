<#
.SYNOPSIS
  Restarts the installed ML Engine services after a change to an env file. Workers stop gently
  (they finish the current step) and are ended by force if they do not stop in time.
  Use this instead of Restart-Service, which waits without a time limit.

.EXAMPLE
  .\deploy\windows\restart.ps1
#>
[CmdletBinding()]
param(
    [string]$AppRoot = ""   # default: the repo this script is in
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
Assert-Admin
$p = Get-AppPaths $AppRoot
$state = Read-InstallState $p.State
$ApiId = "$($state.prefix)-API"; $WorkerId = "$($state.prefix)-Worker"; $MlflowId = "$($state.prefix)-MLflow"
$WorkerIds = if ($state.workers) { @($state.workers) } else { @($WorkerId) }

Write-Step "Stopping services"
foreach ($id in $WorkerIds) { Stop-MLService $id 150 }
Stop-MLService $ApiId 60
if ($state.mlflow) { Stop-MLService $MlflowId 60 }

Write-Step "Starting services"
if ($state.mlflow) { Start-Service $MlflowId }
Start-Service $ApiId
Wait-Health "http://127.0.0.1:$($state.api_port)/health"
foreach ($id in $WorkerIds) { Start-Service $id }
Get-Service "$($state.prefix)-*" | Format-Table Name, Status -AutoSize
Write-Host "Restart done." -ForegroundColor Green

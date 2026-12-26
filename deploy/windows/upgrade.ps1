<#
.SYNOPSIS
  Updates an installed ML Engine after you got new code (git pull): stops the worker gently,
  installs requirements (optional), runs migrations, rebuilds the frontend, starts again.

.EXAMPLE
  git pull
  .\deploy\windows\upgrade.ps1 -InstallRequirements
#>
[CmdletBinding()]
param(
    [string]$AppRoot = "",   # default: the repo this script is in
    [switch]$InstallRequirements,
    [switch]$SkipFrontendBuild,
    [switch]$SkipBackup
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
Assert-Admin
$p = Get-AppPaths $AppRoot
$state = Read-InstallState $p.State
$ApiId = "$($state.prefix)-API"; $WorkerId = "$($state.prefix)-Worker"; $MlflowId = "$($state.prefix)-MLflow"
$WorkerIds = if ($state.workers) { @($state.workers) } else { @($WorkerId) }   # installs before Phase 9: one worker
if ($state.env_file) { $env:MLENGINE_ENV_FILE = $state.env_file }

if ($state.backup_dir -and -not $SkipBackup) {
    Write-Step "Backup before the upgrade"
    & (Join-Path $PSScriptRoot "backup.ps1") -Dest $state.backup_dir -AppRoot $p.Root -EnvFile "$($state.env_file)"
    if ($LASTEXITCODE -ne 0) { throw "The backup failed; nothing was changed. Fix it, or pass -SkipBackup." }
}

Write-Step "Stopping services (the worker finishes its current step first)"
foreach ($id in $WorkerIds) { Stop-MLService $id 150 }
Stop-MLService $ApiId 60

try {
    if ($InstallRequirements) {
        Write-Step "Python requirements"
        Invoke-Checked $p.Python @("-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt") $p.Backend | Out-Null
    }
    Write-Step "Database migrations"
    Invoke-Checked $p.Python @("-m", "alembic", "upgrade", "head") $p.Backend | Out-Null
    Invoke-DeployCheck -Python $p.Python -Backend $p.Backend -Https:([bool]$state.https) | Out-Null

    if (-not $SkipFrontendBuild) {
        Write-Step "Building the frontend"
        Build-Frontend $p.Frontend
    }
    Write-WebConfig -Template $p.Template -Dist $p.Dist -ApiPort $state.api_port
    if (Get-Service -Name "W3SVC" -ErrorAction SilentlyContinue) { Grant-Access $p.Dist "IIS AppPool\$($state.site)" "RX" }
} finally {
    # Start again even when a step failed: the old code or the old build keeps serving
    Write-Step "Starting services"
    if ($state.mlflow) { Start-Service $MlflowId }
    Start-Service $ApiId
    Wait-Health "http://127.0.0.1:$($state.api_port)/health"
    foreach ($id in $WorkerIds) { Start-Service $id }
}
Write-Host "Upgrade done." -ForegroundColor Green

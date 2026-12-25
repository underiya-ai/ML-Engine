<#
.SYNOPSIS
  Runs one ML Engine backup (database + storage, 7 days kept by default). Used by the nightly task;
  can also be run by hand in an elevated PowerShell. Output goes to <Dest>\logs\backup_<date>.log.

.EXAMPLE
  .\deploy\windows\backup.ps1 -Dest D:\MLEngineBackups
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Dest,
    [string]$AppRoot = "",   # default: the repo this script is in
    [int]$KeepDays = 7,
    [string]$EnvFile = "",
    [switch]$IncludeModelCache
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
$p = Get-AppPaths $AppRoot
if ($EnvFile) { $env:MLENGINE_ENV_FILE = (Resolve-Path $EnvFile).Path }

$logs = Join-Path $Dest "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("backup_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
$args_ = @("-m", "scripts.backup", "--dest", $Dest, "--keep-days", "$KeepDays")
if ($IncludeModelCache) { $args_ += "--include-model-cache" }

$ErrorActionPreference = "Continue"   # pg_dump / Python warnings on stderr must not abort the run
Push-Location $p.Backend
try { & $p.Python @args_ *> $log; $code = $LASTEXITCODE } finally { Pop-Location }
# Logs of the backup runs follow the same 7 days
Get-ChildItem $logs -Filter "backup_*.log" | Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-$KeepDays) } |
    Remove-Item -Force
Get-Content $log
exit $code

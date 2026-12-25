<#
.SYNOPSIS
  Checks or restores an ML Engine backup (wraps backend/scripts/restore.py).
  Restore always goes into a NEW database / folder; nothing existing is overwritten.

.EXAMPLE
  # Check the newest backup (restores into a temporary database, checks it, drops it)
  .\deploy\windows\restore.ps1 -Dest D:\MLEngineBackups -Verify

.EXAMPLE
  .\deploy\windows\restore.ps1 -Dest D:\MLEngineBackups -Backup 20261225T020000Z `
      -TargetDb aml_platform_restored -StorageTo D:\MLEngineData\storage_restored
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Dest,
    [string]$Backup = "latest",
    [switch]$Verify,
    [string]$TargetDb = "",
    [string]$StorageTo = "",
    [string]$AdminUser = "postgres",
    [string]$AppRoot = "",   # default: the repo this script is in
    [string]$EnvFile = ""
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
$p = Get-AppPaths $AppRoot
if ($EnvFile) { $env:MLENGINE_ENV_FILE = (Resolve-Path $EnvFile).Path }

$args_ = @("-m", "scripts.restore", "--dest", $Dest, "--backup", $Backup, "--admin-user", $AdminUser)
if ($Verify) { $args_ += "--verify" }
if ($TargetDb) { $args_ += @("--target-db", $TargetDb) }
if ($StorageTo) { $args_ += @("--storage-to", $StorageTo) }

if (-not $env:PG_ADMIN_PASSWORD) {
    $secure = Read-Host "Password for PostgreSQL role '$AdminUser'" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    $env:PG_ADMIN_PASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    $clear = $true
}
$ErrorActionPreference = "Continue"
Push-Location $p.Backend
try { & $p.Python @args_; $code = $LASTEXITCODE }
finally {
    Pop-Location
    if ($clear) { Remove-Item Env:PG_ADMIN_PASSWORD }
}
exit $code

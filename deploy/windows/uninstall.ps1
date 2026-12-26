<#
.SYNOPSIS
  Removes the ML Engine services, IIS site and backup task. Never deletes data: the database,
  STORAGE_ROOT, backups and env files stay. IIS itself and its modules stay installed.

.EXAMPLE
  .\deploy\windows\uninstall.ps1
  .\deploy\windows\uninstall.ps1 -RemoveServiceUser
#>
[CmdletBinding()]
param(
    [string]$AppRoot = "",   # default: the repo this script is in
    [switch]$RemoveServiceUser
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
Assert-Admin
$p = Get-AppPaths $AppRoot
$state = Read-InstallState $p.State
$prefix = $state.prefix

Write-Step "Services"
$workers = @(Get-Service -Name "$prefix-Worker*" -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
foreach ($id in @($workers + @("$prefix-API", "$prefix-MLflow"))) {
    if (Get-Service -Name $id -ErrorAction SilentlyContinue) { Remove-WinSWService $p.Services $id; Write-Note "Removed $id" }
}

$appcmd = "$env:windir\System32\inetsrv\appcmd.exe"
if (Test-Path $appcmd) {
    Write-Step "IIS site"
    if ((& $appcmd list site /text:name) -split "`r?`n" -contains $state.site) {
        Invoke-Checked $appcmd @("delete", "site", $state.site) | Out-Null; Write-Note "Removed site $($state.site)"
    }
    if ((& $appcmd list apppool /text:name) -split "`r?`n" -contains $state.site) {
        Invoke-Checked $appcmd @("delete", "apppool", $state.site) | Out-Null
    }
}

$task = Get-ScheduledTask -TaskName "$prefix-Backup" -ErrorAction SilentlyContinue
if ($task) { Unregister-ScheduledTask -TaskName "$prefix-Backup" -Confirm:$false; Write-Note "Removed task $prefix-Backup" }

if ($RemoveServiceUser -and (Get-LocalUser -Name $state.service_user -ErrorAction SilentlyContinue)) {
    Remove-LocalUser -Name $state.service_user
    Write-Note "Removed local account $($state.service_user) (its profile folder stays in C:\Users)"
}
Remove-Item $p.State -Force
Write-Host "Uninstalled. Kept: database, storage, backups, env files." -ForegroundColor Green
Write-Host "To run from the console again: backend .venv + uvicorn + python -m app.worker (README: Run)."

<#
.SYNOPSIS
  Registers the nightly ML Engine backup in Task Scheduler (runs as SYSTEM, default 02:00).
  The backup folder is locked to Administrators and SYSTEM: it holds password hashes and
  encrypted tokens.

.EXAMPLE
  .\deploy\windows\register-backup-task.ps1 -Dest D:\MLEngineBackups -At 02:00
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Dest,
    [string]$At = "02:00",
    [int]$KeepDays = 7,
    [string]$TaskName = "MLEngine-Backup",
    [string]$AppRoot = "",   # default: the repo this script is in
    [string]$EnvFile = ""
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
Assert-Admin
$p = Get-AppPaths $AppRoot
$storage = (Invoke-DeployCheck -Python $p.Python -Backend $p.Backend -SkipMigrations).info.storage_root
$destFull = [IO.Path]::GetFullPath($Dest)
if ($destFull.StartsWith($storage, [StringComparison]::OrdinalIgnoreCase)) { throw "-Dest must not be inside STORAGE_ROOT ($storage)" }
if ($destFull.Substring(0, 2) -eq $storage.Substring(0, 2)) {
    Write-Warn "The backups are on the same drive as the data ($($destFull.Substring(0, 2))). Copy them to another disk or machine too."
}
Protect-AdminFolder $destFull

$script = Join-Path $PSScriptRoot "backup.ps1"
$arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$script`" -Dest `"$destFull`" -KeepDays $KeepDays -AppRoot `"$($p.Root)`""
if ($EnvFile) { $arguments += " -EnvFile `"$EnvFile`"" }
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 6) `
    -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description "ML Engine: database + storage backup, $KeepDays days kept" -Force | Out-Null
Write-Note "Task $TaskName runs daily at $At into $destFull ($KeepDays days kept)"
Write-Note "Run it now: Start-ScheduledTask -TaskName $TaskName; check: Get-Content $destFull\last_backup.json"

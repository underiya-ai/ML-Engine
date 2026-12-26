<#
.SYNOPSIS
  Installs ML Engine as Windows services (API + worker, optional MLflow) behind IIS,
  with an optional nightly backup task. Run in an elevated Windows PowerShell.

.DESCRIPTION
  1. Checks the settings (scripts/check_deploy.py) and runs the database migrations.
  2. Builds the frontend (npm ci + npm run build) and writes frontend\dist\web.config.
  3. Creates the local account the services run as (one account for both: DPAPI secrets),
     and gives it only the folder rights it needs. The env file(s) are locked down.
  4. Installs the services with WinSW (pinned, SHA256-checked) and starts them.
     uvicorn and MLflow listen on 127.0.0.1 only.
  5. Sets up IIS (URL Rewrite + ARR, Microsoft-signed) and the site.
  6. Registers the nightly backup (Task Scheduler, SYSTEM), if -BackupDir is given.
  Running it again re-installs the services with the same settings (a new service password).

.EXAMPLE
  # Local test on this machine, HTTP on port 8080
  .\deploy\windows\install.ps1 -HttpPort 8080 -BackupDir D:\MLEngineBackups

.EXAMPLE
  # Server with HTTPS (certificate already in LocalMachine\My) and secrets outside the repo
  .\deploy\windows\install.ps1 -HostName ml.example.com -CertThumbprint 1A2B... `
      -EnvFile C:\ProgramData\MLEngine\mlengine.env -BackupDir E:\MLEngineBackups
#>
[CmdletBinding()]
param(
    [string]$AppRoot = "",   # default: the repo this script is in
    [string]$Prefix = "MLEngine",
    [int]$ApiPort = 8000,
    [string]$EnvFile = "",
    [string]$ServiceUser = "mlengine-svc",
    [string]$HostName = "localhost",
    [int]$HttpPort = 80,
    [int]$HttpsPort = 443,
    [string]$CertThumbprint = "",
    [string]$BackupDir = "",
    [string]$BackupTime = "02:00",
    [int]$BackupKeepDays = 7,
    [string]$PostgresService = "",
    [string]$MlflowPython = "",
    [string]$MlflowStore = "",
    [int]$MlflowPort = 5000,
    # Phase 9: CPU workers (training, profiling) share the cores; -RemoteWorker adds a light worker
    # for runs that only wait for a remote GPU (Kaggle), so they never hold a CPU worker
    [ValidateRange(1, 8)][int]$Workers = 1,
    [switch]$RemoteWorker,
    [switch]$SkipIis,
    [switch]$SkipFrontendBuild,
    # Writes the service XML and web.config into -OutDir and stops (no admin, nothing installed)
    [switch]$DryRun,
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
# Set here, not as a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there under -File
if (-not $AppRoot) { $AppRoot = Join-Path $PSScriptRoot "..\.." }
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking

if ($Prefix -notmatch '^[A-Za-z][A-Za-z0-9]{1,30}$') { throw "-Prefix: letters and digits only" }
if ($ServiceUser -notmatch '^[A-Za-z][A-Za-z0-9_-]{2,19}$') { throw "-ServiceUser: 3-20 letters, digits, - or _" }
if ($HostName -notmatch '^[A-Za-z0-9.-]+$') { throw "-HostName: a plain host name, e.g. ml.example.com" }

$p = Get-AppPaths $AppRoot
$ApiId = "$Prefix-API"
$WorkerId = "$Prefix-Worker"
$WorkerIds = @($WorkerId)
for ($i = 2; $i -le $Workers; $i++) { $WorkerIds += "$Prefix-Worker$i" }
$RemoteWorkerId = "$Prefix-WorkerRemote"
if ($RemoteWorker) { $WorkerIds += $RemoteWorkerId }
$MlflowId = "$Prefix-MLflow"
$SiteName = $Prefix
$Account = "$env:COMPUTERNAME\$ServiceUser"
$LogDir = Join-Path $p.Services "logs"
$RunDir = Join-Path $p.Services "run"     # the worker's stop / pid files
$Https = [bool]$CertThumbprint

$envVars = @{ PYTHONUNBUFFERED = "1"; PYTHONUTF8 = "1" }
if ($EnvFile) {
    $EnvFile = (Resolve-Path $EnvFile).Path
    $envVars["MLENGINE_ENV_FILE"] = $EnvFile
    $env:MLENGINE_ENV_FILE = $EnvFile   # the checks and migrations below read the same settings
}
if ($BackupDir) { $envVars["BACKUP_DIR"] = $BackupDir }   # the System page reads last_backup.json there
$depends = @()
if ($PostgresService) { $depends += $PostgresService }
else {
    $local = Get-Service -Name "postgresql*" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($local) { $depends += $local.Name }
}

function Get-ServiceXmls([string]$Password) {
    $common = @{ WorkingDirectory = $p.Backend; LogPath = $LogDir; Environment = $envVars
                 DependsOn = $depends; Account = $Account; Password = $Password }
    $list = [ordered]@{}
    $list[$ApiId] = New-ServiceXml @common -Id $ApiId -DisplayName "ML Engine API" `
        -Description "ML Engine web API (uvicorn on 127.0.0.1:$ApiPort, behind IIS)" -Executable $p.Python `
        -Arguments "-m uvicorn app.main:app --host 127.0.0.1 --port $ApiPort --proxy-headers --forwarded-allow-ips 127.0.0.1 --no-server-header" `
        -StopTimeoutSeconds 30
    # Stop: service_control.py drops a stop file and waits; the worker finishes its current step, the
    # job goes back to the queue, and the process exits. It runs by full path with -I and gets the
    # service id and folder as arguments, so it needs no working folder or env. 120 s: WinSW ends it.
    $stopScript = Join-Path $p.Backend "app\jobs\service_control.py"
    $cpuWorkers = @($WorkerIds | Where-Object { $_ -ne $RemoteWorkerId }).Count
    $threads = [Math]::Max(1, [Math]::Floor(([Environment]::ProcessorCount - 1) / $cpuWorkers))
    foreach ($id in $WorkerIds) {
        $remote = $id -eq $RemoteWorkerId
        $workerEnv = $envVars.Clone()
        $workerEnv["WORKER_CPUS"] = if ($remote) { "2" } else { "$threads" }   # CPU workers share the cores
        $workerCommon = $common.Clone(); $workerCommon["Environment"] = $workerEnv
        $control = "--service-id $id --control-dir `"$RunDir`""
        $queueArg = if ($remote) { "--queue remote" } else { "--queue all" }
        $label = if ($remote) { "ML Engine Worker (remote GPU runs)" } else { "ML Engine Worker" + $(if ($id -ne $WorkerId) { " " + $id.Substring($WorkerId.Length) }) }
        $list[$id] = New-ServiceXml @workerCommon -Id $id -DisplayName $label `
            -Description "ML Engine background jobs ($(if ($remote) { 'runs that only wait for a remote GPU' } else { 'training, profiling' }))" `
            -Executable $p.Python -Arguments "-m app.worker $queueArg $control" -StopTimeoutSeconds 120 `
            -StopExecutable $p.Python -StopArguments "-I `"$stopScript`" --stop $control --wait 110"
    }
    if ($MlflowPython) {
        $store = if ($MlflowStore) { $MlflowStore } else { "C:\ProgramData\MLEngine\mlflow" }
        $db = "sqlite:///" + (Join-Path $store "mlflow.db").Replace("\", "/")
        $art = Join-Path $store "artifacts"
        $list[$MlflowId] = New-ServiceXml @common -Id $MlflowId -DisplayName "ML Engine MLflow" `
            -Description "MLflow tracking server (127.0.0.1:$MlflowPort, never public)" -Executable $MlflowPython `
            -Arguments "-m mlflow server --host 127.0.0.1 --port $MlflowPort --backend-store-uri $db --artifacts-destination `"$art`"" `
            -StopTimeoutSeconds 30
    }
    return $list
}

# --- dry run: files only ------------------------------------------------------
if ($DryRun) {
    if (-not $OutDir) { throw "-DryRun needs -OutDir" }
    New-Item -ItemType Directory -Force $OutDir | Out-Null
    $xmls = Get-ServiceXmls "<password set at install>"
    foreach ($id in $xmls.Keys) {
        $path = Join-Path $OutDir "$id.xml"
        [IO.File]::WriteAllText($path, $xmls[$id], (New-Object Text.UTF8Encoding($false)))
        Remove-ServiceAccountFromXml $path
    }
    $text = [IO.File]::ReadAllText($p.Template).Replace("{{API_PORT}}", "$ApiPort")
    [IO.File]::WriteAllText((Join-Path $OutDir "web.config"), $text, (New-Object Text.UTF8Encoding($false)))
    Write-Host "Dry run: wrote $($xmls.Count) service file(s) and web.config to $OutDir"
    return
}

Assert-Admin
if (-not (Test-Path $p.Python)) { throw "No virtual environment: $($p.Python). See README: Setup." }

Write-Step "Checking settings"
$envFiles = @((Join-Path $p.Root ".env"), (Join-Path $p.Backend ".env")) | Where-Object { Test-Path $_ }
if ($EnvFile) { $envFiles += $EnvFile }
if (-not $envFiles) { throw "No env file: create backend\.env (scripts\create_db.ps1) or pass -EnvFile." }
Invoke-DeployCheck -Python $p.Python -Backend $p.Backend -Https:$Https -SkipMigrations | Out-Null

Write-Step "Database migrations"
Invoke-Checked $p.Python @("-m", "alembic", "upgrade", "head") $p.Backend | Out-Null
$report = Invoke-DeployCheck -Python $p.Python -Backend $p.Backend -Https:$Https
$storageRoot = $report.info.storage_root
$appLogDir = $report.info.log_dir
Write-Note "Database $($report.info.database), storage $storageRoot"

if (-not $SkipFrontendBuild) {
    Write-Step "Building the frontend"
    Build-Frontend $p.Frontend
}
Write-WebConfig -Template $p.Template -Dist $p.Dist -ApiPort $ApiPort

Write-Step "Stopping an earlier install"
$earlier = @(Get-Service -Name "$Prefix-Worker*" -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
foreach ($id in @($earlier + $WorkerIds + @($ApiId, $MlflowId) | Select-Object -Unique)) { Remove-WinSWService $p.Services $id }

Write-Step "Service account and folder rights"
$password = Set-ServiceUser $ServiceUser
Grant-Access $p.Root $Account "RX"
$basePython = Get-VenvBasePython $p.Backend
if (-not $basePython.StartsWith($p.Root, [StringComparison]::OrdinalIgnoreCase)) {
    if ($basePython -like "$env:SystemDrive\Users\*") {
        Write-Warn "The venv uses a per-user Python ($basePython). It gets read access for $ServiceUser; on a server, install Python 3.12 'for all users' and recreate the venv."
    }
    Grant-Access $basePython $Account "RX"
}
foreach ($folder in @($storageRoot, $appLogDir, $LogDir, $RunDir)) { Grant-Access $folder $Account "M" }
if ($MlflowPython) {
    $store = if ($MlflowStore) { $MlflowStore } else { "C:\ProgramData\MLEngine\mlflow" }
    Grant-Access $store $Account "M"
    Grant-Access (Split-Path (Split-Path $MlflowPython)) $Account "RX"
}
foreach ($file in $envFiles) { Protect-SecretFile $file $Account; Write-Note "Locked $file" }

Write-Step "Installing services"
$winsw = Get-WinSW (Join-Path $p.Services "bin")
$xmls = Get-ServiceXmls $password
foreach ($id in $xmls.Keys) {
    Install-WinSWService -WinSW $winsw -Folder $p.Services -Id $id -Xml $xmls[$id]
    Write-Note "Installed $id"
}
$password = $null
# Saved now, not at the end: if a later step fails, upgrade.ps1 / uninstall.ps1 still know this install
Save-InstallState $p.State @{
    prefix = $Prefix; api_port = $ApiPort; env_file = $EnvFile; service_user = $ServiceUser
    host_name = $HostName; http_port = $HttpPort; https = $Https; site = $SiteName
    mlflow = [bool]$MlflowPython; backup_dir = $BackupDir; installed_at = (Get-Date).ToString("s")
    workers = @($WorkerIds)
}

if ($xmls.Contains($MlflowId)) { Start-Service $MlflowId }
Start-Service $ApiId
Wait-Health "http://127.0.0.1:$ApiPort/health"
Write-Note "API is up on 127.0.0.1:$ApiPort"
foreach ($id in $WorkerIds) { Start-Service $id }

if (-not $SkipIis) {
    Write-Step "IIS"
    & (Join-Path $PSScriptRoot "iis.ps1") -SiteName $SiteName -Dist $p.Dist -HostName $HostName `
        -HttpPort $HttpPort -HttpsPort $HttpsPort -CertThumbprint $CertThumbprint -Downloads (Join-Path $p.Services "bin")
}

if ($BackupDir) {
    Write-Step "Nightly backup"
    & (Join-Path $PSScriptRoot "register-backup-task.ps1") -AppRoot $p.Root -Dest $BackupDir -At $BackupTime `
        -KeepDays $BackupKeepDays -TaskName "$Prefix-Backup" -EnvFile $EnvFile
}


$url = if ($Https) { "https://$HostName" + $(if ($HttpsPort -ne 443) { ":$HttpsPort" }) } `
       else { "http://$HostName" + $(if ($HttpPort -ne 80) { ":$HttpPort" }) }
Write-Host ""
Write-Host "ML Engine is installed." -ForegroundColor Green
if (-not $SkipIis) { Write-Host "  Open $url" }
Write-Host "  Services: $($xmls.Keys -join ', ')  (logs: $LogDir)"
Write-Host "  Kaggle accounts connected before this install must be connected again in the app"
Write-Host "  (their tokens are encrypted for the Windows account that saved them)."

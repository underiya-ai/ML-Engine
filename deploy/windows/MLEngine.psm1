# Shared helpers for the ML Engine Windows install scripts (Windows PowerShell 5.1+).
# No secret is ever written to a log or to the console by these functions.

Set-StrictMode -Version 3.0
$ErrorActionPreference = "Stop"

# WinSW is not code-signed: the exact release file is pinned by its SHA256.
$script:WinSWUrl = "https://github.com/winsw/winsw/releases/download/v2.12.0/WinSW-x64.exe"
$script:WinSWSha256 = "05B82D46AD331CC16BDC00DE5C6332C1EF818DF8CEEFCD49C726553209B3A0DA"

# IIS modules from Microsoft: the Authenticode signature must be valid and from Microsoft.
$script:IisModules = @(
    @{ Name = "URL Rewrite 2.1"; Check = "$env:windir\System32\inetsrv\rewrite.dll"
       Url = "https://download.microsoft.com/download/1/2/8/128E2E22-C1B9-44A4-BE2A-5859ED1D4592/rewrite_amd64_en-US.msi" },
    @{ Name = "Application Request Routing 3.0"; Check = "$env:ProgramFiles\IIS\Application Request Routing\requestRouter.dll"
       Url = "https://download.microsoft.com/download/E/9/8/E9849D6A-020E-47E4-9FD0-A023E99B54EB/requestRouter_amd64.msi" }
)

$script:SidAdministrators = "*S-1-5-32-544"
$script:SidSystem = "*S-1-5-18"

function Write-Step([string]$Text) { Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Note([string]$Text) { Write-Host "    $Text" }
function Write-Warn([string]$Text) { Write-Host "    WARNING: $Text" -ForegroundColor Yellow }

function Assert-Admin {
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "Run this script in an elevated PowerShell (Run as administrator)."
    }
}

function Invoke-Checked {
    # Runs a program; throws with its last output lines when it fails.
    param([string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory = $PWD.Path)
    # PowerShell 5.1 turns native stderr lines into errors under "Stop"; the exit code decides here
    $ErrorActionPreference = "Continue"
    Push-Location $WorkingDirectory
    try {
        $output = & $FilePath @Arguments 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
    } finally { Pop-Location }
    if ($code -ne 0) {
        $tail = ($output | Select-Object -Last 8) -join "`n"
        throw "$([IO.Path]::GetFileName($FilePath)) $($Arguments -join ' ') failed (exit $code):`n$tail"
    }
    return $output
}

function Get-AppPaths([string]$AppRoot) {
    $root = (Resolve-Path $AppRoot).Path
    $paths = [ordered]@{
        Root      = $root
        Backend   = Join-Path $root "backend"
        Frontend  = Join-Path $root "frontend"
        Dist      = Join-Path $root "frontend\dist"
        Python    = Join-Path $root "backend\.venv\Scripts\python.exe"
        Services  = Join-Path $root "deploy\windows\services"
        Template  = Join-Path $root "deploy\windows\iis\web.config.template"
        State     = Join-Path $root "deploy\windows\services\install.json"
    }
    return [pscustomobject]$paths
}

function Get-VenvBasePython([string]$Backend) {
    # The folder of the Python the venv was made from (pyvenv.cfg "home").
    $cfg = Join-Path $Backend ".venv\pyvenv.cfg"
    if (-not (Test-Path $cfg)) { throw "No virtual environment at $Backend\.venv (see README: Setup)." }
    foreach ($line in Get-Content $cfg) {
        if ($line -match '^\s*home\s*=\s*(.+)$') { return $Matches[1].Trim() }
    }
    throw "pyvenv.cfg has no 'home' line"
}

function New-RandomPassword([int]$Length = 32) {
    $chars = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789!#%*+-=?".ToCharArray()
    $bytes = New-Object byte[] $Length
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return -join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] })
}

function Set-ServiceUser([string]$Name) {
    # Creates (or resets) the local account both services run as. DPAPI-encrypted secrets need the
    # API and the worker to share one Windows account. Returns the new password (kept in memory only).
    $password = New-RandomPassword
    $secure = ConvertTo-SecureString $password -AsPlainText -Force
    $user = Get-LocalUser -Name $Name -ErrorAction SilentlyContinue
    if ($null -eq $user) {
        New-LocalUser -Name $Name -Password $secure -PasswordNeverExpires -UserMayNotChangePassword `
            -AccountNeverExpires -Description "ML Engine services (API and worker)" | Out-Null
        Write-Note "Created local account $Name"
    } else {
        Set-LocalUser -Name $Name -Password $secure -PasswordNeverExpires $true
        Enable-LocalUser -Name $Name
        Write-Note "Reset the password of local account $Name"
    }
    return $password
}

function Grant-Access {
    # Rights: RX (read and run) or M (modify). Inherited by everything below the folder.
    param([string]$Path, [string]$Account, [ValidateSet("RX", "M")][string]$Rights)
    if (-not (Test-Path $Path)) { New-Item -ItemType Directory -Force $Path | Out-Null }
    $inherit = if ((Get-Item $Path) -is [IO.DirectoryInfo]) { "(OI)(CI)" } else { "" }
    Invoke-Checked "icacls.exe" @($Path, "/grant", "${Account}:$inherit($Rights)", "/Q") | Out-Null
}

function Protect-SecretFile {
    # Only Administrators, SYSTEM, the installing admin (full) and the service account (read).
    param([string]$Path, [string]$ServiceAccount)
    $me = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    Invoke-Checked "icacls.exe" @($Path, "/inheritance:r", "/grant:r", "$($script:SidAdministrators):(F)",
        "/grant:r", "$($script:SidSystem):(F)", "/grant:r", "${me}:(F)", "/grant:r", "${ServiceAccount}:(R)", "/Q") | Out-Null
}

function Protect-AdminFolder([string]$Path) {
    # Backups hold password hashes and encrypted tokens: Administrators and SYSTEM only.
    if (-not (Test-Path $Path)) { New-Item -ItemType Directory -Force $Path | Out-Null }
    Invoke-Checked "icacls.exe" @($Path, "/inheritance:r", "/grant:r", "$($script:SidAdministrators):(OI)(CI)(F)",
        "/grant:r", "$($script:SidSystem):(OI)(CI)(F)", "/Q") | Out-Null
}

function Save-Download([string]$Url, [string]$OutFile, [int]$Attempts = 3) {
    # A short network or DNS hiccup must not stop an install halfway: retry with a pause.
    # No progress bar: in Windows PowerShell 5.1 it makes downloads many times slower.
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $old = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    try {
        for ($i = 1; $i -le $Attempts; $i++) {
            try {
                Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -TimeoutSec 300
                return
            } catch {
                if ($i -eq $Attempts) { throw "Download failed after $Attempts tries ($Url): $($_.Exception.Message). Check the internet connection and run the script again." }
                Write-Warn "Download failed ($($_.Exception.Message)); trying again in $(5 * $i) s"
                Start-Sleep -Seconds (5 * $i)
            }
        }
    } finally { $ProgressPreference = $old }
}

function Get-WinSW([string]$Folder) {
    New-Item -ItemType Directory -Force $Folder | Out-Null
    $exe = Join-Path $Folder "WinSW-x64.exe"
    if (-not (Test-Path $exe) -or (Get-FileHash $exe -Algorithm SHA256).Hash -ne $script:WinSWSha256) {
        Write-Note "Downloading WinSW v2.12.0"
        $temp = "$exe.download"
        Save-Download $script:WinSWUrl $temp
        $hash = (Get-FileHash $temp -Algorithm SHA256).Hash
        if ($hash -ne $script:WinSWSha256) {
            Remove-Item $temp -Force
            throw "WinSW download does not match the pinned SHA256 (got $hash). Not installing."
        }
        Move-Item $temp $exe -Force
    }
    return $exe
}

function Get-SignedMsi([string]$Url, [string]$Folder) {
    New-Item -ItemType Directory -Force $Folder | Out-Null
    $file = Join-Path $Folder ([IO.Path]::GetFileName($Url))
    Save-Download $Url $file
    $sig = Get-AuthenticodeSignature $file
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "O=Microsoft Corporation") {
        Remove-Item $file -Force
        throw "$file is not validly signed by Microsoft (status $($sig.Status)). Not installing."
    }
    return $file
}

function ConvertTo-XmlText([string]$Text) { return [Security.SecurityElement]::Escape($Text) }

function New-ServiceXml {
    # WinSW v2 configuration. The password is only present for `install` and removed right after.
    param(
        [string]$Id, [string]$DisplayName, [string]$Description,
        [string]$Executable, [string]$Arguments, [string]$WorkingDirectory, [string]$LogPath,
        [hashtable]$Environment = @{}, [string[]]$DependsOn = @(),
        [int]$StopTimeoutSeconds = 30, [string]$Account = "", [string]$Password = "",
        # A program that asks the main one to stop (a service has no console for Ctrl+C)
        [string]$StopExecutable = "", [string]$StopArguments = ""
    )
    $x = { param($t) ConvertTo-XmlText $t }
    $lines = @(
        "<service>",
        "  <id>$(& $x $Id)</id>",
        "  <name>$(& $x $DisplayName)</name>",
        "  <description>$(& $x $Description)</description>",
        "  <executable>$(& $x $Executable)</executable>",
        "  <arguments>$(& $x $Arguments)</arguments>",
        "  <workingdirectory>$(& $x $WorkingDirectory)</workingdirectory>",
        "  <startmode>Automatic</startmode>",
        "  <delayedAutoStart>true</delayedAutoStart>"
    )
    foreach ($name in ($Environment.Keys | Sort-Object)) {
        $lines += "  <env name=`"$(& $x $name)`" value=`"$(& $x $Environment[$name])`" />"
    }
    foreach ($dep in $DependsOn) { $lines += "  <depend>$(& $x $dep)</depend>" }
    if ($StopExecutable) {
        $lines += "  <stopexecutable>$(& $x $StopExecutable)</stopexecutable>"
        $lines += "  <stoparguments>$(& $x $StopArguments)</stoparguments>"
    }
    $lines += @(
        "  <onfailure action=`"restart`" delay=`"10 sec`" />",
        "  <onfailure action=`"restart`" delay=`"30 sec`" />",
        "  <onfailure action=`"restart`" delay=`"60 sec`" />",
        "  <resetfailure>1 hour</resetfailure>",
        "  <stopparentprocessfirst>true</stopparentprocessfirst>",
        "  <stoptimeout>$StopTimeoutSeconds sec</stoptimeout>",
        "  <logpath>$(& $x $LogPath)</logpath>",
        "  <log mode=`"roll-by-size`"><sizeThreshold>10240</sizeThreshold><keepFiles>8</keepFiles></log>"
    )
    if ($Account) {
        $lines += @(
            "  <serviceaccount>",
            "    <username>$(& $x $Account)</username>",
            "    <password>$(& $x $Password)</password>",
            "    <allowservicelogon>true</allowservicelogon>",
            "  </serviceaccount>"
        )
    }
    $lines += "</service>"
    return ($lines -join "`r`n")
}

function Remove-ServiceAccountFromXml([string]$Path) {
    # After `install` the service runs from the SCM record; WinSW only needs the account at install.
    $text = [IO.File]::ReadAllText($Path)
    $clean = [regex]::Replace($text, '(?s)\s*<serviceaccount>.*?</serviceaccount>', '')
    [IO.File]::WriteAllText($Path, $clean, (New-Object Text.UTF8Encoding($false)))
}

function Install-WinSWService {
    param([string]$WinSW, [string]$Folder, [string]$Id, [string]$Xml)
    New-Item -ItemType Directory -Force $Folder | Out-Null
    $exe = Join-Path $Folder "$Id.exe"
    $xmlPath = Join-Path $Folder "$Id.xml"
    Copy-Item $WinSW $exe -Force
    # Admin-only while the file holds the password
    [IO.File]::WriteAllText($xmlPath, $Xml, (New-Object Text.UTF8Encoding($false)))
    Invoke-Checked "icacls.exe" @($xmlPath, "/inheritance:r", "/grant:r", "$($script:SidAdministrators):(F)",
        "/grant:r", "$($script:SidSystem):(F)", "/Q") | Out-Null
    try {
        Invoke-Checked $exe @("install") | Out-Null
    } finally {
        Remove-ServiceAccountFromXml $xmlPath
    }
}

function Remove-WinSWService([string]$Folder, [string]$Id, [int]$WaitSeconds = 150) {
    $svc = Get-Service -Name $Id -ErrorAction SilentlyContinue
    if ($null -eq $svc) { return }
    if ($svc.Status -ne "Stopped") { Stop-MLService $Id $WaitSeconds }
    $exe = Join-Path $Folder "$Id.exe"
    if (Test-Path $exe) { Invoke-Checked $exe @("uninstall") | Out-Null }
    else { Invoke-Checked "sc.exe" @("delete", $Id) | Out-Null }
    for ($i = 0; $i -lt 30 -and (Get-Service -Name $Id -ErrorAction SilentlyContinue); $i++) { Start-Sleep 1 }
}

function Stop-MLService([string]$Id, [int]$WaitSeconds = 150) {
    # WinSW sends Ctrl+C: the worker finishes its current step and puts the job back in the queue.
    $svc = Get-Service -Name $Id -ErrorAction SilentlyContinue
    if ($null -eq $svc -or $svc.Status -eq "Stopped") { return }
    Write-Note "Stopping $Id (up to $WaitSeconds s)"
    # -NoWait: Stop-Service itself would wait without a time limit
    Stop-Service -Name $Id -NoWait -ErrorAction SilentlyContinue
    try {
        $svc.WaitForStatus("Stopped", [TimeSpan]::FromSeconds($WaitSeconds))
    } catch [System.ServiceProcess.TimeoutException] {
        # Still stopping: end the service's process tree (a job goes back to the queue from its checkpoint)
        Write-Warning "$Id did not stop within $WaitSeconds s: ending its processes"
        $svcPid = (Get-CimInstance Win32_Service -Filter "Name='$Id'").ProcessId
        if ($svcPid) { & taskkill.exe /PID $svcPid /T /F | Out-Null }
        $svc.WaitForStatus("Stopped", [TimeSpan]::FromSeconds(30))
    }
}

function Wait-Health([string]$Url, [int]$Seconds = 90) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5
            if ($r.StatusCode -eq 200) { return }
        } catch { Start-Sleep -Seconds 2 }
    }
    throw "$Url did not answer within $Seconds s. See the service log in deploy\windows\services\logs."
}

function Invoke-DeployCheck {
    # Runs backend/scripts/check_deploy.py; throws with its errors. Returns the parsed report.
    param([string]$Python, [string]$Backend, [switch]$Https, [switch]$SkipMigrations)
    $args_ = @("-m", "scripts.check_deploy", "--production")
    if ($Https) { $args_ += "--https" }
    if ($SkipMigrations) { $args_ += "--skip-migrations" }
    $ErrorActionPreference = "Continue"
    Push-Location $Backend
    try { $json = (& $Python @args_ 2>$null) -join "`n" } finally { Pop-Location }
    $ErrorActionPreference = "Stop"
    try { $report = $json | ConvertFrom-Json } catch { throw "check_deploy gave no report; run it by hand: cd backend; .venv\Scripts\python -m scripts.check_deploy --production" }
    foreach ($w in $report.warnings) { Write-Warn $w }
    if (-not $report.ok) { throw "Settings check failed:`n - " + ($report.errors -join "`n - ") }
    return $report
}

function Write-WebConfig {
    param([string]$Template, [string]$Dist, [int]$ApiPort)
    if (-not (Test-Path (Join-Path $Dist "index.html"))) { throw "No frontend build in $Dist (run npm run build)." }
    $text = [IO.File]::ReadAllText($Template).Replace("{{API_PORT}}", "$ApiPort")
    [IO.File]::WriteAllText((Join-Path $Dist "web.config"), $text, (New-Object Text.UTF8Encoding($false)))
}

function Build-Frontend([string]$Frontend) {
    $npm = (Get-Command npm.cmd -ErrorAction SilentlyContinue)
    if ($null -eq $npm) { throw "npm not found: install Node.js LTS, or pass -SkipFrontendBuild with a ready frontend\dist." }
    Invoke-Checked $npm.Source @("ci", "--no-audit", "--no-fund") $Frontend | Out-Null
    Invoke-Checked $npm.Source @("run", "build") $Frontend | Out-Null
}

function Save-InstallState([string]$Path, [hashtable]$State) {
    New-Item -ItemType Directory -Force (Split-Path $Path) | Out-Null
    ($State | ConvertTo-Json) | Set-Content -Path $Path -Encoding UTF8
}

function Read-InstallState([string]$Path) {
    if (-not (Test-Path $Path)) { throw "No install found ($Path). Run install.ps1 first." }
    return (Get-Content $Path -Raw | ConvertFrom-Json)
}

Export-ModuleMember -Function * -Variable IisModules

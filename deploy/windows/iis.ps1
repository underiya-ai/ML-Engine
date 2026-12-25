<#
.SYNOPSIS
  Sets up IIS for ML Engine: features, URL Rewrite + ARR (Microsoft-signed), proxy settings,
  an app pool with no .NET code, and the site serving frontend\dist. Called by install.ps1.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SiteName,
    [Parameter(Mandatory)][string]$Dist,
    [string]$HostName = "localhost",
    [int]$HttpPort = 80,
    [int]$HttpsPort = 443,
    [string]$CertThumbprint = "",
    [string]$Downloads = $env:TEMP
)

$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "MLEngine.psm1") -Force -DisableNameChecking
Assert-Admin

$appcmd = "$env:windir\System32\inetsrv\appcmd.exe"

# --- features ---------------------------------------------------------------
if (Get-Command Install-WindowsFeature -ErrorAction SilentlyContinue) {        # Windows Server
    $features = "Web-Server", "Web-Static-Content", "Web-Default-Doc", "Web-Http-Errors", "Web-Filtering",
                "Web-Stat-Compression", "Web-Http-Logging", "Web-Mgmt-Console"
    $missing = $features | Where-Object { -not (Get-WindowsFeature $_).Installed }
    if ($missing) { Write-Note "Installing IIS features: $($missing -join ', ')"; Install-WindowsFeature $missing | Out-Null }
} else {                                                                     # Windows 10 / 11
    $features = "IIS-WebServerRole", "IIS-WebServer", "IIS-CommonHttpFeatures", "IIS-StaticContent",
                "IIS-DefaultDocument", "IIS-HttpErrors", "IIS-RequestFiltering", "IIS-HttpCompressionStatic",
                "IIS-HttpLogging", "IIS-ManagementConsole"
    $missing = $features | Where-Object { (Get-WindowsOptionalFeature -Online -FeatureName $_).State -ne "Enabled" }
    if ($missing) {
        Write-Note "Enabling IIS features: $($missing -join ', ')"
        Enable-WindowsOptionalFeature -Online -FeatureName $missing -All -NoRestart | Out-Null
    }
}
if (-not (Test-Path $appcmd)) { throw "IIS did not install (no appcmd.exe). A restart may be needed; then run again." }

# --- URL Rewrite + ARR ---------------------------------------------------------
foreach ($m in $IisModules) {
    if (Test-Path $m.Check) { continue }
    Write-Note "Installing $($m.Name)"
    $msi = Get-SignedMsi $m.Url $Downloads
    $proc = Start-Process msiexec.exe -ArgumentList @("/i", "`"$msi`"", "/qn", "/norestart") -Wait -PassThru
    if ($proc.ExitCode -notin 0, 3010) { throw "$($m.Name) setup failed (msiexec exit $($proc.ExitCode))" }
}

# --- server-level proxy settings (ARR) ---------------------------------------
# includePortInXForwardedFor=false: uvicorn reads the real client IP for rate limiting.
# Attribute names come from %windir%\System32\inetsrv\config\schema\arr_schema.xml (tests check them).
Invoke-Checked $appcmd @("set", "config", "-section:system.webServer/proxy", "/enabled:True",
    "/preserveHostHeader:True", "/reverseRewriteHostInResponseHeaders:False", "/includePortInXForwardedFor:False",
    "/arrResponseHeader:False", "/timeout:00:30:00", "/commit:apphost") | Out-Null
$allowed = (& $appcmd list config -section:system.webServer/rewrite/allowedServerVariables) -join "`n"
if ($allowed -notmatch "HTTP_X_FORWARDED_PROTO") {
    Invoke-Checked $appcmd @("set", "config", "-section:system.webServer/rewrite/allowedServerVariables",
        "/+[name='HTTP_X_FORWARDED_PROTO']", "/commit:apphost") | Out-Null
}

# --- app pool + site -------------------------------------------------------
$pools = (& $appcmd list apppool /text:name) -split "`r?`n"
if ($pools -notcontains $SiteName) {
    Invoke-Checked $appcmd @("add", "apppool", "/name:$SiteName", "/managedRuntimeVersion:",
        "/processModel.identityType:ApplicationPoolIdentity") | Out-Null
}
Grant-Access $Dist "IIS AppPool\$SiteName" "RX"

$sites = (& $appcmd list site /text:name) -split "`r?`n"
if ($sites -contains $SiteName) { Invoke-Checked $appcmd @("delete", "site", $SiteName) | Out-Null }
$taken = Get-NetTCPConnection -State Listen -LocalPort $HttpPort -ErrorAction SilentlyContinue |
    Where-Object { $_.OwningProcess -ne 4 }   # 4 = System (http.sys, shared by IIS sites)
if ($taken) { throw "Port $HttpPort is used by another program (process $($taken[0].OwningProcess)). Pass -HttpPort." }
$hostPart = if ($HostName -eq "localhost") { "" } else { $HostName }
# Another site (often "Default Web Site" on *:80) with the same binding would stop ours from starting
$clash = (& $appcmd list site) | Where-Object { $_ -notmatch "^SITE `"$([regex]::Escape($SiteName))`"" -and
    $_ -match "http/\*:${HttpPort}:$([regex]::Escape($hostPart))[,)]" }
if ($clash) { throw "Another IIS site already uses port $HttpPort ($clash). Pass -HttpPort 8080, or -HostName." }
Invoke-Checked $appcmd @("add", "site", "/name:$SiteName", "/physicalPath:$Dist",
    "/bindings:http/*:${HttpPort}:$hostPart") | Out-Null
Invoke-Checked $appcmd @("set", "app", "$SiteName/", "/applicationPool:$SiteName") | Out-Null

if ($CertThumbprint) {
    $thumb = $CertThumbprint -replace '\s', ''
    if (-not (Test-Path "Cert:\LocalMachine\My\$thumb")) { throw "Certificate $thumb not found in LocalMachine\My" }
    Import-Module WebAdministration
    New-WebBinding -Name $SiteName -Protocol https -Port $HttpsPort -HostHeader $HostName -SslFlags 1
    (Get-WebBinding -Name $SiteName -Protocol https -Port $HttpsPort).AddSslCertificate($thumb, "my")
    Write-Note "HTTPS binding on port $HttpsPort with certificate $thumb"
}

Invoke-Checked $appcmd @("start", "site", $SiteName) | Out-Null
Write-Note "Site $SiteName serves $Dist"

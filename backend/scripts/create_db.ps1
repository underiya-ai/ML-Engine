<#
.SYNOPSIS
  Creates the PostgreSQL role and database for ML Engine,
  writes DATABASE_URL / SECRET_KEY to backend\.env, and runs the migrations.

.EXAMPLE
  cd backend
  .\scripts\create_db.ps1
  .\scripts\create_db.ps1 -PgBin "C:\Program Files\PostgreSQL\18\bin" -DbName aml_platform
#>
param(
    [string]$PgBin = "",
    [string]$PgHost = "localhost",
    [int]$PgPort = 5432,
    [string]$SuperUser = "postgres",
    [string]$DbName = "aml_platform",
    [string]$AppUser = "aml_platform"
)

$ErrorActionPreference = "Stop"
$BackendDir = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $BackendDir ".env"

# --- find psql --------------------------------------------------------------
if (-not $PgBin) {
    $latest = Get-ChildItem "C:\Program Files\PostgreSQL" -Directory -ErrorAction SilentlyContinue |
        Sort-Object { [int]($_.Name -replace '\D', '') } -Descending | Select-Object -First 1
    if ($null -eq $latest) { throw "PostgreSQL not found. Pass -PgBin 'C:\Program Files\PostgreSQL\<ver>\bin'." }
    $PgBin = Join-Path $latest.FullName "bin"
}
$Psql = Join-Path $PgBin "psql.exe"
if (-not (Test-Path $Psql)) { throw "psql.exe not found at $Psql" }
Write-Host "Using $Psql"

# --- random secrets (letters + digits only: no URL escaping needed) ---------
function New-RandomString([int]$Length) {
    $chars = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789".ToCharArray()
    $bytes = New-Object byte[] $Length
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    -join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] })
}

if ($DbName -notmatch '^[a-z_][a-z0-9_]*$' -or $AppUser -notmatch '^[a-z_][a-z0-9_]*$') {
    throw "DbName and AppUser must be lowercase letters, digits and underscores."
}

$secure = Read-Host "Password for PostgreSQL superuser '$SuperUser'" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
$env:PGPASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)

function Invoke-Psql([string]$Sql, [string]$Database = "postgres") {
    $out = & $Psql -h $PgHost -p $PgPort -U $SuperUser -d $Database -v ON_ERROR_STOP=1 -tAc $Sql
    if ($LASTEXITCODE -ne 0) { throw "psql failed: $Sql" }
    return $out
}

try {
    $appPassword = New-RandomString 32

    $roleExists = Invoke-Psql "SELECT 1 FROM pg_roles WHERE rolname = '$AppUser'"
    if ($roleExists -eq "1") {
        Write-Host "Role '$AppUser' exists - setting a new password"
        Invoke-Psql "ALTER ROLE $AppUser WITH LOGIN PASSWORD '$appPassword'" | Out-Null
    } else {
        Write-Host "Creating role '$AppUser'"
        Invoke-Psql "CREATE ROLE $AppUser WITH LOGIN PASSWORD '$appPassword'" | Out-Null
    }

    $dbExists = Invoke-Psql "SELECT 1 FROM pg_database WHERE datname = '$DbName'"
    if ($dbExists -ne "1") {
        Write-Host "Creating database '$DbName'"
        Invoke-Psql "CREATE DATABASE $DbName OWNER $AppUser ENCODING 'UTF8'" | Out-Null
    } else {
        Write-Host "Database '$DbName' already exists"
    }
    # Only the app role may connect
    Invoke-Psql "REVOKE CONNECT ON DATABASE $DbName FROM PUBLIC; GRANT CONNECT ON DATABASE $DbName TO $AppUser" | Out-Null
}
finally {
    Remove-Item Env:\PGPASSWORD -ErrorAction SilentlyContinue
}

# --- update backend\.env (UTF-8 without BOM) -------------------------------
$lines = @()
if (Test-Path $EnvFile) { $lines = @(Get-Content $EnvFile -Encoding UTF8) }
# @(...) keeps these arrays: with no match PowerShell returns $null, and "$null += 'x'" makes a string,
# which glued SECRET_KEY onto the DATABASE_URL line
$hasSecret = @($lines | Where-Object { $_ -match '^\s*SECRET_KEY\s*=' }).Count -gt 0
$lines = @($lines | Where-Object { $_ -notmatch '^\s*DATABASE_URL\s*=' })
$lines += "DATABASE_URL=postgresql+psycopg://${AppUser}:${appPassword}@${PgHost}:${PgPort}/${DbName}"
if (-not $hasSecret) { $lines += "SECRET_KEY=$(New-RandomString 64)" }
[IO.File]::WriteAllLines($EnvFile, [string[]]$lines, (New-Object Text.UTF8Encoding $false))
Write-Host "Updated $EnvFile"

# --- migrations -------------------------------------------------------------
$Python = Join-Path $BackendDir ".venv\Scripts\python.exe"
if (Test-Path $Python) {
    Push-Location $BackendDir
    try {
        & $Python -m alembic upgrade head
        if ($LASTEXITCODE -ne 0) { throw "alembic upgrade failed" }
    } finally { Pop-Location }
    Write-Host "Database ready."
} else {
    Write-Host "No .venv found. After creating it, run:  python -m alembic upgrade head"
}

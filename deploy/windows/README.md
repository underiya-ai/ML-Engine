# Running ML Engine as Windows services (IIS + WinSW)

For a Windows Server (or a Windows 10/11 test machine). No Docker, no WSL.

```
Browser --HTTPS--> IIS site "MLEngine" (frontend\dist)
                     |-- /api/*, /health --> 127.0.0.1:8000  service MLEngine-API (uvicorn)
                     '-- everything else  --> index.html (React app)
Postgres job queue <-- service MLEngine-Worker (python -m app.worker)
Task Scheduler, daily 02:00 (SYSTEM) --> backup.ps1 (pg_dump + storage, 7 days kept)
```

Only IIS listens on the network. uvicorn and MLflow listen on `127.0.0.1`, and PostgreSQL is not changed. IIS forwards only `/api/*` and `/health`, so the backend's `/docs` and `/openapi.json` are not reachable from outside.

## Before you start
- The setup in the main README is done: PostgreSQL, `backend\.venv`, `scripts\create_db.ps1`, and `python -m scripts.download_models` if you use text or image models.
- Production settings go in the env file (`backend\.env`, or a file outside the repo passed with `-EnvFile`):
  ```
  ENVIRONMENT=production
  COOKIE_SECURE=true          # with HTTPS
  STORAGE_ROOT=D:\MLEngineData\storage
  ```
  Remove `RUN_JOBS_INLINE` if it is set. The installer checks these settings (`python -m scripts.check_deploy --production`) and stops with a clear message if one is wrong.
- Node.js LTS, to build the frontend.
- HTTPS: a certificate in `LocalMachine\My`. Pass its thumbprint with `-CertThumbprint`.

## Install
Open Windows PowerShell **as administrator** in the repo folder:
```powershell
# Local test, HTTP on port 8080, nightly backup
.\deploy\windows\install.ps1 -HttpPort 8080 -BackupDir D:\MLEngineBackups

# Server
.\deploy\windows\install.ps1 -HostName ml.example.com -CertThumbprint <thumbprint> `
    -EnvFile C:\ProgramData\MLEngine\mlengine.env -BackupDir E:\MLEngineBackups
```
Stop any API or worker you started by hand first: the services use the same database and port.

**What the installer does:**
- Runs the migrations.
- Builds the frontend.
- Creates the local account `mlengine-svc`, which both services run as.
- Gives that account only the folder rights it needs, and locks the env files to Administrators, SYSTEM, you, and `mlengine-svc` (read).
- Installs the services with WinSW v2.12.0 (SHA256-checked) and starts them.
- Sets up IIS (URL Rewrite and ARR, Microsoft-signed).
- Registers the backup task.

Running it again re-installs with the same options.

**Options:**
| Option | Default | Meaning |
|---|---|---|
| `-ApiPort` | 8000 | uvicorn port on 127.0.0.1 |
| `-HttpPort` / `-HttpsPort` | 80 / 443 | IIS site ports |
| `-HostName` | localhost | host name of the site (HTTPS binding uses SNI) |
| `-EnvFile` | (repo `.env` files) | an extra env file, read last (`MLENGINE_ENV_FILE`) |
| `-BackupDir`, `-BackupTime`, `-BackupKeepDays` | none, 02:00, 7 | nightly backup |
| `-MlflowPython`, `-MlflowStore`, `-MlflowPort` | none | also run an MLflow server (needs a venv with `mlflow`) |
| `-Workers` | 1 | number of CPU worker services (1-8); the CPU cores are shared between them (`WORKER_CPUS`) |
| `-RemoteWorker` | off | one extra light worker only for Kaggle GPU jobs, which mostly wait, so they never hold up CPU training |
| `-SkipIis`, `-SkipFrontendBuild` | | skip those steps |
| `-DryRun -OutDir <folder>` | | only write the service files and web.config to look at |

**After installing:** connect Kaggle accounts again in the app. Tokens are encrypted (DPAPI) for the Windows account that saved them, and the services run as `mlengine-svc`.

## Going live for free (Cloudflare Tunnel)
Cloudflare Tunnel gives the laptop or server a public HTTPS address without opening any port on the router.

1. Install `cloudflared` from Cloudflare's site (Windows `.msi`).
2. Quick test, no account needed (a random `*.trycloudflare.com` address that changes on every start):
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8080
   ```
   Use `127.0.0.1`, not `localhost`: uvicorn trusts forwarded client addresses only from 127.0.0.1, and `localhost` can resolve to `::1`.
3. Fixed address: add your domain to a free Cloudflare account, then in **Zero Trust → Networks → Tunnels** create a tunnel, run the `cloudflared service install <token>` line it shows (as administrator), and add a public hostname (for example `ml.yourdomain.com`) pointing to `http://127.0.0.1:8080`.
4. Before you share the address, set these in the env file the services read, then restart the services:
   ```ini
   ENVIRONMENT=production
   PUBLIC_BASE_URL=https://ml.yourdomain.com
   COOKIE_SECURE=true
   SIGNUP_MODE=approval        # open | approval | closed
   MALWARE_SCAN=required       # refuse uploads when Windows Defender cannot scan
   SMTP_HOST=smtp.gmail.com    # or smtp-relay.brevo.com
   SMTP_PORT=587
   SMTP_USERNAME=you@gmail.com
   SMTP_PASSWORD=<an app password, only in this file>
   SMTP_FROM=ML Engine <you@gmail.com>
   ```
   `python -m scripts.check_deploy` warns about anything still unsafe.
5. Make your own account a platform admin if it is not one already (the first account always is):
   `python -m scripts.platform_admin you@example.com`
6. Keep the machine awake: Settings → System → Power → Sleep = Never (when plugged in).

**Default limits per organization** (change them in the env file): `ORG_STORAGE_LIMIT_GB=5`, `ORG_MAX_RUNNING_JOBS=1`, `ORG_MAX_RUNS_PER_DAY=20`, `API_KEY_PER_MINUTE=60`, `API_KEY_PER_DAY=10000`.

## Day to day
```powershell
Get-Service MLEngine-*                     # status
.\deploy\windows\restart.ps1                # restart all (after an env file change); not Restart-Service
Get-Content deploy\windows\services\logs\MLEngine-Worker.out.log -Tail 50
```
Stopping the worker is gentle. It finishes its current step, and the job goes back to the queue and continues from its checkpoint when the worker starts again. After 110 s it ends itself, and `restart.ps1` / `upgrade.ps1` end it by force if it is still running. Plain `Restart-Service` can wait forever: WinSW v2 has no time limit once a stop command is set. Every stop request is written to `deploy\windows\services\run\stop.log`.

## Upgrade
```powershell
git pull
.\deploy\windows\upgrade.ps1 -InstallRequirements
```
The upgrade script:
1. Backs up first, if a backup folder was set up.
2. Stops the worker gently, then the API.
3. Installs the requirements.
4. Runs the migrations.
5. Rebuilds the frontend.
6. Starts everything again and checks `/health`.

If a step fails, the services are still started again.

## Backups
- **Daily:** `pg_dump` (custom format, checked with `pg_restore --list`), then a copy of the new or changed files of `STORAGE_ROOT`. `model_cache` is left out because `download_models` gets it again. Kaggle temp folders are left out too.
- **Kept for 7 days.** The newest backup is never removed.
- **Status:** `<BackupDir>\last_backup.json`. **Logs:** `<BackupDir>\logs`.
- The backup folder is readable by Administrators and SYSTEM only. Copy it to another disk or machine as well.

```powershell
Start-ScheduledTask MLEngine-Backup                         # run now
.\deploy\windows\restore.ps1 -Dest D:\MLEngineBackups -Verify  # check the newest backup
```
`-Verify` restores into a temporary database, compares the migration version, checks that every file the database names is in the backup, and drops the temporary database.

**Restore** always goes into a new database and a new folder. Nothing existing is overwritten.
```powershell
.\deploy\windows\restore.ps1 -Dest D:\MLEngineBackups -Backup 20261225T020000Z `
    -TargetDb aml_platform_restored -StorageTo D:\MLEngineData\storage_restored
```
Then stop the services, point `DATABASE_URL` and `STORAGE_ROOT` at the new names, and start them again.

## Uninstall
```powershell
.\deploy\windows\uninstall.ps1                 # services, IIS site, backup task
.\deploy\windows\uninstall.ps1 -RemoveServiceUser
```
The database, storage, backups and env files are never deleted.

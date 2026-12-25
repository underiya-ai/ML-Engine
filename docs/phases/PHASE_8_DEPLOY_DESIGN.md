# Phase 8: Windows par production setup (services, IIS, backup)

Status: implemented (2026-12-25). Branch: `phase-7-specialist-agents`.

## User ke faisle
- Scripts banenge, aur user laptop pe admin PowerShell mein khud chala ke test karega. Baad mein wahi scripts Windows Server pe chalengi.
- Web server: **IIS** (URL Rewrite + ARR), backend sirf `127.0.0.1` pe.
- Is phase mein sirf **backups + restore**. Health page / kai workers / drift abhi nahi.
- **pg_dump ki copy 7 din rakho.**

## Kya bana
```
Internet --HTTPS--> IIS (site MLEngine, frontend/dist)
                     |-- /api/*, /health --> http://127.0.0.1:8000 (uvicorn, service MLEngine-API)
                     '-- baaki sab --> index.html (React SPA)
Postgres job queue <-- MLEngine-Worker (service, python -m app.worker)
Task Scheduler (roz 02:00, SYSTEM) --> python -m scripts.backup
```

| File | Kaam |
|---|---|
| `deploy/windows/MLEngine.psm1` | shared helpers: admin check, WinSW download + SHA256 check, service XML, ACL, health wait |
| `deploy/windows/install.ps1` | checks, service user, ACL, migrations, frontend build, services, IIS, backup task |
| `deploy/windows/upgrade.ps1` | worker ko aaram se roko, requirements, migrations, build, restart, health |
| `deploy/windows/uninstall.ps1` | services + IIS site hatao. Data, DB, backups kabhi nahi |
| `deploy/windows/backup.ps1`, `restore.ps1` | Python scripts ke wrappers (Task Scheduler ke liye) |
| `deploy/windows/iis/web.config.template` | reverse proxy, SPA fallback, 2 GB upload, security headers |
| `backend/scripts/check_deploy.py` | production settings ki jaanch (environment, cookie, DB, migrations, long paths) |
| `backend/scripts/backup.py` | pg_dump + storage copy + manifest + 7 din retention |
| `backend/scripts/restore.py` | naye DB mein restore, ya `--verify` (temp DB mein restore, check, phir drop) |

## Windows ke risks aur unka hal
1. **DPAPI aur service account.** Kaggle token DPAPI se encrypt hai, jo Windows account se bandha hai. API aur worker alag accounts pe chale to worker token padh nahi payega. Isliye har service ka alag virtual account nahi, balki **ek local user `mlengine-svc`** banega (random 32-char password, kahin save nahi). WinSW ke `allowservicelogon` se "Log on as a service" right milta hai, aur install ke baad XML se password hata diya jaata hai. Dev wale account se jode gaye Kaggle tokens service pe nahi khulenge, to user ko ek baar Kaggle dobara jodna hoga.
2. **Per-user Python.** venv ka base Python `C:\Users\<user>\AppData\...` mein ho to service user use padh nahi sakta. Installer use pehchaan ke sirf us Python folder pe Read+Execute deta hai, aur warning deta hai ki production mein "Install for all users" wala Python lo.
3. **Rate limit proxy ke peeche.** IIS ke peeche har request 127.0.0.1 se aati, to sab users ka ek hi rate-limit bucket ban jaata. Isliye uvicorn `--proxy-headers --forwarded-allow-ips 127.0.0.1` ke saath chalta hai, aur ARR `includePortInXFF=false`, `X-Forwarded-Proto` set karta hai.
4. **Service stop.** WinSW stop pe Ctrl+C bhejta hai. Worker pehle se SIGINT/SIGBREAK sambhalta hai: current step pura karta hai aur job queue mein wapas jaati hai. Worker ka `stoptimeout` 120 s hai, phir hi zabardasti band hoga.
5. **WinSW binary signed nahi hai.** Isliye v2.12.0 pinned hai aur SHA256 `05b82d46...a0da` match na ho to install ruk jaata hai. URL Rewrite / ARR MSI ka Microsoft Authenticode signature check hota hai.
6. **Secrets.** `.env` ya `-EnvFile` (jaise `C:\ProgramData\MLEngine\mlengine.env`) pe ACL: sirf Administrators, SYSTEM, installer user (full) aur `mlengine-svc` (read). Nayi setting `MLENGINE_ENV_FILE` se env file repo ke bahar rakh sakte hain. Service XML mein koi secret nahi.
7. **Bahar kuch na khule.** uvicorn sirf 127.0.0.1, MLflow (optional) sirf 127.0.0.1, Postgres ko hum chhoote nahi. IIS sirf `/api/*` aur `/health` aage bhejta hai, `/docs` aur `/openapi.json` nahi.
8. **2 GB upload.** IIS `maxAllowedContentLength` 2.2 GB aur ARR timeout 30 min.

## Backup ka design
- **Order:** pehle `pg_dump -Fc` (password `PGPASSWORD` env se, command line pe nahi), phir storage copy. Jo file DB mein hai wo commit se pehle likhi gayi thi, isliye dump wali har file copy mein milegi.
- Dump pehle `.partial` naam se likha jaata hai. `pg_restore --list` se check hone ke baad hi asli naam milta hai.
- **Storage:** `dest/storage/` mein sirf nayi ya badli files copy hoti hain (dataset versions write-once hain, to roz poora copy nahi). `rt/`, `remote_tmp/` (temp) aur `model_cache/` (dobara download ho sakta hai) chhode jaate hain, flag se model_cache shamil ho sakta hai.
- **Manifest** (`manifests/<time>.json`): dump file, uska sha256, alembic revision, aur har storage file ka size + mtime.
- **Retention 7 din**, lekin aakhri achha backup kabhi nahi hatega. Jo storage files kisi bache manifest mein nahi, wo hata di jaati hain.
- Lock file, taaki do backup ek saath na chalein. `last_backup.json` mein status likha jaata hai.
- Backup folder pe ACL: sirf Administrators + SYSTEM (dump mein password hashes aur encrypted tokens hain).
- **Restore:** hamesha **naye** DB mein (`--target-db`). Pehle se maujood DB ko kabhi overwrite nahi karta. `pg_restore --no-owner --role=<app user>`.
- **Verify:** temp DB `aml_restore_check_<time>` mein restore karta hai, alembic revision milata hai, aur datasets / dataset_versions / dataset_profiles / model_candidates / model_versions ki har storage key backup store mein dhundhta hai. Phir temp DB hamesha drop hota hai.
- Seema: koi file baad mein overwrite hui ho (jaise cache) to purane point pe uska naya version aayega. Verify ise "changed" bata deta hai.
- Backup folder + gehri storage key 260 characters se lamba ho sakta hai, isliye storage copy/restore extended-length paths (`\\?\`) se hote hain.

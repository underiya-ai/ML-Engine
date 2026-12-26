# Phase 9: Go-live (free, laptop + Cloudflare Tunnel) aur SaaS readiness

Branch: `go-live-saas`. Date: 26 Dec 2026.

## Faisle (user ne chune)
| Cheez | Faisla |
|---|---|
| Sign-up | Khula, lekin **platform admin approve kare** tabhi account chale |
| Email | Password reset aur invite **sirf SMTP email** se (Gmail app password / Brevo). SMTP password sirf env file mein |
| Limits (har organization) | Storage 5 GB, ek waqt mein 1 training job, 20 workflow runs/din, API key 60 predictions/minute aur 10k/din |
| Phase 8 ke chhute kaam | System page + usage, kai workers + Kaggle ke liye alag worker, bade dataset ki EDA worker pe, Windows Defender scan, model drift |
| Drift | Evidently install nahi (plotly downgrade + telemetry + ~20 packages). Wahi tests scipy se khud |
| Billing | Baad mein |
| Agla phase | Local runner (user ke laptop pe training) + Kaggle pe bhaari classic training |

## Hissa A: Account aur email
- `users.approval_status` = `approved` / `pending` / `rejected`, aur `users.is_platform_admin`.
- `SIGNUP_MODE` = `open` / `approval` / `closed`. Production default: `approval`.
  - `approval`: register pe account `pending` banta hai, token nahi milta (202), login pe 403 "waiting for approval".
  - Pehla account (DB mein koi user nahi) apne aap approved + platform admin. Baad mein `python -m scripts.platform_admin <email>`.
- Platform admin page: pending accounts, Approve / Reject. Approve pe user ko email.
- Password reset: `POST /auth/forgot-password` hamesha 202 (email hai ya nahi, pata nahi chalta). Token random, sirf SHA-256 save, 30 minute, ek baar. Reset pe saare refresh tokens revoke.
- Invite: org admin email daale. Token 7 din, ek baar. Accept pe naya account seedha approved (admin ne bulaya hai) aur membership.
- Email links `PUBLIC_BASE_URL` se bante hain, request ke Host header se kabhi nahi (host header injection).
- SMTP: `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_TLS` (starttls / ssl). Bhejna response ke baad background mein, 20 s timeout, fail hua to log.

## Hissa B: Limits aur usage
- Storage: org ki dataset files + model files ka total. Upload se pehle check, limit paar = 413 `storage_quota`.
- Training: worker ek org ki ek hi training ek waqt mein chalata hai (baaki queue mein intezaar). Refuse nahi, line.
- Runs/din: workflow start pe 24 ghante ke runs gine, 20 se zyada = 429 `daily_run_limit`.
- API key: minute aur din ki ginti `prediction_requests` table se (restart pe reset nahi). Limit paar = 429 + `Retry-After`.
- `GET /usage`: org ka use vs limit, UI mein progress bars.

## Hissa C: Workers aur System page
- `jobs.queue` = `default` / `remote`. Training approval ke baad agar saare chune models Kaggle pe hain to job `remote` queue mein. Remote worker (`--queue remote`) sirf ye leta hai; normal workers sab.
- `jobs.kind` mein `profile`. Dataset `PROFILE_INLINE_MAX_MB` (25) se bada ho to EDA / quality / report worker pe; UI "computing" dikhata hai aur har 2 s poochta hai. Profile jobs training se pehle uthti hain (priority).
- `worker_heartbeats` table: har worker har 10 s likhta hai (naam, queue, abhi kaunsi job). System page: workers zinda / mare, queue, disk khali, aakhri backup, DB size.
- `install.ps1 -Workers 2 -RemoteWorker`.

## Hissa D: Malware scan
- Upload pe `MpCmdRun.exe -Scan -ScanType 3 -File <path> -DisableRemediation`. Exit 2 = virus: file delete, 422 `malware_found`, audit.
- `MALWARE_SCAN` = `off` / `auto` (Defender ho to scan, na ho to warning) / `required` (na ho to upload refuse). Production default `required`.
- Windows risk: service user ko Defender scan chalane ka right chahiye; nahi mila to `auto` mein warning, `required` mein refuse (saaf message).

## Hissa E: Model drift
- Reference = model ki training ka data. Current = koi bhi dataset (same columns) ya log kiye prediction inputs.
- Prediction inputs log karna workspace setting `log_prediction_inputs` (default band, admin). Har model ke aakhri 5,000 rows.
- Tests (Evidently ke defaults jaise): numeric: KS (reference 1000 rows tak) warna Wasserstein (normed, 0.1); category: chi-square (1000 tak) warna Jensen-Shannon (0.1). Saath mein PSI. 50% ya zyada columns drift = dataset drift.

## Hissa F: Cloudflare Tunnel guide
- Tunnel `http://127.0.0.1:8080` pe (localhost nahi: `::1` se aaye to asli IP nahi milta).
- `COOKIE_SECURE=true`, `PUBLIC_BASE_URL=https://...`, `SIGNUP_MODE=approval`, `MALWARE_SCAN=required`, laptop sleep band.
- `check_deploy.py` inhe check kare.

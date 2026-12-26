"""
Runs ONE Kaggle API call and prints its result as JSON. Never imported by the app.

The worker starts it as `python -I kaggle_helper.py` (isolated: no app code, no user site) in a
fresh process whose environment holds only this user's token and an empty home folder. The
`kaggle` package logs in when it is imported and reads ~/.kaggle files when no token is given,
so it must never be imported inside the API or worker process.

Input: one JSON object on stdin, {"cmd": ..., ...}. Output: the last stdout line is
RESULT_MARKER + JSON, {"ok": true, ...} or {"ok": false, "kind": ..., "message": ...}.
Only the standard library and `kaggle` are used here.
"""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

RESULT_MARKER = "@@MLE-RESULT@@"


def _emit(payload: dict) -> None:
    sys.stdout.write("\n" + RESULT_MARKER + json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()


def _kind(message: str) -> str:
    low = message.lower()
    if "phone" in low and "verif" in low:
        return "phone_verification"
    if "quota" in low or ("exceeded" in low and "gpu" in low):
        return "quota"
    if "401" in low or "unauthorized" in low or "authentication" in low or "invalid credentials" in low:
        return "auth"
    if "403" in low or "permission" in low or "forbidden" in low:
        return "forbidden"
    if "404" in low or "not found" in low:
        return "not_found"
    if "429" in low or "too many requests" in low:
        return "rate_limited"
    return "error"


def _response_text(exc: Exception) -> str:
    """The reason Kaggle sent with an HTTP error (requests drops it from the message)."""
    response = getattr(exc, "response", None)
    try:
        text = (response.text or "").strip() if response is not None else ""
    except Exception:  # noqa: BLE001
        return ""
    return " ".join(text.split())[:400]


def _api():
    noise = io.StringIO()
    with contextlib.redirect_stdout(noise), contextlib.redirect_stderr(noise):
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        try:
            api.authenticate()
        except SystemExit:
            raise PermissionError("authentication failed: the Kaggle token is not valid or has expired")
    username = api.config_values.get(api.CONFIG_NAME_USER)
    if not username:
        raise PermissionError("authentication failed: Kaggle did not return a username for this token")
    return api, username


def _quiet(fn, *args, **kwargs):
    noise = io.StringIO()
    with contextlib.redirect_stdout(noise), contextlib.redirect_stderr(noise):
        return fn(*args, **kwargs)


def _quota(api) -> dict:
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
        with api.build_kaggle_client() as client:
            stats = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest())
        gpu = stats.gpu_quota
        if gpu is None:
            return {}
        used, allowed = gpu.time_used.total_seconds(), gpu.total_time_allowed.total_seconds()
        return {"gpu_hours_used": round(used / 3600, 2), "gpu_hours_allowed": round(allowed / 3600, 2),
                "gpu_hours_left": round(max(allowed - used, 0) / 3600, 2),
                "quota_refresh": stats.quota_refresh_time.isoformat() if stats.quota_refresh_time else None}
    except Exception:  # noqa: BLE001 - quota is a nice-to-have; the run itself will report a real limit
        return {}


def verify(api, username, args) -> dict:
    # A legacy username + key is "authenticated" without asking Kaggle: make one real call
    _quiet(api.kernels_list, page_size=1, mine=True)
    return {"username": username, **_quota(api)}


def _short(folder: Path) -> str:
    """Work from the folder's parent and give Kaggle only the folder name. Kaggle names its upload
    state file after the full path of each uploaded file ('D__..._storage_<org>_<ws>_..._u_x.npy.json'
    inside TEMP), which passes the 260-character Windows path limit for our deep storage folders."""
    os.chdir(folder.parent)
    return folder.name


def dataset_create(api, username, args) -> dict:
    folder = Path(args["folder"]).resolve()
    ref = f"{username}/{args['slug']}"
    (folder / "dataset-metadata.json").write_text(json.dumps({
        "title": args["title"], "id": ref, "licenses": [{"name": "CC0-1.0"}]}), encoding="utf-8")
    result = _quiet(api.dataset_create_new, _short(folder), public=False, quiet=True, convert_to_csv=False,
                    dir_mode="zip")
    error = getattr(result, "error", None)
    if error:
        raise RuntimeError(f"dataset upload failed: {error}")
    return {"ref": ref}


def dataset_status(api, username, args) -> dict:
    return {"status": str(_quiet(api.dataset_status, args["ref"]) or "").lower()}


def kernel_push(api, username, args) -> dict:
    folder = Path(args["folder"]).resolve()
    ref = f"{username}/{args['slug']}"
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": ref, "title": args["title"], "code_file": args["code_file"], "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": bool(args.get("gpu", True)), "enable_tpu": False,
        "enable_internet": bool(args.get("internet", False)),
        "dataset_sources": args.get("datasets", []), "competition_sources": [], "kernel_sources": [],
        "model_sources": []}), encoding="utf-8")
    result = _quiet(api.kernels_push, _short(folder), timeout=str(int(args["timeout_seconds"])),
                    acc=args.get("accelerator"))
    error = getattr(result, "error", None)
    if error:
        raise RuntimeError(f"starting the Kaggle run failed: {error}")
    bad = [s for s in (getattr(result, "invalid_dataset_sources", None) or [])]
    if bad:
        raise RuntimeError(f"Kaggle could not attach the data: {', '.join(bad)}")
    # Kaggle answers with the URL path ('/code/owner/slug'); the parent turns it into 'owner/slug'
    return {"ref": getattr(result, "ref", None) or ref, "own_ref": ref, "url": getattr(result, "url", None),
            "version": getattr(result, "version_number", None)}


def kernel_status(api, username, args) -> dict:
    response = _quiet(api.kernels_status, args["ref"])
    status = getattr(response, "status", None)
    name = getattr(status, "name", str(status)).lower()
    return {"status": name, "message": getattr(response, "failure_message", None) or None}


def kernel_logs(api, username, args) -> dict:
    text = _quiet(api.kernels_logs, args["ref"]) or ""
    return {"log": text[-20_000:]}


def kernel_output(api, username, args) -> dict:
    dest = Path(args["dest"])
    dest.mkdir(parents=True, exist_ok=True)
    files, token = [], None
    for _ in range(50):
        got, token = _quiet(api.kernels_output, args["ref"], str(dest), force=True, quiet=True, page_token=token)
        files.extend(got or [])
        if not token:
            break
    return {"files": [str(f) for f in files]}


def kernel_delete(api, username, args) -> dict:
    _quiet(api.kernels_delete, args["ref"], no_confirm=True)
    return {}


def dataset_delete(api, username, args) -> dict:
    owner, slug = args["ref"].split("/", 1)
    _quiet(api.dataset_delete, owner, slug, no_confirm=True)
    return {}


COMMANDS = {"verify": verify, "dataset_create": dataset_create, "dataset_status": dataset_status,
            "kernel_push": kernel_push, "kernel_status": kernel_status, "kernel_logs": kernel_logs,
            "kernel_output": kernel_output, "kernel_delete": kernel_delete, "dataset_delete": dataset_delete}


def main() -> None:
    try:
        args = json.loads(sys.stdin.read() or "{}")
        command = COMMANDS[args["cmd"]]
    except (ValueError, KeyError):
        _emit({"ok": False, "kind": "invalid", "message": "unknown or malformed command"})
        return
    try:
        api, username = _api()
        _emit({"ok": True, **command(api, username, args)})
    except PermissionError as exc:
        _emit({"ok": False, "kind": "auth", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001 - every failure goes back as data, the parent decides
        message = f"{type(exc).__name__}: {exc}"
        body = _response_text(exc)
        if body and body not in message:
            message += f" Kaggle said: {body}"
        _emit({"ok": False, "kind": _kind(message), "message": message[:1000]})


if __name__ == "__main__":
    main()

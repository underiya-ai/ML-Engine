"""Phase 8: Windows service files, IIS config, install script syntax, and the worker's service stop."""

import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from app.core.config import BACKEND_DIR, PROJECT_DIR

DEPLOY = PROJECT_DIR / "deploy" / "windows"
windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell scripts")


def _powershell(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", *args],
                          capture_output=True, text=True, timeout=timeout)


@windows_only
def test_every_script_parses():
    files = sorted(DEPLOY.glob("*.ps1")) + sorted(DEPLOY.glob("*.psm1"))
    assert len(files) >= 8
    command = ("$bad = 0; foreach ($f in $args) { $t = $null; $e = $null; "
               "[System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$t, [ref]$e) | Out-Null; "
               "foreach ($x in $e) { $bad++; Write-Output \"$f L$($x.Extent.StartLineNumber): $($x.Message)\" } }; exit $bad")
    done = _powershell("-Command", f"& {{ {command} }}", *map(str, files))
    assert done.returncode == 0, done.stdout + done.stderr


@windows_only
def test_install_dry_run_writes_safe_service_files(tmp_path):
    done = _powershell("-File", str(DEPLOY / "install.ps1"), "-DryRun", "-OutDir", str(tmp_path), "-ApiPort", "8123",
                       "-MlflowPython", r"C:\mlflow\venv\Scripts\python.exe")
    assert done.returncode == 0, done.stdout + done.stderr

    api = ET.parse(tmp_path / "MLEngine-API.xml").getroot()
    args = api.findtext("arguments")
    assert "--host 127.0.0.1" in args and "--port 8123" in args
    assert "--proxy-headers" in args and "--forwarded-allow-ips 127.0.0.1" in args
    assert api.findtext("executable").endswith(r"backend\.venv\Scripts\python.exe")
    assert [f.get("action") for f in api.findall("onfailure")] == ["restart"] * 3

    worker = ET.parse(tmp_path / "MLEngine-Worker.xml").getroot()
    run_dir = str(PROJECT_DIR / "deploy" / "windows" / "services" / "run")
    control = f'--service-id MLEngine-Worker --control-dir "{run_dir}"'
    assert worker.findtext("arguments") == f"-m app.worker --queue all {control}"
    stop = worker.findtext("stoparguments")
    # Runs by full path, isolated: no working folder or env needed
    assert stop.startswith(f'-I "{BACKEND_DIR / "app" / "jobs" / "service_control.py"}" --stop {control}')
    assert worker.findtext("stopexecutable") == worker.findtext("executable")
    wait = float(stop.split("--wait")[1])
    assert int(worker.findtext("stoptimeout").split()[0]) > wait     # WinSW waits longer than the stop command

    mlflow = ET.parse(tmp_path / "MLEngine-MLflow.xml").getroot()
    assert "--host 127.0.0.1" in mlflow.findtext("arguments")

    for name in ("MLEngine-API.xml", "MLEngine-Worker.xml", "MLEngine-MLflow.xml"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert "<serviceaccount>" not in text and "<password>" not in text

    ns = {}
    web = ET.parse(tmp_path / "web.config").getroot()
    actions = [r.find("action").get("url") for r in web.iter("rule")]
    assert actions.count("http://127.0.0.1:8123/{R:1}") == 2 and "/index.html" in actions
    matches = [r.find("match").get("url") for r in web.iter("rule")]
    assert "docs" not in " ".join(matches) and "openapi" not in " ".join(matches)
    limit = int(web.find(".//requestLimits", ns).get("maxAllowedContentLength"))
    assert limit >= 2 * 1024**3
    # Entries IIS already has by default must not be added again (duplicate = every request 500)
    assert web.find(".//hiddenSegments") is None
    headers = {h.get("name"): h.get("value") for h in web.iter("add") if h.get("name")}
    assert headers["X-Frame-Options"] == "DENY" and "frame-ancestors 'none'" in headers["Content-Security-Policy"]


def test_worker_stops_cleanly_on_service_stop(tmp_path):
    env = dict(os.environ, LOG_DIR=str(tmp_path / "logs"), RUN_JOBS_INLINE="false", PYTHONUNBUFFERED="1")
    run_dir = tmp_path / "run"
    control = ["--service-id", "Test-Worker", "--control-dir", str(run_dir)]
    worker = subprocess.Popen([sys.executable, "-m", "app.worker", *control], cwd=BACKEND_DIR, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pid_file = run_dir / "Test-Worker.pid"
    try:
        deadline = time.monotonic() + 90
        while not pid_file.exists() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.3)
        assert pid_file.exists(), worker.stdout.read() if worker.poll() is not None else "worker did not start"
        # The venv python.exe is a launcher: the file holds the real interpreter's pid
        from app.jobs.service_control import alive
        assert alive(int(pid_file.read_text().strip()))

        # As the service runs it: by full path, isolated, from another folder, with no app settings
        bare = {k: v for k, v in os.environ.items() if k in ("SYSTEMROOT", "PATH", "TEMP", "TMP")}
        # WinSW v2 appends the service's own arguments to the stop command
        stop = subprocess.run([sys.executable, "-I", str(BACKEND_DIR / "app" / "jobs" / "service_control.py"),
                               "--stop", *control, "--wait", "60", "-m", "app.worker", "--service-id", "Other",
                               "--control-dir", str(tmp_path / "elsewhere")], cwd=tmp_path, env=bare,
                              capture_output=True, text=True, timeout=90)
        assert stop.returncode == 0, stop.stderr
        assert worker.wait(timeout=30) == 0         # it exited by itself, before --stop returned
        output = worker.stdout.read()
        assert "Stop requested by the service" in output and "stopped" in output
        assert not pid_file.exists() and not (pid_file.parent / "Test-Worker.stop").exists()
        log = (pid_file.parent / "stop.log").read_text(encoding="utf-8")
        assert "stop requested for Test-Worker" in log and "has exited" in log
    finally:
        if worker.poll() is None:
            worker.kill()

    # Stopping a worker that is not running returns at once
    again = subprocess.run([sys.executable, "-m", "app.worker", "--stop", *control, "--wait", "5"],
                           cwd=BACKEND_DIR, env=env, capture_output=True, text=True, timeout=60)
    assert again.returncode == 0


ARR_SCHEMA = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "inetsrv" / "config" / "schema" / "arr_schema.xml"


@pytest.mark.skipif(not ARR_SCHEMA.exists(), reason="Application Request Routing is not installed here")
def test_iis_proxy_settings_exist_in_the_arr_schema():
    import re

    schema = ET.parse(ARR_SCHEMA).getroot()
    section = next(s for s in schema.iter("sectionSchema") if s.get("name") == "system.webServer/proxy")
    known = {a.get("name") for a in section.findall("attribute")}
    script = (DEPLOY / "iis.ps1").read_text(encoding="utf-8")
    line = script[script.index("-section:system.webServer/proxy"):script.index("/commit:apphost")]
    used = set(re.findall(r'"/([A-Za-z]+):', line))
    assert used and used <= known, f"unknown ARR attributes: {used - known}"


def test_worker_ends_itself_when_a_step_does_not_finish(monkeypatch):
    """WinSW v2 waits forever once a stop command is set: the worker must end itself after a stop."""
    from app import worker

    exits = []
    monkeypatch.setattr(worker.os, "_exit", lambda code: exits.append(code))
    worker._force_exit_later(0.05)
    deadline = time.monotonic() + 5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.02)
    assert exits == [1]

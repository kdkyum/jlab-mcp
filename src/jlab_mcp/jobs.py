"""Detached jobs: commands and scripts that outlive the kernel that started them.

A job is a process group on the JupyterLab host (the SLURM compute node, or
this machine in local mode). It is launched through a throwaway kernel but in
its own session, so shutting that kernel down — or any other kernel — leaves
it running. Its lifetime is bounded only by the JupyterLab server itself.

Everything about a job lives in one directory on the shared filesystem:

    JOBS_DIR/<job_id>/
        job.json        what was asked for, where it runs (written here)
        run.sh          wrapper the node executes
        command.sh      the user's command text, verbatim (command jobs)
        output.log      combined stdout + stderr
        pid             written by the wrapper when it starts
        exit_code       written by the wrapper when the job ends
        cancel_requested / cancelled   written by cancel()

Status, log reads and waiting therefore need no kernel and no JupyterLab —
they are file reads from the login node. Only launching and cancelling touch
the node.
"""

import json
import logging
import os
import re
import shlex
import shutil
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from jlab_mcp import config, slurm

logger = logging.getLogger("jlab-mcp.jobs")

ACTIVE_STATES = ("starting", "running")

_JOB_ID_RE = re.compile(r"job_[0-9a-f]{8}")
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_RESULT_MARKER = "JLAB_MCP_RESULT "

# A launch that never reported back (MCP server died mid-launch) stops
# counting as "starting" after this long.
_LAUNCH_GRACE_SECONDS = 120

# Pause after starting a throwaway kernel before sending it code (the same
# settling time the server gives its other temporary kernels).
_KERNEL_START_PAUSE = 2

# Cap on one log read, whatever the caller asks for.
_MAX_READ_BYTES = 1 << 20

# squeue answers are reused this long: wait loops and list_jobs would
# otherwise query the controller once per job per second.
_HOST_CACHE_SECONDS = 20
_host_cache: dict[str, tuple[float, bool | None]] = {}

# Variables the kernel sets for itself that would mislead a plain process:
# the inline matplotlib backend, forced ANSI colors in logs, the kernel's
# parent-process bookkeeping — and the JupyterLab token, which a job has no
# use for and which `env` in a job would otherwise print into its log.
_KERNEL_ONLY_ENV = (
    "MPLBACKEND", "FORCE_COLOR", "CLICOLOR", "CLICOLOR_FORCE",
    "JPY_PARENT_PID", "JPY_SESSION_NAME", "JUPYTER_TOKEN",
)

_LAUNCH_CODE = """
import json, os, socket, subprocess, sys
out = {"hostname": socket.gethostname()}
try:
    missing = {k: P[k] for k in ("job_dir", "cwd", "script")
               if P.get(k) and not os.path.exists(P[k])}
    if missing:
        out.update(error="not_visible", missing=missing)
    else:
        env = dict(os.environ)
        for key in P["drop_env"]:
            env.pop(key, None)
        env.update(PYTHONUNBUFFERED="1", JLAB_MCP_PYTHON=sys.executable,
                   JLAB_MCP_JOB_ID=P["job_id"], JLAB_MCP_JOB_DIR=P["job_dir"])
        env.update(P["env"])
        with open(os.path.join(P["job_dir"], "output.log"), "ab") as log:
            proc = subprocess.Popen(
                ["/bin/bash", os.path.join(P["job_dir"], "run.sh")],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, cwd=P["job_dir"], start_new_session=True,
            )
        out["pid"] = proc.pid
except Exception as exc:
    out.update(error="launch_failed", detail=f"{type(exc).__name__}: {exc}")
print("JLAB_MCP_RESULT " + json.dumps(out))
"""

# Job processes are found by the JLAB_MCP_JOB_ID they inherited rather than
# by PID or process group: that cannot hit a recycled PID, and it still
# reaches descendants that moved to their own process group.
_CANCEL_CODE = """
import json, os, signal, time
marker = ("JLAB_MCP_JOB_ID=" + P["job_id"]).encode()
me = os.getpid()

def members():
    found = []
    if os.path.isdir("/proc"):
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == me:
                continue
            try:
                with open(f"/proc/{name}/environ", "rb") as handle:
                    if marker in handle.read().split(b"\\0"):
                        found.append(int(name))
            except OSError:
                pass
    elif P.get("pid"):  # no /proc (macOS): fall back to the process group
        try:
            os.killpg(P["pid"], 0)
            found.append(-P["pid"])
        except OSError:
            pass
    return found

def send(sig):
    for pid in members():
        try:
            os.killpg(-pid, sig) if pid < 0 else os.kill(pid, sig)
        except OSError:
            pass

def wait_gone(seconds):
    deadline = time.time() + seconds
    while members() and time.time() < deadline:
        time.sleep(0.2)
    return members()

out = {"signaled": len(members()), "killed": False}
send(signal.SIGTERM)
if wait_gone(P["grace"]):
    out["killed"] = True
    send(signal.SIGKILL)
out["alive"] = wait_gone(5)
print("JLAB_MCP_RESULT " + json.dumps(out))
"""


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def job_dir(job: str) -> Path:
    """Resolve a job ID (or an absolute job directory path) to its directory."""
    job = str(job).strip()
    if _JOB_ID_RE.fullmatch(job):
        path = config.JOBS_DIR / job
    elif os.path.isabs(job):
        path = Path(job)
    else:
        raise ValueError(f"Invalid job ID: {job!r}")
    if not (path / "job.json").is_file():
        raise ValueError(f"Unknown job: {job}")
    return path


def _read_record(path: Path) -> dict:
    return json.loads((path / "job.json").read_text())


def _write_record(path: Path, record: dict) -> None:
    tmp = path / "job.json.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, path / "job.json")


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds")


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def create(
    command: str = "",
    script_path: str = "",
    args: list[str] | None = None,
    cwd: str = "",
    env: dict[str, str] | None = None,
    name: str = "",
    server: dict | None = None,
) -> dict:
    """Write a job directory (record + wrapper script) without launching it.

    Exactly one of command (shell text, run with bash) or script_path. A
    script is run by its suffix: .py with the kernel's Python (unbuffered),
    .sh/.bash with bash, anything else executed directly. Relative cwd is
    taken from the project directory, a relative script_path from cwd.
    """
    command = command or ""
    if bool(command.strip()) == bool(script_path):
        raise ValueError("Specify exactly one of command or script_path")
    args = [str(arg) for arg in (args or [])]
    if args and not script_path:
        raise ValueError(
            "args only apply to script_path; put arguments in the command text"
        )
    env = {str(k): str(v) for k, v in (env or {}).items()}
    for key in env:
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")

    workdir = Path(cwd).expanduser() if cwd else config.PROJECT_DIR
    if not workdir.is_absolute():
        workdir = config.PROJECT_DIR / workdir

    config.ensure_work_dirs()
    job_id = "job_" + uuid.uuid4().hex[:8]
    path = config.JOBS_DIR / job_id
    path.mkdir()

    script = ""
    if script_path:
        script_file = Path(script_path).expanduser()
        if not script_file.is_absolute():
            script_file = workdir / script_file
        script = str(script_file)
        suffix = script_file.suffix.lower()
        if suffix == ".py":
            argv = ['"$JLAB_MCP_PYTHON"', "-u", shlex.quote(script)]
        elif suffix in (".sh", ".bash"):
            argv = ["bash", shlex.quote(script)]
        else:
            argv = [shlex.quote(script)]
        invocation = " ".join(argv + [shlex.quote(arg) for arg in args])
        display = shlex.join([script, *args])
    else:
        # Verbatim into its own file: no quoting layer between the caller's
        # text and bash, whatever quotes or heredocs it contains.
        (path / "command.sh").write_text(command.rstrip("\n") + "\n")
        invocation = f"bash {shlex.quote(str(path / 'command.sh'))}"
        display = command.strip()

    quoted_dir = shlex.quote(str(path))
    cd_error = shlex.quote(f"[jlab-mcp] cannot cd to {workdir}")
    (path / "run.sh").write_text(f"""#!/bin/bash
# jlab-mcp job {job_id} -- generated wrapper. The job is the line after `cd`.
# TERM/INT/HUP get a handler rather than SIG_IGN (which children would
# inherit): cancel_job's SIGTERM ends the job, and this wrapper survives
# long enough to record the exit code.
trap ':' TERM INT HUP
JOB_DIR={quoted_dir}
echo "$$" > "$JOB_DIR/pid"
finish() {{
    echo "$1" > "$JOB_DIR/exit_code.tmp" && mv "$JOB_DIR/exit_code.tmp" "$JOB_DIR/exit_code"
    exit "$1"
}}
cd {shlex.quote(str(workdir))} || {{ echo {cd_error}; finish 126; }}
{invocation}
finish $?
""")

    record = {
        "job_id": job_id,
        "name": name,
        "command": display,
        "kind": "script" if script_path else "command",
        "script": script,
        "args": args,
        "cwd": str(workdir),
        "env": env,
        "created_time": time.time(),
        "started_time": None,
        "pid": None,
        "hostname": None,
        "launch_error": None,
        "server": server or {},
    }
    _write_record(path, record)
    return record


# ---------------------------------------------------------------------------
# Node access (launch / cancel only)
# ---------------------------------------------------------------------------

def _run_on_node(client, code: str, params: dict, timeout: int = 60) -> dict:
    """Run a snippet on a throwaway kernel and return its JSON result."""
    source = f"import json\nP = json.loads({json.dumps(params)!r})\n{code}"
    kernel_id = client.start_kernel()
    try:
        time.sleep(_KERNEL_START_PAUSE)
        outputs = client.execute_code(kernel_id, source, timeout)
    finally:
        try:
            client.shutdown_kernel(kernel_id)
        except Exception:
            pass
    for out in outputs:
        if out["type"] == "text":
            for line in out["content"].splitlines():
                if line.startswith(_RESULT_MARKER):
                    return json.loads(line[len(_RESULT_MARKER):])
    errors = [out for out in outputs if out["type"] == "error"]
    if errors:
        raise RuntimeError(f"{errors[0].get('ename')}: {errors[0].get('evalue')}")
    raise RuntimeError("No result from the JupyterLab host")


def launch(client, record: dict) -> dict:
    """Start a created job on the JupyterLab host. Returns the updated record
    (launch_error set, never raised, when the node refuses the job)."""
    path = config.JOBS_DIR / record["job_id"]
    params = {
        "job_id": record["job_id"],
        "job_dir": str(path),
        "cwd": record["cwd"],
        "script": record["script"],
        "env": record["env"],
        "drop_env": list(_KERNEL_ONLY_ENV),
    }
    try:
        out = _run_on_node(client, _LAUNCH_CODE, params)
    except Exception as exc:
        out = {"error": "launch_failed", "detail": str(exc)}

    record["hostname"] = out.get("hostname")
    if out.get("error") == "not_visible":
        missing = out["missing"]
        # A path that is missing here too is simply wrong; only one that
        # exists on this machine is a visibility problem.
        if "script" in missing and not os.path.exists(missing["script"]):
            record["launch_error"] = (
                f"Script not found: {missing['script']}. A relative "
                f"script_path is resolved against cwd ({record['cwd']})."
            )
        elif "cwd" in missing and not os.path.exists(missing["cwd"]):
            record["launch_error"] = (
                f"Working directory not found: {missing['cwd']}. A relative "
                f"cwd is resolved against the project directory "
                f"({config.PROJECT_DIR})."
            )
        else:
            where = out.get("hostname") or "the JupyterLab host"
            paths = ", ".join(f"{k}={v}" for k, v in missing.items())
            record["launch_error"] = (
                f"Not visible from {where}: {paths}. Node-local paths such "
                "as /tmp exist only on the machine that created them — put "
                "scripts and data under the shared directory "
                f"({config.SHARED_DIR}) or the project directory."
            )
    elif out.get("error"):
        record["launch_error"] = out.get("detail") or out["error"]
    else:
        record["pid"] = out["pid"]
        record["started_time"] = time.time()
    _write_record(path, record)
    return record


# ---------------------------------------------------------------------------
# Status (files only)
# ---------------------------------------------------------------------------

def _host_alive(record: dict) -> bool | None:
    """Is the JupyterLab server the job ran on still up? None = unknown."""
    server = record.get("server") or {}
    if server.get("mode") == "local":
        pid = record.get("pid")
        if not pid or record.get("hostname") != socket.gethostname():
            return None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True
    slurm_job_id = server.get("slurm_job_id")
    if not slurm_job_id or not shutil.which("squeue"):
        return None
    cached = _host_cache.get(slurm_job_id)
    if cached and time.time() - cached[0] < _HOST_CACHE_SECONDS:
        return cached[1]
    try:
        alive = not slurm.job_ended(slurm.get_job_state(slurm_job_id, retries=1))
    except Exception:
        alive = None  # controller hiccup: unknown, not dead
    _host_cache[slurm_job_id] = (time.time(), alive)
    return alive


def _derive_state(path: Path, record: dict) -> tuple[str, int | None, str]:
    """(state, exit_code, message) from the files in a job directory."""
    exit_code = _read_int(path / "exit_code")
    cancel_requested = (path / "cancel_requested").exists()
    if exit_code is not None:
        if exit_code == 0:
            return "completed", 0, ""
        return ("cancelled" if cancel_requested else "failed"), exit_code, ""
    if record.get("launch_error"):
        return "launch_failed", None, record["launch_error"]
    if (path / "cancelled").exists():
        return "cancelled", None, ""
    started = record.get("pid") or (path / "pid").exists()
    if not started:
        if time.time() - record["created_time"] > _LAUNCH_GRACE_SECONDS:
            return "launch_failed", None, "The launch never completed."
        return "starting", None, ""
    if _host_alive(record) is False:
        server = record.get("server") or {}
        host = (
            f"SLURM job {server['slurm_job_id']} hosting JupyterLab has ended "
            "(walltime limit or cancellation)"
            if server.get("slurm_job_id")
            else "its process is gone"
        )
        return "lost", None, (
            f"The job stopped without recording an exit code: {host}. "
            "Whatever it wrote before that is still in the log and on disk."
        )
    return "running", None, ""


def _clean(text: str) -> str:
    """Log text for reading: no ANSI codes, and progress bars redrawn with
    carriage returns collapsed to their final state."""
    lines = []
    for line in _ANSI_RE.sub("", text).split("\n"):
        line = line.rstrip("\r")
        if "\r" in line:
            line = line.rsplit("\r", 1)[1]
        lines.append(line)
    return "\n".join(lines)


def read_log(
    job: str, tail_lines: int = 100, offset: int = -1, max_chars: int = 10000
) -> dict:
    """Read a job's log: the last tail_lines lines, or — with offset >= 0 —
    forward from that byte. next_offset continues an incremental read."""
    log = job_dir(job) / "output.log"
    try:
        size = log.stat().st_size
    except OSError:
        return {"text": "", "log_size": 0, "next_offset": 0, "truncated": False}
    limit = max_chars if max_chars > 0 else _MAX_READ_BYTES
    truncated = False
    with log.open("rb") as handle:
        if offset >= 0:
            # Budget in bytes (never more characters than max_chars), so
            # next_offset is exact and the next read resumes without a gap.
            start = min(offset, size)
            handle.seek(start)
            data = handle.read(min(_MAX_READ_BYTES, limit))
            next_offset = start + len(data)
            text = _clean(data.decode(errors="replace"))
            truncated = next_offset < size
        else:
            start = max(0, size - min(_MAX_READ_BYTES, limit * 4))
            handle.seek(start)
            text = _clean(handle.read().decode(errors="replace"))
            lines = text.splitlines()
            if start > 0 and lines:
                lines = lines[1:]  # first line is probably cut mid-way
                truncated = True
            if tail_lines > 0 and len(lines) > tail_lines:
                lines = lines[-tail_lines:]
                truncated = True
            text = "\n".join(lines)
            if max_chars > 0 and len(text) > max_chars:
                text = text[-max_chars:]
                truncated = True
            next_offset = size
    return {
        "text": text,
        "log_size": size,
        "next_offset": next_offset,
        "truncated": truncated,
    }


def status(job: str, tail_lines: int = 20) -> dict:
    """Current state of a job, with the end of its log."""
    path = job_dir(job)
    record = _read_record(path)
    state, exit_code, message = _derive_state(path, record)
    # Start and finish both come from file timestamps the wrapper produced
    # (pid, exit_code), i.e. one clock. The launch time recorded here is
    # taken after the kernel round trip, by which point a short job may
    # already have finished: mixing the two gave negative durations.
    started = _mtime(path / "pid") or record.get("started_time")
    finished = None
    if state not in ACTIVE_STATES:
        finished = _mtime(path / "exit_code") or _mtime(path / "cancelled")
    result = {
        "job_id": record["job_id"],
        "name": record.get("name", ""),
        "state": state,
        "exit_code": exit_code,
        "command": record["command"],
        "cwd": record["cwd"],
        "hostname": record.get("hostname"),
        "pid": record.get("pid") or _read_int(path / "pid"),
        "created_at": _iso(record["created_time"]),
        "started_at": _iso(started),
        "finished_at": _iso(finished),
        "elapsed_seconds": max(0.0, round((finished or time.time()) - started, 1))
        if started and (finished or state in ACTIVE_STATES)
        else None,
        "log_file": str(path / "output.log"),
        "log_size": (path / "output.log").stat().st_size
        if (path / "output.log").exists()
        else 0,
    }
    if (path / "cancel_requested").exists():
        result["cancel_requested"] = True
    if message:
        result["message"] = message
    if tail_lines > 0:
        result["log_tail"] = read_log(str(path), tail_lines, max_chars=4000)["text"]
    return result


def wait(
    job: str, timeout: float = 600, progress: dict | None = None,
    tail_lines: int = 20, poll: float = 1.0,
) -> dict:
    """Block until a job leaves the starting/running states, or timeout.

    Only reads files: waiting, or abandoning the wait, never affects the
    job. progress["message"] is kept current for keepalive notifications.
    """
    path = str(job_dir(job))
    deadline = time.monotonic() + timeout
    timed_out = False
    while True:
        current = status(path, tail_lines=0)
        if current["state"] not in ACTIVE_STATES:
            break
        if progress is not None:
            last = read_log(path, 1, max_chars=200)["text"]
            elapsed = int(current["elapsed_seconds"] or 0)
            progress["message"] = (
                f"{current['job_id']} {current['state']} {elapsed}s"
                + (f": {last}" if last else "")
            )
        if time.monotonic() >= deadline:
            timed_out = True
            break
        time.sleep(poll)
    result = status(path, tail_lines)
    result["timed_out"] = timed_out
    return result


def cancel(client, job: str, grace: int = 10) -> dict:
    """SIGTERM a job's processes, SIGKILL whatever is left after grace
    seconds. A finished or lost job is returned unchanged."""
    path = job_dir(job)
    record = _read_record(path)
    if _derive_state(path, record)[0] not in ACTIVE_STATES:
        return status(str(path))
    (path / "cancel_requested").write_text(_iso(time.time()) + "\n")
    grace = max(0, min(int(grace), 300))
    out = _run_on_node(
        client, _CANCEL_CODE,
        {"job_id": record["job_id"], "pid": record.get("pid"), "grace": grace},
        timeout=grace + 60,
    )
    if not out.get("alive"):
        (path / "cancelled").write_text(_iso(time.time()) + "\n")
    result = status(str(path))
    result.update(signaled_processes=out.get("signaled", 0),
                  force_killed=out.get("killed", False))
    if out.get("alive"):
        result["message"] = (
            f"{len(out['alive'])} process(es) survived SIGKILL: {out['alive']}"
        )
    return result


def list_jobs(limit: int = 20, state: str = "") -> list[dict]:
    """Most recent jobs first, optionally only those in one state."""
    if not config.JOBS_DIR.is_dir():
        return []
    records = []
    for entry in config.JOBS_DIR.iterdir():
        if _JOB_ID_RE.fullmatch(entry.name) and (entry / "job.json").is_file():
            try:
                records.append(_read_record(entry))
            except (OSError, ValueError):
                continue
    records.sort(key=lambda record: record["created_time"], reverse=True)
    jobs = []
    for record in records:
        if len(jobs) >= max(1, limit):
            break
        summary = status(record["job_id"], tail_lines=0)
        if state and summary["state"] != state:
            continue
        jobs.append({
            key: summary[key]
            for key in ("job_id", "name", "state", "exit_code", "command",
                        "created_at", "elapsed_seconds", "log_size")
        })
    return jobs


def notify_command(job_id: str) -> str:
    """Shell command that blocks until the job ends and prints its result —
    meant for a client's background shell, which reports when it exits."""
    return (
        f"cd {shlex.quote(str(config.PROJECT_DIR))} && "
        f"{shlex.quote(sys.executable)} -m jlab_mcp job wait "
        f"{shlex.quote(str(config.JOBS_DIR / job_id))}"
    )

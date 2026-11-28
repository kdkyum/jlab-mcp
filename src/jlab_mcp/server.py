import asyncio
import base64
import functools
import inspect
import json
import logging
import re
import shlex
import shutil
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import MCPError
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from jlab_mcp import autostart, config, jobs, slurm
from jlab_mcp.image_utils import resize_image_if_needed
from jlab_mcp.jupyter_client import JupyterLabClient
from jlab_mcp.notebook import NotebookManager, SourceConflict
from jlab_mcp.output import render_outputs
from jlab_mcp.runs import RunManager, request_fingerprint, server_key

logger = logging.getLogger("jlab-mcp")

_INSTRUCTIONS = """\
jlab-mcp runs Python and shell work on a JupyterLab server: a SLURM compute \
node, or this machine in local mode.

Choose the tool by how long the work has to live:
- execute_scratch: a one-off check on a throwaway kernel. Nothing survives \
the call: the kernel and every process it started are killed when it returns.
- Notebook sessions (start_new_notebook, execute_code, run_cells): stateful \
work recorded in an .ipynb. start_run runs cells in the background.
- start_job: a shell command or a script file (path + args + cwd) that must \
outlive kernels, e.g. training or batch analysis. It returns a job_id at \
once; get_job_status and get_job_output read its log, cancel_job stops it. \
Use this instead of setsid/nohup plus a hand-written log-polling loop.

Learning that background work finished: start_job and start_run return a \
notify_command. Run it in a background shell: it exits when the work ends \
and prints the result, so the client is notified without polling. \
wait_for_job and wait_for_run do the same as blocking tool calls.

Files: the MCP server and JupyterLab may be on different machines, and /tmp \
is node-local. Use the shared_dir reported by wait_for_server and ping \
(exported to kernels and jobs as $JLAB_MCP_SHARED_DIR), or the project \
directory, for anything both sides must see.

Walltime: in SLURM mode the server dies at its walltime limit, taking all \
kernel state and running jobs with it. Tool results carry a walltime_warning \
once little time is left, and ping always reports the remaining time. \
start_server(auto_restart=true) resubmits a server that ran into the limit.
"""

mcp = MCPServer("jlab-mcp", instructions=_INSTRUCTIONS)

# Failures a tool raises on purpose: the message alone is the explanation.
_EXPECTED_ERRORS = (ValueError, RuntimeError, IndexError, OSError)


def _tool(**options):
    """Register an MCP tool whose failures reach the client with their text.

    The SDK (>= 2.1) forwards only the message of a ToolError; any other
    exception arrives as a bare "Error executing tool <name>". This server's
    errors are instructions to the agent ("No JupyterLab server running.
    Call start_server...", "SLURM job ... reached its walltime limit"), so
    every failure is re-raised as a ToolError carrying its message.

    Returns the original function: module-level names stay plain callables
    that raise their own exception types (tests call them directly).
    """
    def register(fn):
        def explain(exc: Exception) -> ToolError:
            text = str(exc)
            if not text or not isinstance(exc, _EXPECTED_ERRORS):
                text = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
            return ToolError(text)

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                try:
                    return await fn(*args, **kwargs)
                except (ToolError, MCPError):
                    raise
                except Exception as exc:
                    raise explain(exc) from exc
        else:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except (ToolError, MCPError):
                    raise
                except Exception as exc:
                    raise explain(exc) from exc

        mcp.tool(**options)(wrapper)
        return fn

    return register

_STATUS_FILE = config.STATUS_FILE


# ---------------------------------------------------------------------------
# Shared JupyterLab server (managed externally via `jlab-mcp start`)
# ---------------------------------------------------------------------------

@dataclass
class JupyterServer:
    """A JupyterLab instance running on a SLURM compute node or local subprocess."""
    job_id: str
    client: JupyterLabClient
    hostname: str


@dataclass
class Session:
    session_id: str
    kernel_id: str
    jupyter_client: JupyterLabClient
    notebook_path: Path
    notebook_manager: NotebookManager


# Global state
sessions: dict[str, Session] = {}
_server: JupyterServer | None = None
_server_lock = threading.Lock()
_sessions_lock = threading.Lock()
_notebook_start_lock = threading.RLock()
_runs_lock = threading.Lock()
_runs: RunManager | None = None
# When a tool last needed the server — the walltime watchdog only resubmits
# on its own for a session that is actually being used.
_last_activity = time.time()
# job_id -> (checked_at, walltime end epoch or None), for servers started by
# a CLI that did not record JOB_END in the status file.
_job_end_cache: dict[str, tuple[float, float | None]] = {}
# (job_id, when the walltime warning was last attached to a tool result)
_last_walltime_notice: tuple[str, float] = ("", 0.0)


def _run_manager() -> RunManager:
    global _runs
    with _runs_lock:
        if _runs is None:
            _runs = RunManager(config.STATUS_DIR / "runs")
        return _runs


def _read_status_file() -> dict:
    """Read the server-status file written by `jlab-mcp start`."""
    if not _STATUS_FILE.exists():
        return {}
    info = {}
    for line in _STATUS_FILE.read_text().strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k] = v
    return info


def _connect_to_server() -> JupyterServer:
    """Connect to JupyterLab using connection info from the status file."""
    info = _read_status_file()
    state = info.get("STATE")

    if not info or state is None:
        raise RuntimeError(
            "No JupyterLab server running. Call the start_server tool to "
            "launch one, then wait_for_server until it is ready."
        )
    if state != "ready":
        raise RuntimeError(
            f"JupyterLab not ready (state={state}). "
            "Call wait_for_server to monitor startup."
        )

    hostname = info["HOSTNAME"]
    port = int(info["PORT"])
    token = info["TOKEN"]
    job_id = info.get("JOB_ID", "")

    client = JupyterLabClient(hostname, port, token)
    if not client.health_check():
        raise RuntimeError(_describe_unreachable(info)["message"])

    return JupyterServer(job_id=job_id, client=client, hostname=hostname)


def _describe_unreachable(info: dict) -> dict:
    """Why a server whose status says 'ready' does not answer.

    A SLURM job that left the queue is the usual cause (walltime), and the
    one case where waiting cannot help — say so explicitly instead of a
    bare "not responding", and resubmit if the project enabled auto-restart.
    Returns {status, message, ...}.
    """
    result = {
        "status": "unreachable",
        "message": "JupyterLab not responding. Call start_server to restart it.",
    }
    job_id = info.get("JOB_ID", "")
    if not job_id or info.get("MODE", "slurm") != "slurm":
        return result
    try:
        job_state = slurm.get_job_state(job_id)
    except Exception:
        return result  # squeue unavailable — genuinely unknown
    if not slurm.job_ended(job_state):
        result["job_state"] = job_state
        return result

    timed_out = job_state.startswith("TIMEOUT") or autostart.walltime_expired(info)
    if timed_out:
        why = "it reached its walltime limit"
    elif job_state:
        why = f"it ended early ({job_state})"
    elif autostart.job_end_time(info) is not None:
        why = "it ended before its walltime limit (cancelled or failed)"
    else:
        why = "it likely hit its walltime limit"
    message = (
        f"SLURM job {job_id} is no longer in the queue — {why}. JupyterLab, "
        "all kernel state, and any start_job jobs running on it are gone "
        "(saved notebooks, job logs and files on disk survive). "
    )
    restarted = False
    try:
        restarted = autostart.maybe_auto_restart(info)
    except Exception as exc:
        logger.warning("Auto-restart failed: %s", exc)
    if restarted:
        message += (
            "auto_restart is on: a replacement server was submitted with "
            "the saved options. Call wait_for_server."
        )
    else:
        message += "Call start_server to launch a new server."
    return {"status": "job_ended", "message": message, "auto_restarted": restarted}


def _get_or_start_server() -> JupyterServer:
    """Get the shared JupyterLab server, connecting on first call.

    Reads connection info from the status file written by `jlab-mcp start`.
    If the server stops responding, clears cached state and reconnects.

    Network I/O happens outside _server_lock so a slow health check can't
    stall every other tool call.
    """
    global _server, _last_activity
    _last_activity = time.time()
    with _server_lock:
        srv = _server

    if srv is not None:
        # One failed GET is not server death (transient blips happen exactly
        # when long executions are in flight) — require repeated failures.
        for attempt in range(3):
            if srv.client.health_check():
                return srv
            if attempt < 2:
                time.sleep(1)
        logger.warning("JupyterLab server not responding, reconnecting...")
        with _server_lock:
            if _server is srv:
                _server = None
        # Preserve session identities and WebSockets across transient outages.
        # Kernel death requires affirmative evidence, not a failed health check.

    new_server = _connect_to_server()
    with _server_lock:
        if _server is None:
            _server = new_server
        else:
            new_server = _server  # another thread reconnected first
    logger.info(f"Connected to JupyterLab on {new_server.hostname}")
    return new_server


# ---------------------------------------------------------------------------
# Cleanup (kernels only — SLURM job is managed by user)
# ---------------------------------------------------------------------------

def _cleanup_kernels():
    """Shutdown all kernels. Does NOT cancel the SLURM job."""
    with _sessions_lock:
        for session in list(sessions.values()):
            try:
                session.jupyter_client.shutdown_kernel(session.kernel_id)
            except Exception:
                pass
        sessions.clear()
    logger.info("All sessions cleaned up")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_notebook_path(notebook_path: str) -> Path:
    """Validate that notebook_path is within NOTEBOOK_DIR to prevent traversal."""
    nb_path = Path(notebook_path).expanduser()
    if not nb_path.is_absolute():
        nb_path = config.NOTEBOOK_DIR / nb_path
    nb_path = nb_path.resolve()
    notebook_dir = config.NOTEBOOK_DIR.resolve()
    if not nb_path.is_relative_to(notebook_dir):
        raise ValueError(
            f"Notebook path must be within {notebook_dir}, "
            f"got: {notebook_path}"
        )
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    return nb_path


def _resolve_new_notebook_target(
    experiment_name: str, notebook_path: str
) -> tuple[str, Path]:
    """Resolve where start_new_notebook should create its file.

    notebook_path may be empty (default NOTEBOOK_DIR), a directory, or a
    full .ipynb path (its stem then overrides experiment_name). The target
    must stay within NOTEBOOK_DIR (same traversal rule as opening).

    Returns (name, directory) for NotebookManager.create_notebook.
    """
    if not notebook_path:
        return experiment_name, config.NOTEBOOK_DIR
    target = Path(notebook_path)
    if not target.is_absolute():
        target = config.NOTEBOOK_DIR / target
    target = target.resolve()
    if target.suffix == ".ipynb":
        name, directory = target.stem, target.parent
    else:
        name, directory = experiment_name, target
    notebook_dir = config.NOTEBOOK_DIR.resolve()
    if not directory.is_relative_to(notebook_dir):
        raise ValueError(
            f"Notebook path must be within {notebook_dir}, "
            f"got: {notebook_path}"
        )
    return name, directory


def _format_outputs(outputs: list[dict]) -> list:
    """Format kernel outputs into a list of content blocks.

    Returns a list of text strings and Image objects.  The MCP SDK converts
    each element into a separate MCP content block (TextContent or
    ImageContent), so this must always return a list — not a bare string.
    """
    parts: list = []
    for out in outputs:
        if out["type"] == "text":
            parts.append(out["content"])
        elif out["type"] == "image":
            image_bytes = base64.b64decode(out["content"])
            resized = resize_image_if_needed(image_bytes)
            parts.append(Image(data=resized, format="png"))
        elif out["type"] == "error":
            tb = "\n".join(out.get("traceback", []))
            # Strip ANSI escape codes from IPython tracebacks
            tb = re.sub(r"\x1b\[[0-9;]*m", "", tb)
            parts.append(
                f"Error: {out.get('ename', 'Error')}: "
                f"{out.get('evalue', '')}\n{tb}"
            )
    if not parts:
        return ["(no output)"]
    return parts


def _start_kernel(server: JupyterServer) -> str:
    """Start a new kernel on the shared JupyterLab server."""
    kernel_id = server.client.start_kernel()
    time.sleep(2)
    logger.info(f"Kernel {kernel_id} started on {server.hostname}")
    return kernel_id


def _shutdown_kernel_in_background(client: JupyterLabClient, kernel_id: str) -> None:
    """Shut down a throwaway kernel without blocking the event loop."""
    def _shutdown():
        try:
            client.shutdown_kernel(kernel_id)
        except Exception:
            pass

    threading.Thread(target=_shutdown, daemon=True).start()


def _register_session(
    kernel_id: str,
    client: JupyterLabClient,
    nb_path: Path,
    nb_manager: NotebookManager,
) -> Session:
    """Create a Session, register it in the global store, and return it."""
    session_id = str(uuid.uuid4())[:8]
    session = Session(
        session_id=session_id,
        kernel_id=kernel_id,
        jupyter_client=client,
        notebook_path=nb_path,
        notebook_manager=nb_manager,
    )
    with _sessions_lock:
        sessions[session_id] = session
    _run_manager().store.save_session(session)
    return session


def _get_session(session_id: str) -> Session:
    """Look up a session by ID or raise ValueError."""
    with _sessions_lock:
        session = sessions.get(session_id)
    if session is not None:
        return session
    saved = next((s for s in _run_manager().store.sessions()
                  if s["session_id"] == session_id), None)
    if saved is None:
        raise ValueError(f"Unknown session: {session_id}")
    server = _get_or_start_server()
    if saved["server_key"] != server_key(server.client):
        raise ValueError("Session belongs to a previous JupyterLab server")
    live = {kernel["id"] for kernel in server.client.list_kernels()}
    if saved["kernel_id"] not in live:
        raise ValueError(f"Kernel for session {session_id} no longer exists")
    session = Session(session_id, saved["kernel_id"], server.client,
                      _validate_notebook_path(saved["notebook_path"]), NotebookManager())
    with _sessions_lock:
        return sessions.setdefault(session_id, session)


def _document(session_id: str = "", notebook_path: str = "") -> tuple[Path, NotebookManager]:
    if bool(session_id) == bool(notebook_path):
        raise ValueError("Specify exactly one of session_id or notebook_path")
    if notebook_path:
        return _validate_notebook_path(notebook_path), NotebookManager()
    # Editing a known session never needs a kernel health check or startup.
    with _sessions_lock:
        session = sessions.get(session_id)
    if session is not None:
        return session.notebook_path, session.notebook_manager
    saved = next((s for s in _run_manager().store.sessions() if s["session_id"] == session_id), None)
    if saved is None:
        raise ValueError(f"Unknown session: {session_id}")
    return _validate_notebook_path(saved["notebook_path"]), NotebookManager()


def _selector(cell_index: int | None, cell_id: str) -> int | str:
    if cell_id and cell_index is not None:
        raise ValueError("Specify cell_id or cell_index, not both")
    if cell_id:
        return cell_id
    if cell_index is None:
        raise ValueError("Specify cell_id or cell_index")
    return cell_index


async def _run_with_progress(
    ctx: Context,
    fn,
    *args,
    progress: int = 0,
    total: int = 0,
    message=None,
):
    """Run a blocking function in a thread, sending MCP progress every 15s.

    This keeps the stdio pipe active so Claude Code doesn't consider
    the MCP server dead during long-running kernel executions.

    On cancellation (user presses ESC), the background thread is NOT
    automatically stopped -- callers must handle CancelledError and
    clean up (e.g. close WebSocket, interrupt kernel).

    The *progress* and *total* parameters are forwarded to
    ``ctx.report_progress`` so callers can report cell-level progress
    instead of elapsed seconds. *message* is an optional callable returning
    the text to send with each notification (what is being waited for).
    """
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    start = time.time()
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=15)
            if done:
                break
            report = int(time.time() - start) if total == 0 else progress
            text = message() if message else None
            if text:
                await ctx.report_progress(progress=report, total=total, message=text)
            else:
                await ctx.report_progress(progress=report, total=total)
        return task.result()
    except asyncio.CancelledError:
        task.cancel()
        raise


def _interrupt_and_close_ws(client: JupyterLabClient, kernel_id: str) -> None:
    """Interrupt a kernel and abort its in-flight execution.

    Used on cancellation: closes the cached WebSocket (unblocking any
    background thread stuck on ws.recv()) and marks the execution
    cancelled so the client does not reconnect and re-send the code.
    """
    client.cancel_execution(kernel_id)
    try:
        client.interrupt_kernel(kernel_id)
    except Exception:
        pass


async def _execute_with_cancellation(
    ctx: Context,
    client: JupyterLabClient,
    kernel_id: str,
    code: str,
    *,
    timeout: int | None = None,
    progress: int = 0,
    total: int = 0,
) -> dict:
    """Execute code on a kernel, handling cancellation cleanly.

    Returns the client's {"outputs": [...], "execution_count": ...} dict.
    Wraps _run_with_progress and, on CancelledError, interrupts the
    kernel and closes the WebSocket so the background thread unblocks.
    """
    try:
        return await _run_with_progress(
            ctx, client.execute, kernel_id, code, timeout,
            progress=progress, total=total,
        )
    except asyncio.CancelledError:
        _interrupt_and_close_ws(client, kernel_id)
        raise


def _slurm_walltime_info(info: dict) -> dict | None:
    """slurm.walltime_info for the job in a status-file dict, or None when
    not applicable (local mode, no job, squeue unavailable)."""
    job_id = info.get("JOB_ID", "")
    if not job_id or info.get("MODE", "slurm") != "slurm":
        return None
    if not shutil.which("squeue"):
        return None
    return slurm.walltime_info(job_id)


def _job_end(info: dict) -> float | None:
    """Epoch at which the server's SLURM job hits its walltime limit.

    Normally read straight from the status file. A status file without it
    costs one squeue call per job (a failed lookup is retried after 5 min).
    """
    end = autostart.job_end_time(info)
    if end is not None:
        return end
    job_id = info.get("JOB_ID", "")
    cached = _job_end_cache.get(job_id)
    if cached and (cached[1] is not None or time.time() - cached[0] < 300):
        return cached[1]
    walltime = _slurm_walltime_info(info)
    if walltime and "remaining_seconds" in walltime:
        end = time.time() + walltime["remaining_seconds"]
    _job_end_cache[job_id] = (time.time(), end)
    return end


def _walltime_notice(throttle: bool = False) -> str | None:
    """Warning text once the server's remaining walltime is short, else None.

    Cheap enough to check on every execution result, so an agent learns
    the server is about to disappear without having to ask (ping). With
    throttle, the text is not repeated on every call: at most every 10
    minutes, and every 2 minutes in the last 10.
    """
    global _last_walltime_notice
    try:
        info = _read_status_file()
        job_id = info.get("JOB_ID", "")
        if (
            info.get("STATE") != "ready"
            or info.get("MODE", "slurm") != "slurm"
            or not job_id
        ):
            return None
        end = _job_end(info)
        if end is None:
            return None
        now = time.time()
        remaining = end - now
        if remaining >= config.WALLTIME_WARN_SECONDS:
            return None
        if throttle:
            last_job, last_time = _last_walltime_notice
            interval = 600 if remaining > 600 else 120
            if last_job == job_id and now - last_time < interval:
                return None
            _last_walltime_notice = (job_id, now)
        if remaining <= 0:
            # Past the limit: results that need no server (job status, run
            # history) still come back, and should not promise time left.
            return (
                f"SLURM job {job_id} has reached its walltime limit. "
                "JupyterLab, kernel state and running start_job jobs are "
                "gone or about to be. Call ping for the current state."
            )
        return slurm.walltime_warning(job_id, slurm.format_duration(remaining))
    except Exception:
        return None  # a warning must never break the tool it rides on


def _with_walltime(result):
    """Attach the walltime warning (if one is due) to a tool result."""
    notice = _walltime_notice(throttle=True)
    if notice:
        if isinstance(result, dict):
            result["walltime_warning"] = notice
        elif isinstance(result, list):
            result.append(f"[walltime warning] {notice}")
    return result


def _auto_restart_tick(now: float | None = None) -> bool:
    """One watchdog pass: resubmit the server if it just ran into its
    walltime limit, auto-restart is on, and the session is in use.

    An idle session is left alone — its restart happens on the next tool
    call instead (_describe_unreachable), so a forgotten session cannot
    keep consuming allocations. Returns True if a start is in flight.
    """
    if not autostart.read_auto_restart():
        return False
    info = _read_status_file()
    job_id = info.get("JOB_ID", "")
    if (
        info.get("STATE") != "ready"
        or info.get("MODE", "slurm") != "slurm"
        or not job_id
    ):
        return False
    now = now or time.time()
    if not autostart.walltime_expired(info, now):
        return False
    if now - _last_activity > config.AUTO_RESTART_IDLE_SECONDS:
        return False
    try:
        if not slurm.job_ended(slurm.get_job_state(job_id)):
            return False
    except Exception:
        return False
    return autostart.maybe_auto_restart(info)


def start_walltime_watchdog(interval: float = 60) -> threading.Thread:
    """Run _auto_restart_tick periodically for the life of the MCP server."""
    def loop():
        while True:
            time.sleep(interval)
            try:
                _auto_restart_tick()
            except Exception:
                logger.exception("Walltime watchdog pass failed")

    thread = threading.Thread(target=loop, name="walltime-watchdog", daemon=True)
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@_tool()
def start_server(
    mode: str = "",
    time_limit: str = "",
    partition: str = "",
    gres: str = "",
    cpus: int = 0,
    mem_mb: int = 0,
    auto_restart: bool | None = None,
) -> dict:
    """Start the JupyterLab server in the background (SLURM job or local process).

    Call this yourself whenever no server is running (ping returns
    "no_server", or a tool errors with "No JupyterLab server running") —
    do NOT tell the user to run `jlab-mcp start` manually.

    First use in a project: if no run mode has been chosen yet, this
    returns status="mode_required". Ask the user where JupyterLab should
    run — "slurm" (submits a job to a SLURM compute node; GPUs, may wait
    in the queue) or "local" (subprocess on this machine). If they pick
    "slurm", ALSO ask in the same question set how long the job should
    run (walltime) and what resources it needs (partition, GPUs, CPUs,
    memory), presenting the returned slurm_defaults as the recommended
    option. Then call again with mode and their answers. All choices are
    saved for this project and reused on later starts without re-asking;
    passing any of them explicitly updates the saved value.

    If the project has no Python environment yet (e.g. only .mcp.json),
    the launcher bootstraps it automatically (uv init + uv add
    jupyterlab) before starting — the first start can take a few minutes.

    After status="starting", immediately call wait_for_server to monitor
    startup and notify the user when the server is ready.

    A SLURM server dies at its walltime limit, with all kernel state and
    running jobs. auto_restart=true makes a server that ran into that limit
    come back by itself with the saved options: at once while this session
    is in use, otherwise on the next tool call that needs it. State in
    memory is still lost — only the wait for a new job is saved. Offer it
    to the user for long unattended work; it is off unless chosen.

    Args:
        mode: "slurm" or "local". Optional once a mode is saved.
        time_limit: SLURM walltime, e.g. "4:00:00" or "1-00:00:00".
        partition: SLURM partition, e.g. "gpu1".
        gres: SLURM GPU spec, e.g. "gpu:a100:1".
        cpus: CPUs per task, e.g. 18.
        mem_mb: Memory in MB, e.g. 125000.
        auto_restart: Resubmit after a walltime expiry (SLURM only). Saved
            for the project; omit to keep the current choice.

    Returns:
        Dict with status: "already_running" | "mode_required" | "starting".
    """
    if auto_restart is not None:
        autostart.save_auto_restart(auto_restart)

    state, info = autostart.read_status()
    if state == "ready":
        hostname = info.get("HOSTNAME", "")
        port = info.get("PORT", "")
        token = info.get("TOKEN", "")
        if hostname and port and token:
            client = JupyterLabClient(hostname, int(port), token)
            if client.health_check():
                result = {
                    "status": "already_running",
                    "mode": info.get("MODE", "slurm"),
                    "hostname": hostname,
                    "url": f"http://{hostname}:{port}",
                    "shared_dir": autostart.shared_dir_info(info),
                }
                walltime = _slurm_walltime_info(info)
                if walltime:
                    result["walltime"] = walltime
                if result["mode"] == "slurm":
                    result["auto_restart"] = autostart.read_auto_restart()
                return result
        # ready-but-unreachable: fall through, `jlab-mcp start` recovers it

    # Explicit args override and update the project's saved SLURM options
    requested = autostart.validate_slurm_options({
        "time": time_limit,
        "partition": partition,
        "gres": gres,
        "cpus": cpus,
        "mem_mb": mem_mb,
    })
    slurm_opts = {**autostart.read_slurm_options(), **requested}

    resolved = autostart.resolve_mode(mode or None)
    if resolved is None:
        partitions = autostart.survey_slurm_partitions()
        result = {
            "status": "mode_required",
            "message": (
                "No run mode configured for this project. Ask the user "
                "where JupyterLab should run:\n"
                "- 'slurm': submit a job to a SLURM compute node "
                "(GPUs available; may wait in the queue)\n"
                "- 'local': run as a subprocess on this machine\n"
                "If they pick 'slurm', also ask (in the same question set) "
                "for the job walltime and resources. Use slurm_partitions — "
                "a live sinfo survey of THIS cluster — to propose concrete "
                "options (partition, GPU type from gres, CPUs/memory per "
                "node, walltime within max_time), with slurm_defaults as "
                "the recommended pick. Then call start_server again with "
                "mode and the chosen time_limit/partition/gres/cpus/mem_mb."
            ),
            "slurm_defaults": {
                "time_limit": slurm_opts.get("time", config.SLURM_TIME),
                "partition": slurm_opts.get("partition", config.SLURM_PARTITION),
                "gres": slurm_opts.get("gres", config.SLURM_GRES),
                "cpus": int(slurm_opts.get("cpus", config.SLURM_CPUS)),
                "mem_mb": int(slurm_opts.get("mem_mb", config.SLURM_MEM)),
            },
        }
        if partitions:
            result["slurm_partitions"] = partitions
        else:
            result["message"] += (
                "\n(No sinfo survey available — investigate the cluster "
                "yourself, e.g. `sinfo`, before proposing resources, or "
                "fall back to slurm_defaults.)"
            )
        return result

    if requested:
        autostart.save_slurm_options(slurm_opts)

    if autostart.start_in_flight():
        result = {
            "status": "starting",
            "mode": resolved,
            "log_file": str(autostart.START_LOG),
            "message": (
                "A start is already in progress. Call wait_for_server "
                "to monitor it."
            ),
        }
        if requested:
            result["message"] += (
                " Note: the new SLURM settings were saved but do not "
                "apply to the attempt already in flight."
            )
        return result

    autostart.spawn_start(resolved, slurm_opts if resolved == "slurm" else None)
    return {
        "status": "starting",
        "mode": resolved,
        "log_file": str(autostart.START_LOG),
        **({"auto_restart": autostart.read_auto_restart()}
           if resolved == "slurm" else {}),
        "message": (
            "JupyterLab is starting in the background"
            + (
                " (SLURM job submitted or resumed; it may wait in the queue)"
                if resolved == "slurm"
                else ""
            )
            + ". Call wait_for_server now to monitor it and notify the "
            "user once it is ready."
        ),
    }


@_tool()
async def wait_for_server(timeout: int = 600, *, ctx: Context) -> dict:
    """Wait until the JupyterLab server is ready, with progress keepalives.

    Call right after start_server. Blocks (reporting progress every 15s)
    through environment bootstrap, SLURM queue wait, and JupyterLab
    startup. If the CLI's queue wait lapses while the job is still
    queued, the wait is resumed automatically.

    When it returns status="ready", tell the user the server is up
    (hostname/url) and continue with the pending work. The result names
    shared_dir: the directory both this machine and the JupyterLab host
    can see ($JLAB_MCP_SHARED_DIR in kernels and jobs). Keep scripts and
    results that both sides need there, not in /tmp, which is node-local.

    On "timeout" with a still-queued SLURM job, the result's queue field
    gives the pending reason and, once the scheduler has planned the job,
    its estimated start time. Pass those on to the user and call
    wait_for_server again to keep waiting — the job stays queued either way.

    Args:
        timeout: Max seconds to wait (default 600, capped at 3600).

    Returns:
        Dict with status: "ready" | "error" | "timeout" (+ details).
    """
    global _last_activity
    _last_activity = time.time()
    timeout = max(10, min(int(timeout), 3600))
    progress: dict = {}
    return await _run_with_progress(
        ctx, autostart.poll_until_ready, float(timeout), progress,
        message=lambda: progress.get("message"),
    )


def _notebook_response(session: Session, server: JupyterServer, reused: bool,
                       include_cells: str, kernel_status: str = "idle") -> dict:
    result = {
        "session_id": session.session_id, "notebook_path": str(session.notebook_path),
        "kernel_id": session.kernel_id, "kernel_status": kernel_status,
        "kernel_reused": reused, "kernel_created": not reused,
        "job_id": server.job_id, "hostname": server.hostname,
        "cell_count": session.notebook_manager.get_cell_count(session.notebook_path),
    }
    if include_cells == "summary":
        result["cells"] = session.notebook_manager.list_cells(session.notebook_path)
    elif include_cells == "source":
        result["cells"] = session.notebook_manager.snapshot_cells(session.notebook_path)
    return result


@_tool()
def create_notebook(experiment_name: str, notebook_path: str = "") -> dict:
    """Create an empty notebook without connecting to JupyterLab or starting a kernel.

    notebook_path is an optional directory or .ipynb path under NOTEBOOK_DIR.
    Existing files are preserved by adding a numeric suffix to the new name.
    """
    name, directory = _resolve_new_notebook_target(experiment_name, notebook_path)
    path = NotebookManager().create_notebook(name, directory)
    return {"notebook_path": str(path), "cell_count": 0, "kernel_created": False}


@_tool()
def open_notebook(notebook_path: str, include_cells: str = "none") -> dict:
    """Open a document for editing without a kernel. Use its path in editing tools.

    include_cells: none (default), summary, or source.
    """
    if include_cells not in ("none", "summary", "source"):
        raise ValueError("include_cells must be none, summary, or source")
    path = _validate_notebook_path(notebook_path)
    manager = NotebookManager()
    result = {"notebook_path": str(path), "cell_count": manager.get_cell_count(path),
              "kernel_created": False}
    if include_cells != "none":
        result["cells"] = manager.list_cells(path) if include_cells == "summary" else manager.snapshot_cells(path)
    return result


@_tool()
def start_new_notebook(experiment_name: str, notebook_path: str = "") -> dict:
    """Create a notebook and start its kernel, preserving every existing kernel.

    notebook_path optionally selects a directory or .ipynb path under NOTEBOOK_DIR.
    Use create_notebook for editing without a kernel. Shutdown is explicit.
    """
    with _notebook_start_lock:
        document = create_notebook(experiment_name, notebook_path)
        return start_notebook(document["notebook_path"])


@_tool()
def start_notebook(notebook_path: str, include_cells: str = "none") -> dict:
    """Attach to an existing notebook, reporting kernel_reused or kernel_created.

    Returns compact session metadata by default. include_cells accepts none,
    summary, or source. Recovered sessions reuse their kernels after an MCP
    restart. If kernel liveness cannot be checked, no new kernel is started.
    """
    if include_cells not in ("none", "summary", "source"):
        raise ValueError("include_cells must be none, summary, or source")
    with _notebook_start_lock:
        path = _validate_notebook_path(notebook_path)
        manager = NotebookManager()
        manager.get_notebook(path)
        server = _get_or_start_server()
        identity = server_key(server.client)
        live = {kernel["id"]: kernel for kernel in server.client.list_kernels()}
        with _sessions_lock:
            candidates = [session for session in sessions.values()
                          if session.notebook_path.resolve() == path
                          and server_key(session.jupyter_client) == identity]
        saved = [item for item in _run_manager().store.sessions()
                 if Path(item["notebook_path"]).resolve() == path and item["server_key"] == identity]
        for item in saved:
            if all(session.session_id != item["session_id"] for session in candidates):
                candidates.append(Session(item["session_id"], item["kernel_id"], server.client, path, manager))
        for session in candidates:
            if session.kernel_id in live:
                with _sessions_lock:
                    sessions[session.session_id] = session
                return _notebook_response(session, server, True, include_cells,
                                          live[session.kernel_id].get("execution_state", "unknown"))
            with _sessions_lock:
                sessions.pop(session.session_id, None)
            _run_manager().store.delete_session(session.session_id)
        kernel_id = _start_kernel(server)
        try:
            session = _register_session(kernel_id, server.client, path, manager)
        except Exception:
            server.client.shutdown_kernel(kernel_id)
            raise
        return _notebook_response(session, server, False, include_cells,
                                  server.client._kernel_exec_state(kernel_id) or "gone")


@_tool()
def get_cell(
    session_id: str = "", cell_index: int | None = None, cell_id: str = "",
    notebook_path: str = "", include_source: bool = True, include_history: bool = False,
) -> dict:
    """Read one cell by stable ID or index, including source hash and provenance.

    Provide session_id or notebook_path. Reading a path does not start a kernel.
    include_history returns references to prior runs and any preserved outputs.
    """
    path, manager = _document(session_id, notebook_path)
    result = manager.get_cell(path, _selector(cell_index, cell_id))
    if not include_source:
        result.pop("source")
    if not include_history:
        result["provenance"].pop("history", None)
    return {"notebook_path": str(path), **result}


@_tool()
def list_cells(session_id: str = "", notebook_path: str = "") -> dict:
    """List all cells with stable cell_id, index, source_hash, and output counts.

    Provide session_id or notebook_path. No kernel is needed for document access.
    """
    path, manager = _document(session_id, notebook_path)
    return {"notebook_path": str(path), "cells": manager.list_cells(path)}


@_tool()
def add_code_cell(session_id: str = "", code: str = "", cell_index: int = -1,
                  notebook_path: str = "") -> dict:
    """Insert source without executing or starting a kernel. -1 appends.

    Provide session_id or notebook_path. Returns the inserted cell's stable ID.
    """
    path, manager = _document(session_id, notebook_path)
    with manager._lock(path):
        index = manager.add_code_cell(path, code, index=cell_index)
        return {"notebook_path": str(path), "executed": False,
                **manager.get_cell(path, index)}


@_tool()
def edit_cell(
    session_id: str = "", cell_index: int | None = None, code: str | None = None,
    cell_id: str = "", notebook_path: str = "", expected_source_hash: str = "",
    preserve_history: bool = False,
) -> str | dict:
    """Edit code without execution. Identical source preserves outputs.

    Changed source clears current outputs. expected_source_hash returns a conflict
    with current source if the cell changed. preserve_history keeps old outputs
    in cell metadata, available with get_cell(include_history=true).
    Provide session_id or notebook_path, and cell_index or cell_id.
    """
    if code is None:
        raise ValueError("code is required; pass an empty string to clear the source")
    path, manager = _document(session_id, notebook_path)
    try:
        index = manager.edit_cell(path, _selector(cell_index, cell_id), code,
                                  expected_source_hash=expected_source_hash,
                                  preserve_history=preserve_history)
    except SourceConflict as exc:
        return exc.current
    return f"Cell {index} updated (not executed)"


@_tool()
def batch_edit(notebook_path: str, operations: list[dict]) -> dict:
    """Apply validated document edits in one save, without a kernel.

    Each operation has op: insert, edit, delete, or move. insert takes source,
    optional cell_type (code or markdown), and index (-1 appends). Other operations
    take cell_id or index and optional expected_source_hash. edit takes source
    and optional preserve_history. move takes to_index in the resulting notebook.
    Indices refer to the document after earlier operations in the batch.
    A source conflict or invalid operation leaves the document unchanged.
    """
    path = _validate_notebook_path(notebook_path)
    try:
        results = NotebookManager().batch_edit(path, operations)
    except SourceConflict as exc:
        return exc.current
    return {"status": "updated", "notebook_path": str(path), "operations": results}


@_tool()
def add_markdown(session_id: str = "", markdown: str = "", cell_index: int = -1,
                 notebook_path: str = "") -> str:
    """Insert Markdown without a kernel. Provide session_id or notebook_path."""
    path, manager = _document(session_id, notebook_path)
    index = manager.add_markdown_cell(path, markdown, index=cell_index)
    return f"Added markdown cell at index {index}"


@_tool()
def edit_markdown(session_id: str = "", cell_index: int | None = None, markdown: str | None = None,
                  cell_id: str = "", notebook_path: str = "", expected_source_hash: str = "") -> str | dict:
    """Edit Markdown by ID or index, optionally checking the source revision.

    Provide session_id or notebook_path. No kernel is needed for document access.
    """
    if markdown is None:
        raise ValueError("markdown is required; pass an empty string to clear the source")
    path, manager = _document(session_id, notebook_path)
    try:
        index = manager.edit_markdown_cell(path, _selector(cell_index, cell_id), markdown,
                                           expected_source_hash=expected_source_hash)
    except SourceConflict as exc:
        return exc.current
    return f"Markdown cell {index} updated"


@_tool()
def delete_cell(session_id: str = "", cell_index: int | None = None, cell_id: str = "",
                notebook_path: str = "", expected_source_hash: str = "") -> str | dict:
    """Delete a cell by ID or index, optionally checking its source hash.

    Provide session_id or notebook_path. No kernel is needed for document access.
    """
    path, manager = _document(session_id, notebook_path)
    try:
        index = manager.delete_cell(path, _selector(cell_index, cell_id), expected_source_hash)
    except SourceConflict as exc:
        return exc.current
    return f"Deleted cell at index {index}"


def _select_run_cells(session, start_index, end_index, cell_ids):
    snapshot = session.notebook_manager.snapshot_cells(session.notebook_path)
    if cell_ids is not None:
        if start_index != 0 or end_index != -1:
            raise ValueError("Specify cell_ids or an index range, not both")
        if len(set(cell_ids)) != len(cell_ids):
            raise ValueError("cell_ids must not contain duplicates")
        by_id = {cell["cell_id"]: cell for cell in snapshot}
        missing = set(cell_ids) - by_id.keys()
        if missing:
            raise ValueError(f"Unknown cell IDs: {sorted(missing)}")
        selected = [by_id[cell_id] for cell_id in cell_ids]
    elif not snapshot:
        return []
    else:
        count = len(snapshot)
        first = start_index + count if start_index < 0 else start_index
        last = end_index + count if end_index < 0 else end_index
        if not (0 <= first <= last < count):
            raise IndexError(f"Cell range {start_index}..{end_index} out of bounds ({count} cells)")
        selected = snapshot[first:last + 1]
    return [cell for cell in selected if cell["cell_type"] == "code"]


@_tool(structured_output=True)
def start_run(
    session_id: str, start_index: int = 0, end_index: int = -1,
    stop_on_error: bool = True, timeout: int = 0,
    request_id: str = "", cell_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Start a background run and return its run_id without waiting for execution.

    Snapshots source and IDs. Range endpoints are inclusive; cell_ids instead
    selects explicit IDs in the supplied order. Markdown is skipped. Reusing
    request_id returns the existing run, even after an MCP restart; different
    parameters return a conflict. One whole run reserves the kernel. Competing
    execution returns state=busy and active_run_id instead of interleaving cells.
    timeout is a per-cell monitoring limit; 0 is unlimited. On timeout the run
    becomes unknown, code may still run, and the kernel remains reserved.
    Use get_run_status/get_run_output to query and cancel_run to interrupt.
    To learn when it finishes without polling, run the returned
    notify_command in a background shell (it exits when the run ends), or
    call wait_for_run. The run lives in a notebook kernel; for a shell
    command or script that needs no notebook, use start_job.
    """
    if timeout < 0:
        raise ValueError("timeout must be nonnegative")
    manager = _run_manager()
    request_id = request_id or str(uuid.uuid4())
    fingerprint = request_fingerprint({
        "session_id": session_id, "start_index": start_index, "end_index": end_index,
        "cell_ids": cell_ids, "stop_on_error": stop_on_error, "timeout": timeout,
    })
    existing = manager.store.find_request(request_id)
    if existing:
        if fingerprint != existing["fingerprint"]:
            return {"state": "conflict", "run_id": existing["run_id"],
                    "message": "request_id was already used with different execution parameters."}
        return manager.status(existing["run_id"])
    session = _get_session(session_id)
    cells = _select_run_cells(session, start_index, end_index, cell_ids)
    response = manager.start(session, cells, request_id, fingerprint, stop_on_error, timeout)
    if response.get("run_id") and response["state"] in _RUN_ACTIVE_STATES:
        response["notify_command"] = _run_notify_command(response["run_id"])
    return _with_walltime(response)


_RUN_ACTIVE_STATES = ("queued", "running", "cancelling")


def _run_notify_command(run_id: str) -> str:
    """Shell command that blocks until a run ends (for a background shell)."""
    return (
        f"cd {shlex.quote(str(config.PROJECT_DIR))} && "
        f"{shlex.quote(sys.executable)} -m jlab_mcp run wait {run_id} "
        f"--store {shlex.quote(str(_run_manager().store.directory))}"
    )


@_tool(structured_output=True)
async def wait_for_run(run_id: str, timeout: int = 600, *, ctx: Context) -> dict[str, Any]:
    """Block until a background run finishes, then return its status.

    The completion signal for start_run: one call instead of polling
    get_run_status. Sends progress keepalives while waiting. Purely a read —
    a timeout or a cancelled wait leaves the run untouched (timed_out=true
    means it is still going; call again). timeout is capped at 86400.
    """
    deadline = time.monotonic() + max(1, min(int(timeout), 86400))
    last_progress = time.monotonic()
    while True:
        status = await asyncio.to_thread(_run_manager().status, run_id)
        timed_out = time.monotonic() >= deadline
        if status["state"] not in _RUN_ACTIVE_STATES or timed_out:
            status["timed_out"] = status["state"] in _RUN_ACTIVE_STATES
            return _with_walltime(status)
        if time.monotonic() - last_progress >= 15:
            await ctx.report_progress(
                progress=status["completed_code_cells"],
                total=status["total_code_cells"],
                message=f"{run_id} {status['state']}: "
                        f"{status['latest_output'][-200:]}",
            )
            last_progress = time.monotonic()
        await asyncio.sleep(0.5)


@_tool(structured_output=True)
def get_run_status(run_id: str, include_cells: bool = False) -> dict[str, Any]:
    """Read durable progress without waiting for, executing, or cancelling code.

    Reports cells started and completed separately, elapsed times, latest text,
    capture/save status, and errors. A cancelled or timed-out status request has
    no effect on the run. include_cells adds per-cell hashes and timestamps.
    A lost MCP monitor reports unknown; it never silently reruns a request.
    Use wait_for_run to block until the run ends instead of polling.
    """
    return _with_walltime(_run_manager().status(run_id, include_cells))


@_tool(structured_output=True)
def cancel_run(run_id: str) -> dict[str, Any]:
    """Explicitly request interruption of this run. Does not shut down the kernel.

    Live workers observe cancellation within a receive poll, interrupt, and capture
    final outputs. Returns cancelling until idle confirms completion. For an
    unknown run, interrupt the recorded kernel and release its reservation only
    when it is confirmed idle or gone. An unconfirmed interrupt stays unknown.
    """
    manager = _run_manager()
    record = manager.record(run_id)
    status = manager.cancel(run_id)
    if record["state"] == "unknown" and record["active"]:
        try:
            return manager.cancel(run_id, _get_or_start_server().client)
        except Exception as exc:
            logger.warning("Could not confirm cancellation of %s: %s", run_id, exc)
            return {**status, "cancel_error": str(exc)}
    return status


@_tool(structured_output=False)
def get_run_output(
    run_id: str, cell_id: str = "", include_images: bool = False, max_chars: int = 10000,
    output_index: int | None = None, start_output: int = 0, end_output: int = -1,
    metadata_only: bool = False, image_resolution: str = "preview", max_image_dimension: int = 2576,
    include_source: bool = False,
) -> list:
    """Read captured output from a run, including a running or source-mismatched cell.

    Defaults to the current or last attempted cell. output_index selects one output;
    start_output..end_output is an inclusive range. metadata_only reports counts,
    types, image dimensions, hashes, and execution/capture/save failures.
    image_resolution=original returns the saved original; preview uses the optional
    max_image_dimension. max_chars keeps the text tail; 0 disables truncation.
    include_source returns the exact executed source, including older revisions.
    """
    manager = _run_manager()
    record = manager.record(run_id)
    if not record["cells"]:
        return [json.dumps({"run_id": run_id, "state": record["state"], "output_count": 0})]
    if not cell_id:
        cell_id = record["current_cell_id"] or next(
            (cell["cell_id"] for cell in reversed(record["cells"]) if cell["state"] != "pending"),
            record["cells"][0]["cell_id"],
        )
    cell = next((cell for cell in record["cells"] if cell["cell_id"] == cell_id), None)
    if cell is None:
        raise ValueError(f"Cell {cell_id} is not part of run {run_id}")
    metadata = {key: value for key, value in cell.items() if key not in ("source", "id", "latest_output", "errors")}
    metadata["errors"] = [{"ename": out.get("ename"), "evalue": out.get("evalue", "")[:500],
                           "transient": out.get("transient", False)} for out in cell["errors"]]
    if include_source:
        metadata["executed_source"] = cell["source"]
    metadata.update(run_id=run_id, run_state=record["state"])
    return render_outputs(manager.outputs(run_id, cell_id), metadata=metadata,
                          include_images=include_images, max_chars=max_chars, output_index=output_index,
                          start_output=start_output, end_output=end_output, metadata_only=metadata_only,
                          image_resolution=image_resolution, max_image_dimension=max_image_dimension)


@_tool(structured_output=False)
def get_cell_output(
    session_id: str = "", cell_index: int | None = None, include_images: bool = False,
    max_chars: int = 10000, cell_id: str = "", notebook_path: str = "",
    output_index: int | None = None, start_output: int = 0, end_output: int = -1,
    metadata_only: bool = False, image_resolution: str = "preview", max_image_dimension: int = 2576,
) -> list:
    """Read saved output by stable cell ID or index without execution.

    Provide session_id or notebook_path. output_index selects one output;
    start_output..end_output is inclusive. metadata_only reports counts, types,
    dimensions, and provenance. include_images returns selected images only.
    image_resolution accepts preview or original. max_image_dimension controls
    previews without changing saved originals. max_chars keeps the text tail.
    """
    path, manager = _document(session_id, notebook_path)
    selector = _selector(cell_index, cell_id)
    with manager._lock(path):
        cell = manager.get_cell(path, selector)
        outputs = manager.get_cell_outputs(path, cell["cell_id"])
    execution = cell["provenance"].get("execution", {})
    source_mismatch = bool(execution.get("source_hash") and execution["source_hash"] != cell["source_hash"])
    return render_outputs(outputs, metadata={"cell_id": cell["cell_id"], "index": cell["index"],
                                             "source_hash": cell["source_hash"], "provenance": execution,
                                             "source_mismatch": source_mismatch},
                          include_images=include_images, max_chars=max_chars, output_index=output_index,
                          start_output=start_output, end_output=end_output, metadata_only=metadata_only,
                          image_resolution=image_resolution, max_image_dimension=max_image_dimension)


async def _wait_for_run(run_id: str, ctx: Context) -> dict:
    last_progress = time.monotonic()
    try:
        while True:
            status = await asyncio.to_thread(_run_manager().status, run_id, True)
            if status["state"] not in ("queued", "running", "cancelling"):
                return status
            if time.monotonic() - last_progress >= 15:
                await ctx.report_progress(progress=status["completed_code_cells"], total=status["total_code_cells"])
                last_progress = time.monotonic()
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        # Foreground execution retains its explicit cancellation behavior.
        # Status/output tools never call this waiting helper.
        await asyncio.to_thread(_run_manager().cancel, run_id)
        raise


@_tool(structured_output=False)
async def execute_code(
    session_id: str, code: str, cell_index: int = -1, timeout: int = 0, *, ctx: Context,
) -> list:
    """Insert a code cell and run it in the foreground with durable provenance.

    Competing runs return busy. timeout limits monitoring per cell; 0 is unlimited.
    Use add_code_cell for insertion without execution and start_run for background work.
    """
    if timeout < 0:
        raise ValueError("timeout must be nonnegative")

    def insert_and_start():
        session = _get_session(session_id)
        def prepare():
            with session.notebook_manager._lock(session.notebook_path):
                index = session.notebook_manager.add_code_cell(session.notebook_path, code, index=cell_index)
                return [session.notebook_manager.get_cell(session.notebook_path, index)]
        return _run_manager().start(
            session, [], str(uuid.uuid4()), request_fingerprint({"code": code, "timeout": timeout}),
            timeout=timeout, prepare=prepare,
        )
    response = await asyncio.to_thread(insert_and_start)
    if response["state"] in ("busy", "conflict"):
        return [json.dumps(response)]
    await _wait_for_run(response["run_id"], ctx)
    return _with_walltime(
        await asyncio.to_thread(get_run_output, response["run_id"], include_images=True)
    )


@_tool(structured_output=False)
async def run_cell(
    session_id: str, cell_index: int | None = None, timeout: int = 0, *, ctx: Context,
    cell_id: str = "",
) -> list:
    """Run one existing cell by ID or index, recording source and output provenance.

    Competing runs return busy. timeout limits monitoring; 0 is unlimited.
    """
    session = await asyncio.to_thread(_get_session, session_id)
    cell = await asyncio.to_thread(session.notebook_manager.get_cell, session.notebook_path,
                                   _selector(cell_index, cell_id))
    if cell["cell_type"] != "code":
        return [f"Skipped {cell['cell_type']} cell (only code cells can be executed)."]
    response = await asyncio.to_thread(start_run, session_id, timeout=timeout, cell_ids=[cell["cell_id"]])
    if response["state"] in ("busy", "conflict"):
        return [json.dumps(response)]
    await _wait_for_run(response["run_id"], ctx)
    return _with_walltime(
        await asyncio.to_thread(get_run_output, response["run_id"], cell["cell_id"], True)
    )


@_tool()
async def run_cells(
    session_id: str, start_index: int = 0, end_index: int = -1,
    stop_on_error: bool = True, timeout: int = 0, *, ctx: Context,
    cell_ids: list[str] | None = None,
) -> dict:
    """Run a range or explicit cell IDs in the foreground, saving each result.

    A whole run reserves the kernel. Use start_run to return immediately with a
    queryable run ID. Endpoints are inclusive and Markdown is skipped.
    """
    response = await asyncio.to_thread(start_run, session_id, start_index, end_index,
                                       stop_on_error, timeout, cell_ids=cell_ids)
    if response["state"] in ("busy", "conflict"):
        return response
    result = await _wait_for_run(response["run_id"], ctx)
    entries = []
    for cell in result["cells"]:
        if cell["state"] == "pending":
            continue
        entries.append({**cell, "status": "ok" if cell["state"] == "completed" else "error",
                        "output_preview": cell["latest_output"]})
    good = sum(cell["status"] == "ok" for cell in entries)
    summary = f"{good} cell(s) ran ok, {len(entries) - good} errored"
    if entries and len(entries) < result["total_code_cells"]:
        summary += f"; stopped at cell {entries[-1]['index']}"
    return _with_walltime({**result, "summary": summary, "cells": entries})


@_tool()
def shutdown_session(session_id: str) -> str:
    """Shutdown session: stop kernel. The SLURM job stays alive for other sessions.

    IMPORTANT: Do NOT call this automatically after finishing work.
    The user may want to continue experiments on the same notebook later.
    Only call this when the user explicitly asks to shut down this session.

    Args:
        session_id: Session identifier.

    Returns:
        Confirmation message.
    """
    session = _get_session(session_id)
    session.jupyter_client.shutdown_kernel(session.kernel_id)
    with _sessions_lock:
        sessions.pop(session_id, None)
    _run_manager().store.delete_session(session_id)
    logger.info(f"Shutting down session {session_id} (kernel={session.kernel_id})")
    logger.info(f"Kernel {session.kernel_id} stopped")

    return (
        f"Session {session_id} shutdown successfully. "
        f"Notebook saved at {session.notebook_path}"
    )


@_tool()
def interrupt_kernel(session_id: str) -> str:
    """Interrupt the running kernel to stop execution.

    Use this when code is taking too long and you want to cancel it
    without shutting down the session. Safe to call on an idle kernel.

    Args:
        session_id: Session identifier.

    Returns:
        Confirmation message.
    """
    session = _get_session(session_id)
    session.jupyter_client.interrupt_kernel(session.kernel_id)
    return f"Kernel interrupted for session {session_id}"


@_tool()
async def ping() -> dict:
    """Check if JupyterLab is reachable and responding.

    Lightweight health check — no kernel needed. Use this to verify
    the connection before starting a session. In SLURM mode the result
    includes the job's remaining walltime (and a warning when it is
    almost exhausted — save results before the job dies); while the job
    is still queued it includes the pending reason and start estimate.
    If the job has ended, status is "job_ended" and the message says why.

    Returns:
        Dict with status, hostname, url, walltime, shared_dir (the
        directory both nodes can see), kernels (mapped to their
        notebooks), active sessions count.
    """
    global _last_activity
    _last_activity = time.time()
    info = _read_status_file()
    state = info.get("STATE")

    if not info or state is None:
        return {
            "status": "no_server",
            "message": "No JupyterLab server. Call start_server to launch one.",
        }
    if state != "ready":
        result = {
            "status": state,
            "message": (
                f"Server not ready (state={state}). "
                "Call wait_for_server to monitor startup."
            ),
        }
        if state == "pending" and info.get("JOB_ID") and shutil.which("squeue"):
            queue = await asyncio.to_thread(slurm.get_queue_info, info["JOB_ID"])
            if queue:
                result["queue"] = queue
                result["message"] = (
                    f"{slurm.describe_queue(info['JOB_ID'], queue)}. "
                    "Call wait_for_server to monitor startup."
                )
        return result

    hostname = info.get("HOSTNAME", "")
    port = info.get("PORT", "")
    token = info.get("TOKEN", "")

    if not (hostname and port and token):
        return {"status": "error", "message": "Incomplete status file"}

    client = JupyterLabClient(hostname, int(port), token)
    # Network I/O off the event loop: ping is typically called WHILE a long
    # execution is running, and blocking the loop here would starve the
    # progress keepalives that execution depends on. The health check and
    # the squeue walltime lookup are independent — run them concurrently
    # so a slow slurmctld doesn't stack on top of the HTTP timeout.
    healthy, walltime = await asyncio.gather(
        asyncio.to_thread(client.health_check),
        asyncio.to_thread(_slurm_walltime_info, info),
    )

    with _sessions_lock:
        active_sessions = len(sessions)
        kernel_to_session = {
            s.kernel_id: (sid, str(s.notebook_path))
            for sid, s in sessions.items()
        }

    result = {
        "status": "ok" if healthy else "unreachable",
        "hostname": hostname,
        "url": f"http://{hostname}:{port}",
        "healthy": healthy,
        "active_sessions": active_sessions,
    }

    if walltime:
        result["walltime"] = walltime
    if info.get("MODE", "slurm") == "slurm":
        result["auto_restart"] = autostart.read_auto_restart()

    if not healthy:
        # "Unreachable" alone is useless after a walltime kill — say whether
        # the job itself is gone so the agent knows kernel state is lost.
        result.update(await asyncio.to_thread(_describe_unreachable, info))

    if healthy:
        result["shared_dir"] = autostart.shared_dir_info(info)
        try:
            kernels = await asyncio.to_thread(client.list_kernels)
            kernel_infos = []
            for k in kernels:
                entry = {
                    "id": k["id"],
                    "name": k.get("name", ""),
                    "state": k.get("execution_state", "unknown"),
                    "last_activity": k.get("last_activity", ""),
                }
                mapped = kernel_to_session.get(k["id"])
                if mapped:
                    entry["session_id"] = mapped[0]
                    entry["notebook_path"] = mapped[1]
                kernel_infos.append(entry)
            result["kernels"] = kernel_infos
        except Exception:
            result["kernels"] = []

    return result


@_tool()
async def check_resources() -> dict:
    """Check compute resource usage: CPU, memory, and GPU.

    Runs on a throwaway kernel so it does not pollute session state.
    No session required — only needs a running JupyterLab server.

    Returns:
        Dict with cpu, memory, and gpu resource information.
    """
    code = """\
import json, os, subprocess

result = {}

# --- CPU ---
try:
    nproc = os.cpu_count()
    load1, load5, load15 = os.getloadavg()
    result["cpu"] = {
        "count": nproc,
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "load_15m": round(load15, 2),
    }
except Exception as e:
    result["cpu"] = {"error": str(e)}

# --- Memory ---
try:
    with open("/proc/meminfo") as f:
        mem = {}
        for line in f:
            parts = line.split()
            if parts[0] in ("MemTotal:", "MemAvailable:", "MemFree:"):
                mem[parts[0].rstrip(":")] = int(parts[1])
    total = mem.get("MemTotal", 0)
    avail = mem.get("MemAvailable", mem.get("MemFree", 0))
    used = total - avail
    result["memory"] = {
        "total_mb": round(total / 1024),
        "used_mb": round(used / 1024),
        "available_mb": round(avail / 1024),
        "percent_used": round(used / total * 100, 1) if total else 0,
    }
except Exception as e:
    result["memory"] = {"error": str(e)}

# --- GPU ---
try:
    r = subprocess.run(
        ["nvidia-smi",
         "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    gpus = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 6:
            gpus.append({
                "index": int(p[0]),
                "name": p[1],
                "memory_used_mb": int(p[2]),
                "memory_total_mb": int(p[3]),
                "utilization_percent": int(p[4]),
                "temperature_c": int(p[5]),
            })
    result["gpu"] = gpus if gpus else {"error": "no GPUs found"}
except FileNotFoundError:
    result["gpu"] = {"error": "nvidia-smi not found (no GPU)"}
except Exception as e:
    result["gpu"] = {"error": str(e)}

print(json.dumps(result))
"""
    server = await asyncio.to_thread(_get_or_start_server)
    kernel_id = await asyncio.to_thread(server.client.start_kernel)
    await asyncio.sleep(2)
    try:
        outputs = await asyncio.to_thread(
            server.client.execute_code, kernel_id, code, 30
        )
    finally:
        _shutdown_kernel_in_background(server.client, kernel_id)

    for out in outputs:
        if out["type"] == "text":
            try:
                return json.loads(out["content"].strip())
            except json.JSONDecodeError:
                pass
        if out["type"] == "error":
            return {"error": f"{out.get('ename')}: {out.get('evalue')}"}

    return {"error": "no output from resource check"}


@_tool(structured_output=False)
async def execute_scratch(code: str, ctx: Context) -> list:
    """Execute code on a temporary kernel for diagnostics (GPU status, etc.).

    Starts a throwaway kernel, runs the code, and shuts it down immediately.
    The code is NOT saved to any notebook and does not affect session state.

    Nothing outlives the call: when it returns, the kernel is killed along
    with every process it started. For work that must keep running — or to
    run a script file instead of a code string — use start_job, which gives
    a job ID, a log to tail and a completion signal. The kernel runs on the
    JupyterLab host: this machine's /tmp is not visible there; use the
    shared directory ($JLAB_MCP_SHARED_DIR) or the project directory.

    Args:
        code: Python code to execute.

    Returns:
        List of text strings and Image objects.
    """
    server = await asyncio.to_thread(_get_or_start_server)
    kernel_id = await asyncio.to_thread(server.client.start_kernel)
    await asyncio.sleep(2)
    try:
        result = await _execute_with_cancellation(
            ctx, server.client, kernel_id, code
        )
        return _with_walltime(_format_outputs(result["outputs"]))
    finally:
        # Runs in a daemon thread: must not block the loop, and must work
        # even when this coroutine is being cancelled (awaiting in a
        # finally during cancellation would raise immediately)
        _shutdown_kernel_in_background(server.client, kernel_id)


# ---------------------------------------------------------------------------
# Detached jobs (outlive kernels; see jobs.py)
# ---------------------------------------------------------------------------

async def _wait_for_job(job_id: str, timeout: float, ctx: Context) -> dict:
    """Poll a job's files until it ends or timeout, with progress keepalives.

    Read-only: being cancelled here just stops the waiting.
    """
    deadline = time.monotonic() + timeout
    last_progress = time.monotonic()
    while True:
        status = await asyncio.to_thread(jobs.status, job_id, 0)
        timed_out = time.monotonic() >= deadline
        if status["state"] not in jobs.ACTIVE_STATES or timed_out:
            result = await asyncio.to_thread(jobs.status, job_id)
            result["timed_out"] = result["state"] in jobs.ACTIVE_STATES
            return result
        if time.monotonic() - last_progress >= 15:
            last = (await asyncio.to_thread(jobs.read_log, job_id, 1, -1, 200))["text"]
            elapsed = int(status["elapsed_seconds"] or 0)
            await ctx.report_progress(
                progress=elapsed, total=0,
                message=f"{job_id} {status['state']} {elapsed}s"
                        + (f": {last}" if last else ""),
            )
            last_progress = time.monotonic()
        await asyncio.sleep(1)


def _job_result(status: dict) -> dict:
    """Decorate a job status for the agent: how to be notified, walltime."""
    if status["state"] in jobs.ACTIVE_STATES:
        status["notify_command"] = jobs.notify_command(status["job_id"])
    return _with_walltime(status)


@_tool(structured_output=True)
async def start_job(
    command: str = "",
    script_path: str = "",
    args: list[str] | None = None,
    cwd: str = "",
    env: dict[str, str] | None = None,
    name: str = "",
    wait: int = 0,
    *,
    ctx: Context,
) -> dict[str, Any]:
    """Run a shell command or a script file as a detached job on the JupyterLab host.

    For work that must outlive the call: training, batch analysis, anything
    long. The job runs in its own process session — no kernel owns it, so
    execute_scratch returning or a session shutting down does not stop it.
    It ends when it finishes, when cancel_job is called, or when the
    JupyterLab server itself ends (SLURM walltime). stdout and stderr go to
    one log file; the exit code is recorded.

    Give exactly one of:
      command: shell text, run by bash exactly as written (pipes, &&,
        quotes and heredocs need no extra escaping).
      script_path (+ args): a file to run. *.py runs with the kernel's
        Python, unbuffered; *.sh with bash; anything else is executed
        directly. Relative paths are resolved against cwd.

    The job inherits the JupyterLab environment (project venv, loaded
    modules, GPU) plus env, and sees JLAB_MCP_JOB_ID, JLAB_MCP_JOB_DIR and
    JLAB_MCP_SHARED_DIR. Scripts, cwd and data must be visible from the
    JupyterLab host: use the project directory or the shared directory,
    never this machine's /tmp. A path the host cannot see is reported as
    state="launch_failed" with the reason.

    Returns at once with job_id (wait=0). To be told when it ends without
    polling, run the returned notify_command in a background shell — it
    blocks until the job finishes, then prints the state, exit code and log
    tail — or call wait_for_job. wait=N instead waits up to N seconds here
    and, if the job finished, returns its exit code and log tail directly:
    convenient for short scripts.

    Args:
        command: Shell command line(s).
        script_path: Script file to run instead of command.
        args: Arguments for script_path.
        cwd: Working directory (default: project directory).
        env: Extra environment variables.
        name: Optional label shown by list_jobs.
        wait: Seconds to wait for completion before returning (max 3600).

    Returns:
        Dict with job_id, state (starting | running | completed | failed |
        cancelled | lost | launch_failed), exit_code, log_file,
        notify_command, and log_tail when waited.
    """
    server = await asyncio.to_thread(_get_or_start_server)
    info = _read_status_file()
    mode = info.get("MODE", "slurm")
    identity = {
        "mode": mode,
        "slurm_job_id": server.job_id if mode == "slurm" else "",
    }
    record = await asyncio.to_thread(
        jobs.create, command, script_path, args, cwd, env, name, identity
    )
    record = await asyncio.to_thread(jobs.launch, server.client, record)
    job_id = record["job_id"]
    wait = max(0, min(int(wait), 3600))
    if wait and not record["launch_error"]:
        return _job_result(await _wait_for_job(job_id, wait, ctx))
    return _job_result(await asyncio.to_thread(jobs.status, job_id, 0))


@_tool(structured_output=True)
def get_job_status(job_id: str, tail_lines: int = 20) -> dict[str, Any]:
    """State of a start_job job, with the last lines of its log.

    Reads files only: works without a kernel, and even after the JupyterLab
    server is gone. state is starting, running, completed (exit 0), failed
    (nonzero exit_code), cancelled, lost (the process disappeared without an
    exit code — typically the server hit its walltime) or launch_failed.
    tail_lines=0 omits the log. Use get_job_output for more of the log and
    wait_for_job to block until the job ends.
    """
    return _job_result(jobs.status(job_id, max(0, tail_lines)))


@_tool(structured_output=False)
def get_job_output(
    job_id: str, tail_lines: int = 100, offset: int = -1, max_chars: int = 10000,
) -> list:
    """Read a job's log (stdout + stderr) while it runs or after it ends.

    Default: the last tail_lines lines. For incremental reading pass
    offset=<next_offset from the previous call> to get only what was written
    since; offset=0 reads from the start. max_chars bounds the returned text
    (0 = up to 1 MB). ANSI color codes are removed and carriage-return
    progress bars are collapsed to their latest state. Returns a JSON
    metadata block (state, exit_code, log_size, next_offset, truncated)
    followed by the log text.
    """
    status = jobs.status(job_id, 0)
    log = jobs.read_log(job_id, tail_lines, offset, max_chars)
    metadata = {
        "job_id": status["job_id"],
        "state": status["state"],
        "exit_code": status["exit_code"],
        "log_file": status["log_file"],
        "log_size": log["log_size"],
        "next_offset": log["next_offset"],
        "truncated": log["truncated"],
    }
    return [json.dumps(metadata), log["text"] or "(no output)"]


@_tool(structured_output=True)
async def wait_for_job(job_id: str, timeout: int = 600, *, ctx: Context) -> dict[str, Any]:
    """Block until a job finishes, then return its state, exit code and log tail.

    The completion signal for start_job: one call instead of a polling
    loop. Sends progress keepalives (with the latest log line) while
    waiting. Purely a read — a timeout or a cancelled wait never affects
    the job (timed_out=true means it is still running; call again or use
    the job's notify_command in a background shell). timeout is capped at
    86400 seconds.
    """
    timeout = max(1, min(int(timeout), 86400))
    return _job_result(await _wait_for_job(job_id, timeout, ctx))


@_tool(structured_output=True)
async def cancel_job(job_id: str, grace_seconds: int = 10) -> dict[str, Any]:
    """Stop a running job: SIGTERM to all its processes, SIGKILL after grace_seconds.

    Only this job is affected — kernels, other jobs and the server keep
    running. A job that already ended is returned unchanged. The log written
    so far is kept.
    """
    status = await asyncio.to_thread(jobs.status, job_id, 0)
    if status["state"] not in jobs.ACTIVE_STATES:
        return await asyncio.to_thread(jobs.status, job_id)
    server = await asyncio.to_thread(_get_or_start_server)
    return await asyncio.to_thread(jobs.cancel, server.client, job_id, grace_seconds)


@_tool(structured_output=True)
def list_jobs(limit: int = 20, state: str = "") -> dict[str, Any]:
    """List this project's start_job jobs, newest first.

    state optionally filters (e.g. "running"). Job directories (log, exit
    code, wrapper script) are kept until deleted by hand from jobs_dir.
    """
    return {
        "jobs_dir": str(config.JOBS_DIR),
        "jobs": jobs.list_jobs(max(1, limit), state),
    }


# ---------------------------------------------------------------------------
# MCP Resource
# ---------------------------------------------------------------------------

@mcp.resource("jlab-mcp://server/status")
async def server_status() -> dict:
    """Get server status: shared SLURM job, active sessions."""
    with _server_lock:
        srv = _server  # snapshot: the reconnect path may null this out

    server_info = {}
    if srv is not None:
        healthy = False
        try:
            healthy = await asyncio.to_thread(srv.client.health_check)
        except Exception:
            pass
        server_info = {
            "job_id": srv.job_id,
            "hostname": srv.hostname,
            "url": srv.client.base_url,
            "healthy": healthy,
        }

    with _sessions_lock:
        session_info = {}
        for sid, session in sessions.items():
            session_info[sid] = {
                "kernel_id": session.kernel_id,
                "notebook_path": str(session.notebook_path),
            }
        session_count = len(sessions)

    return {
        "server": server_info if server_info else "not connected",
        "active_sessions": session_count,
        "sessions": session_info,
    }

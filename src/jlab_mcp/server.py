import asyncio
import base64
import json
import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from mcp.server.mcpserver import Context, Image, MCPServer

from jlab_mcp import autostart, config, slurm
from jlab_mcp.image_utils import resize_image_if_needed
from jlab_mcp.jupyter_client import JupyterLabClient
from jlab_mcp.notebook import NotebookManager

logger = logging.getLogger("jlab-mcp")

mcp = MCPServer("jlab-mcp")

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
        raise RuntimeError(
            "JupyterLab not responding. Call start_server to restart it."
        )

    return JupyterServer(job_id=job_id, client=client, hostname=hostname)


def _get_or_start_server() -> JupyterServer:
    """Get the shared JupyterLab server, connecting on first call.

    Reads connection info from the status file written by `jlab-mcp start`.
    If the server stops responding, clears cached state and reconnects.

    Network I/O happens outside _server_lock so a slow health check can't
    stall every other tool call.
    """
    global _server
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
        # Drop session bookkeeping only. Do NOT shutdown_kernel/_close_ws
        # here: if the server is merely unreachable from this side, closing
        # cached WebSockets would falsely kill in-flight executions; if it
        # is truly dead, the kernels are gone anyway.
        with _sessions_lock:
            orphaned = len(sessions)
            sessions.clear()
        if orphaned:
            logger.info("Dropped %d orphaned session(s)", orphaned)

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
        for sid, session in list(sessions.items()):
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
    nb_path = Path(notebook_path).resolve()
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
    return session


def _get_session(session_id: str) -> Session:
    """Look up a session by ID or raise ValueError."""
    with _sessions_lock:
        if session_id not in sessions:
            raise ValueError(f"Unknown session: {session_id}")
        return sessions[session_id]


async def _run_with_progress(
    ctx: Context,
    fn,
    *args,
    progress: int = 0,
    total: int = 0,
):
    """Run a blocking function in a thread, sending MCP progress every 15s.

    This keeps the stdio pipe active so Claude Code doesn't consider
    the MCP server dead during long-running kernel executions.

    On cancellation (user presses ESC), the background thread is NOT
    automatically stopped -- callers must handle CancelledError and
    clean up (e.g. close WebSocket, interrupt kernel).

    The *progress* and *total* parameters are forwarded to
    ``ctx.report_progress`` so callers can report cell-level progress
    instead of elapsed seconds.
    """
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    start = time.time()
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=15)
            if done:
                break
            report = int(time.time() - start) if total == 0 else progress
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


def _save_outputs_and_format(
    session: Session, cell_id: str, result: dict
) -> list:
    """Persist execution outputs to the notebook (by cell id), then format.

    The cell is located by its stable nbformat id, not by position — the
    positional index can shift while code runs (concurrent cell edits).
    A failed save must not discard the outputs of an execution that
    already happened, so save errors become a warning in the response.

    Outputs marked "transient" (ConnectionLost etc.) describe the tool's
    connection, not the computation — they are returned to the caller but
    never written into the saved .ipynb as fake execution errors. If
    nothing non-transient remains (e.g. the request was never delivered),
    the cell is left untouched so its previous outputs survive. If real
    outputs WERE collected before a drop, they are saved with an explicit
    incompleteness marker — a truncated run must not read as a completed
    one in the saved notebook.
    """
    outputs = result["outputs"]
    execution_count = result.get("execution_count")
    persistable = [o for o in outputs if not o.get("transient")]
    skipped_save = len(persistable) < len(outputs) and not persistable
    if persistable and len(persistable) < len(outputs):
        persistable = persistable + [{
            "type": "text",
            "name": "stderr",
            "content": (
                "[jlab-mcp] Output incomplete: the tool's connection to the "
                "kernel dropped during execution. Re-run the cell for "
                "complete output.\n"
            ),
        }]

    warning = None
    if not skipped_save:
        try:
            session.notebook_manager.update_cell_outputs_by_id(
                session.notebook_path, cell_id, persistable,
                execution_count=execution_count,
            )
        except Exception as e:
            warning = (
                "Warning: the code executed, but saving its outputs to the "
                f"notebook failed: {e}"
            )
            logger.warning(
                "Failed to save outputs to %s: %s", session.notebook_path, e
            )
    parts = _format_outputs(outputs)
    if warning:
        parts.append(warning)
    return parts


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def start_server(
    mode: str = "",
    time_limit: str = "",
    partition: str = "",
    gres: str = "",
    cpus: int = 0,
    mem_mb: int = 0,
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

    Args:
        mode: "slurm" or "local". Optional once a mode is saved.
        time_limit: SLURM walltime, e.g. "4:00:00" or "1-00:00:00".
        partition: SLURM partition, e.g. "gpu1".
        gres: SLURM GPU spec, e.g. "gpu:a100:1" (or "" for none).
        cpus: CPUs per task, e.g. 18.
        mem_mb: Memory in MB, e.g. 125000.

    Returns:
        Dict with status: "already_running" | "mode_required" | "starting".
    """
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
                }
                walltime = _slurm_walltime_info(info)
                if walltime:
                    result["walltime"] = walltime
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


@mcp.tool()
async def wait_for_server(timeout: int = 600, *, ctx: Context) -> dict:
    """Wait until the JupyterLab server is ready, with progress keepalives.

    Call right after start_server. Blocks (reporting progress every 15s)
    through environment bootstrap, SLURM queue wait, and JupyterLab
    startup. If the CLI's queue wait lapses while the job is still
    queued, the wait is resumed automatically.

    When it returns status="ready", tell the user the server is up
    (hostname/url) and continue with the pending work. On "timeout" with
    a still-queued SLURM job, inform the user and call wait_for_server
    again to keep waiting — the job stays queued either way.

    Args:
        timeout: Max seconds to wait (default 600, capped at 3600).

    Returns:
        Dict with status: "ready" | "error" | "timeout" (+ details).
    """
    timeout = max(10, min(int(timeout), 3600))
    return await _run_with_progress(
        ctx, autostart.poll_until_ready, float(timeout)
    )


@mcp.tool()
def start_new_notebook(experiment_name: str, notebook_path: str = "") -> dict:
    """Start a new session: start kernel, create notebook.

    Uses the shared JupyterLab server (if none is running, call
    start_server + wait_for_server first).

    Args:
        experiment_name: Name for the experiment/notebook.
        notebook_path: Optional location for the new notebook — a directory
            or a full .ipynb path (relative paths are under the notebook
            dir; must stay within it). Empty = default notebook dir. Never
            overwrites: name collisions get _2, _3, ... suffixes.

    Returns:
        Dict with session_id, notebook_path, job_id, hostname.
    """
    name, directory = _resolve_new_notebook_target(
        experiment_name, notebook_path
    )
    server = _get_or_start_server()

    # Shut down all existing kernels before starting a new one
    # Use JupyterLab API directly (sessions dict may be empty after process restart)
    try:
        existing_kernels = server.client.list_kernels()
        for k in existing_kernels:
            try:
                server.client.shutdown_kernel(k["id"])
                logger.info(f"Auto-closed previous kernel {k['id']}")
            except Exception:
                logger.warning(f"Failed to close kernel {k['id']}", exc_info=True)
    except Exception:
        logger.warning("Failed to list existing kernels", exc_info=True)
    with _sessions_lock:
        sessions.clear()

    kernel_id = _start_kernel(server)

    try:
        nb_manager = NotebookManager()
        nb_path = nb_manager.create_notebook(name, directory)
    except Exception:
        server.client.shutdown_kernel(kernel_id)
        raise

    session = _register_session(kernel_id, server.client, nb_path, nb_manager)
    return {
        "session_id": session.session_id,
        "notebook_path": str(nb_path),
        "job_id": server.job_id,
        "hostname": server.hostname,
    }


@mcp.tool()
def start_notebook(notebook_path: str) -> dict:
    """Open an existing notebook, reusing the kernel if still alive.

    If a session already exists for this notebook and its kernel is
    still running, returns that session (all state preserved).
    Otherwise starts a fresh kernel (no previous state).

    Use shutdown_session + start_notebook to force a kernel restart.

    Args:
        notebook_path: Path to existing notebook.

    Returns:
        Dict with session_id, notebook_path, job_id, hostname, cells.
    """
    nb_path = _validate_notebook_path(notebook_path)
    server = _get_or_start_server()

    # Check for existing sessions on this notebook. Compare resolved paths:
    # NOTEBOOK_DIR may be reached through symlinks (e.g. /ptmp -> /viper/ptmp2)
    # and a naive equality check would never match.
    with _sessions_lock:
        candidates = [
            s for s in sessions.values()
            if Path(s.notebook_path).resolve() == nb_path
        ]

    existing = None
    if candidates:
        try:
            live_ids = {k["id"] for k in server.client.list_kernels()}
        except Exception:
            live_ids = set()
        # Purge dead sessions for this notebook — otherwise a session whose
        # kernel died keeps shadowing live ones, and every start_notebook
        # call would leak another fresh kernel.
        with _sessions_lock:
            for s in candidates:
                if s.kernel_id not in live_ids:
                    sessions.pop(s.session_id, None)
                elif existing is None and s.session_id in sessions:
                    existing = s

    if existing is not None:
        return {
            "session_id": existing.session_id,
            "notebook_path": str(nb_path),
            "job_id": server.job_id,
            "hostname": server.hostname,
            "cells": existing.notebook_manager.get_code_cells(nb_path),
        }

    # No live session — start a fresh kernel
    kernel_id = _start_kernel(server)

    try:
        nb_manager = NotebookManager()
        nb_manager.get_notebook(nb_path)  # validate it's a real notebook
    except Exception:
        server.client.shutdown_kernel(kernel_id)
        raise

    session = _register_session(kernel_id, server.client, nb_path, nb_manager)
    return {
        "session_id": session.session_id,
        "notebook_path": str(nb_path),
        "job_id": server.job_id,
        "hostname": server.hostname,
        "cells": nb_manager.get_code_cells(nb_path),
    }


@mcp.tool(structured_output=False)
async def execute_code(
    session_id: str,
    code: str,
    cell_index: int = -1,
    timeout: int = 0,
    *,
    ctx: Context,
) -> list:
    """Insert a new code cell and execute it.

    Args:
        session_id: Session identifier.
        code: Python code to execute.
        cell_index: Position to insert the cell. -1 = append (default).
        timeout: Max execution seconds; 0 = no limit (default). On timeout
            the code keeps running on the kernel (use interrupt_kernel).

    Returns:
        List of text strings and Image objects.
    """
    session = _get_session(session_id)
    # Notebook file I/O off the event loop: parsing/writing a large .ipynb
    # (embedded PNGs) on the loop would starve the progress keepalives of
    # concurrent executions.
    # Add cell to notebook first (visible during execution)
    idx = await asyncio.to_thread(
        session.notebook_manager.add_code_cell,
        session.notebook_path, code, index=cell_index,
    )
    cell_id = await asyncio.to_thread(
        session.notebook_manager.get_cell_id, session.notebook_path, idx
    )
    result = await _execute_with_cancellation(
        ctx, session.jupyter_client, session.kernel_id, code,
        timeout=timeout if timeout > 0 else None,
    )
    return await asyncio.to_thread(
        _save_outputs_and_format, session, cell_id, result
    )


@mcp.tool()
def edit_cell(session_id: str, cell_index: int, code: str) -> str:
    """Edit an existing cell's source code (no execution).

    Updates the cell source and clears stale outputs.
    Use run_cell afterwards to execute the updated cell.

    Args:
        session_id: Session identifier.
        cell_index: Cell index (supports negative indexing).
        code: New code for the cell.

    Returns:
        Confirmation string.
    """
    session = _get_session(session_id)
    resolved = session.notebook_manager.edit_cell(
        session.notebook_path, cell_index, code, outputs=[]
    )
    return f"Cell {resolved} updated (not executed)"


@mcp.tool(structured_output=False)
async def run_cell(
    session_id: str, cell_index: int, timeout: int = 0, *, ctx: Context
) -> list:
    """Run an existing cell without modifying its source.

    Reads the cell source, executes it on the kernel, and updates
    the cell outputs in the notebook.

    Args:
        session_id: Session identifier.
        cell_index: Cell index (supports negative indexing).
        timeout: Max execution seconds; 0 = no limit (default). On timeout
            the code keeps running on the kernel (use interrupt_kernel).

    Returns:
        List of text strings and Image objects.
    """
    session = _get_session(session_id)
    # One consistent notebook read (off the event loop) for type, source
    # AND id: the id pins the cell across the long execution — a
    # negative/positional index can point at a different cell by the time
    # the execution finishes.
    snapshot = await asyncio.to_thread(
        session.notebook_manager.snapshot_cells, session.notebook_path
    )
    if cell_index < 0:
        cell_index = len(snapshot) + cell_index
    if not (0 <= cell_index < len(snapshot)):
        raise IndexError(
            f"Cell index {cell_index} out of range "
            f"(notebook has {len(snapshot)} cells)"
        )
    cell = snapshot[cell_index]
    if cell["cell_type"] != "code":
        return [
            f"Skipped {cell['cell_type']} cell "
            "(only code cells can be executed)."
        ]
    result = await _execute_with_cancellation(
        ctx, session.jupyter_client, session.kernel_id, cell["source"],
        timeout=timeout if timeout > 0 else None,
    )
    return await asyncio.to_thread(
        _save_outputs_and_format, session, cell["id"], result
    )


@mcp.tool()
def list_cells(session_id: str) -> dict:
    """List ALL cells (code and markdown) with their current indices.

    Use this instead of hand-tracking indices after insertions/deletions.
    Each entry has index, cell_type, first_line (truncated), line_count;
    code cells also carry execution_count, output_count and has_error.

    Args:
        session_id: Session identifier.

    Returns:
        Dict with notebook_path and cells (the listing).
    """
    session = _get_session(session_id)
    return {
        "notebook_path": str(session.notebook_path),
        "cells": session.notebook_manager.list_cells(session.notebook_path),
    }


@mcp.tool()
async def run_cells(
    session_id: str,
    start_index: int = 0,
    end_index: int = -1,
    stop_on_error: bool = True,
    timeout: int = 0,
    *,
    ctx: Context,
) -> dict:
    """Run a range of cells in order (markdown cells are skipped).

    Executes every code cell from start_index through end_index
    (inclusive; -1 = last cell), saving outputs and execution counts to
    the notebook as it goes. Defaults run the whole notebook ("run all").

    Args:
        session_id: Session identifier.
        start_index: First cell index of the range (default 0).
        end_index: Last cell index, inclusive; -1 = last cell (default).
        stop_on_error: Stop at the first cell whose execution errors
            (default True). Kernel death/connection loss always stops.
        timeout: Per-cell max execution seconds; 0 = no limit (default).

    Returns:
        Dict with per-cell results (index, status, output_preview) and a
        summary. Images are saved to the notebook — fetch them with
        get_cell_output if needed.
    """
    session = _get_session(session_id)
    nb_manager = session.notebook_manager

    # Snapshot the target cells (id + source) in ONE notebook read;
    # execution then pins each cell by id so concurrent edits can't shift
    # what gets executed or where outputs get written.
    snapshot = await asyncio.to_thread(
        nb_manager.snapshot_cells, session.notebook_path
    )
    total_cells = len(snapshot)
    if total_cells == 0:
        return {"summary": "notebook has no cells", "cells": []}
    if start_index < 0:
        start_index = total_cells + start_index
    if end_index < 0:
        end_index = total_cells + end_index
    if not (0 <= start_index < total_cells) or not (0 <= end_index < total_cells):
        raise IndexError(
            f"Cell range {start_index}..{end_index} out of bounds "
            f"(notebook has {total_cells} cells)"
        )
    if start_index > end_index:
        raise IndexError(
            f"start_index {start_index} is after end_index {end_index}"
        )

    todo = [
        {"index": c["index"], "id": c["id"], "source": c["source"]}
        for c in snapshot[start_index : end_index + 1]
        if c["cell_type"] == "code"
    ]

    results = []
    ran = failed = 0
    stopped_early = None
    for pos, cell in enumerate(todo):
        result = await _execute_with_cancellation(
            ctx, session.jupyter_client, session.kernel_id, cell["source"],
            timeout=timeout if timeout > 0 else None,
            progress=pos + 1, total=len(todo),
        )
        parts = await asyncio.to_thread(
            _save_outputs_and_format, session, cell["id"], result
        )
        text_parts = [p for p in parts if isinstance(p, str)]
        errors = [
            o for o in result["outputs"] if o["type"] == "error"
        ]
        entry = {
            "index": cell["index"],
            "status": "error" if errors else "ok",
            "execution_count": result.get("execution_count"),
        }
        preview = "\n".join(text_parts).strip()
        if len(preview) > 500:
            preview = preview[:250] + "\n…\n" + preview[-250:]
        if preview and preview != "(no output)":
            entry["output_preview"] = preview
        results.append(entry)

        if errors:
            failed += 1
            # ExecutionTimeout is fatal too: the kernel is STILL running the
            # timed-out cell, so sending the next one would pile requests
            # onto a busy kernel.
            fatal = any(
                e.get("ename") in (
                    "KernelDied", "KernelGone", "ConnectionLost",
                    "ExecutionTimeout",
                )
                for e in errors
            )
            if fatal or stop_on_error:
                stopped_early = cell["index"]
                break
        else:
            ran += 1

    summary = f"{ran} cell(s) ran ok, {failed} errored"
    if stopped_early is not None:
        remaining = len(todo) - len(results)
        summary += (
            f"; stopped at cell {stopped_early}"
            + (f" ({remaining} cell(s) not run)" if remaining else "")
        )
    return {"summary": summary, "cells": results}


@mcp.tool(structured_output=False)
def get_cell_output(
    session_id: str,
    cell_index: int,
    include_images: bool = False,
    max_chars: int = 10000,
) -> list:
    """Fetch a cell's saved outputs from the notebook after the fact.

    Use this to recover results when a long run finished in the background
    or a connection dropped mid-execution — no re-execution, it just reads
    what the notebook file has for that cell.

    Args:
        session_id: Session identifier.
        cell_index: Cell index (supports negative indexing).
        include_images: Return image outputs too (default False: images
            are summarized as a count, useful for large sweeps).
        max_chars: Truncate combined text output to its LAST max_chars
            characters (default 10000; the tail — final metrics, the error
            traceback — usually matters most). 0 = no truncation.

    Returns:
        List of text strings and Image objects.
    """
    session = _get_session(session_id)
    outputs = session.notebook_manager.get_cell_outputs(
        session.notebook_path, cell_index
    )
    if not outputs:
        return ["(cell has no saved outputs)"]

    images = [o for o in outputs if o["type"] == "image"]
    text_blocks = [
        p for p in _format_outputs([o for o in outputs if o["type"] != "image"])
        if isinstance(p, str) and p != "(no output)"
    ]

    # Tail-priority truncation: keep the LAST max_chars of text, dropping
    # from the front — the end of the output (final results, tracebacks)
    # is what post-hoc recovery is usually after.
    if max_chars > 0:
        kept: list[str] = []
        budget = max_chars
        for block in reversed(text_blocks):
            if budget <= 0:
                break
            if len(block) > budget:
                block = f"[…truncated to last {budget} chars]\n" + block[-budget:]
                budget = 0
            else:
                budget -= len(block)
            kept.append(block)
        dropped = len(text_blocks) - len(kept)
        kept.reverse()
        if dropped:
            kept.insert(0, f"[…{dropped} earlier output block(s) omitted]")
        text_blocks = kept

    parts: list = list(text_blocks)
    if images:
        if include_images:
            for out in images:
                image_bytes = base64.b64decode(out["content"])
                parts.append(
                    Image(data=resize_image_if_needed(image_bytes), format="png")
                )
        else:
            parts.append(
                f"({len(images)} image output(s) not shown — "
                "pass include_images=true to fetch them)"
            )
    return parts or ["(no text output)"]


@mcp.tool()
def add_markdown(session_id: str, markdown: str, cell_index: int = -1) -> str:
    """Add a markdown cell to the notebook.

    Args:
        session_id: Session identifier.
        markdown: Markdown content.
        cell_index: Position to insert. -1 = append (default).

    Returns:
        Confirmation with cell index.
    """
    session = _get_session(session_id)
    cell_idx = session.notebook_manager.add_markdown_cell(
        session.notebook_path, markdown, index=cell_index
    )
    return f"Added markdown cell at index {cell_idx}"


@mcp.tool()
def edit_markdown(session_id: str, cell_index: int, markdown: str) -> str:
    """Edit an existing markdown cell's content.

    Args:
        session_id: Session identifier.
        cell_index: Cell index (supports negative indexing).
        markdown: New markdown content.

    Returns:
        Confirmation string.
    """
    session = _get_session(session_id)
    resolved = session.notebook_manager.edit_markdown_cell(
        session.notebook_path, cell_index, markdown
    )
    return f"Markdown cell {resolved} updated"


@mcp.tool()
def delete_cell(session_id: str, cell_index: int) -> str:
    """Delete a cell (code or markdown) from the notebook.

    Args:
        session_id: Session identifier.
        cell_index: Cell index (supports negative indexing).

    Returns:
        Confirmation string.
    """
    session = _get_session(session_id)
    resolved = session.notebook_manager.delete_cell(
        session.notebook_path, cell_index
    )
    return f"Deleted cell at index {resolved}"


@mcp.tool()
def shutdown_session(session_id: str) -> str:
    """Shutdown session: stop kernel. The SLURM job stays alive for other sessions.

    IMPORTANT: Do NOT call this automatically after finishing work.
    The user may want to continue experiments on the same notebook later.
    Only call this when the user explicitly asks to shutdown, or when
    starting a new session for a different notebook.

    Args:
        session_id: Session identifier.

    Returns:
        Confirmation message.
    """
    with _sessions_lock:
        if session_id not in sessions:
            raise ValueError(f"Unknown session: {session_id}")
        session = sessions.pop(session_id)
    logger.info(f"Shutting down session {session_id} (kernel={session.kernel_id})")
    try:
        session.jupyter_client.shutdown_kernel(session.kernel_id)
    except Exception:
        pass
    logger.info(f"Kernel {session.kernel_id} stopped")

    return (
        f"Session {session_id} shutdown successfully. "
        f"Notebook saved at {session.notebook_path}"
    )


@mcp.tool()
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


@mcp.tool()
async def ping() -> dict:
    """Check if JupyterLab is reachable and responding.

    Lightweight health check — no kernel needed. Use this to verify
    the connection before starting a session. In SLURM mode the result
    includes the job's remaining walltime (and a warning when it is
    almost exhausted — save results before the job dies).

    Returns:
        Dict with status, hostname, url, walltime, kernels (mapped to
        their notebooks), active sessions count.
    """
    info = _read_status_file()
    state = info.get("STATE")

    if not info or state is None:
        return {
            "status": "no_server",
            "message": "No JupyterLab server. Call start_server to launch one.",
        }
    if state != "ready":
        return {
            "status": state,
            "message": (
                f"Server not ready (state={state}). "
                "Call wait_for_server to monitor startup."
            ),
        }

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

    if not healthy and info.get("MODE", "slurm") == "slurm" and info.get("JOB_ID"):
        # "Unreachable" alone is useless after a walltime kill — say whether
        # the job itself is gone so the agent knows kernel state is lost.
        try:
            job_state = await asyncio.to_thread(
                slurm.get_job_state, info["JOB_ID"]
            )
        except Exception:
            job_state = None  # squeue unavailable — genuinely unknown
        if job_state == "":
            result["status"] = "job_ended"
            result["message"] = (
                f"SLURM job {info['JOB_ID']} is no longer in the queue — it "
                "likely hit its walltime limit. JupyterLab and all kernel "
                "state are gone (saved notebooks survive). Call start_server "
                "to launch a new server."
            )
        elif job_state:
            result["job_state"] = job_state

    if healthy:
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


@mcp.tool()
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


@mcp.tool(structured_output=False)
async def execute_scratch(code: str, ctx: Context) -> list:
    """Execute code on a temporary kernel for diagnostics (GPU status, etc.).

    Starts a throwaway kernel, runs the code, and shuts it down immediately.
    The code is NOT saved to any notebook and does not affect session state.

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
        return _format_outputs(result["outputs"])
    finally:
        # Runs in a daemon thread: must not block the loop, and must work
        # even when this coroutine is being cancelled (awaiting in a
        # finally during cancellation would raise immediately)
        _shutdown_kernel_in_background(server.client, kernel_id)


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

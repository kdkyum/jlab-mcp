import logging
import os
import random
import re
import secrets
import subprocess
import tempfile
import time
from pathlib import Path

from jlab_mcp import config

logger = logging.getLogger("jlab-mcp")


class SlurmCommandError(RuntimeError):
    """A SLURM command (squeue/scancel) itself failed — job state unknown."""


def random_port() -> int:
    return random.randint(*config.PORT_RANGE)


def generate_token() -> str:
    return secrets.token_hex(24)


def _build_module_commands(modules_str: str) -> str:
    """Build shell commands for loading modules."""
    modules_str = modules_str.strip()
    if not modules_str:
        return "# No modules configured"
    lines = ["module purge"]
    for mod in modules_str.split():
        lines.append(f"module load {mod}")
    return "\n".join(lines)


def _advertised_host_expr(bind_ip: str) -> str:
    """Shell expression written as HOSTNAME in the connection file.

    For a wildcard bind, the MCP server (on the login node) reaches the job by
    the node's hostname, so emit `$(hostname)` for the job script to expand. For
    a concrete bind IP, advertise that exact IP so the client connects to the
    interface we bound.
    """
    if bind_ip.strip() in config.WILDCARD_BIND_IPS:
        return "$(hostname)"
    return bind_ip.strip()


def render_slurm_script(
    port: int,
    token: str,
    connection_file: str,
    notebook_dir: str | None = None,
    log_dir: str | None = None,
    project_dir: str | None = None,
) -> str:
    template = config.get_template_content()
    bind_ip = config.SLURM_BIND_IP
    return template.format(
        port=port,
        token=token,
        connection_file=connection_file,
        notebook_dir=notebook_dir or str(config.SERVER_ROOT_DIR),
        log_dir=log_dir or str(config.LOG_DIR),
        project_dir=project_dir or str(config.PROJECT_DIR),
        partition=config.SLURM_PARTITION,
        gres=config.SLURM_GRES,
        cpus=config.SLURM_CPUS,
        mem=config.SLURM_MEM,
        time=config.SLURM_TIME,
        module_commands=_build_module_commands(config.SLURM_MODULES),
        bind_ip=bind_ip,
        host_expr=_advertised_host_expr(bind_ip),
    )


def parse_sbatch_output(stdout: str) -> str:
    """Parse job ID from sbatch stdout like 'Submitted batch job 12345'.

    Multi-cluster SLURM prints 'Submitted batch job 12345 on cluster x',
    so take the numeric ID rather than the last token.
    """
    match = re.search(r"Submitted batch job (\d+)", stdout)
    if match:
        return match.group(1)
    raise ValueError(f"Cannot parse sbatch output: {stdout!r}")


def parse_squeue_output(stdout: str) -> tuple[str, str]:
    """Parse state and nodelist from squeue output like 'RUNNING ravg1001'."""
    parts = stdout.strip().split()
    if len(parts) >= 2:
        return parts[0], parts[1]
    if len(parts) == 1:
        return parts[0], ""
    return "", ""


def parse_connection_file(path: str | Path) -> dict[str, str]:
    """Parse connection file with KEY=VALUE lines."""
    result = {}
    text = Path(path).read_text()
    for line in text.strip().splitlines():
        line = line.strip()
        if "=" in line:
            key, _, value = line.partition("=")
            result[key.strip()] = value.strip()
    return result


def submit_job(
    notebook_dir: str | None = None,
) -> tuple[str, str, int, str]:
    """Submit a SLURM job for JupyterLab.

    Returns (job_id, connection_file_path, port, token).
    """
    port = random_port()
    token = generate_token()
    # Unique per submission (not just per port) so a stale file from an
    # earlier job that drew the same port can never be read as this job's
    # connection info; also remove any leftover at the same path.
    connection_file = str(
        config.CONNECTION_DIR / f"jupyter-{port}-{token[:8]}.conn"
    )
    Path(connection_file).unlink(missing_ok=True)

    script_content = render_slurm_script(
        port=port,
        token=token,
        connection_file=connection_file,
        notebook_dir=notebook_dir,
    )

    # Write script to temp file and submit
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".sh", delete=False, dir=str(config.LOG_DIR)
    ) as f:
        f.write(script_content)
        script_path = f.name

    try:
        result = subprocess.run(
            ["sbatch", script_path],
            capture_output=True,
            text=True,
            check=True,
        )
        job_id = parse_sbatch_output(result.stdout)
    finally:
        os.unlink(script_path)

    return job_id, connection_file, port, token


def wait_for_job_running(job_id: str, timeout: int = 120) -> str:
    """Wait until SLURM job is RUNNING. Returns the hostname."""
    start = time.time()
    while time.time() - start < timeout:
        result = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%T %N"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip()
            if "Invalid job id" in stderr:
                raise RuntimeError(
                    f"Job {job_id} disappeared from queue (may have failed)"
                )
            # squeue itself failed (e.g. controller timeout) — state is
            # unknown, keep polling rather than declaring the job dead
            logger.warning("squeue failed while waiting for job %s: %s", job_id, stderr)
            time.sleep(3)
            continue
        stdout = result.stdout.strip()
        if not stdout:
            # Job no longer in queue — may have failed
            raise RuntimeError(
                f"Job {job_id} disappeared from queue (may have failed)"
            )
        state, node = parse_squeue_output(stdout)
        if state == "RUNNING" and node:
            return node
        time.sleep(3)
    raise TimeoutError(f"Job {job_id} did not start within {timeout}s")


def wait_for_connection_file(
    path: str | Path, timeout: int = 60, job_id: str | None = None
) -> dict[str, str]:
    """Wait for connection file to appear and have content."""
    p = Path(path)
    required_keys = {"HOSTNAME", "PORT", "TOKEN"}
    start = time.time()
    while time.time() - start < timeout:
        if job_id and not is_job_running(job_id):
            raise RuntimeError(
                f"SLURM job {job_id} is no longer running"
            )
        if p.exists() and p.stat().st_size > 0:
            info = parse_connection_file(p)
            if required_keys <= info.keys():
                return info
        time.sleep(2)
    raise TimeoutError(f"Connection file {path} not ready within {timeout}s")


def cancel_job(job_id: str) -> None:
    """Cancel a SLURM job. Raises SlurmCommandError if scancel fails."""
    result = subprocess.run(["scancel", job_id], capture_output=True, text=True)
    if result.returncode != 0:
        stderr = result.stderr.strip()
        if "Invalid job id" in stderr:
            return  # job already gone — nothing to cancel
        raise SlurmCommandError(
            f"scancel {job_id} failed (rc={result.returncode}): {stderr}"
        )


def get_job_state(job_id: str, retries: int = 3) -> str:
    """Get current state of a SLURM job ('' if the job is not in the queue).

    A nonzero squeue exit code means the answer is UNKNOWN (e.g. transient
    slurmctld timeout), not that the job is gone — retry briefly, then
    raise SlurmCommandError so callers don't mistake a controller hiccup
    for a finished job.
    """
    last_err = ""
    for attempt in range(retries):
        result = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%T"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return result.stdout.strip()
        last_err = result.stderr.strip()
        if "Invalid job id" in last_err:
            return ""  # squeue rejects unknown/expired job IDs with rc=1
        if attempt < retries - 1:
            time.sleep(2)
    raise SlurmCommandError(
        f"squeue failed for job {job_id} after {retries} attempts: {last_err}"
    )


def is_job_running(job_id: str) -> bool:
    """Quick check if job is in RUNNING state.

    On squeue failure the state is unknown — report True (assume still
    running) so polling loops keep waiting instead of declaring a live
    job dead and cancelling/resubmitting it.
    """
    try:
        return get_job_state(job_id) == "RUNNING"
    except SlurmCommandError as e:
        logger.warning("squeue unavailable, assuming job %s still running: %s", job_id, e)
        return True


def parse_slurm_duration(value: str) -> int | None:
    """Parse a SLURM duration ('D-HH:MM:SS', 'HH:MM:SS', 'MM:SS', 'MM')
    into seconds. Returns None for non-durations ('UNLIMITED', 'INVALID',
    'NOT_SET', '')."""
    value = value.strip()
    if not re.fullmatch(r"\d+-\d+(:\d+){0,2}|\d+(:\d+){0,2}", value):
        return None
    days = 0
    if "-" in value:
        day_part, value = value.split("-", 1)
        days = int(day_part)
        parts = [int(p) for p in value.split(":")]
        # After a day count, fields are H / H:M / H:M:S
        parts += [0] * (3 - len(parts))
        hours, minutes, seconds = parts
    else:
        parts = [int(p) for p in value.split(":")]
        if len(parts) == 3:
            hours, minutes, seconds = parts
        elif len(parts) == 2:
            hours = 0
            minutes, seconds = parts
        else:
            hours, minutes, seconds = 0, parts[0], 0  # bare minutes
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def get_job_walltime(job_id: str) -> tuple[str, str] | None:
    """(time_remaining, time_limit) squeue strings for a job, or None if the
    job is not in the queue or squeue failed. Best effort — never raises."""
    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%L|%l"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    parts = line.split("|")
    if len(parts) != 2:
        return None
    return parts[0].strip(), parts[1].strip()


def walltime_info(job_id: str) -> dict | None:
    """Remaining-walltime info dict for a job, or None if unavailable.

    The one schema every caller (ping, start_server, wait_for_server)
    exposes: {job_id, remaining, limit, remaining_seconds?, warning?}.
    warning is set when remaining drops below WALLTIME_WARN_SECONDS.
    Best effort — never raises.
    """
    walltime = get_job_walltime(job_id)
    if walltime is None:
        return None
    remaining, limit = walltime
    result = {"job_id": job_id, "remaining": remaining, "limit": limit}
    remaining_s = parse_slurm_duration(remaining)
    if remaining_s is not None:
        result["remaining_seconds"] = remaining_s
        if remaining_s < config.WALLTIME_WARN_SECONDS:
            result["warning"] = (
                f"SLURM job {job_id} has only {remaining} of walltime left. "
                "When it expires, JupyterLab dies and ALL kernel state is "
                "lost. Save important results to disk now; afterwards a new "
                "server can be started with start_server (saved notebooks "
                "survive, in-memory state does not)."
            )
    return result


def is_job_alive(job_id: str) -> bool:
    """Check if job is in any active SLURM state (PENDING, RUNNING, etc.).

    On squeue failure the state is unknown — report True (assume alive)
    so callers resume waiting rather than submitting a duplicate job.
    """
    try:
        return get_job_state(job_id) != ""
    except SlurmCommandError as e:
        logger.warning("squeue unavailable, assuming job %s alive: %s", job_id, e)
        return True


def cleanup_connection_file(path: str | Path) -> None:
    """Remove a connection file (contains token)."""
    p = Path(path)
    if p.exists():
        p.unlink()

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Test Commands

```bash
# Install/sync dependencies
uv sync

# Install torch separately (GPU support, not in pyproject.toml)
uv pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA
uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.3 # AMD (MI300A)

# Run the MCP server
uv run python -m jlab_mcp

# Run all unit tests (no SLURM required)
uv run python -m pytest tests/ --ignore=tests/test_tools.py -v

# Run a single test
uv run python -m pytest tests/test_notebook.py::TestEditCell::test_edit_negative_index -v

# Run integration tests against a disposable local JupyterLab (no SLURM)
JLAB_MCP_TEST_LOCAL=1 uv run python -m pytest tests/test_live_runs.py tests/test_tools.py -v --timeout=180

# Run integration tests against the project's own server (requires `jlab-mcp start` first)
uv run python -m pytest tests/test_tools.py -v -s --timeout=600
```

## Architecture

MCP server (official `mcp` SDK ≥2.0 `MCPServer`, stdio transport, speaks both the stateless 2026-07-28 protocol and the legacy initialize-handshake protocol) that manages JupyterLab sessions. Supports two modes: **SLURM** (HPC clusters) and **local** (laptops/workstations). Mode is auto-detected (`sbatch` on PATH → SLURM, else local) or set via `JLAB_MCP_RUN_MODE`.

```
Claude Code ↔ stdio ↔ MCP Server ↔ HTTP/WS ↔ JupyterLab (SLURM compute node or local subprocess)
```

Communication happens via:
1. **Status file** — `jlab-mcp start` writes hostname/port/token to a per-project file (`~/.jlab-mcp/servers/{name}-{hash}/server-status`), MCP server reads it. Project is determined by `Path.cwd()` at startup. In the ready state it also carries `SHARED_DIR`/`SHARED_DIR_OK` and, in SLURM mode, `JOB_END` (epoch of the walltime limit).
2. **JupyterLab REST API** — kernel lifecycle (start, stop, list)
3. **Kernel WebSocket** — code execution via Jupyter message protocol v5.3
4. **Shared filesystem** — detached jobs are described, logged, and tracked entirely through files in `JOBS_DIR/<job_id>/` (default `<project>/.jlab-mcp/jobs/`), which the MCP server's host and the JupyterLab host both mount

### Module Roles

- **server.py** — `MCPServer` (mcp SDK 2.x) with tools listed in README.md and one status resource. Passes `_INSTRUCTIONS` (which tool for which lifetime, completion signals, shared directory, walltime) to the client; keep it in step with the tools. Also holds the server-lifetime helpers: `_describe_unreachable` (why a "ready" server does not answer), `_walltime_notice`/`_with_walltime` (warning attached to tool results), and the walltime watchdog (`_auto_restart_tick`, started from `__main__` only when running as the MCP server). Maintains a global `sessions: dict[str, Session]` mapping session IDs to `Session` dataclasses (kernel_id, JupyterLabClient, notebook_path, NotebookManager). All access to `sessions` dict is guarded by `_sessions_lock`.
- **autostart.py** — Lets the MCP server drive `jlab-mcp start` itself (`start_server`/`wait_for_server` tools): persists the per-project run-mode choice (`STATUS_DIR/run-mode`), spawns a detached bootstrap+start pipeline (own session, stdio redirected to `STATUS_DIR/start.log` — never the MCP stdio pipe), bootstraps bare projects (`uv init --bare` + `uv add jupyterlab ipykernel ipywidgets matplotlib numpy` when `.venv/bin/jupyter-lab` is missing; `ipywidgets` silences the tqdm `IProgress` warning on kernel start), and polls the status file (`poll_until_ready`, which also reports queue reason/start estimate while pending). Holds the auto-restart choice (`STATUS_DIR/auto-restart`) and `maybe_auto_restart`, which respawns the start pipeline only for a job that ran into its walltime limit, plus `shared_dir_info`. The CLI remains the sole owner of the startup state machine.
- **jobs.py** — Detached jobs (`start_job` and friends): a shell command or script file run on the JupyterLab host in its own session, independent of every kernel. `create` writes the job directory (`job.json`, generated `run.sh` wrapper, verbatim `command.sh`), `launch` and `cancel` run a short snippet on a throwaway kernel (`_run_on_node`), and everything else (`status`, `read_log`, `wait`, `list_jobs`) only reads files. State is derived, never stored: `exit_code` file → completed/failed/cancelled; PID without exit code → running while the hosting server is alive (`_host_alive`: cached `squeue` lookup, or a PID check in local mode), else lost.
- **slurm.py** — Renders SLURM template, runs `sbatch`/`squeue`/`scancel`, polls for job state and connection file. All SLURM output parsing is string-based (no `jq`). A nonzero squeue/scancel exit raises `SlurmCommandError`; `is_job_running`/`is_job_alive` treat that as "assume alive" so transient controller failures never get a healthy job cancelled. `job_ended` treats terminal states that squeue still lists (`TIMEOUT`, `CANCELLED`, …) the same as an absent job. `get_queue_info`/`describe_queue` give the pending reason and start estimate.
- **local.py** — Local mode: spawns `jupyter lab` as a subprocess, manages PID-based lifecycle. PIDs are verified against `/proc/<pid>/cmdline` before trusting/killing (PID recycling). The token is passed via the `JUPYTER_TOKEN` env var, never argv.
- **jupyter_client.py** — `JupyterLabClient` class: REST API calls (`requests`) for kernel management, WebSocket (`websocket-client`) for code execution. Caches one WebSocket per kernel (`_ws_cache`) to avoid reconnection storms; a cached socket idle >30s (`_PROBE_IDLE_AFTER`) is probed with a kernel_info round trip before an execute_request is trusted to it (idle sockets get silently killed; a send into a half-closed socket "succeeds" while the request vanishes). Executions on the same kernel are serialized via per-kernel locks (`_exec_locks`) — two recv loops on one WS would steal each other's messages. Collects outputs (text/image/error) until kernel goes idle. `execute()` returns `{"outputs", "execution_count"}`; `execute_code()` is the outputs-only wrapper.
- **runs.py** — Background workers, SQLite run records and streamed output capture, durable request-id deduplication, per-kernel reservations, and session mappings. Owner file locks detect MCP-process loss. Unfinished runs become unknown and never rerun automatically.
- **output.py** — Shared metadata, output selection, text truncation, and preview/original image rendering for notebook and run output.
- **notebook.py** — `NotebookManager` class: creates/edits/saves `.ipynb` files with `nbformat`. Handles output conversion (stream stdout/stderr, execute_result, images, errors), cell ID generation, and id-based output updates (`get_cell_id`/`update_cell_outputs_by_id`). All mutating methods are serialized through a lock shared by all managers for the same notebook file — every mutation is a read-modify-write of the file, and concurrent tool calls must not lose each other's changes. `update_cell_outputs*` take an `execution_count` and persist it on the cell and its execute_result outputs. `list_cells` returns a compact all-cells listing; `get_cell_outputs` reads saved outputs back into output dicts. `create_notebook` never overwrites — name collisions get `_2`, `_3`, … suffixes.
- **config.py** — All defaults overridable via `JLAB_MCP_*` environment variables. Directories auto-created on import (token-bearing dirs with mode 0700); paths are symlink-resolved. The project work area (`SHARED_DIR`, `JOBS_DIR` under `<project>/.jlab-mcp/`) is the exception: created on demand by `ensure_work_dirs()`, with a catch-all `.gitignore`.
- **image_utils.py** — Resizes images >2576px on the long edge maintaining aspect ratio (Pillow). Gracefully returns original bytes on error.
- **__main__.py** — CLI entry point: `jlab-mcp start [--debug]`, `stop`, `wait`, `status`, `job list|status|tail|wait|cancel`, `run wait`, or MCP server (no args). Parses `JLAB_MCP_RUN_MODE` for SLURM vs local mode. `job wait` and `run wait` are the commands behind `notify_command`: they block, print the result, and exit.

### Session Lifecycle

`create_notebook` and `open_notebook` operate without a kernel. `start_new_notebook` creates a notebook and kernel while preserving all existing kernels. `start_notebook` reuses a live recorded kernel or creates a fresh one after a successful liveness check confirms its absence. It reports kernel reuse/creation and defaults to compact metadata; cell source is opt-in. Session mappings persist in the run store across MCP restarts. Restart kernel: `shutdown_session` + `start_notebook(same_path)`. The MCP server does **not** own the startup state machine — `jlab-mcp start` handles job submission and writes the status file. It can be run manually, or launched by the agent via the `start_server` tool (spawns it detached; asks the user local-vs-slurm on first use — plus SLURM walltime/resources, grounded in a live `sinfo` partition survey (`survey_slurm_partitions`) included in the `mode_required` response, forwarded as `JLAB_MCP_SLURM_*` env to the child — choices saved in `STATUS_DIR/run-mode` and `STATUS_DIR/slurm-options`; `JLAB_MCP_RUN_MODE` env overrides the mode) followed by `wait_for_server` (progress keepalives; auto-resumes a lapsed SLURM queue wait with the saved options). Shutdown: stop kernel only (SLURM job stays alive). `jlab-mcp start`/`stop` are serialized per project via an flock; the status file is written atomically with mode 0600. A queue-wait timeout leaves the job queued and the status `pending` (rerun `start` or let `wait_for_server` resume); a readiness timeout after the job is running cancels the job.

Server end: a SLURM job that left the queue is reported as such (`_describe_unreachable`), with walltime named as the cause when the state is `TIMEOUT` or `JOB_END` has passed. With auto-restart on, that walltime case respawns `jlab-mcp start` with the saved options: immediately from the watchdog if a tool was used within `AUTO_RESTART_IDLE_SECONDS`, otherwise on the next tool call that needs the server. A job that ended early is never resubmitted automatically.

## Key Constraints

- `nbformat` v5+ requires cell IDs — `clean_notebook()` ensures they exist, never removes them
- `torch` is installed separately via `uv pip install` (not in pyproject.toml dependencies)
- The SLURM template at `src/jlab_mcp/jupyter_slurm.sh.template` uses Python `.format()` placeholders (curly braces)
- All SLURM settings (partition, GPU, modules, etc.) are configurable via `JLAB_MCP_*` env vars — see README.md
- `server.py` validates notebook paths against `NOTEBOOK_DIR` to prevent path traversal
- Connection files are created with `umask 077`, unique per submission (`jupyter-{port}-{token[:8]}.conn`), and removed once the server is ready and on `jlab-mcp stop`/error paths
- Tokens never appear on command lines (world-readable `/proc/<pid>/cmdline`) — they travel via the `JUPYTER_TOKEN` env var and 0600 files only
- `execute_code`, `run_cell`, and `run_cells` use durable background runs and `_wait_for_run` to send cell-completion progress every 15 seconds. `start_run` returns immediately. `execute_scratch` still uses `_run_with_progress` on a temporary kernel.
- Network-bound sync work inside async tools goes through `asyncio.to_thread` — blocking the event loop starves the progress keepalives of concurrent executions
- Notebook execution snapshots stable cell IDs and exact source hashes. `update_cell_outputs_by_id` compares the executed hash with current source before attaching output. Mismatches remain in run history; save failures have structured fields and never discard captured output.
- Document editing accepts session IDs or notebook paths and never starts a kernel. Stable cell IDs and optional expected_source_hash checks prevent stale index/revision edits. Identical-source edits preserve outputs. Batch edits validate all operations before one save.
- Tools are registered with `@_tool(...)` (server.py), never `@mcp.tool(...)` directly. mcp SDK >= 2.1 forwards only the message of a `ToolError`; any other exception reaches the client as a bare "Error executing tool <name>", which would hide every instruction this server puts in its errors ("Call start_server", the walltime explanation). `_tool` re-raises failures as `ToolError` with their text and returns the original function, so module-level tools still raise their own exception types.
- Tools returning `Image` objects must use `@_tool(structured_output=False)` and return `list` — the SDK then serializes each element as its own content block (`Image` → `ImageContent`)
- The `mcp` SDK is ≥2.0 (protocol 2026-07-28 + legacy era). `@_tool()` returns the original function (tests call tools directly, no `.fn` unwrapping); `Context`/`Image` import from `mcp.server.mcpserver`; `ctx.report_progress` is a no-op when the client sends no `progressToken`
- `_sessions_lock` must guard all reads/writes to the `sessions` dict; `_server` reads outside `_get_or_start_server` snapshot it under `_server_lock` (thread safety for concurrent tool calls)
- Kernel death is detected through restarting/dead broadcasts, changed kernel session identities, or confirmed kernel removal; a WebSocket close alone is a connection failure; the cached WS is evicted on death so buffered death broadcasts can't poison the next execution. A 404 channels handshake returns `KernelGone`. A death broadcast surfacing during the idle-socket probe also reports `KernelDied` (never silently executes on a restarted, state-less kernel)
- A failed connection can be retried before sending code. After any execute_request send attempt, never automatically resend. No parented reply plus an idle kernel is uncertain, not proof of non-delivery. Reconnection listens under the existing request ID and marks capture incomplete.
- Transient connection and monitoring-timeout errors stay in run history/status, never as fake Python output in the notebook. Partial notebook output carries capture-completeness metadata.
- Only cancel_run or foreground execution cancellation requests interruption of a managed run. Status/output query cancellation and timeout never control execution. A per-cell monitoring timeout leaves computation alone and keeps the kernel reserved with state unknown.
- Whole-run kernel reservations reject competing MCP execution with state busy and active_run_id. Scratch/resource kernels remain independent. Reservations do not govern direct JupyterLab execution.
- MCP-process loss preserves committed output and session mappings. Current kernel code may continue, but remaining cells are not dispatched. Recovery reports unknown and does not rerun code. A run ID cannot recover messages never received and committed.
- `_run_with_progress()` accepts `progress`/`total` kwargs: `total=0` (default) reports elapsed seconds, `total>0` reports caller-provided cell-level progress
- Detached jobs must not depend on a kernel: the wrapper is spawned with `start_new_session=True` (a kernel's shutdown terminates its own process group), and status/log/wait never start a kernel or call JupyterLab. They must keep working after the server is gone.
- The job wrapper traps TERM/INT/HUP with a handler, not `SIG_IGN` (children inherit ignored signals), so `cancel_job` ends the job while the wrapper still records the exit code. Cancellation targets processes by `JLAB_MCP_JOB_ID` in `/proc/<pid>/environ`, never by a bare PID (recycling).
- A job's `command` text is written verbatim to `command.sh`; it is never interpolated into another shell string. Script paths and arguments go through `shlex.quote`.
- "Lost" requires affirmative evidence that the hosting server ended (`job_ended` state from squeue, or a dead PID in local mode). A failed squeue call means unknown, and the job stays `running`.
- MCP cannot push into the client's conversation. Completion is signalled by something that ends: `wait_for_job`/`wait_for_run` (blocking tools) or `notify_command` (a blocking CLI for the client's background shell). All of them only read. A timed-out or cancelled wait never affects the job or run.
- Paths handed to the node (job dir, cwd, script) are verified on the node before launch; a path the node cannot see becomes `launch_failed` with the path named, not a silent failure inside the log.
- `_with_walltime` must never raise or call squeue per tool call: it reads `JOB_END` from the status file (one cached squeue lookup only for status files that lack it).
- Auto-restart is opt-in and applies only to walltime expiry; the watchdog acts only for a recently used session so an idle one cannot keep consuming allocations.
- `start_server` never blocks and never inherits stdio: the bootstrap+`jlab-mcp start` pipeline is spawned with `start_new_session=True` and output redirected to `STATUS_DIR/start.log` (0600) — the MCP server's stdout IS the stdio transport, and in local mode the spawned process is JupyterLab's parent and must outlive the MCP server. `wait_for_server` is the blocking monitor (runs `poll_until_ready` via `_run_with_progress`); it treats `error`/`terminated` states as stale while a start attempt is in flight (`start_in_flight()`)

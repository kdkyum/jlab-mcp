# How jlab-mcp Works: Step-by-Step

jlab-mcp supports two modes: **SLURM** (HPC clusters) and **local** (laptops/workstations). `jlab-mcp start` auto-detects the mode: SLURM if `sbatch` is on PATH, local otherwise. The `start_server` MCP tool instead asks the user once per project and saves the answer. `JLAB_MCP_RUN_MODE=local|slurm` overrides both.

## 1. Start JupyterLab (`jlab-mcp start`)

The startup state machine lives in one place, the `jlab-mcp start` command. It can be run by hand in a separate terminal:

```bash
jlab-mcp start
```

or by the agent: the `start_server` tool spawns the same command as a detached background process (bootstrapping the project's `.venv` first if it has none), and `wait_for_server` polls the status file that the command writes. Either way the steps below are the same.

### SLURM Mode

On an HPC cluster, this runs on the **login node** and does the following:

#### 1a. Generate Connection Details

```python
# slurm.py → submit_job()
port = random.randint(18000, 19000)      # e.g. 18432
token = secrets.token_hex(24)             # e.g. "a3f8b2c1..."
# Unique per submission: port plus the first 8 characters of the token
connection_file = "~/.jlab-mcp/connections/jupyter-18432-a3f8b2c1.conn"
```

The project's shared and jobs directories (`.jlab-mcp/shared`, `.jlab-mcp/jobs`) are created at this point, on the login node, so the compute node can confirm that it sees them.

#### 1b. Render the SLURM Script

The template (`jupyter_slurm.sh.template`) is filled in:

```bash
#!/bin/bash
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=125000
...

module purge
module load cuda/12.6

# cwd's .venv, put on PATH (kernels and jobs inherit it)
export VIRTUAL_ENV="/shared/fs/my-project/.venv"
export PATH="/shared/fs/my-project/.venv/bin:$PATH"

export JUPYTER_TOKEN="a3f8b2c1..."

# Scratch directory both nodes should see; check it from this side
export JLAB_MCP_SHARED_DIR="/shared/fs/my-project/.jlab-mcp/shared"
[ -d "$JLAB_MCP_SHARED_DIR" ] && [ -w "$JLAB_MCP_SHARED_DIR" ] && SHARED_DIR_OK=yes || SHARED_DIR_OK=no

# Write connection info immediately
umask 077
echo "HOSTNAME=$(hostname)" > ~/.jlab-mcp/connections/jupyter-18432-a3f8b2c1.conn
echo "PORT=18432" >> ...
echo "TOKEN=a3f8b2c1..." >> ...
echo "SHARED_DIR_OK=$SHARED_DIR_OK" >> ...

jupyter lab --no-browser --ip=0.0.0.0 --port=18432 ...
# (token comes from the exported JUPYTER_TOKEN env var — never argv,
#  which is world-readable via /proc/<pid>/cmdline on shared nodes)
```

This is submitted via `sbatch`.

#### 1c. Wait for SLURM Job (up to `JLAB_MCP_QUEUE_TIMEOUT`, default 5 min)

```
SLURM job 24215408 submitted, waiting in queue...
```

Polls `squeue` every 3 seconds until the job state is `RUNNING`. If the queue is slow, the wait times out but the job **stays queued** and the status stays `pending` — rerun `jlab-mcp start` to resume waiting (the job is never cancelled just for being queued). `wait_for_server` resumes a lapsed wait by itself.

While the job is pending, `wait_for_server`, `ping`, `jlab-mcp wait`, and `jlab-mcp status` report why it is waiting and when SLURM expects to start it, read from `squeue -o "%T|%r|%S"`:

```
SLURM job 24215408 PENDING (reason: Priority, estimated start: 2026-11-28T21:03:00)
```

The estimate appears only after the backfill scheduler has planned the job. Until then the reason is reported without a time.

#### 1d. Wait for Connection File (up to `JLAB_MCP_READY_TIMEOUT`, default 2 min)

The SLURM script on the compute node writes hostname/port/token to the shared filesystem. The login node polls until the file appears. Once the server is ready, the connection file is deleted (the token then lives only in the 0600 status file). If this times out while the job is running, the job is cancelled so it doesn't burn its allocation unreachable.

#### 1e. Wait for JupyterLab (up to `JLAB_MCP_READY_TIMEOUT`, default 2 min)

```python
requests.get("http://ravg1011:18432/api/status", headers={"Authorization": "token a3f8b2c1..."})
```

#### 1f. Write Status File

When ready, writes the per-project status file. The path is derived from the current working directory:

```
~/.jlab-mcp/servers/{project_name}-{sha256(cwd)[:12]}/server-status
```

This means each project directory gets its own isolated JupyterLab instance. Both `jlab-mcp start` and the MCP server use `Path.cwd()` to determine which status file to use.

```
STATE=ready
JOB_ID=24215408
HOSTNAME=ravg1011
PORT=18432
TOKEN=a3f8b2c1...
SHARED_DIR=/shared/fs/my-project/.jlab-mcp/shared
SHARED_DIR_OK=yes
JOB_END=1796074981
```

`SHARED_DIR_OK` is the compute node's answer from the connection file. `JOB_END` is the epoch time at which the job reaches its walltime limit, computed once from `squeue`'s remaining time. With it the MCP server can warn ahead of the limit, and afterwards tell a walltime kill from a crash, without calling `squeue` on every tool call.

Terminal output:

```
SLURM job 24215408 submitted, waiting in queue...
Job running on ravg1011, JupyterLab starting...
JupyterLab ready at http://ravg1011:18432
Walltime: 3:59:21 remaining (limit 4:00:00)
Shared directory (login + compute node): /shared/fs/my-project/.jlab-mcp/shared
```

### Local Mode

On machines without SLURM, `jlab-mcp start` spawns JupyterLab as a local subprocess:

#### 1a. Generate Port and Token

```python
# local.py → start_jupyter_local()
port = random.randint(18000, 19000)
token = secrets.token_hex(24)
```

#### 1b. Spawn JupyterLab Subprocess

```python
subprocess.Popen([python, "-m", "jupyter", "lab",   # the project's .venv Python if present
    "--ip=0.0.0.0", "--port=18432",                 # JLAB_MCP_LOCAL_BIND_IP
    "--no-browser", "--ServerApp.port_retries=0",
    "--notebook-dir=<project root>"],               # JLAB_MCP_SERVER_ROOT_DIR
    env={**os.environ, "JUPYTER_TOKEN": token,      # token via env, not argv
         "JLAB_MCP_SHARED_DIR": "<project>/.jlab-mcp/shared"})
```

JupyterLab listens on all interfaces by default; the MCP server, on the same machine, connects over loopback.

Logs are written to `~/.jlab-mcp/logs/jupyter-local-18432.log`.

#### 1c. Wait for Health Check (up to 1 min)

Polls `GET /api/status` every second. Also checks `proc.poll()` to detect early crashes.

#### 1d. Write Status File

Same format as SLURM mode, with `MODE=local` and `PID=` instead of `JOB_ID=`:

```
STATE=ready
MODE=local
PID=12345
HOSTNAME=127.0.0.1
PORT=18432
TOKEN=a3f8b2c1...
SHARED_DIR=/home/me/my-project/.jlab-mcp/shared
SHARED_DIR_OK=yes
```

The process stays in the **foreground** — press Ctrl+C to stop. When the agent starts it through `start_server`, the same process runs detached, with its output in `STATUS_DIR/start.log`.

Terminal output:

```
JupyterLab starting (PID 12345)...
JupyterLab ready at http://127.0.0.1:18432 (PID 12345)
Press Ctrl+C to stop.
```

The MCP server reads this same status file to connect, regardless of mode.

## 2. MCP Server Connects

When Claude Code starts, it reads your `.mcp.json` and spawns `jlab-mcp` (no args = MCP server mode). The MCP server communicates with Claude Code over **stdin/stdout pipes** and advertises the tools listed in [README.md](README.md#mcp-tools), plus one status resource.

The MCP server **does not own the startup state machine**. It reads the status file written by `jlab-mcp start` to find the running JupyterLab, and when asked to start a server it spawns that same command (`start_server`) and watches the status file (`wait_for_server`). Its direct SLURM calls are read-only `squeue`/`sinfo` queries: remaining walltime, queue state, whether the job still exists, and the partition survey shown on first use.

On connection the server also sends the client its `instructions`: which tool fits which kind of work, how completion signals work, where shared files go, and how walltime is handled.

### Diagnostic Tools (no session required)

**`ping`** — Lightweight health check that reads the status file and calls `GET /api/status` on JupyterLab. No kernel needed. Returns connection status, hostname, the remaining walltime, the shared directory, the kernels with their notebooks, and the active session count.

```python
# Reads status file → one HTTP GET and one squeue call in parallel → returns dict
{"status": "ok", "hostname": "ravg1011", "url": "http://ravg1011:18432", "healthy": true,
 "active_sessions": 1,
 "walltime": {"job_id": "24215408", "remaining": "3:12:40", "limit": "4:00:00", "remaining_seconds": 11560},
 "auto_restart": false,
 "shared_dir": {"path": "/shared/fs/my-project/.jlab-mcp/shared", "env_var": "JLAB_MCP_SHARED_DIR",
                "visible_on_compute_node": true, "note": "..."},
 "kernels": [{"id": "...", "state": "idle", "session_id": "ab12cd34", "notebook_path": "..."}]}
```

Other statuses: `no_server`, `pending`/`starting` (with `queue` details while pending), `unreachable`, and `job_ended` once the SLURM job has left the queue.

### Resource Monitoring

**`check_resources`** — Runs a lightweight script on a throwaway kernel to report CPU, memory, and GPU usage without polluting session state:

```python
check_resources()
# Returns:
{
    "cpu": {"count": 18, "load_1m": 0.5, "load_5m": 0.3, "load_15m": 0.2},
    "memory": {"total_mb": 125000, "used_mb": 8500, "available_mb": 116500, "percent_used": 6.8},
    "gpu": [{"index": 0, "name": "NVIDIA A100-SXM4-80GB", "memory_used_mb": 2048,
             "memory_total_mb": 81920, "utilization_percent": 35, "temperature_c": 42}]
}
```

This uses a **throwaway kernel** (like `execute_scratch`) so it doesn't pollute your session's namespace. It reads `/proc/meminfo` for memory, `os.getloadavg()` for CPU, and `nvidia-smi` for GPU. No session required — only needs a running JupyterLab server.

## 3. Notebook and kernel attachment

`create_notebook` creates a document on the shared filesystem. `open_notebook` reads a document. Neither operation contacts JupyterLab. Editing tools can use the notebook path directly.

`start_new_notebook` creates the document and calls `start_notebook` to attach a kernel. Other kernels stay running. `start_notebook` first checks in-memory and durable session mappings for that notebook and server. It verifies the recorded kernel against JupyterLab's kernel list. A successful match reuses the kernel; a confirmed absence creates a fresh one. A failed liveness request does not create a replacement.

The response contains session and kernel IDs, the notebook path, kernel reuse/creation flags, status, and cell count. Cell summaries or complete source are opt-in.

## 4. Execution and captured output

`start_run` reads the notebook once and snapshots stable cell IDs, indices, source, and SHA-256 source hashes. A SQLite transaction records the run and reserves the kernel before its worker starts. A unique request identifier prevents duplicate starts, including concurrent retries and retries after an MCP restart. Another MCP execution on that kernel receives a busy response until the whole run finishes or its uncertainty is explicitly resolved.

The worker is a daemon thread owned by the MCP process. The tool call returns the run ID while the worker executes cells in order. `run_cell`, `run_cells`, and `execute_code` use the same worker and wait for its result, sending MCP progress notifications during the wait. The SDK can suppress those notifications when the client supplies no progress token; run-status queries do not depend on notification support.

### Kernel messages

The client sends one `execute_request` for each selected cell. It stores the request identity before attempting the send, then receives messages with that request's parent ID. It records kernel acknowledgement separately from the matching idle message, so status distinguishes cells started from cells completed. Stream text, images, errors, execution counts, and completion events update durable records as they arrive. A long cell's elapsed time and latest output remain queryable without notebook instrumentation.

The client preserves its session identity when reconnecting and listens for the existing request. It never resends code after an attempted delivery. A missing acknowledgement followed by an idle kernel is ambiguous: the cell may have completed before its replies were lost. Any connection gap leaves `output_capture_complete=false`, even when a subsequent idle message establishes completion. This follows the parent-message and session-identity distinctions in the [Jupyter messaging specification](https://jupyter-client.readthedocs.io/en/stable/messaging.html#general-message-format).

A restarting/dead broadcast, changed kernel session identity, or a confirmed missing kernel reports kernel death. A closed WebSocket alone reports a connection problem, not loss of all kernel state. Python exceptions have a separate error kind.

### Notebook attachment and history

The durable store keeps each execution's exact source and captured original outputs. The notebook writer looks up the current cell by stable ID and compares its current source hash with the executed hash. A moved cell receives its own result. A changed cell keeps its new source and current outputs; the old result remains in run history with `source_mismatch=true`. Save failures are reported separately from execution failures and do not discard captured output.

`get_cell_output` reads attached notebook output. `get_run_output` reads the durable capture, including partial output and results from an older source revision. Both can list output metadata, select an individual output or range, and return a preview or original image. Resizing affects only the returned preview.

### Cancellation and process loss

Status and output requests are reads. Their timeout or cancellation does not interrupt a run. `cancel_run` sets a durable cancellation flag. The worker observes that flag, sends an interrupt after its own request has been sent, and captures the resulting output. A confirmed idle message ends the cancellation. If completion cannot be confirmed, the run stays unknown and keeps its kernel reservation. Foreground execution cancellation also sets this flag.

Run records and outputs use SQLite commits with `synchronous=FULL` under the project's status directory. Each monitor holds an operating-system file lock identifying its ownership. The lock is released when its process dies, so recovery does not confuse a reused process ID with the original monitor.

After an MCP-process crash, another MCP process can query committed output and reuse recorded live kernels. It marks unfinished runs unknown and does not dispatch their remaining cells. The current cell may continue in JupyterLab. Neither a run ID nor a source snapshot recovers output messages that were never received and committed.

## 5. Detached jobs

`execute_scratch` and notebook cells run inside a kernel, and a kernel that shuts down terminates the processes in its process group. A process backgrounded from `execute_scratch` therefore dies when the call returns. `start_job` exists for work that must not depend on any kernel.

### Launch

The MCP server (login node) first writes a job directory on the shared filesystem:

```
.jlab-mcp/jobs/job_1a2b3c4d/
    job.json       request, working directory, hosting server, PID
    run.sh         generated wrapper
    command.sh     the command text, verbatim (command jobs only)
    output.log     stdout + stderr
    pid            written by the wrapper when it starts
    exit_code      written by the wrapper when the job ends
```

It then starts a throwaway kernel and has it run a few lines that spawn the wrapper in a **new session**, and shuts the kernel down again:

```python
subprocess.Popen(["/bin/bash", "<job_dir>/run.sh"], stdin=subprocess.DEVNULL,
                 stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
```

The new session is what detaches the job: it is outside the kernel's process group, so the kernel's shutdown does not reach it. The kernel is only the means of getting onto the node. The job's environment is the kernel's (project venv, modules, GPU) minus kernel-only variables (`MPLBACKEND`, forced colors, `JUPYTER_TOKEN`), plus `PYTHONUNBUFFERED=1`, `JLAB_MCP_JOB_ID`, `JLAB_MCP_JOB_DIR`, and the caller's `env`.

Before spawning, the snippet checks from the node's side that the job directory, the working directory, and the script exist. A path that only exists on the login node (such as `/tmp/...`) comes back as `launch_failed` with that path named.

A `command` is written verbatim to `command.sh` and run with bash, so the text needs no escaping beyond the JSON string of the tool call. A `script_path` becomes one quoted command line in the wrapper: `"$JLAB_MCP_PYTHON" -u script.py args...` for `.py` (the kernel's interpreter), `bash script.sh args...` for shell scripts, or the file itself.

### Status without the node

The wrapper records the job's exit code:

```bash
trap ':' TERM INT HUP          # a handler, not SIG_IGN: children keep default signal handling
echo "$$" > "$JOB_DIR/pid"
cd <cwd> || finish 126
<the job>
finish $?                      # writes exit_code atomically
```

`get_job_status`, `get_job_output`, `wait_for_job`, `list_jobs`, and the `jlab-mcp job` commands read these files from the login node. They start no kernel and still work when JupyterLab is gone. A job with a PID and no exit code is `running` as long as its host is alive. For SLURM that is one `squeue` lookup of the hosting job, cached for 20 seconds; in local mode it is a PID check. If the host has ended, the job is `lost`: a walltime kill takes the wrapper down with everything else, so nothing could record an exit code. A failed `squeue` call counts as unknown, not as dead.

### Cancel

`cancel_job` goes back to the node through another throwaway kernel. It finds the job's processes by the `JLAB_MCP_JOB_ID` in their environment (`/proc/<pid>/environ`), which cannot match a recycled PID and also reaches descendants that changed process group. They get SIGTERM, and SIGKILL after the grace period. The wrapper's signal handler lets it outlive the SIGTERM long enough to record the exit code.

### Completion

Nothing in MCP lets a server interrupt the client's conversation, so completion is signalled by something that ends. `wait_for_job` is a tool call that returns when the job does. `notify_command` (`jlab-mcp job wait <job_dir>`) is the same wait as a shell command, meant for a client's background shell, which reports when a command exits. `start_run` returns the equivalent `jlab-mcp run wait <run_id>`, which polls the run store. All of them only read.

## 6. Walltime and server loss

The status file's `JOB_END` makes the remaining walltime a subtraction. Every execution, run, and job tool result passes through a check that adds `walltime_warning` once less than `JLAB_MCP_WALLTIME_WARN_SECONDS` (default one hour) remain. A status file written by an older CLI has no `JOB_END`; then the first check costs one `squeue` call and the answer is cached.

When JupyterLab stops answering, the server asks `squeue` whether the job still exists before reporting anything. A job in a terminal state (`TIMEOUT`, `CANCELLED`, ...) or no longer listed is reported as ended, with the cause: walltime if the state is `TIMEOUT` or the recorded limit has passed, an early end otherwise.

With auto-restart enabled (`start_server(auto_restart=true)`, saved in `STATUS_DIR/auto-restart`), a job that ended at its walltime limit is resubmitted by spawning `jlab-mcp start` with the saved options, the same path `start_server` takes. Two triggers exist:

- A watchdog thread in the MCP server checks once a minute. It resubmits as soon as the limit has passed and the job has left the queue, but only if a tool was used within `JLAB_MCP_AUTO_RESTART_IDLE_SECONDS`.
- Otherwise the next tool call that needs the server triggers the resubmission and tells the agent to call `wait_for_server`.

A job that ended early is never resubmitted automatically, since repeating a cancelled or crashing configuration could loop.

## 7. Shutdown and Cleanup

### 7a. `shutdown_session` — Kills Kernel Only

```python
requests.delete("http://ravg1011:18432/api/kernels/kernel-uuid-1234")
```

The **kernel** is stopped, but the **SLURM job stays alive** for other sessions. The notebook is preserved. Detached jobs are not affected.

### 7b. User Exits Claude Code

When Claude Code terminates, it kills the MCP server process. Kernels and detached jobs keep running on the JupyterLab server (the MCP server has no shutdown hook), and the SLURM job is untouched. `start_new_notebook` preserves those kernels. Durable session mappings let `start_notebook` reconnect to them. Unfinished run records become unknown. Job status stays readable from the job directories. `jlab-mcp stop` stops the server, its kernels, and its jobs.

### 7c. `jlab-mcp stop` — Stops JupyterLab

When you're done for the day:

```bash
jlab-mcp stop
```

- **SLURM mode**: runs `scancel` and removes the status file
- **Local mode**: sends `SIGTERM` to the subprocess and removes the status file (or just press Ctrl+C in the `jlab-mcp start` terminal)

### 7d. Kernel Death (OOM / Crash)

If a kernel dies during execution (CUDA OOM, segfault, etc.), JupyterLab auto-restarts the kernel process. A `status: restarting` broadcast or a changed kernel session identity reports `KernelDied`. A closed connection without that evidence remains a connection failure. All in-memory state (variables, models, imports) is lost — start a new session to continue.

### 7e. Server Death (Walltime / Preemption / Crash)

If JupyterLab terminates while using Claude Code (SLURM walltime, preemption, or local process crash), the next MCP tool call that needs it fails with a message naming the cause when it can be determined (see [Walltime and server loss](#6-walltime-and-server-loss)):

```
SLURM job 24215408 is no longer in the queue — it reached its walltime limit. JupyterLab,
all kernel state, and any start_job jobs running on it are gone (saved notebooks, job logs
and files on disk survive). Call start_server to launch a new server.
```

The agent calls `start_server` (or you run `jlab-mcp start`) to get a new server; with auto-restart on, the replacement is submitted automatically. Notebooks, run history, and job logs remain. In-memory kernel state does not.

## Summary Diagram

### SLURM Mode

```
Terminal 1 (login node)              Shared FS                Compute Node (ravg1011)
-------------------                  ---------                -----------------------

jlab-mcp start
  |
  | sbatch script.sh ------------------------------------------------> SLURM schedules job
  | squeue (poll) <--------------------------------------------------- job starts
  |                               connection file <------------------- writes hostname/port/token
  | read file <-----------------------+                                |
  | GET /api/status -------------------------------------------------> JupyterLab ready
  | writes server-status
  v
"JupyterLab ready at http://ravg1011:18432"


Terminal 2 (login node)
-------------------

claude (starts Claude Code)
  | stdin/stdout
  v
MCP Server starts
  | reads server-status
  |
  |-- Claude calls start_new_notebook
  |   POST /api/kernels -----------------------------------------------> kernel-1 started
  |   create notebook.ipynb
  |
  |-- Claude calls execute_code
  |   WS execute_request ----------------------------------------------> runs code on GPU
  |   <- stream/display_data <-------------------------------------------+
  |   save cell ----------------------> notebook.ipynb
  |
  |-- Claude calls start_job
  |   write job dir ------------------> .jlab-mcp/jobs/job_x/
  |   temp kernel: spawn run.sh in a new session ----------------------> job runs, kernel exits
  |                                   output.log, exit_code <------------ job writes
  |   get_job_status / wait_for_job
  |   read files <--------------------+
  |
  |-- User exits Claude Code
  |   MCP server stops (kernels and jobs keep running, SLURM job stays alive)
  v


Terminal 1
-------------------

jlab-mcp stop
  | scancel 24215408 -------------------------------------------------> SLURM job cancelled
  v
Done
```

### Local Mode

```
Terminal 1                               Local Machine
-------------------                      -------------

jlab-mcp start
  |
  | subprocess.Popen("jupyter lab") --> JupyterLab starts (PID 12345)
  | GET /api/status (poll) <----------- responds when ready
  | writes server-status
  v
"JupyterLab ready at http://127.0.0.1:18432 (PID 12345)"
"Press Ctrl+C to stop."
  | (blocks in foreground)


Terminal 2
-------------------

claude (starts Claude Code)
  | stdin/stdout
  v
MCP Server starts
  | reads server-status (same format, MODE=local)
  |
  |-- Claude calls start_new_notebook
  |   POST /api/kernels ----------------> kernel-1 started
  |   create notebook.ipynb
  |
  |-- Claude calls execute_code
  |   WS execute_request ----------------> runs code locally
  |   <- stream/display_data <-----------+
  |   save cell --> notebook.ipynb
  |
  |-- User exits Claude Code
  |   MCP server stops (kernels keep running, JupyterLab stays alive)
  v


Terminal 1
-------------------

Ctrl+C (or jlab-mcp stop from another terminal)
  | SIGTERM to PID 12345 --> JupyterLab stopped
  v
Done
```

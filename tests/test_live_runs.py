"""Run with JLAB_MCP_TEST_LOCAL=1 against a disposable local JupyterLab."""

import asyncio
import json
import os
import time

import pytest

from jlab_mcp import server

pytestmark = pytest.mark.skipif(
    os.environ.get("JLAB_MCP_TEST_LOCAL") != "1",
    reason="Set JLAB_MCP_TEST_LOCAL=1 for isolated live kernel tests",
)


class Context:
    async def report_progress(self, **kwargs):
        pass


def wait_for(run_id, predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = server.get_run_status(run_id, include_cells=True)
        if predicate(status):
            return status
        time.sleep(0.02)
    raise AssertionError(server.get_run_status(run_id, include_cells=True))


def done(run_id):
    return wait_for(
        run_id,
        lambda status: status["state"] not in ("queued", "running", "cancelling"),
    )


@pytest.fixture
def session():
    opened = server.start_new_notebook("background_live")
    yield opened
    server.shutdown_session(opened["session_id"])


def test_background_progress_and_retry_execute_once(session):
    sid = session["session_id"]
    inserted = server.add_code_cell(
        sid,
        "import time\ncounter = globals().get('counter', 0) + 1\nprint('started', flush=True)\ntime.sleep(2)\nprint(counter)",
    )
    before = time.monotonic()
    run = server.start_run(sid, request_id="live-idempotent")
    assert time.monotonic() - before < 1
    progress = wait_for(
        run["run_id"], lambda status: "started" in status["latest_output"]
    )
    assert progress["started_code_cells"] == 1 and progress["completed_code_cells"] == 0
    assert "started" in str(server.get_run_output(run["run_id"]))
    assert (
        server.start_run(sid, request_id="live-idempotent")["run_id"] == run["run_id"]
    )
    result = done(run["run_id"])
    assert result["state"] == "completed" and result["outputs_saved"]
    assert result["cells"][0]["execution_count"] == 1
    assert inserted["execution_count"] is None
    contents = server.get_cell(sid, cell_id=inserted["cell_id"])
    assert contents["execution_count"] == 1


def test_new_notebook_preserves_variables_and_insert_does_not_execute(session):
    sid = session["session_id"]
    asyncio.run(
        server.execute_code(
            sid, "model_state = object()\nsaved_id = id(model_state)", ctx=Context()
        )
    )
    inserted = server.add_code_cell(sid, "raise RuntimeError('must not execute')")
    assert inserted["execution_count"] is None
    other = server.start_new_notebook("independent_kernel")
    try:
        response = asyncio.run(
            server.execute_code(
                sid, "print(id(model_state) == saved_id)", ctx=Context()
            )
        )
        assert "True" in str(response)
        assert json.loads(response[0])["execution_count"] == 2
        attached = server.start_notebook(session["notebook_path"])
        assert attached["kernel_reused"]
    finally:
        server.shutdown_session(other["session_id"])


def test_running_cell_move_and_source_edit(session):
    sid = session["session_id"]
    cell = server.add_code_cell(
        sid,
        "import time\nprint('started', flush=True)\ntime.sleep(1)\nprint('old result')",
    )
    server.add_code_cell(sid, "print('untouched')")
    run = server.start_run(sid, cell_ids=[cell["cell_id"]])
    wait_for(run["run_id"], lambda status: "started" in status["latest_output"])
    server.batch_edit(
        session["notebook_path"],
        [
            {"op": "move", "cell_id": cell["cell_id"], "to_index": 1},
            {"op": "edit", "cell_id": cell["cell_id"], "source": "print('new source')"},
        ],
    )
    status = done(run["run_id"])
    assert status["source_mismatches"] == [cell["cell_id"]]
    current = server.get_cell(sid, cell_id=cell["cell_id"])
    assert current["index"] == 1 and current["output_count"] == 0
    assert "old result" in str(server.get_run_output(run["run_id"]))


def test_explicit_cancel_captures_interrupt_and_keeps_kernel(session):
    sid = session["session_id"]
    server.add_code_cell(
        sid, "import time\nprint('started', flush=True)\ntime.sleep(30)"
    )
    server.add_code_cell(sid, "unexpected = True")
    run = server.start_run(sid)
    wait_for(run["run_id"], lambda status: "started" in status["latest_output"])
    competing = asyncio.run(server.run_cell(sid, 1, ctx=Context()))
    assert json.loads(competing[0])["state"] == "busy"
    server.cancel_run(run["run_id"])
    status = done(run["run_id"])
    assert status["state"] == "cancelled"
    assert status["started_code_cells"] == 1
    result = asyncio.run(
        server.execute_code(sid, "print('unexpected' in globals())", ctx=Context())
    )
    assert "False" in str(result)


def test_connection_drop_never_reexecutes(session):
    sid = session["session_id"]
    server.add_code_cell(
        sid,
        "import time\ncounter = globals().get('counter', 0) + 1\nprint('started', flush=True)\ntime.sleep(2)\nprint(counter)",
    )
    run = server.start_run(sid)
    wait_for(run["run_id"], lambda status: "started" in status["latest_output"])
    attached = server._get_session(sid)
    attached.jupyter_client._close_ws(attached.kernel_id)
    status = done(run["run_id"])
    assert status["state"] in ("completed", "unknown")
    if status["state"] == "unknown":
        time.sleep(2)
        server.cancel_run(run["run_id"])
    output = asyncio.run(server.execute_code(sid, "print(counter)", ctx=Context()))
    assert "".join(output[1:]).strip() == "1"


# ---------------------------------------------------------------------------
# Detached jobs and completion signals, against real kernels
# ---------------------------------------------------------------------------


def kernel_ids():
    return {kernel["id"] for kernel in server._server.client.list_kernels()}


def test_job_outlives_its_launch_kernel_and_reports_completion():
    before = kernel_ids()
    started = asyncio.run(
        server.start_job(command="sleep 2; echo from-the-job", ctx=Context())
    )
    assert started["state"] == "running" and started["job_id"] in started["notify_command"]
    # The throwaway kernel that launched the job is gone; the job is not
    deadline = time.monotonic() + 10
    while kernel_ids() != before:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert server.get_job_status(started["job_id"])["state"] == "running"
    result = asyncio.run(server.wait_for_job(started["job_id"], 30, ctx=Context()))
    assert (result["state"], result["exit_code"], result["timed_out"]) == ("completed", 0, False)
    assert result["log_tail"] == "from-the-job"
    assert "notify_command" not in result
    metadata, text = server.get_job_output(started["job_id"])
    assert json.loads(metadata)["state"] == "completed" and text == "from-the-job"


def test_job_runs_a_script_file_with_the_kernel_python(tmp_path):
    from jlab_mcp import config

    config.ensure_work_dirs()
    script = config.SHARED_DIR / "report.py"
    script.write_text(
        "import os, sys\n"
        "print(sys.argv[1], os.environ['JLAB_MCP_JOB_ID'], 'MPLBACKEND' in os.environ)\n"
        "sys.exit(4)\n"
    )
    result = asyncio.run(
        server.start_job(script_path=str(script), args=["cohort-7"], wait=30, ctx=Context())
    )
    assert (result["state"], result["exit_code"]) == ("failed", 4)
    assert result["log_tail"] == f"cohort-7 {result['job_id']} False"
    assert any(job["job_id"] == result["job_id"] for job in server.list_jobs()["jobs"])


def test_job_with_wrong_script_path_fails_to_launch_with_a_reason():
    result = asyncio.run(
        server.start_job(script_path="/nonexistent/analysis.py", ctx=Context())
    )
    assert result["state"] == "launch_failed"
    assert "Script not found: /nonexistent/analysis.py" in result["message"]


def test_cancel_job_stops_only_that_job(session):
    sid = session["session_id"]
    asyncio.run(server.execute_code(sid, "kept = 41 + 1", ctx=Context()))
    started = asyncio.run(server.start_job(command="sleep 300", ctx=Context()))
    result = asyncio.run(server.cancel_job(started["job_id"], grace_seconds=5))
    assert result["state"] == "cancelled" and result["signaled_processes"] >= 2
    assert "42" in str(asyncio.run(server.execute_code(sid, "print(kept)", ctx=Context())))


def test_scratch_processes_die_but_jobs_do_not():
    """The gap start_job fills: a process merely backgrounded from
    execute_scratch is killed with the scratch kernel."""
    from jlab_mcp import config

    config.ensure_work_dirs()
    marker = config.SHARED_DIR / "scratch-child.txt"
    asyncio.run(server.execute_scratch(
        "import subprocess\n"
        f"subprocess.Popen('sleep 4; echo alive > {marker}', shell=True)\n",
        Context(),
    ))
    job = asyncio.run(server.start_job(
        command=f"sleep 4; echo alive > {marker}.job", wait=30, ctx=Context()
    ))
    assert job["state"] == "completed"
    assert (config.SHARED_DIR / "scratch-child.txt.job").exists()
    assert not marker.exists()


def test_wait_for_run_returns_when_the_run_ends(session):
    sid = session["session_id"]
    server.add_code_cell(sid, "import time\ntime.sleep(1.5)\nprint('trained')")
    run = server.start_run(sid)
    assert run["run_id"] in run["notify_command"]
    early = asyncio.run(server.wait_for_run(run["run_id"], 1, ctx=Context()))
    assert early["timed_out"] and early["state"] == "running"
    result = asyncio.run(server.wait_for_run(run["run_id"], 30, ctx=Context()))
    assert (result["state"], result["timed_out"]) == ("completed", False)
    assert "trained" in result["latest_output"]

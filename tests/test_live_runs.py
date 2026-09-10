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

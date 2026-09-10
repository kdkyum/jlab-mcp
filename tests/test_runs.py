"""Execution lifecycle tests with controllable kernel replies and real durable storage."""

import asyncio
import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest
from PIL import Image

from jlab_mcp import server
from jlab_mcp.notebook import NotebookManager, source_hash
from jlab_mcp.runs import RunManager, RunStore


def eventually(fn, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = fn()
        if result:
            return result
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def finished(run_id):
    status = server.get_run_status(run_id, include_cells=True)
    return (
        status if status["state"] not in ("queued", "running", "cancelling") else None
    )


class ControlledClient:
    base_url = "http://test:8888"
    token = "test-token"

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = []
        self.kernels = [{"id": "k1", "execution_state": "idle"}]
        self.shutdowns = []
        self.interrupts = []
        self.result_error = None

    def execute(
        self, kernel_id, code, timeout=None, *, on_event=None, cancel_event=None
    ):
        self.calls.append(code)
        count = len(self.calls)
        output = {"type": "text", "content": f"output of {code}\n", "name": "stdout"}
        on_event({"type": "submitted", "msg_id": "request"})
        on_event({"type": "started", "msg_id": "request"})
        on_event(
            {"type": "execution_count", "msg_id": "request", "execution_count": count}
        )
        on_event({"type": "outputs", "msg_id": "request", "outputs": [output]})
        self.started.set()
        while not self.release.wait(0.01):
            if cancel_event.is_set():
                self.interrupts.append(kernel_id)
                break
        complete = (
            self.result_error is None or self.result_error.get("ename") == "NameError"
        )
        outputs = [output] + ([self.result_error] if self.result_error else [])
        if complete:
            on_event(
                {
                    "type": "completed",
                    "msg_id": "request",
                    "output_capture_complete": True,
                }
            )
        return {
            "outputs": outputs,
            "execution_count": count,
            "started": True,
            "completed": complete,
            "output_capture_complete": complete,
        }

    def list_kernels(self):
        return self.kernels

    def start_kernel(self):
        kernel_id = f"k{len(self.kernels) + 1}"
        self.kernels.append({"id": kernel_id, "execution_state": "idle"})
        return kernel_id

    def shutdown_kernel(self, kernel_id):
        self.shutdowns.append(kernel_id)
        self.kernels = [kernel for kernel in self.kernels if kernel["id"] != kernel_id]

    def interrupt_kernel(self, kernel_id):
        self.interrupts.append(kernel_id)
        self.release.set()

    def _kernel_exec_state(self, kernel_id):
        return "idle"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    manager = RunManager(tmp_path / "runs")
    notebook_manager = NotebookManager()
    path = notebook_manager.create_notebook("experiment", tmp_path)
    notebook_manager.add_code_cell(path, "old_source")
    notebook_manager.add_code_cell(path, "second_source")
    client = ControlledClient()
    session = server.Session("s1", "k1", client, path, notebook_manager)
    srv = server.JupyterServer("", client, "test")
    monkeypatch.setattr(server, "sessions", {"s1": session})
    monkeypatch.setattr(server, "_runs", manager)
    monkeypatch.setattr(server.config, "NOTEBOOK_DIR", tmp_path)
    monkeypatch.setattr(server, "_get_or_start_server", lambda: srv)
    monkeypatch.setattr(server, "_start_kernel", lambda s: s.client.start_kernel())
    manager.store.save_session(session)
    yield SimpleNamespace(
        manager=manager, client=client, session=session, path=path, nb=notebook_manager
    )
    client.release.set()
    with manager._lock:
        workers = list(manager._workers.values())
    for worker in workers:
        worker.join(5)
        assert not worker.is_alive()
    manager.store.close()


def test_background_returns_and_reports_started_separately(runtime):
    before = time.monotonic()
    run = server.start_run("s1", request_id="request-one")
    assert time.monotonic() - before < 1
    assert runtime.client.started.wait(2)
    status = server.get_run_status(run["run_id"])
    assert status["started_code_cells"] == 1
    assert status["completed_code_cells"] == 0
    assert status["total_code_cells"] == 2
    assert status["current_cell"]["index"] == 0
    assert "old_source" in status["latest_output"]
    assert not status["outputs_saved"]
    assert status["current_cell_elapsed_seconds"] >= 0
    captured = server.get_run_output(run["run_id"])
    assert "output of old_source" in str(captured)
    runtime.client.release.set()
    done = eventually(lambda: finished(run["run_id"]))
    assert done["completed_code_cells"] == 2
    assert done["outputs_saved"]
    assert done["output_capture_complete"]


def test_idempotency_survives_source_edits_and_concurrent_retries(runtime):
    with ThreadPoolExecutor(4) as pool:
        starts = list(
            pool.map(
                lambda _: server.start_run("s1", request_id="same-request"), range(4)
            )
        )
    assert len({run["run_id"] for run in starts}) == 1
    assert runtime.client.started.wait(2)
    server.edit_cell("s1", 0, "new_source")
    again = server.start_run("s1", request_id="same-request")
    assert again["run_id"] == starts[0]["run_id"]
    assert runtime.client.calls == ["old_source"]
    assert (
        server.start_run("s1", end_index=0, request_id="same-request")["state"]
        == "conflict"
    )


def test_competing_whole_runs_are_rejected(runtime):
    first = server.start_run("s1")
    assert runtime.client.started.wait(2)
    second = server.start_run("s1")
    assert second["state"] == "busy"
    assert second["active_run_id"] == first["run_id"]
    runtime.client.release.set()
    eventually(lambda: finished(first["run_id"]))
    assert runtime.client.calls == ["old_source", "second_source"]


def test_busy_execute_code_does_not_insert_cell(runtime):
    run = server.start_run("s1")
    assert runtime.client.started.wait(2)
    response = asyncio.run(server.execute_code("s1", "unexpected", ctx=None))
    assert json.loads(response[0])["state"] == "busy"
    assert runtime.nb.get_cell_count(runtime.path) == 2
    assert server.get_run_status(run["run_id"])["state"] == "running"


def test_mcp_transport_serializes_background_tools(runtime):
    async def scenario():
        tools = {tool.name: tool for tool in await server.mcp.list_tools()}
        assert {
            "start_run",
            "get_run_status",
            "get_run_output",
            "cancel_run",
            "add_code_cell",
        } <= tools.keys()
        response = await server.mcp.call_tool("start_run", {"session_id": "s1"})
        assert not response.is_error, response
        result = response.structured_content
        assert result["run_id"].startswith("run_")
        progress = await server.mcp.call_tool(
            "get_run_status", {"run_id": result["run_id"]}
        )
        assert not progress.is_error
        output = await server.mcp.call_tool(
            "get_run_output", {"run_id": result["run_id"]}
        )
        assert output.content[0].type == "text"

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_query", [False, True])
def test_status_timeout_and_cancellation_do_not_cancel_run(
    runtime, monkeypatch, cancel_query
):
    run = server.start_run("s1")
    assert runtime.client.started.wait(2)
    original = runtime.manager.status
    gate = threading.Event()

    def slow_status(*args, **kwargs):
        gate.wait(2)
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime.manager, "status", slow_status)

    async def query():
        task = asyncio.create_task(
            asyncio.to_thread(server.get_run_status, run["run_id"])
        )
        if cancel_query:
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=0.02)
        gate.set()

    asyncio.run(query())
    monkeypatch.setattr(runtime.manager, "status", original)
    assert runtime.client.interrupts == []
    assert not server.get_run_status(run["run_id"])["cancel_requested"]
    runtime.client.release.set()
    eventually(lambda: finished(run["run_id"]))
    assert runtime.client.calls == ["old_source", "second_source"]


def test_explicit_cancel_stops_run_before_second_cell(runtime):
    run = server.start_run("s1")
    assert runtime.client.started.wait(2)
    server.cancel_run(run["run_id"])
    done = eventually(lambda: finished(run["run_id"]))
    assert done["state"] == "cancelled"
    assert runtime.client.interrupts == ["k1"]
    assert runtime.client.calls == ["old_source"]


def test_move_during_execution_preserves_cell_identity(runtime):
    cell_id = runtime.nb.get_cell_id(runtime.path, 0)
    run = server.start_run("s1", cell_ids=[cell_id])
    assert runtime.client.started.wait(2)
    server.batch_edit(
        str(runtime.path), [{"op": "move", "cell_id": cell_id, "to_index": 1}]
    )
    runtime.client.release.set()
    eventually(lambda: finished(run["run_id"]))
    assert runtime.nb.get_cell(runtime.path, cell_id)["index"] == 1
    assert (
        runtime.nb.get_cell_outputs(runtime.path, cell_id)[0]["content"]
        == "output of old_source\n"
    )


def test_edit_during_execution_keeps_old_result_in_history(runtime):
    cell_id = runtime.nb.get_cell_id(runtime.path, 0)
    run = server.start_run("s1", cell_ids=[cell_id])
    assert runtime.client.started.wait(2)
    server.edit_cell("s1", code="new_source", cell_id=cell_id)
    runtime.client.release.set()
    done = eventually(lambda: finished(run["run_id"]))
    assert done["source_mismatches"] == [cell_id]
    assert not done["outputs_saved"]
    assert runtime.nb.get_cell_outputs(runtime.path, cell_id) == []
    assert "output of old_source" in str(server.get_run_output(run["run_id"]))
    history = server.get_cell("s1", cell_id=cell_id, include_history=True)[
        "provenance"
    ]["history"]
    assert history[-1]["run_id"] == run["run_id"]
    assert history[-1]["source_hash"] == source_hash("old_source")


def test_save_failure_is_structured_and_preserves_result(runtime, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(runtime.nb, "update_cell_outputs_by_id", fail)
    runtime.client.release.set()
    run = server.start_run("s1", end_index=0)
    done = eventually(lambda: finished(run["run_id"]))
    assert done["save_errors"][0]["error"] == "disk full"
    assert not done["outputs_saved"]
    assert done["captured_outputs_saved"]
    assert "output of old_source" in str(server.get_run_output(run["run_id"]))


def test_capture_store_write_failure_does_not_report_a_live_monitor(
    runtime, monkeypatch
):
    run = server.start_run("s1", end_index=0)
    assert runtime.client.started.wait(2)

    def readonly(*args, **kwargs):
        raise OSError("run store became read-only")

    monkeypatch.setattr(runtime.manager.store, "update", readonly)
    runtime.client.release.set()
    status = eventually(lambda: finished(run["run_id"]))
    assert status["state"] == "unknown"
    assert status["error_kind"] == "monitor_error"
    assert not status["captured_outputs_saved"]
    assert status["capture_errors"][0]["error"] == "run store became read-only"
    output = server.get_run_output(run["run_id"])
    assert not json.loads(output[0])["capture_saved"]
    assert "output of old_source" in str(output)


def test_connection_loss_is_uncertain_and_keeps_kernel_reserved(runtime):
    runtime.client.result_error = {
        "type": "error",
        "ename": "ConnectionLost",
        "evalue": "Lost connection",
        "traceback": [],
        "transient": True,
    }
    runtime.client.release.set()
    run = server.start_run("s1")
    done = eventually(lambda: finished(run["run_id"]))
    assert done["state"] == "unknown"
    assert done["completed_code_cells"] == 0
    assert done["error_kind"] == "connection_lost"
    assert not done["output_capture_complete"]
    assert server.start_run("s1")["state"] == "busy"
    assert runtime.client.calls == ["old_source"]
    server.cancel_run(run["run_id"])
    assert server.get_run_status(run["run_id"])["state"] == "cancelled"


@pytest.mark.parametrize(
    "name,state,kind,complete",
    [
        ("NameError", "failed", "python_exception", True),
        ("KernelDied", "kernel_died", "kernel_died", False),
        ("ExecutionTimeout", "unknown", "execution_timeout", False),
    ],
)
def test_execution_errors_are_distinct_from_capture_and_save_status(
    runtime, name, state, kind, complete
):
    runtime.client.result_error = {
        "type": "error",
        "ename": name,
        "evalue": "test error",
        "traceback": [],
        "transient": name == "ExecutionTimeout",
    }
    runtime.client.release.set()
    run = server.start_run("s1")
    status = eventually(lambda: finished(run["run_id"]))
    assert status["state"] == state
    assert status["error_kind"] == kind
    assert status["output_capture_complete"] is complete
    assert status["cells"][0]["notebook_saved"]
    assert status["completed_code_cells"] == int(complete)
    assert runtime.client.calls == ["old_source"]


def test_previous_figures_can_be_preserved_when_editing(runtime):
    runtime.nb.update_cell_outputs(
        runtime.path, 0, [{"type": "text", "content": "old result"}], 7
    )
    server.edit_cell("s1", 0, "new_source", preserve_history=True)
    cell = server.get_cell("s1", 0, include_history=True)
    assert cell["output_count"] == 0
    history = cell["provenance"]["history"][-1]
    assert history["source"] == "old_source"
    assert history["execution_count"] == 7
    assert history["outputs"][0]["text"] == "old result"


def test_captured_outputs_and_request_id_survive_monitor_crash(tmp_path):
    # Use an actual process to exercise automatic file-lock release on exit.
    import subprocess
    import sys

    script = """
import os, sys, time
from pathlib import Path
from jlab_mcp.runs import RunManager
from jlab_mcp.notebook import NotebookManager
from types import SimpleNamespace
class Client:
    base_url = "http://test:8888"
    token = "test"
    def execute(self, kernel, code, timeout, *, on_event, cancel_event):
        on_event({"type": "started", "msg_id": "request"})
        on_event({"type": "outputs", "msg_id": "request",
                  "outputs": [{"type": "text", "content": "captured before crash"}]})
        os._exit(0)
directory = Path(sys.argv[1])
nb = NotebookManager()
path = nb.create_notebook("crash", directory)
nb.add_code_cell(path, "side_effect()")
manager = RunManager(directory / "runs")
session = SimpleNamespace(session_id="s", kernel_id="k", notebook_path=path,
                          notebook_manager=nb, jupyter_client=Client())
manager.start(session, nb.snapshot_cells(path), "durable-request", "fingerprint")
time.sleep(10)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], check=True, timeout=15
    )
    store = RunStore(tmp_path / "runs")
    try:
        record = store.find_request("durable-request")
        assert record["state"] == "unknown"
        assert record["active"]
        assert record["error_kind"] == "monitor_lost"
        assert (
            store.outputs(record["run_id"], record["cells"][0]["cell_id"])[0]["content"]
            == "captured before crash"
        )
        assert not record["cells"][0]["output_capture_complete"]
    finally:
        store.close()


def test_new_notebook_preserves_existing_kernel_and_reuse_is_explicit(runtime):
    created = server.start_new_notebook("second")
    assert runtime.client.shutdowns == []
    assert "s1" in server.sessions
    assert created["kernel_created"] and not created["kernel_reused"]
    attached = server.start_notebook(str(runtime.path))
    assert attached["session_id"] == "s1"
    assert attached["kernel_reused"] and not attached["kernel_created"]
    assert attached["cell_count"] == 2 and "cells" not in attached
    assert "source" in server.start_notebook(str(runtime.path), "source")["cells"][0]


def test_session_recovers_from_durable_mapping_without_new_kernel(runtime, monkeypatch):
    monkeypatch.setattr(server, "sessions", {})
    result = server.start_notebook(str(runtime.path))
    assert result["session_id"] == "s1" and result["kernel_reused"]
    assert len(runtime.client.kernels) == 1


def test_liveness_failure_does_not_start_replacement_kernel(runtime, monkeypatch):
    def offline():
        raise ConnectionError("offline")

    monkeypatch.setattr(runtime.client, "list_kernels", offline)
    with pytest.raises(ConnectionError):
        server.start_notebook(str(runtime.path))
    assert len(runtime.client.kernels) == 1
    assert "s1" in server.sessions


def test_document_edits_need_no_kernel_and_identical_source_preserves_outputs(
    runtime, monkeypatch
):
    def no_server():
        raise AssertionError("editing must not access JupyterLab")

    monkeypatch.setattr(server, "_get_or_start_server", no_server)
    created = server.create_notebook("offline")
    cell = server.add_code_cell(
        notebook_path=created["notebook_path"], code="print(42)"
    )
    assert cell["execution_count"] is None
    assert runtime.client.calls == []
    runtime.nb.update_cell_outputs(
        created["notebook_path"],
        0,
        [{"type": "text", "content": "42"}],
        execution_count=3,
    )
    before = Path(created["notebook_path"]).read_bytes()
    server.edit_cell(
        notebook_path=created["notebook_path"],
        cell_id=cell["cell_id"],
        code="print(42)",
    )
    assert Path(created["notebook_path"]).read_bytes() == before
    conflict = server.edit_cell(
        notebook_path=created["notebook_path"],
        cell_id=cell["cell_id"],
        code="print(0)",
        expected_source_hash="wrong",
    )
    assert conflict["status"] == "conflict" and conflict["source"] == "print(42)"
    assert Path(created["notebook_path"]).read_bytes() == before


def test_batch_validation_prevents_partial_edits(runtime):
    before = runtime.path.read_bytes()
    with pytest.raises(ValueError):
        server.batch_edit(
            str(runtime.path),
            [
                {"op": "insert", "source": "new"},
                {"op": "invalid"},
            ],
        )
    assert runtime.path.read_bytes() == before

    result = server.batch_edit(
        str(runtime.path),
        [
            {"op": "insert", "source": "new"},
            {
                "op": "edit",
                "index": 0,
                "source": "changed",
                "expected_source_hash": "wrong",
            },
        ],
    )
    assert result["status"] == "conflict"
    assert runtime.path.read_bytes() == before


@pytest.mark.parametrize("edit", [server.edit_cell, server.edit_markdown])
def test_omitted_source_never_clears_a_cell(runtime, edit):
    before = runtime.path.read_bytes()
    with pytest.raises(ValueError, match="required"):
        edit("s1", cell_index=0)
    assert runtime.path.read_bytes() == before


def test_select_one_image_and_preserve_original_resolution(runtime):
    from mcp.server.mcpserver import Image as MCPImage

    buffer = io.BytesIO()
    Image.new("RGB", (3000, 100), color="blue").save(buffer, format="PNG")
    original = buffer.getvalue()
    encoded = base64.b64encode(original).decode()
    runtime.nb.update_cell_outputs(
        runtime.path, 0, [{"type": "image", "content": encoded}] * 6
    )
    before = runtime.path.read_bytes()
    metadata = server.get_cell_output("s1", 0, metadata_only=True)
    info = json.loads(metadata[0])
    assert info["output_count"] == 6
    assert info["outputs"][4]["width"] == 3000
    outputs = server.get_cell_output(
        "s1", 0, include_images=True, output_index=4, image_resolution="original"
    )
    images = [output for output in outputs if isinstance(output, MCPImage)]
    assert len(images) == 1 and images[0].data == original
    preview = server.get_cell_output(
        "s1", 0, include_images=True, output_index=4, max_image_dimension=500
    )
    image = next(output for output in preview if isinstance(output, MCPImage))
    assert Image.open(io.BytesIO(image.data)).size[0] == 500
    assert runtime.path.read_bytes() == before

    response = asyncio.run(
        server.mcp.call_tool(
            "get_cell_output",
            {
                "session_id": "s1",
                "cell_index": 0,
                "output_index": 4,
                "include_images": True,
                "image_resolution": "original",
            },
        )
    )
    assert not response.is_error
    image_blocks = [block for block in response.content if block.type == "image"]
    assert len(image_blocks) == 1
    assert base64.b64decode(image_blocks[0].data) == original


def test_missing_ids_are_persisted_before_snapshot(tmp_path):
    path = tmp_path / "missing.ipynb"
    raw = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1")])
    raw.cells[0].pop("id")
    path.write_text(json.dumps(raw))
    manager = NotebookManager()
    first = manager.snapshot_cells(path)[0]["cell_id"]
    assert manager.snapshot_cells(path)[0]["cell_id"] == first
    assert json.loads(path.read_text())["cells"][0]["id"] == first

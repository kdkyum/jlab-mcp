"""Integration tests — exercises all MCP tools against a live JupyterLab.

Works in both modes (the mode is whatever `jlab-mcp start` was run in):
  SLURM: run `jlab-mcp start` first (needs sbatch + a GPU partition)
  local: JLAB_MCP_RUN_MODE=local jlab-mcp start

Run with:
  uv run python -m pytest tests/test_tools.py -v -s --timeout=600

The execution tools are async and require a FastMCP Context — tests drive
them through asyncio.run() with a stub context (report_progress no-op).
"""

import asyncio
import time
from pathlib import Path

import pytest

from jlab_mcp import config
# mcp 2.x @mcp.tool() registers the tool and returns the original function,
# so the tools are directly callable.
from jlab_mcp.server import (
    _cleanup_kernels,
    add_markdown,
    delete_cell,
    edit_cell,
    edit_markdown,
    execute_code,
    get_cell_output,
    list_cells,
    ping,
    run_cell,
    run_cells,
    server_status,
    sessions,
    shutdown_session,
    start_new_notebook,
    start_notebook,
)


class _CtxStub:
    """Minimal stand-in for mcp Context (only report_progress is used)."""

    async def report_progress(self, progress=None, total=None):
        pass


CTX = _CtxStub()


def run(coro):
    return asyncio.run(coro)


def execute(session_id, code, cell_index=-1):
    return run(execute_code(
        session_id=session_id, code=code, cell_index=cell_index, ctx=CTX
    ))


def text_of(result):
    return "".join(str(item) for item in result)


@pytest.fixture
def session():
    """A fresh session per test.

    start_new_notebook shuts down ALL existing kernels/sessions (single
    active session contract), so a shared module-scoped session would be
    silently killed by any test that starts its own notebook.
    """
    result = start_new_notebook(experiment_name="test_integration")
    yield result
    try:
        shutdown_session(session_id=result["session_id"])
    except Exception:
        pass


@pytest.fixture(scope="module", autouse=True)
def cleanup_kernels_after():
    """Cleanup all kernels after tests. The JupyterLab server stays alive."""
    yield
    _cleanup_kernels()


class TestStartNewNotebook:
    def test_returns_required_fields(self, session):
        assert "session_id" in session
        assert "notebook_path" in session
        assert "job_id" in session
        assert "hostname" in session

    def test_session_registered(self, session):
        assert session["session_id"] in sessions

    def test_notebook_exists(self, session):
        assert Path(session["notebook_path"]).exists()

    def test_same_name_never_overwrites(self):
        """Reusing an experiment_name must not clobber the old notebook."""
        s1 = start_new_notebook(experiment_name="test_overwrite_check")
        execute(s1["session_id"], "kept = 1")
        p1 = Path(s1["notebook_path"])

        s2 = start_new_notebook(experiment_name="test_overwrite_check")
        p2 = Path(s2["notebook_path"])
        try:
            assert p1 != p2
            assert p1.exists() and p2.exists()
            # Original notebook still has its cell
            from jlab_mcp.notebook import NotebookManager

            assert NotebookManager().get_cell_count(p1) == 1
        finally:
            shutdown_session(session_id=s2["session_id"])


class TestExecuteCode:
    def test_print(self, session):
        result = execute(session["session_id"], "print('hello world')")
        assert any("hello world" in str(item) for item in result)

    @pytest.mark.skipif(
        config.RUN_MODE == "local",
        reason="GPU only expected on SLURM compute nodes",
    )
    def test_gpu_available(self, session):
        result = execute(
            session["session_id"],
            (
                "import torch\n"
                "print(f'CUDA available: {torch.cuda.is_available()}')\n"
                "if torch.cuda.is_available():\n"
                "    print(f'GPU: {torch.cuda.get_device_name(0)}')"
            ),
        )
        assert "CUDA available: True" in text_of(result)

    def test_image_output(self, session):
        from mcp.server.mcpserver import Image

        execute(session["session_id"], "%matplotlib inline")
        result = execute(
            session["session_id"],
            (
                "import matplotlib.pyplot as plt\n"
                "import numpy as np\n"
                "x = np.linspace(0, 10, 100)\n"
                "fig, ax = plt.subplots()\n"
                "ax.plot(x, np.sin(x))\n"
                "ax.set_title('Test Plot')\n"
                "plt.show()"
            ),
        )
        assert isinstance(result, list)
        assert any(isinstance(item, Image) for item in result)

    def test_error_handling(self, session):
        result = execute(session["session_id"], "1/0")
        assert "ZeroDivisionError" in text_of(result)

    def test_state_persistence(self, session):
        execute(session["session_id"], "x_persist = 42")
        result = execute(session["session_id"], "print(x_persist)")
        assert "42" in text_of(result)

    def test_large_output(self, session):
        result = execute(
            session["session_id"],
            "for i in range(1000): print(f'line {i}')",
        )
        assert "line 999" in text_of(result)

    def test_long_running(self, session):
        result = execute(
            session["session_id"],
            "import time; time.sleep(3); print('done sleeping')",
        )
        assert "done sleeping" in text_of(result)

    def test_unknown_session(self):
        with pytest.raises(ValueError, match="Unknown session"):
            execute("nonexistent", "print(1)")


class TestEditCell:
    def test_edit_cell_no_execution(self, session):
        """edit_cell updates source and clears outputs, does not execute."""
        execute(session["session_id"], "y_edit = 10")
        result = edit_cell(
            session_id=session["session_id"],
            cell_index=-1,
            code="y_edit = 20\nprint(y_edit)",
        )
        assert "updated" in result.lower()
        assert "not executed" in result.lower()

    def test_edit_then_run(self, session):
        """edit_cell + run_cell produces correct output."""
        execute(session["session_id"], "placeholder = 1")
        edit_cell(
            session_id=session["session_id"],
            cell_index=-1,
            code="placeholder = 99\nprint(placeholder)",
        )
        result = run(run_cell(
            session_id=session["session_id"], cell_index=-1, ctx=CTX
        ))
        assert "99" in text_of(result)

    def test_edit_markdown_cell_rejected(self, session):
        """edit_cell must refuse markdown cells (outputs would corrupt them)."""
        add_markdown(session_id=session["session_id"], markdown="# heading")
        with pytest.raises(ValueError, match="markdown"):
            edit_cell(
                session_id=session["session_id"], cell_index=-1, code="x = 1"
            )


class TestRunCell:
    def test_run_existing_cell(self, session):
        """run_cell executes an existing cell without modifying source."""
        execute(session["session_id"], "print('run_cell_test')")
        result = run(run_cell(
            session_id=session["session_id"], cell_index=-1, ctx=CTX
        ))
        assert "run_cell_test" in text_of(result)

    def test_run_cell_negative_index(self, session):
        execute(session["session_id"], "rc_a = 1")
        execute(session["session_id"], "print('rc_last')")
        result = run(run_cell(
            session_id=session["session_id"], cell_index=-1, ctx=CTX
        ))
        assert "rc_last" in text_of(result)

    def test_run_markdown_cell_skipped(self, session):
        add_markdown(session_id=session["session_id"], markdown="# md")
        result = run(run_cell(
            session_id=session["session_id"], cell_index=-1, ctx=CTX
        ))
        assert "skipped" in text_of(result).lower()


class TestMarkdownAndDelete:
    def test_add_markdown(self, session):
        result = add_markdown(
            session_id=session["session_id"],
            markdown="# Test Section\nThis is a test.",
        )
        assert "cell" in result.lower()

    def test_edit_markdown(self, session):
        add_markdown(session_id=session["session_id"], markdown="# before")
        result = edit_markdown(
            session_id=session["session_id"], cell_index=-1, markdown="# after"
        )
        assert "updated" in result.lower()

    def test_delete_cell(self, session):
        from jlab_mcp.notebook import NotebookManager

        execute(session["session_id"], "to_delete = 1")
        count_before = NotebookManager().get_cell_count(session["notebook_path"])
        result = delete_cell(session_id=session["session_id"], cell_index=-1)
        assert "deleted" in result.lower()
        count_after = NotebookManager().get_cell_count(session["notebook_path"])
        assert count_after == count_before - 1


class TestExecuteCodeCellIndex:
    def test_insert_at_beginning(self, session):
        """execute_code with cell_index=0 inserts at the beginning."""
        from jlab_mcp.notebook import NotebookManager

        nb_path = session["notebook_path"]
        nb_manager = NotebookManager()

        count_before = nb_manager.get_cell_count(nb_path)
        execute(session["session_id"], "print('inserted_first')", cell_index=0)
        nb = nb_manager.get_notebook(nb_path)
        assert nb.cells[0].source == "print('inserted_first')"
        assert nb_manager.get_cell_count(nb_path) == count_before + 1

    def test_outputs_follow_cell_when_index_shifts(self, session):
        """Outputs land on the executed cell even if cells are inserted
        at lower indices during/after execution (cell-id tracking)."""
        from jlab_mcp.notebook import NotebookManager

        nb_path = session["notebook_path"]
        execute(session["session_id"], "print('tracked_output')")
        nb = NotebookManager().get_notebook(nb_path)
        # The output must be attached to the cell with the matching source
        for cell in nb.cells:
            if cell.source == "print('tracked_output')":
                texts = "".join(
                    o.get("text", "") for o in cell.outputs
                )
                assert "tracked_output" in texts
                break
        else:
            pytest.fail("executed cell not found in notebook")


class TestStartNotebook:
    def test_reuses_live_session(self, session):
        """start_notebook on a notebook with a live kernel returns the SAME
        session with state preserved (documented kernel-reuse contract)."""
        execute(session["session_id"], "reuse_var = 7")
        s2 = start_notebook(notebook_path=session["notebook_path"])
        assert s2["session_id"] == session["session_id"]
        result = execute(s2["session_id"], "print(reuse_var)")
        assert "7" in text_of(result)

    def test_attaches_to_existing_notebook(self):
        """After shutdown, start_notebook opens the notebook on a fresh kernel."""
        s1 = start_new_notebook(experiment_name="test_start_nb")
        execute(s1["session_id"], "start_nb_var = 99")
        nb_path = s1["notebook_path"]
        shutdown_session(session_id=s1["session_id"])

        s2 = start_notebook(notebook_path=nb_path)
        try:
            # Same notebook path, no fork
            assert s2["notebook_path"] == nb_path
            # Fresh kernel — old variables are NOT available
            result = execute(
                s2["session_id"],
                (
                    "try:\n"
                    "    print(start_nb_var)\n"
                    "except NameError:\n"
                    "    print('NameError: variable not defined')"
                ),
            )
            assert "NameError" in text_of(result)
        finally:
            shutdown_session(session_id=s2["session_id"])

    def test_returns_cells(self):
        """start_notebook returns code cells in the response."""
        s1 = start_new_notebook(experiment_name="test_cells_return")
        execute(s1["session_id"], "x = 1")
        execute(s1["session_id"], "y = 2")
        nb_path = s1["notebook_path"]
        shutdown_session(session_id=s1["session_id"])

        s2 = start_notebook(notebook_path=nb_path)
        try:
            assert "cells" in s2
            cells = s2["cells"]
            assert len(cells) >= 2
            sources = [c["source"] for c in cells]
            assert "x = 1" in sources
            assert "y = 2" in sources
        finally:
            shutdown_session(session_id=s2["session_id"])

    def test_rejects_path_outside_notebook_dir(self):
        with pytest.raises((ValueError, FileNotFoundError)):
            start_notebook(notebook_path="/etc/passwd")


class TestSingleSessionContract:
    def test_new_notebook_shuts_down_previous(self):
        """start_new_notebook kills all existing kernels and sessions —
        exactly one active session at a time."""
        sa = start_new_notebook(experiment_name="test_auto_a")
        sb = start_new_notebook(experiment_name="test_auto_b")
        try:
            assert sa["job_id"] == sb["job_id"]
            assert sa["hostname"] == sb["hostname"]
            assert sa["session_id"] not in sessions
            assert sb["session_id"] in sessions
            result = execute(sb["session_id"], "print('only_session')")
            assert "only_session" in text_of(result)
        finally:
            shutdown_session(session_id=sb["session_id"])


class TestShutdownSession:
    def test_shutdown_removes_session(self):
        s = start_new_notebook(experiment_name="test_shutdown")
        result = shutdown_session(session_id=s["session_id"])
        assert "shutdown" in result.lower()
        assert s["session_id"] not in sessions

    def test_server_survives_shutdown(self):
        """Shutdown stops the kernel but the JupyterLab server stays up
        (SLURM job / local process is managed by `jlab-mcp` CLI, not tools)."""
        s = start_new_notebook(experiment_name="test_shutdown_srv")
        job_id = s["job_id"]
        shutdown_session(session_id=s["session_id"])
        time.sleep(2)
        if job_id:  # SLURM mode
            from jlab_mcp.slurm import get_job_state

            assert get_job_state(job_id) == "RUNNING"
        status = run(ping())
        assert status["status"] == "ok"


class TestStartNewNotebookPath:
    def test_custom_relative_path(self):
        s = start_new_notebook(
            experiment_name="ignored", notebook_path="subdir/custom_name.ipynb"
        )
        try:
            p = Path(s["notebook_path"])
            assert p.exists()
            assert p.parent == config.NOTEBOOK_DIR / "subdir"
            assert p.stem.startswith("custom_name")
        finally:
            shutdown_session(session_id=s["session_id"])

    def test_traversal_rejected(self):
        with pytest.raises(ValueError, match="must be within"):
            start_new_notebook(
                experiment_name="x", notebook_path="/etc/evil.ipynb"
            )


class TestListCells:
    def test_lists_markdown_and_code(self, session):
        sid = session["session_id"]
        add_markdown(session_id=sid, markdown="# Title")
        execute(sid, "x = 1")
        result = list_cells(session_id=sid)
        cells = result["cells"]
        assert [c["cell_type"] for c in cells] == ["markdown", "code"]
        assert cells[0]["first_line"] == "# Title"
        assert cells[1]["first_line"] == "x = 1"
        assert cells[1]["execution_count"] == 1  # fresh kernel: In[1]


class TestExecutionCount:
    def test_recorded_in_notebook(self, session):
        sid = session["session_id"]
        execute(sid, "a = 1")
        execute(sid, "a + 1")
        from jlab_mcp.notebook import NotebookManager

        nb = NotebookManager().get_notebook(session["notebook_path"])
        assert nb.cells[0].execution_count == 1
        assert nb.cells[1].execution_count == 2
        assert nb.cells[1].outputs[0]["execution_count"] == 2


class TestRunCells:
    def test_run_all_from_scratch(self, session):
        sid = session["session_id"]
        add_markdown(session_id=sid, markdown="# Experiment")
        execute(sid, "acc = 1")
        execute(sid, "acc += 10")
        execute(sid, "print(f'acc={acc}')")
        # Restart-equivalent: run everything again on the same kernel
        result = run(run_cells(session_id=sid, ctx=CTX))
        assert "3 cell(s) ran ok" in result["summary"]
        statuses = [c["status"] for c in result["cells"]]
        assert statuses == ["ok", "ok", "ok"]
        assert "acc=11" in str(result)

    def test_stops_on_error(self, session):
        sid = session["session_id"]
        execute(sid, "ok = 1")
        edit_cell(session_id=sid, cell_index=0, code="boom()")
        execute(sid, "never = 1", cell_index=-1)
        result = run(run_cells(session_id=sid, ctx=CTX))
        assert result["cells"][0]["status"] == "error"
        assert len(result["cells"]) == 1  # stopped before the second cell
        assert "stopped at cell 0" in result["summary"]

    def test_range_and_continue_on_error(self, session):
        sid = session["session_id"]
        execute(sid, "boom()")
        execute(sid, "fine = 'ran anyway'")
        result = run(run_cells(
            session_id=sid, start_index=0, end_index=1,
            stop_on_error=False, ctx=CTX,
        ))
        assert [c["status"] for c in result["cells"]] == ["error", "ok"]


class TestGetCellOutput:
    def test_fetches_saved_text(self, session):
        sid = session["session_id"]
        execute(sid, "print('needle-42')")
        result = get_cell_output(session_id=sid, cell_index=0)
        assert "needle-42" in text_of(result)

    def test_images_summarized_unless_requested(self, session):
        sid = session["session_id"]
        execute(sid, "%matplotlib inline")
        execute(sid, (
            "import matplotlib.pyplot as plt\n"
            "plt.plot([1, 2]); plt.show()"
        ))
        summary = get_cell_output(session_id=sid, cell_index=1)
        assert any("image output" in str(p) for p in summary)
        full = get_cell_output(
            session_id=sid, cell_index=1, include_images=True
        )
        from mcp.server.mcpserver import Image as McpImage

        assert any(isinstance(p, McpImage) for p in full)

    def test_no_outputs(self, session):
        sid = session["session_id"]
        add_markdown(session_id=sid, markdown="md")
        execute(sid, "quiet = 1")
        result = get_cell_output(session_id=sid, cell_index=1)
        assert "no saved output" in text_of(result)


class TestPingAndStatus:
    def test_ping(self, session):
        result = run(ping())
        assert result["status"] == "ok"
        assert result["healthy"] is True
        assert result["active_sessions"] >= 1

    def test_ping_maps_kernels_to_notebooks(self, session):
        result = run(ping())
        mapped = [
            k for k in result.get("kernels", [])
            if k.get("session_id") == session["session_id"]
        ]
        assert len(mapped) == 1
        assert mapped[0]["notebook_path"] == session["notebook_path"]

    def test_status_resource(self, session):
        status = run(server_status())
        assert "active_sessions" in status
        assert status["active_sessions"] == 1
        assert session["session_id"] in status["sessions"]
        assert "server" in status
        assert status["server"]["healthy"] is True

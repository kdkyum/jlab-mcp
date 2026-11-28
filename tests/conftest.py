"""Opt-in local integration server. Never uses an existing project server."""

import os
import socket
import subprocess
import sys
import time
import uuid

import pytest


@pytest.fixture(scope="session")
def isolated_jupyter(tmp_path_factory):
    from jlab_mcp import config, server
    from jlab_mcp.jupyter_client import JupyterLabClient
    from jlab_mcp.runs import RunManager

    root = tmp_path_factory.mktemp("local-jupyter")
    root.chmod(0o700)
    notebooks = root / "notebooks"
    notebooks.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = uuid.uuid4().hex
    env = {
        **os.environ,
        "JUPYTER_TOKEN": token,
        "JUPYTER_RUNTIME_DIR": str(root / "runtime"),
        "JUPYTER_CONFIG_DIR": str(root / "config"),
        "IPYTHONDIR": str(root / "ipython"),
    }
    status_path = root / "server-status"
    status_path.write_text(
        f"STATE=ready\nMODE=local\nHOSTNAME=127.0.0.1\nPORT={port}\nTOKEN={token}\n"
    )
    status_path.chmod(0o600)
    patch = pytest.MonkeyPatch()
    manager = RunManager(root / "runs")
    client = JupyterLabClient("127.0.0.1", port, token)
    with (root / "jupyter.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "jupyterlab",
                "--no-browser",
                "--allow-root",
                "--ServerApp.ip=127.0.0.1",
                f"--ServerApp.port={port}",
                "--ServerApp.port_retries=0",
                f"--ServerApp.root_dir={root}",
            ],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            while not client.health_check():
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(
                        f"Isolated JupyterLab did not start; see {root / 'jupyter.log'}"
                    )
                time.sleep(0.1)
            patch.setattr(config, "NOTEBOOK_DIR", notebooks)
            # Jobs and shared files of the disposable server stay in its root
            patch.setattr(config, "_WORK_DIR", root / ".jlab-mcp")
            patch.setattr(config, "SHARED_DIR", root / ".jlab-mcp" / "shared")
            patch.setattr(config, "JOBS_DIR", root / ".jlab-mcp" / "jobs")
            patch.setattr(server, "_STATUS_FILE", status_path)
            patch.setattr(server, "sessions", {})
            patch.setattr(server, "_runs", manager)
            patch.setattr(
                server, "_server", server.JupyterServer("", client, "127.0.0.1")
            )
            yield server
        finally:
            try:
                for kernel in client.list_kernels():
                    client.shutdown_kernel(kernel["id"])
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                with manager._lock:
                    workers = list(manager._workers.values())
                for worker in workers:
                    worker.join(5)
                manager.store.close()
                patch.undo()


@pytest.fixture(autouse=True)
def no_real_server_status(request, tmp_path, monkeypatch):
    """Unit tests must not read this project's real server status: a live
    server near its walltime limit would add warnings to tool results."""
    if request.module.__name__ in ("tests.test_tools", "tests.test_live_runs"):
        return
    from jlab_mcp import server

    monkeypatch.setattr(server, "_STATUS_FILE", tmp_path / "no-server-status")


@pytest.fixture(autouse=True)
def use_isolated_integration_server(request):
    if os.environ.get("JLAB_MCP_TEST_LOCAL") == "1" and request.module.__name__ in (
        "tests.test_tools",
        "tests.test_live_runs",
    ):
        request.getfixturevalue("isolated_jupyter")
        if request.module.__name__ == "tests.test_tools":
            from jlab_mcp import server

            request.getfixturevalue("monkeypatch").setattr(
                request.module, "sessions", server.sessions
            )

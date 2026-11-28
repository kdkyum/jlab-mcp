"""Server lifetime: walltime warnings, an ended job, auto-restart — no
JupyterLab or SLURM needed."""

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from jlab_mcp import autostart, server


@pytest.fixture
def status(tmp_path, monkeypatch):
    """A writable status file plus isolated autostart state."""
    path = tmp_path / "server-status"
    monkeypatch.setattr(server, "_STATUS_FILE", path)
    monkeypatch.setattr("jlab_mcp.config.STATUS_FILE", path)
    monkeypatch.setattr(autostart, "AUTO_RESTART_FILE", tmp_path / "auto-restart")
    monkeypatch.setattr(autostart, "SLURM_OPTS_FILE", tmp_path / "slurm-options")
    monkeypatch.setattr(autostart, "MODE_FILE", tmp_path / "run-mode")
    monkeypatch.setattr(autostart, "_LOCK_FILE", tmp_path / "lifecycle.lock")
    monkeypatch.setattr(autostart, "_start_proc", None)
    monkeypatch.setattr("jlab_mcp.config.AUTO_RESTART", False)
    monkeypatch.setattr(server, "_job_end_cache", {})
    monkeypatch.setattr(server, "_last_walltime_notice", ("", 0.0))
    monkeypatch.setattr(server, "_last_activity", time.time())

    def write(state="ready", **fields):
        lines = [f"STATE={state}"] + [f"{k.upper()}={v}" for k, v in fields.items()]
        path.write_text("\n".join(lines) + "\n")

    return write


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr(
        autostart, "spawn_start", lambda mode, opts=None: calls.append((mode, opts))
    )
    return calls


def job_state(monkeypatch, state):
    if isinstance(state, Exception):
        def raising(job_id, retries=3):
            raise state
        monkeypatch.setattr(server.slurm, "get_job_state", raising)
    else:
        monkeypatch.setattr(server.slurm, "get_job_state", lambda job_id, retries=3: state)


class TestWalltimeNotice:
    def test_silent_with_plenty_of_time(self, status):
        status(job_id="5", job_end=int(time.time() + 5 * 3600))
        assert server._walltime_notice() is None

    def test_warns_inside_the_threshold_without_asking_squeue(self, status, monkeypatch):
        monkeypatch.setattr(server, "_slurm_walltime_info",
                            lambda info: pytest.fail("squeue must not be needed"))
        status(job_id="5", job_end=int(time.time() + 20 * 60))
        notice = server._walltime_notice()
        assert "SLURM job 5 has only 19:" in notice and "start_job" in notice

    def test_past_the_limit_promises_no_time(self, status):
        status(job_id="5", job_end=int(time.time() - 30))
        notice = server._walltime_notice()
        assert "has reached its walltime limit" in notice and "left" not in notice

    def test_no_notice_without_a_slurm_server(self, status):
        assert server._walltime_notice() is None  # no status file
        status(mode="local", pid="1", job_end=int(time.time() + 60))
        assert server._walltime_notice() is None
        status("pending", job_id="5", job_end=int(time.time() + 60))
        assert server._walltime_notice() is None

    def test_older_status_file_costs_one_squeue_lookup(self, status, monkeypatch):
        lookups = []

        def lookup(info):
            lookups.append(info["JOB_ID"])
            return {"remaining_seconds": 600}

        monkeypatch.setattr(server, "_slurm_walltime_info", lookup)
        status(job_id="5")  # written by a CLI that did not record JOB_END
        assert "SLURM job 5" in server._walltime_notice()
        assert "SLURM job 5" in server._walltime_notice()
        assert lookups == ["5"]

    def test_failed_lookup_is_not_retried_at_once(self, status, monkeypatch):
        lookups = []
        monkeypatch.setattr(server, "_slurm_walltime_info",
                            lambda info: lookups.append(1))
        status(job_id="5")
        assert server._walltime_notice() is None
        assert server._walltime_notice() is None
        assert len(lookups) == 1

    def test_attaches_to_dict_and_list_results(self, status, monkeypatch):
        status(job_id="5", job_end=int(time.time() + 60))
        assert "walltime_warning" in server._with_walltime({"state": "ok"})
        monkeypatch.setattr(server, "_last_walltime_notice", ("", 0.0))
        blocks = server._with_walltime(["output"])
        assert blocks[0] == "output" and blocks[1].startswith("[walltime warning]")

    def test_warning_is_not_repeated_on_every_result(self, status, monkeypatch):
        status(job_id="5", job_end=int(time.time() + 40 * 60))
        assert "walltime_warning" in server._with_walltime({})
        assert server._with_walltime({}) == {}
        # ...but comes back after a while, and more often near the end
        now = time.time()
        monkeypatch.setattr(server, "_last_walltime_notice", ("5", now - 601))
        assert "walltime_warning" in server._with_walltime({})
        status(job_id="5", job_end=int(now + 5 * 60))
        monkeypatch.setattr(server, "_last_walltime_notice", ("5", now - 121))
        assert "walltime_warning" in server._with_walltime({})
        # A new server job warns at once
        status(job_id="6", job_end=int(now + 5 * 60))
        assert "walltime_warning" in server._with_walltime({})

    def test_results_untouched_when_nothing_to_say(self, status):
        assert server._with_walltime({"state": "ok"}) == {"state": "ok"}
        assert server._with_walltime(["output"]) == ["output"]


class TestDescribeUnreachable:
    def test_walltime_expiry_is_named(self, status, monkeypatch, spawned):
        job_state(monkeypatch, "")
        result = server._describe_unreachable(
            {"JOB_ID": "9", "JOB_END": str(time.time() - 30)}
        )
        assert result["status"] == "job_ended" and not result["auto_restarted"]
        assert "reached its walltime limit" in result["message"]
        assert "Call start_server" in result["message"]
        assert spawned == []

    def test_timeout_state_needs_no_recorded_end(self, status, monkeypatch):
        job_state(monkeypatch, "TIMEOUT")
        result = server._describe_unreachable({"JOB_ID": "9"})
        assert "reached its walltime limit" in result["message"]

    def test_early_end_is_not_blamed_on_walltime(self, status, monkeypatch, spawned):
        autostart.save_auto_restart(True)
        job_state(monkeypatch, "")
        result = server._describe_unreachable(
            {"JOB_ID": "9", "JOB_END": str(time.time() + 7200)}
        )
        assert "before its walltime limit" in result["message"]
        assert not result["auto_restarted"] and spawned == []

    def test_auto_restart_resubmits_and_says_so(self, status, monkeypatch, spawned):
        autostart.save_auto_restart(True)
        autostart.save_slurm_options({"time": "8:00:00"})
        job_state(monkeypatch, "")
        result = server._describe_unreachable(
            {"JOB_ID": "9", "JOB_END": str(time.time() - 30)}
        )
        assert result["auto_restarted"] and "Call wait_for_server" in result["message"]
        assert spawned == [("slurm", {"time": "8:00:00"})]

    def test_running_job_or_unknown_state_is_just_unreachable(self, status, monkeypatch):
        job_state(monkeypatch, "RUNNING")
        result = server._describe_unreachable({"JOB_ID": "9"})
        assert result["status"] == "unreachable" and result["job_state"] == "RUNNING"
        job_state(monkeypatch, server.slurm.SlurmCommandError("down"))
        assert server._describe_unreachable({"JOB_ID": "9"})["status"] == "unreachable"
        assert server._describe_unreachable({"MODE": "local"})["status"] == "unreachable"

    def test_tools_raise_the_explanation(self, status, monkeypatch):
        status(job_id="9", hostname="node1", port="18500", token="tok",
               job_end=int(time.time() - 30))
        job_state(monkeypatch, "")
        client = MagicMock()
        client.health_check.return_value = False
        monkeypatch.setattr(server, "JupyterLabClient", lambda *a: client)
        with pytest.raises(RuntimeError, match="reached its walltime limit"):
            server._connect_to_server()


class TestWatchdog:
    def expired(self, status):
        status(job_id="9", job_end=int(time.time() - 120))

    def test_resubmits_an_expired_server_in_an_active_session(
        self, status, monkeypatch, spawned
    ):
        autostart.save_auto_restart(True)
        self.expired(status)
        job_state(monkeypatch, "")
        assert server._auto_restart_tick() is True
        assert spawned == [("slurm", {})]

    def test_does_nothing_unless_enabled(self, status, monkeypatch, spawned):
        self.expired(status)
        job_state(monkeypatch, "")
        assert server._auto_restart_tick() is False and spawned == []

    def test_leaves_an_idle_session_for_the_next_tool_call(
        self, status, monkeypatch, spawned
    ):
        autostart.save_auto_restart(True)
        self.expired(status)
        job_state(monkeypatch, "")
        monkeypatch.setattr(server, "_last_activity", time.time() - 3 * 3600)
        assert server._auto_restart_tick() is False and spawned == []

    def test_waits_while_the_job_is_still_there(self, status, monkeypatch, spawned):
        autostart.save_auto_restart(True)
        self.expired(status)
        job_state(monkeypatch, "RUNNING")  # e.g. within SLURM's grace period
        assert server._auto_restart_tick() is False
        job_state(monkeypatch, server.slurm.SlurmCommandError("down"))
        assert server._auto_restart_tick() is False
        assert spawned == []

    def test_ignores_servers_with_time_left_or_not_ready(
        self, status, monkeypatch, spawned
    ):
        autostart.save_auto_restart(True)
        job_state(monkeypatch, "")
        status(job_id="9", job_end=int(time.time() + 3600))
        assert server._auto_restart_tick() is False
        status("pending", job_id="9", job_end=int(time.time() - 120))
        assert server._auto_restart_tick() is False
        assert spawned == []


class TestToolSurface:
    def test_start_server_saves_auto_restart_choice(self, status, monkeypatch, spawned):
        autostart.save_mode("slurm")
        monkeypatch.delenv("JLAB_MCP_RUN_MODE", raising=False)
        result = server.start_server(auto_restart=True)
        assert result["status"] == "starting" and result["auto_restart"] is True
        assert autostart.read_auto_restart() is True
        # Omitting it keeps the saved choice
        assert server.start_server()["auto_restart"] is True
        assert server.start_server(auto_restart=False)["auto_restart"] is False

    def test_ping_explains_a_queued_job(self, status, monkeypatch):
        status("pending", job_id="9")
        monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/bin/squeue")
        queue = {"state": "PENDING", "reason": "Resources",
                 "estimated_start": "2026-11-28T22:00:00"}
        monkeypatch.setattr(server.slurm, "get_queue_info", lambda job_id: queue)
        result = asyncio.run(server.ping())
        assert result["status"] == "pending" and result["queue"] == queue
        assert "reason: Resources" in result["message"]

    def test_ping_reports_an_ended_job_and_shared_dir(self, status, monkeypatch):
        status(job_id="9", hostname="node1", port="18500", token="tok",
               job_end=int(time.time() - 30), shared_dir="/p/shared", shared_dir_ok="yes")
        client = MagicMock()
        client.health_check.return_value = False
        monkeypatch.setattr(server, "JupyterLabClient", lambda *a: client)
        monkeypatch.setattr(server, "_slurm_walltime_info", lambda info: None)
        job_state(monkeypatch, "")
        result = asyncio.run(server.ping())
        assert result["status"] == "job_ended" and result["auto_restart"] is False

        client.health_check.return_value = True
        client.list_kernels.return_value = []
        result = asyncio.run(server.ping())
        assert result["status"] == "ok"
        assert result["shared_dir"]["visible_on_compute_node"] is True

    def test_instructions_point_at_the_right_tools(self):
        text = server._INSTRUCTIONS
        for name in ("execute_scratch", "start_job", "notify_command",
                     "JLAB_MCP_SHARED_DIR", "auto_restart"):
            assert name in text


class TestErrorsReachTheClient:
    """mcp SDK >= 2.1 forwards only a ToolError's message; anything else
    becomes a bare "Error executing tool <name>". Every tool's failure text
    is an instruction to the agent, so it must survive the transport."""

    def call(self, name, arguments):
        async def scenario():
            try:
                result = await server.mcp.call_tool(name, arguments)
            except Exception as exc:  # the handler turns this into is_error text
                return str(exc)
            return " ".join(getattr(block, "text", "") for block in result.content)

        return asyncio.run(scenario())

    def test_no_server_says_what_to_do(self, status):
        text = self.call("execute_scratch", {"code": "1"})
        assert "No JupyterLab server running" in text and "start_server" in text

    def test_sync_tool_message_survives(self, status):
        assert "Unknown job: job_deadbeef" in self.call(
            "get_job_status", {"job_id": "job_deadbeef"}
        )

    def test_file_errors_keep_their_path(self, status):
        text = self.call("open_notebook", {"notebook_path": "missing.ipynb"})
        assert "Notebook not found: missing.ipynb" in text

    def test_walltime_explanation_survives(self, status, monkeypatch):
        status(job_id="9", hostname="node1", port="18500", token="tok",
               job_end=int(time.time() - 30))
        job_state(monkeypatch, "")
        client = MagicMock()
        client.health_check.return_value = False
        monkeypatch.setattr(server, "JupyterLabClient", lambda *a: client)
        monkeypatch.setattr(server, "_server", None)
        text = self.call("check_resources", {})
        assert "reached its walltime limit" in text

    def test_unexpected_errors_name_their_type(self, status, monkeypatch):
        monkeypatch.setattr(server.jobs, "list_jobs",
                            lambda *a: (_ for _ in ()).throw(KeyError("created_time")))
        text = self.call("list_jobs", {})
        assert "KeyError" in text and "created_time" in text

    def test_module_level_tools_still_raise_plain_exceptions(self, status):
        with pytest.raises(ValueError, match="Unknown job"):
            server.get_job_status("job_deadbeef")

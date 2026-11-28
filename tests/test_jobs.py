"""Detached jobs, end to end, without JupyterLab.

The fake client stands in for a throwaway kernel by running the node-side
snippet in a short-lived Python subprocess. That subprocess exits as soon as
the snippet returns — exactly the situation jobs must survive.
"""

import os
import subprocess
import sys
import time

import pytest

from jlab_mcp import __main__ as cli
from jlab_mcp import config, jobs


class NodeClient:
    """Runs kernel code in a fresh interpreter that exits afterwards."""

    def __init__(self, env=None):
        self.env = env
        self.kernels = 0

    def start_kernel(self):
        self.kernels += 1
        return f"kernel-{self.kernels}"

    def execute_code(self, kernel_id, code, timeout=None):
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            timeout=timeout, env=self.env,
        )
        outputs = [{"type": "text", "content": result.stdout}]
        if result.returncode != 0:
            outputs.append({"type": "error", "ename": "Crash",
                            "evalue": result.stderr[-300:], "traceback": []})
        return outputs

    def shutdown_kernel(self, kernel_id):
        pass


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project whose jobs/shared directories live in a temp dir."""
    monkeypatch.setattr(config, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(config, "_WORK_DIR", tmp_path / ".jlab-mcp")
    monkeypatch.setattr(config, "SHARED_DIR", tmp_path / ".jlab-mcp" / "shared")
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / ".jlab-mcp" / "jobs")
    # The pause is for a real kernel's startup; the fake has none
    monkeypatch.setattr(jobs, "_KERNEL_START_PAUSE", 0)
    jobs._host_cache.clear()
    return tmp_path


def start(client=None, **kwargs):
    record = jobs.create(server={"mode": "local"}, **kwargs)
    return jobs.launch(client or NodeClient(), record)["job_id"]


def finish(job_id, timeout=20):
    result = jobs.wait(job_id, timeout, poll=0.05)
    assert not result["timed_out"], result
    return result


class TestCreate:
    def test_needs_exactly_one_of_command_or_script(self, project):
        with pytest.raises(ValueError):
            jobs.create()
        with pytest.raises(ValueError):
            jobs.create(command="true", script_path="a.py")

    def test_args_require_a_script(self, project):
        with pytest.raises(ValueError):
            jobs.create(command="echo", args=["x"])

    def test_rejects_bad_env_names(self, project):
        with pytest.raises(ValueError):
            jobs.create(command="true", env={"A B": "1"})

    def test_work_dir_is_git_ignored(self, project):
        jobs.create(command="true")
        assert (project / ".jlab-mcp" / ".gitignore").read_text() == "*\n"
        assert (project / ".jlab-mcp" / "shared").is_dir()

    def test_unknown_and_malformed_ids(self, project):
        with pytest.raises(ValueError, match="Unknown job"):
            jobs.status("job_00000000")
        with pytest.raises(ValueError, match="Invalid job ID"):
            jobs.status("../etc")


class TestRun:
    def test_command_completes_with_log_and_exit_code(self, project):
        result = finish(start(command="echo hello; echo oops >&2"))
        assert result["state"] == "completed" and result["exit_code"] == 0
        assert result["log_tail"].splitlines() == ["hello", "oops"]
        assert result["finished_at"] and result["elapsed_seconds"] is not None

    def test_command_text_reaches_bash_verbatim(self, project):
        command = """cat <<'EOF'
it's "quoted" $HOME `not run`
EOF
printf '%s\\n' "a b" 'c"d'"""
        result = finish(start(command=command))
        assert result["log_tail"].splitlines() == [
            "it's \"quoted\" $HOME `not run`", "a b", 'c"d',
        ]

    def test_duration_of_an_instant_job_is_never_negative(self, project):
        """The job can finish before the launch call returns; its duration
        must come from the wrapper's own timestamps."""
        job_id = start(command="true")
        result = finish(job_id)
        record_path = config.JOBS_DIR / job_id
        record = jobs._read_record(record_path)
        record["started_time"] = time.time() + 30  # launch bookkeeping ran late
        jobs._write_record(record_path, record)
        again = jobs.status(job_id)
        assert again["elapsed_seconds"] == result["elapsed_seconds"]
        assert 0 <= again["elapsed_seconds"] < 5
        assert again["started_at"] <= again["finished_at"]

    def test_failure_reports_exit_code(self, project):
        result = finish(start(command="echo before; exit 7"))
        assert (result["state"], result["exit_code"]) == ("failed", 7)
        assert "before" in result["log_tail"]

    def test_python_script_gets_args_cwd_and_env(self, project):
        work = project / "work"
        work.mkdir()
        (work / "task.py").write_text(
            "import os, sys\n"
            "print(sys.argv[1:], os.path.basename(os.getcwd()))\n"
            "print(os.environ['EXTRA'], os.environ['JLAB_MCP_JOB_ID'])\n"
            "print(sorted(k for k in ('MPLBACKEND', 'JUPYTER_TOKEN') if k in os.environ))\n"
        )
        client = NodeClient(env={**os.environ, "MPLBACKEND": "inline",
                                 "JUPYTER_TOKEN": "secret"})
        job_id = start(client, script_path="task.py", args=["--n", "a b"],
                       cwd="work", env={"EXTRA": "yes"})
        result = finish(job_id)
        assert result["state"] == "completed", result
        assert result["log_tail"].splitlines() == [
            "['--n', 'a b'] work", f"yes {job_id}", "[]",
        ]

    def test_shell_script(self, project):
        (project / "go.sh").write_text('echo "arg=$1"\n')
        result = finish(start(script_path="go.sh", args=["x y"]))
        assert result["log_tail"] == "arg=x y"

    def test_outlives_the_kernel_that_launched_it(self, project):
        job_id = start(command="sleep 0.6; echo survived")
        # The launching interpreter is long gone; the job is still going
        assert jobs.status(job_id)["state"] == "running"
        assert finish(job_id)["log_tail"] == "survived"

    def test_wrong_script_path_is_reported_not_raised(self, project):
        (project / "work").mkdir()
        record = jobs.launch(
            NodeClient(), jobs.create(script_path="scripts/x.py", cwd="work")
        )
        # Missing everywhere: a wrong path, and the usual cause is named
        assert f"Script not found: {project}/work/scripts/x.py" in record["launch_error"]
        assert f"resolved against cwd ({project}/work)" in record["launch_error"]
        assert jobs.status(record["job_id"])["state"] == "launch_failed"

    def test_wrong_cwd_is_reported(self, project):
        record = jobs.launch(NodeClient(), jobs.create(command="true", cwd="nope"))
        assert f"Working directory not found: {project}/nope" in record["launch_error"]

    def test_node_local_script_is_a_visibility_problem(self, project):
        """The script exists on this machine and the node cannot see it."""
        script = project / "only_here.py"
        script.write_text("print(1)\n")

        class OtherNode(NodeClient):
            def execute_code(self, kernel_id, code, timeout=None):
                result = {"hostname": "node9", "error": "not_visible",
                          "missing": {"script": str(script)}}
                return [{"type": "text",
                         "content": "JLAB_MCP_RESULT " + jobs.json.dumps(result)}]

        record = jobs.launch(OtherNode(), jobs.create(script_path=str(script)))
        assert "Not visible from node9" in record["launch_error"]
        assert str(config.SHARED_DIR) in jobs.status(record["job_id"])["message"]

    def test_kernel_failure_is_a_launch_failure(self, project):
        class Broken(NodeClient):
            def execute_code(self, kernel_id, code, timeout=None):
                return [{"type": "error", "ename": "KernelDied", "evalue": "gone"}]

        record = jobs.launch(Broken(), jobs.create(command="true"))
        assert "KernelDied" in record["launch_error"]

    def test_wait_times_out_without_touching_the_job(self, project):
        job_id = start(command="sleep 1; echo done")
        result = jobs.wait(job_id, 0.1, poll=0.05)
        assert result["timed_out"] and result["state"] == "running"
        assert finish(job_id)["state"] == "completed"

    def test_wait_reports_progress(self, project):
        progress = {}
        job_id = start(command="echo step-1; sleep 0.5")
        jobs.wait(job_id, 10, progress, poll=0.05)
        assert job_id in progress["message"] and "step-1" in progress["message"]


class TestCancel:
    def test_cancel_terminates_the_whole_job(self, project):
        job_id = start(command="sleep 30 & sleep 30; echo unreachable")
        time.sleep(0.3)
        result = jobs.cancel(NodeClient(), job_id, grace=5)
        assert result["state"] == "cancelled"
        assert result["signaled_processes"] >= 3 and not result["force_killed"]
        # The wrapper outlived SIGTERM long enough to record the exit code
        assert result["exit_code"] not in (None, 0)
        assert "unreachable" not in result["log_tail"]

    def test_cancel_force_kills_what_ignores_sigterm(self, project):
        job_id = start(command="trap '' TERM; echo armed; sleep 30")
        deadline = time.time() + 5
        while "armed" not in jobs.read_log(job_id)["text"]:
            assert time.time() < deadline
            time.sleep(0.05)
        result = jobs.cancel(NodeClient(), job_id, grace=1)
        assert result["state"] == "cancelled" and result["force_killed"]

    def test_cancel_of_finished_job_changes_nothing(self, project):
        job_id = start(command="true")
        finish(job_id)
        client = NodeClient()
        assert jobs.cancel(client, job_id)["state"] == "completed"
        assert client.kernels == 0


class TestLost:
    def test_local_process_gone_without_exit_code(self, project):
        job_id = start(command="sleep 30")
        pid = jobs.status(job_id)["pid"]
        os.killpg(pid, 9)  # wrapper included: nothing records an exit code
        deadline = time.time() + 5
        while jobs.status(job_id)["state"] == "running":
            assert time.time() < deadline
            time.sleep(0.05)
        result = jobs.status(job_id)
        assert result["state"] == "lost" and "without recording" in result["message"]

    def test_server_job_ended(self, project, monkeypatch):
        record = jobs.create(command="sleep 30",
                             server={"mode": "slurm", "slurm_job_id": "777"})
        record["pid"] = 12345
        jobs._write_record(config.JOBS_DIR / record["job_id"], record)
        monkeypatch.setattr(jobs.shutil, "which", lambda name: "/usr/bin/squeue")
        monkeypatch.setattr(jobs.slurm, "get_job_state", lambda *a, **k: "RUNNING")
        assert jobs.status(record["job_id"])["state"] == "running"
        jobs._host_cache.clear()
        monkeypatch.setattr(jobs.slurm, "get_job_state", lambda *a, **k: "TIMEOUT")
        result = jobs.status(record["job_id"])
        assert result["state"] == "lost" and "SLURM job 777" in result["message"]

    def test_squeue_failure_is_not_death(self, project, monkeypatch):
        record = jobs.create(command="sleep 30",
                             server={"mode": "slurm", "slurm_job_id": "778"})
        record["pid"] = 12345
        jobs._write_record(config.JOBS_DIR / record["job_id"], record)
        monkeypatch.setattr(jobs.shutil, "which", lambda name: "/usr/bin/squeue")

        def down(*args, **kwargs):
            raise jobs.slurm.SlurmCommandError("controller timeout")

        monkeypatch.setattr(jobs.slurm, "get_job_state", down)
        assert jobs.status(record["job_id"])["state"] == "running"

    def test_launch_that_never_reported_back(self, project, monkeypatch):
        record = jobs.create(command="true")
        assert jobs.status(record["job_id"])["state"] == "starting"
        monkeypatch.setattr(jobs, "_LAUNCH_GRACE_SECONDS", -1)
        assert jobs.status(record["job_id"])["state"] == "launch_failed"


class TestLog:
    def write(self, project, data: bytes):
        record = jobs.create(command="true")
        (config.JOBS_DIR / record["job_id"] / "output.log").write_bytes(data)
        return record["job_id"]

    def test_tail_lines(self, project):
        job_id = self.write(project, b"".join(b"line %d\n" % i for i in range(50)))
        log = jobs.read_log(job_id, tail_lines=3)
        assert log["text"].splitlines() == ["line 47", "line 48", "line 49"]
        assert log["truncated"] and log["next_offset"] == log["log_size"]

    def test_incremental_offsets_cover_the_log_exactly(self, project):
        data = b"".join(b"row %03d\n" % i for i in range(40))
        job_id = self.write(project, data)
        offset, pieces = 0, []
        while True:
            log = jobs.read_log(job_id, offset=offset, max_chars=64)
            pieces.append(log["text"])
            offset = log["next_offset"]
            if not log["truncated"]:
                break
        assert "".join(pieces) == data.decode()
        assert jobs.read_log(job_id, offset=offset)["text"] == ""

    def test_progress_bars_and_colors_are_cleaned(self, project):
        job_id = self.write(
            project, b"start\n 10%|#\r 50%|###\r100%|#####\n\x1b[31mred\x1b[0m\n"
        )
        assert jobs.read_log(job_id)["text"].splitlines() == [
            "start", "100%|#####", "red",
        ]

    def test_max_chars_keeps_the_tail(self, project):
        job_id = self.write(project, b"x" * 5000 + b"\nEND\n")
        log = jobs.read_log(job_id, max_chars=10)
        assert log["text"].endswith("END") and len(log["text"]) <= 10

    def test_no_log_yet(self, project):
        record = jobs.create(command="true")
        assert jobs.read_log(record["job_id"])["text"] == ""


class TestListAndCli:
    def test_list_is_newest_first_and_filters(self, project):
        first = start(command="true", name="one")
        finish(first)
        second = start(command="exit 2", name="two")
        finish(second)
        listed = jobs.list_jobs()
        assert [job["job_id"] for job in listed] == [second, first]
        assert [job["job_id"] for job in jobs.list_jobs(state="failed")] == [second]
        assert jobs.list_jobs(limit=1)[0]["name"] == "two"

    def test_notify_command_points_at_the_job_directory(self, project):
        job_id = start(command="true")
        command = jobs.notify_command(job_id)
        assert command.startswith(f"cd {project} && ")
        assert command.endswith(f"job wait {config.JOBS_DIR / job_id}")

    @pytest.mark.parametrize("command, code", [("echo fine", 0), ("exit 9", 9)])
    def test_cli_wait_exit_code_follows_the_job(self, project, capsys, command, code):
        job_id = start(command=command)
        with pytest.raises(SystemExit) as exit_info:
            cli._cmd_job(["wait", str(config.JOBS_DIR / job_id)])
        assert exit_info.value.code == code
        printed = capsys.readouterr().out
        assert job_id in printed and ("completed" if code == 0 else "failed") in printed

    def test_cli_wait_timeout(self, project):
        job_id = start(command="sleep 2")
        with pytest.raises(SystemExit) as exit_info:
            cli._cmd_job(["wait", job_id, "--timeout", "0.2"])
        assert exit_info.value.code == 124
        finish(job_id)

    def test_cli_list_status_and_tail(self, project, capsys):
        job_id = start(command="echo one; echo two", name="demo")
        finish(job_id)
        cli._cmd_job(["list"])
        assert "[demo]" in capsys.readouterr().out
        cli._cmd_job(["status", job_id])
        assert "completed (exit 0)" in capsys.readouterr().out
        cli._cmd_job(["tail", job_id, "-n", "1"])
        assert capsys.readouterr().out.strip() == "two"

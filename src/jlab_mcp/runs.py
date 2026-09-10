"""Background execution with durable progress and a reservation per kernel.

SQLite transactions use FULL synchronous writes. Captured messages survive an
MCP restart; messages never received cannot be recovered. An owner file lock
distinguishes a live monitor from a crashed process without trusting a PID.
"""

import fcntl
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from jlab_mcp.notebook import OutputSourceMismatch

logger = logging.getLogger("jlab-mcp")


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def server_key(client) -> str:
    # A replacement server at the same address must not inherit old kernels.
    value = f"{client.base_url}\n{client.token}"
    return hashlib.sha256(value.encode()).hexdigest()


def request_fingerprint(parameters: dict) -> str:
    return hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()


def error_summary(error: dict) -> dict:
    return {
        "ename": error.get("ename"),
        "evalue": error.get("evalue", "")[:500],
        "transient": error.get("transient", False),
    }


class RunStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.directory, 0o700)
        self.path = self.directory / "runs.sqlite3"
        self.owner = uuid.uuid4().hex
        self._owner_file = (self.directory / f"{self.owner}.owner").open("w")
        fcntl.flock(self._owner_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, request_id TEXT UNIQUE NOT NULL,
                    server_key TEXT NOT NULL, kernel_id TEXT NOT NULL,
                    active INTEGER NOT NULL, record TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_run_per_kernel
                    ON runs(server_key, kernel_id) WHERE active = 1;
                CREATE TABLE IF NOT EXISTS outputs (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL, cell_id TEXT NOT NULL,
                    cleared INTEGER NOT NULL DEFAULT 0, output TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS outputs_by_cell
                    ON outputs(run_id, cell_id, cleared);
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, record TEXT NOT NULL
                );
            """)
        os.chmod(self.path, 0o600)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    def owner_alive(self, owner: str) -> bool:
        if owner == self.owner and not self._owner_file.closed:
            return True
        try:
            # NFS may implement flock through byte-range locks, which require
            # a writable descriptor for an exclusive lock.
            with (self.directory / f"{owner}.owner").open("r+") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
        except FileNotFoundError:
            pass
        return False

    def close(self):
        """Release the monitor ownership lock, after workers have stopped."""
        self._owner_file.close()

    def find_request(self, request_id: str) -> dict | None:
        with self.connection() as db:
            row = db.execute(
                "SELECT record FROM runs WHERE request_id = ?", (request_id,)
            ).fetchone()
        return self.get(json.loads(row[0])["run_id"]) if row else None

    def get(self, run_id: str) -> dict:
        with self.connection() as db:
            row = db.execute(
                "SELECT record FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if not row:
            raise ValueError(f"Unknown run: {run_id}")
        record = json.loads(row[0])
        if record["state"] in (
            "queued",
            "running",
            "cancelling",
        ) and not self.owner_alive(record["owner"]):

            def lost(current):
                if current["state"] not in ("queued", "running", "cancelling"):
                    return
                current.update(
                    state="unknown",
                    finished_at=None,
                    monitor_ended_at=timestamp(),
                    ended_time=time.time(),
                    error_kind="monitor_lost",
                    error="MCP execution monitor stopped. Execution state is unknown; no code was resent.",
                )
                for cell in current["cells"]:
                    if cell["state"] in ("starting", "running"):
                        cell["state"] = "completed" if cell["completed"] else "unknown"
                        if not cell["completed"]:
                            cell["output_capture_complete"] = False

            record = self.update(run_id, lost)
        return record

    def reserve(self, record: dict, prepare=None) -> tuple[dict, bool]:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT record FROM runs WHERE request_id = ?", (record["request_id"],)
            ).fetchone()
            if existing:
                return json.loads(existing[0]), False
            busy = db.execute(
                "SELECT run_id FROM runs WHERE server_key = ? AND kernel_id = ? AND active = 1",
                (record["server_key"], record["kernel_id"]),
            ).fetchone()
            if busy:
                return {
                    "state": "busy",
                    "active_run_id": busy[0],
                    "message": "This kernel already has an active or uncertain run. Query or cancel that run first.",
                }, False
            if prepare:
                record["cells"] = prepare()
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, 1, ?)",
                (
                    record["run_id"],
                    record["request_id"],
                    record["server_key"],
                    record["kernel_id"],
                    json.dumps(record),
                ),
            )
        return record, True

    def update(
        self, run_id: str, change, *, cell_id: str = "", outputs=(), clear=False
    ) -> dict:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT record FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Unknown run: {run_id}")
            record = json.loads(row[0])
            change(record)
            if clear:
                db.execute(
                    "UPDATE outputs SET cleared = 1 WHERE run_id = ? AND cell_id = ?",
                    (run_id, cell_id),
                )
            for output in outputs:
                db.execute(
                    "INSERT INTO outputs(run_id, cell_id, output) VALUES (?, ?, ?)",
                    (run_id, cell_id, json.dumps(output)),
                )
            db.execute(
                "UPDATE runs SET record = ?, active = ? WHERE run_id = ?",
                (json.dumps(record), int(record["active"]), run_id),
            )
        return record

    def outputs(self, run_id: str, cell_id: str) -> list[dict]:
        with self.connection() as db:
            rows = db.execute(
                "SELECT output FROM outputs WHERE run_id = ? AND cell_id = ? AND cleared = 0 ORDER BY sequence",
                (run_id, cell_id),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def save_session(self, session) -> None:
        record = {
            "session_id": session.session_id,
            "kernel_id": session.kernel_id,
            "notebook_path": str(session.notebook_path),
            "server_key": server_key(session.jupyter_client),
        }
        with self.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?, ?)",
                (session.session_id, json.dumps(record)),
            )

    def sessions(self) -> list[dict]:
        with self.connection() as db:
            return [
                json.loads(row[0]) for row in db.execute("SELECT record FROM sessions")
            ]

    def delete_session(self, session_id: str) -> None:
        with self.connection() as db:
            db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))


class _CancelFlag:
    def __init__(self, store: RunStore, run_id: str):
        self.store, self.run_id = store, run_id

    def is_set(self):
        return self.store.get(self.run_id)["cancel_requested"]


class RunManager:
    def __init__(self, directory: Path):
        self.store = RunStore(directory)
        self._workers: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self._failures: dict[str, str] = {}
        self._unsaved_outputs: dict[tuple[str, str], list[dict]] = {}

    def record(self, run_id: str) -> dict:
        record = self.store.get(run_id)
        with self._lock:
            failure = self._failures.get(run_id)
        if failure and record["active"]:
            record.update(state="unknown", error_kind="monitor_error", error=failure)
            for cell in record["cells"]:
                if cell["cell_id"] == record["current_cell_id"]:
                    cell.update(
                        state="unknown",
                        capture_saved=False,
                        capture_error=failure,
                        output_capture_complete=False,
                    )
        return record

    def outputs(self, run_id: str, cell_id: str) -> list[dict]:
        with self._lock:
            unsaved = self._unsaved_outputs.get((run_id, cell_id))
        return unsaved if unsaved is not None else self.store.outputs(run_id, cell_id)

    def start(
        self,
        session,
        cells: list[dict],
        request_id: str,
        fingerprint: str,
        stop_on_error: bool = True,
        timeout: int = 0,
        prepare=None,
    ) -> dict:
        def cell_record(cell):
            return {
                **cell,
                "cell_id": cell.get("cell_id", cell.get("id")),
                "state": "pending",
                "started": False,
                "completed": False,
                "started_at": None,
                "finished_at": None,
                "started_time": None,
                "submitted_at": None,
                "execution_count": None,
                "output_capture_complete": False,
                "capture_saved": True,
                "notebook_saved": False,
                "source_mismatch": False,
                "save_error": None,
                "capture_error": None,
                "errors": [],
                "output_count": 0,
                "latest_output": "",
            }

        record = {
            "run_id": "run_" + uuid.uuid4().hex,
            "request_id": request_id,
            "fingerprint": fingerprint,
            "owner": self.store.owner,
            "session_id": session.session_id,
            "kernel_id": session.kernel_id,
            "notebook_path": str(session.notebook_path),
            "server_key": server_key(session.jupyter_client),
            "state": "queued",
            "active": True,
            "cancel_requested": False,
            "created_at": timestamp(),
            "created_time": time.time(),
            "finished_at": None,
            "ended_time": None,
            "current_cell_id": None,
            "error_kind": None,
            "error": None,
            "cells": [cell_record(cell) for cell in cells],
        }
        record, created = self.store.reserve(
            record,
            (lambda: [cell_record(cell) for cell in prepare()]) if prepare else None,
        )
        if record["state"] == "busy":
            return record
        if record["fingerprint"] != fingerprint:
            return {
                "state": "conflict",
                "run_id": record["run_id"],
                "message": "request_id was already used with different execution parameters.",
            }
        if created:
            thread = threading.Thread(
                target=self._work,
                args=(record["run_id"], session, stop_on_error, timeout),
                name=record["run_id"],
                daemon=True,
            )
            with self._lock:
                self._workers[record["run_id"]] = thread
            try:
                thread.start()
            except BaseException:
                self.store.update(
                    record["run_id"],
                    lambda r: r.update(
                        state="failed",
                        active=False,
                        error_kind="monitor_error",
                        error="Execution worker could not start",
                        ended_time=time.time(),
                        finished_at=timestamp(),
                    ),
                )
                with self._lock:
                    self._workers.pop(record["run_id"], None)
                raise
        return self.status(record["run_id"])

    def _work(self, run_id, session, stop_on_error, timeout):
        final_state = "completed"
        error_kind = None
        result = None
        cell_id = None
        try:
            self.store.update(run_id, lambda r: r.update(state="running"))
            cells = self.store.get(run_id)["cells"]
            for position, snapshot in enumerate(cells):
                result = None
                if self.store.get(run_id)["cancel_requested"]:
                    final_state = "cancelled"
                    break
                cell_id = snapshot["cell_id"]

                def change_cell(record, fields, position=position):
                    record["cells"][position].update(fields)

                def begin(record, cell_id=cell_id):
                    record["current_cell_id"] = cell_id
                    change_cell(record, {"state": "starting"})

                self.store.update(run_id, begin)
                capture_error = None

                def on_event(event, position=position, cell_id=cell_id):
                    nonlocal capture_error
                    fields = {}
                    kind = event["type"]
                    if kind == "submitted":
                        fields["request_msg_id"] = event["msg_id"]
                        fields["submitted_at"] = timestamp()
                    elif kind == "started":
                        fields.update(
                            started=True,
                            state="running",
                            started_at=timestamp(),
                            started_time=time.time(),
                        )
                    elif kind == "execution_count":
                        fields["execution_count"] = event["execution_count"]
                    elif kind == "completed":
                        fields.update(
                            completed=True,
                            finished_at=timestamp(),
                            output_capture_complete=event["output_capture_complete"],
                        )
                    elif kind == "connection_lost":
                        fields.update(
                            output_capture_complete=False,
                            connection_error="ConnectionLost",
                        )
                    elif kind == "cancel_error":
                        fields["cancel_error"] = event["message"]
                    new_outputs = event.get("outputs", [])

                    def capture(record):
                        cell = record["cells"][position]
                        cell.update(fields)
                        if kind == "clear_output":
                            cell.update(output_count=0, latest_output="")
                        cell["output_count"] += len(new_outputs)
                        for out in new_outputs:
                            if out["type"] == "text":
                                cell["latest_output"] = (
                                    cell["latest_output"] + out["content"]
                                )[-500:]
                            elif out["type"] == "error":
                                cell["latest_output"] = (
                                    f"{out.get('ename')}: {out.get('evalue')}"[-500:]
                                )
                        cell["updated_at"] = timestamp()

                    try:
                        self.store.update(
                            run_id,
                            capture,
                            cell_id=cell_id,
                            outputs=new_outputs,
                            clear=kind == "clear_output",
                        )
                    except Exception as exc:
                        # Continue collecting in memory if the durable store fails.
                        # Finalization retries saving; the error remains visible.
                        capture_error = str(exc)
                        logger.exception("Could not capture output for %s", run_id)

                result = session.jupyter_client.execute(
                    session.kernel_id,
                    snapshot["source"],
                    timeout or None,
                    on_event=on_event,
                    cancel_event=_CancelFlag(self.store, run_id),
                )
                outputs = result["outputs"]
                errors = [out for out in outputs if out["type"] == "error"]
                names = {out.get("ename") for out in errors}
                completed = result.get("completed", False)
                cancelled = self.store.get(run_id)["cancel_requested"]
                if names & {"KernelDied", "KernelGone"}:
                    cell_state, error_kind = "kernel_died", "kernel_died"
                elif not completed and not result.get("not_executed"):
                    cell_state = "unknown"
                    if "ExecutionTimeout" in names:
                        error_kind = "execution_timeout"
                    elif "ExecutionCancelled" in names:
                        error_kind = "cancellation_unconfirmed"
                    else:
                        error_kind = "connection_lost"
                elif cancelled or "ExecutionCancelled" in names:
                    cell_state, error_kind = "cancelled", "cancelled"
                elif errors:
                    cell_state = "failed"
                    error_kind = (
                        "connection_lost"
                        if "ConnectionLost" in names
                        else "python_exception"
                    )
                else:
                    cell_state = "completed"
                fields = {
                    "state": cell_state,
                    "started": result.get("started", False),
                    "completed": completed,
                    "finished_at": timestamp() if completed else None,
                    "capture_ended_at": timestamp(),
                    "execution_count": result.get("execution_count"),
                    "output_capture_complete": result.get(
                        "output_capture_complete", False
                    ),
                    "capture_error": capture_error,
                    "errors": errors,
                    "execution_failed": bool(
                        errors and error_kind == "python_exception"
                    ),
                    "connection_error": result.get("connection_error"),
                    "output_count": len(outputs),
                }
                captured = self.store.outputs(run_id, cell_id)
                self.store.update(
                    run_id,
                    lambda r, fields=fields: change_cell(r, fields),
                    cell_id=cell_id,
                    clear=captured != outputs,
                    outputs=outputs if captured != outputs else (),
                )
                cell_record = self.store.get(run_id)["cells"][position]
                provenance = {
                    key: cell_record.get(key)
                    for key in (
                        "cell_id",
                        "source_hash",
                        "execution_count",
                        "started_at",
                        "finished_at",
                        "submitted_at",
                        "output_capture_complete",
                        "capture_saved",
                        "capture_error",
                        "execution_failed",
                    )
                }
                provenance.update(run_id=run_id, state=cell_state)
                real_outputs = [out for out in outputs if not out.get("transient")]
                try:
                    if completed or (cell_record["started"] and real_outputs):
                        session.notebook_manager.update_cell_outputs_by_id(
                            session.notebook_path,
                            cell_id,
                            real_outputs,
                            execution_count=result.get("execution_count"),
                            executed_source_hash=snapshot["source_hash"],
                            provenance=provenance,
                        )
                        self.store.update(
                            run_id, lambda r: change_cell(r, {"notebook_saved": True})
                        )
                except OutputSourceMismatch:
                    self.store.update(
                        run_id, lambda r: change_cell(r, {"source_mismatch": True})
                    )
                except Exception as exc:
                    logger.warning("Notebook save failed for %s: %s", run_id, exc)
                    self.store.update(
                        run_id,
                        lambda r, error=str(exc): change_cell(r, {"save_error": error}),
                    )
                if cell_state in ("unknown", "kernel_died", "cancelled"):
                    final_state = cell_state
                    break
                if cell_state == "failed":
                    final_state = "failed"
                    if stop_on_error or error_kind != "python_exception":
                        break

            def finish(record):
                record.update(
                    state=final_state,
                    active=final_state == "unknown",
                    error_kind=error_kind,
                    ended_time=time.time(),
                    monitor_ended_at=timestamp(),
                    finished_at=timestamp() if final_state != "unknown" else None,
                )
                if final_state != "unknown":
                    record["current_cell_id"] = None

            self.store.update(run_id, finish)
        except Exception as exc:
            logger.exception("Execution monitor failed for %s", run_id)
            with self._lock:
                self._failures[run_id] = str(exc)
                if result is not None and cell_id is not None:
                    self._unsaved_outputs[(run_id, cell_id)] = result["outputs"]
            try:

                def monitor_failed(record, error=str(exc)):
                    record.update(
                        state="unknown",
                        error_kind="monitor_error",
                        error=error,
                        ended_time=time.time(),
                        monitor_ended_at=timestamp(),
                    )
                    for cell in record["cells"]:
                        if cell["cell_id"] == record["current_cell_id"]:
                            cell.update(
                                state="unknown",
                                capture_saved=False,
                                capture_error=error,
                                output_capture_complete=False,
                            )

                self.store.update(run_id, monitor_failed)
            except Exception:
                logger.exception("Could not persist monitor failure for %s", run_id)
        finally:
            with self._lock:
                self._workers.pop(run_id, None)

    def status(self, run_id: str, include_cells: bool = False) -> dict:
        record = self.record(run_id)
        cells = record["cells"]
        started = [cell for cell in cells if cell["started"]]
        current = next(
            (cell for cell in cells if cell["cell_id"] == record["current_cell_id"]),
            None,
        )
        result = {
            key: record[key]
            for key in (
                "run_id",
                "request_id",
                "session_id",
                "kernel_id",
                "notebook_path",
                "state",
                "created_at",
                "finished_at",
                "cancel_requested",
                "error_kind",
                "error",
            )
        }
        result.update(
            current_cell={"cell_id": current["cell_id"], "index": current["index"]}
            if current
            else None,
            started_code_cells=len(started),
            completed_code_cells=sum(cell["completed"] for cell in cells),
            total_code_cells=len(cells),
            completed_cell_ids=[cell["cell_id"] for cell in cells if cell["completed"]],
            elapsed_seconds=round(
                (record["ended_time"] or time.time()) - record["created_time"], 3
            ),
            current_cell_elapsed_seconds=round(time.time() - current["started_time"], 3)
            if current and current["started_time"]
            else None,
            latest_output=current["latest_output"]
            if current
            else next(
                (cell["latest_output"] for cell in reversed(cells) if cell["started"]),
                "",
            ),
            outputs_saved=bool(started)
            and all(cell["notebook_saved"] for cell in started),
            captured_outputs_saved=all(cell["capture_saved"] for cell in cells),
            output_capture_complete=record["state"]
            not in ("queued", "running", "cancelling", "unknown")
            and all(
                cell["output_capture_complete"]
                for cell in cells
                if cell["state"] != "pending"
            ),
            errors=[error_summary(out) for cell in cells for out in cell["errors"]],
            save_errors=[
                {"cell_id": cell["cell_id"], "error": cell["save_error"]}
                for cell in cells
                if cell["save_error"]
            ],
            source_mismatches=[
                cell["cell_id"] for cell in cells if cell["source_mismatch"]
            ],
            capture_errors=[
                {"cell_id": cell["cell_id"], "error": cell["capture_error"]}
                for cell in cells
                if cell["capture_error"]
            ],
        )
        if include_cells:
            result["cells"] = [
                {
                    **{
                        key: value
                        for key, value in cell.items()
                        if key not in ("source", "id", "errors")
                    },
                    "errors": [error_summary(out) for out in cell["errors"]],
                }
                for cell in cells
            ]
        return result

    def cancel(self, run_id: str, client=None) -> dict:
        record = self.record(run_id)
        if not record["active"]:
            return self.status(run_id)

        def request(record):
            record["cancel_requested"] = True
            if record["state"] != "unknown":
                record["state"] = "cancelling"

        self.store.update(run_id, request)
        # Live workers observe the durable flag, including requests from another
        # MCP process. They interrupt only after their own request was sent.
        if record["state"] == "unknown" and client is not None:
            if server_key(client) != record["server_key"]:
                raise ValueError("Run belongs to a different JupyterLab server")
            if client._kernel_exec_state(record["kernel_id"]) is not None:
                client.interrupt_kernel(record["kernel_id"])
            kernel_state = client._kernel_exec_state(record["kernel_id"])
            if kernel_state in ("idle", None):
                self.store.update(
                    run_id,
                    lambda r: r.update(
                        state="cancelled" if kernel_state == "idle" else "kernel_died",
                        error_kind="cancelled"
                        if kernel_state == "idle"
                        else "kernel_died",
                        active=False,
                        current_cell_id=None,
                        ended_time=time.time(),
                        finished_at=timestamp(),
                    ),
                )
        return self.status(run_id)

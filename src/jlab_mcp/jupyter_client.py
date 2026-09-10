import base64
import json
import logging
import threading
import time
import uuid

import requests
import websocket

logger = logging.getLogger("jlab-mcp")

# WebSocket recv wakes up every RECV_POLL_INTERVAL seconds so the
# thread stays responsive and the MCP stdio connection is never
# considered dead by Claude Code during long-running executions.
RECV_POLL_INTERVAL = 30

# A dropped WebSocket is recoverable: reconnect and keep listening up to this
# many times before giving up — never re-sending code that is already running.
_MAX_RECONNECTS = 3

# Seconds of total silence after an execute_request before the client asks
# the server (via REST) whether the request was lost. The kernel echoes
# status/execute_input as soon as it dequeues a request, so silence beyond
# this either means the request is queued behind other work (kernel busy)
# or never arrived (kernel idle).
_SILENT_REQUEST_TIMEOUT = 60

# A cached WebSocket that has been quiet longer than this is probed with a
# kernel_info round trip before an execute_request is trusted to it. Idle
# connections get silently killed (proxy/firewall/conntrack timeouts), and a
# send into a half-closed socket "succeeds" locally while the request never
# reaches the kernel.
_PROBE_IDLE_AFTER = 30

# Connection errors that indicate a broken WebSocket.
# WebSocketException covers handshake failures (e.g. WebSocketBadStatusException
# when the kernel no longer exists) and timeouts, which are not OSErrors.
_WS_CONNECTION_ERRORS = (
    websocket.WebSocketException,
    ConnectionError,
    OSError,
)


def _kernel_died_error(detail: str = "") -> dict:
    """Build a standardised 'KernelDied' error output dict."""
    reason = detail if detail else "likely OOM or crash"
    return {
        "type": "error",
        "ename": "KernelDied",
        "evalue": (
            f"Kernel died during execution ({reason}). "
            "All in-memory state is lost. "
            "Start a new session to continue."
        ),
        "traceback": [],
    }


def _kernel_gone_error() -> dict:
    """Error output for a kernel that no longer exists on the server."""
    return {
        "type": "error",
        "ename": "KernelGone",
        "evalue": (
            "Kernel no longer exists on the JupyterLab server "
            "(it was shut down or removed after repeated crashes). "
            "Use shutdown_session and start a new session to recover."
        ),
        "traceback": [],
    }


def _execution_cancelled_error() -> dict:
    """Error output for an execution aborted by user cancellation."""
    return {
        "type": "error",
        "ename": "ExecutionCancelled",
        "evalue": "Execution was cancelled by the user.",
        "traceback": [],
    }


def _connection_lost_error(still_running: bool = True) -> dict:
    """Connection failure leaves execution uncertain. It is not a Python error."""
    tail = (
        "Execution state is uncertain. The cell may still be running."
        if still_running else
        "The kernel is idle, but this request may have finished or never arrived. "
        "Execution state and output completeness are uncertain."
    )
    return {
        "type": "error",
        "ename": "ConnectionLost",
        "evalue": (
            "The output connection to JupyterLab was lost. " + tail +
            " Do not automatically re-run this request."
        ),
        "traceback": [],
        "transient": True,
    }


def _request_not_delivered_error() -> dict:
    """No execute_request was sent because opening the channels failed."""
    return {
        "type": "error", "ename": "ConnectionLost",
        "evalue": "Could not open kernel channels. No execute_request was sent.",
        "traceback": [], "transient": True, "not_executed": True,
    }


def _execution_timeout_error(timeout: int) -> dict:
    return {
        "type": "error",
        "transient": True,
        "ename": "ExecutionTimeout",
        "evalue": (
            f"Monitoring timed out after {timeout} seconds; the kernel was not interrupted. "
            "Use cancel_run for a tracked run, or interrupt_kernel otherwise."
        ),
        "traceback": [],
    }


class _KernelDiedOnProbe(Exception):
    """A buffered death broadcast surfaced while probing a cached socket."""


class JupyterLabClient:
    """HTTP + WebSocket client to JupyterLab on a compute node."""

    def __init__(self, host: str, port: int | str, token: str):
        self.host = host
        self.port = int(port)
        self.token = token
        self.base_url = f"http://{self.host}:{self.port}"
        self._headers = {"Authorization": f"token {self.token}"}
        self._ws_cache: dict[str, websocket.WebSocket] = {}
        # Last time each cached WebSocket demonstrably carried traffic —
        # used to decide when a cached socket must be probed before reuse.
        self._ws_last_used: dict[str, float] = {}
        # Guards _ws_cache, _ws_last_used, _exec_locks and _cancelled — never
        # held across network calls (connect/close happen outside the lock).
        self._ws_lock = threading.Lock()
        # One execution conversation per kernel at a time: a kernel executes
        # serially anyway, and two recv loops on one WebSocket steal each
        # other's messages (lost outputs, missed idle -> infinite wait).
        self._exec_locks: dict[str, threading.Lock] = {}
        # Kernels whose in-flight execution was cancelled via cancel_execution;
        # the executing thread must not reconnect-and-resend after the close.
        self._cancelled: set[str] = set()
        self._session_id = str(uuid.uuid4())

    def health_check(self) -> bool:
        """Check if JupyterLab is responding."""
        try:
            resp = requests.get(
                f"{self.base_url}/api/status",
                headers=self._headers,
                timeout=10,
            )
            return resp.status_code == 200
        except (requests.ConnectionError, requests.Timeout):
            return False

    def start_kernel(self, kernel_name: str = "python3") -> str:
        """Start a new kernel. Returns kernel_id."""
        resp = requests.post(
            f"{self.base_url}/api/kernels",
            headers=self._headers,
            json={"name": kernel_name},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["id"]

    def shutdown_kernel(self, kernel_id: str) -> None:
        """Shutdown a kernel and close its cached WebSocket."""
        self._close_ws(kernel_id)
        resp = requests.delete(
            f"{self.base_url}/api/kernels/{kernel_id}",
            headers=self._headers,
            timeout=10,
        )
        if resp.status_code != 404:
            resp.raise_for_status()

    def interrupt_kernel(self, kernel_id: str) -> None:
        """Interrupt a running kernel."""
        resp = requests.post(
            f"{self.base_url}/api/kernels/{kernel_id}/interrupt",
            headers=self._headers,
            timeout=10,
        )
        resp.raise_for_status()

    def list_kernels(self) -> list[dict]:
        """List all running kernels."""
        resp = requests.get(
            f"{self.base_url}/api/kernels",
            headers=self._headers,
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()

    def _kernel_exec_state(self, kernel_id: str) -> str | None:
        """The kernel's execution_state via REST ('idle'/'busy'/'starting'),
        or None if the kernel no longer exists.

        Lets a dropped socket (kernel alive) be told apart from a dead kernel
        without trusting the socket. Conservative: any transient REST error
        returns 'unknown', so a live kernel is never declared dead
        on a network blip — only a definitive 404 reports it gone.
        """
        try:
            resp = requests.get(
                f"{self.base_url}/api/kernels/{kernel_id}",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json().get("execution_state", "busy")
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            return "unknown"

    def _touch_ws(self, kernel_id: str) -> None:
        """Record that the kernel's cached socket just carried traffic."""
        with self._ws_lock:
            self._ws_last_used[kernel_id] = time.time()

    def _probe_cached_ws(self, ws: websocket.WebSocket, kernel_id: str) -> str:
        """Round-trip a kernel_info_request on a cached socket.

        Returns "ok" (socket live), "stale" (no answer / broken — evict and
        reconnect), or "kernel_died" (a buffered restarting/dead broadcast
        surfaced — the kernel restarted while idle and its state is gone).
        """
        msg_id = str(uuid.uuid4())
        try:
            ws.send(json.dumps({
                "header": {
                    "msg_id": msg_id,
                    "msg_type": "kernel_info_request",
                    "username": "",
                    "session": self._session_id,
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "content": {},
                "buffers": [],
                "channel": "shell",
            }))
            ws.settimeout(2)
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    return "stale"
                if not raw:
                    return "stale"  # close frame: peer already hung up
                msg = json.loads(raw)
                msg_type = msg.get("msg_type") or msg.get(
                    "header", {}
                ).get("msg_type", "")
                if msg_type == "status" and msg.get("content", {}).get(
                    "execution_state"
                ) in ("restarting", "dead"):
                    return "kernel_died"
                if msg.get("parent_header", {}).get("msg_id") == msg_id:
                    return "ok"
            return "stale"
        except Exception as e:
            logger.debug("Probe of cached WS for kernel %s failed: %s",
                         kernel_id, e)
            return "stale"
        finally:
            try:
                ws.settimeout(RECV_POLL_INTERVAL)
            except Exception:
                pass

    def _get_ws(self, kernel_id: str, probe: bool = True) -> websocket.WebSocket:
        """Get or create a cached WebSocket connection for a kernel.

        A cached socket that has been idle longer than _PROBE_IDLE_AFTER is
        probed (kernel_info round trip) before being handed out: idle sockets
        get silently killed by the network, and an execute_request sent into
        one vanishes without an error. A dead probe evicts the socket and
        falls through to a fresh connect.

        The connect happens outside _ws_lock so a slow handshake (wedged
        node) cannot stall threads working on other kernels or the
        cancellation path.
        """
        with self._ws_lock:
            ws = self._ws_cache.get(kernel_id)
            last_used = self._ws_last_used.get(kernel_id, 0.0)
            stale = None
            if ws is not None and ws.connected:
                if time.time() - last_used <= _PROBE_IDLE_AFTER:
                    return ws
            elif ws is not None:
                stale = self._ws_cache.pop(kernel_id, None)
                self._ws_last_used.pop(kernel_id, None)
                ws = None
        if ws is not None:
            verdict = self._probe_cached_ws(ws, kernel_id)
            if verdict == "ok":
                self._touch_ws(kernel_id)
                return ws
            self._close_ws(kernel_id)
            if verdict == "kernel_died":
                raise _KernelDiedOnProbe(
                    f"kernel {kernel_id} restarted/died while idle"
                )
        if stale is not None:
            try:
                stale.close()
            except Exception:
                pass
        ws_url = (
            f"ws://{self.host}:{self.port}"
            f"/api/kernels/{kernel_id}/channels"
            f"?token={self.token}&session_id={self._session_id}"
        )
        ws = websocket.create_connection(ws_url, timeout=RECV_POLL_INTERVAL)
        # The server accepts the WS upgrade before the kernel's ZMQ channels
        # are necessarily wired up; anything sent in that window is silently
        # dropped. Handshake before handing the socket out.
        if probe and not self._wait_channel_ready(ws):
            try:
                ws.close()
            except Exception:
                pass
            raise ConnectionError(
                f"Kernel {kernel_id} channels not ready (no kernel_info reply)"
            )
        with self._ws_lock:
            existing = self._ws_cache.get(kernel_id)
            if existing is not None and existing.connected:
                # Another thread connected first — use theirs.
                ws_extra = ws
                ws = existing
            else:
                self._ws_cache[kernel_id] = ws
                ws_extra = None
            self._ws_last_used[kernel_id] = time.time()
        if ws_extra is not None:
            try:
                ws_extra.close()
            except Exception:
                pass
        return ws

    def _close_ws(self, kernel_id: str) -> None:
        """Close and remove a cached WebSocket connection."""
        with self._ws_lock:
            ws = self._ws_cache.pop(kernel_id, None)
            self._ws_last_used.pop(kernel_id, None)
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _wait_channel_ready(self, ws: websocket.WebSocket, attempts: int = 3) -> bool:
        """Confirm the kernel actually answers on a fresh channels WebSocket.

        Sends kernel_info_request and waits for any reply parented to it.
        A freshly started kernel can take a moment before its ZMQ channels
        are bridged — until then, requests vanish without a trace, which
        would leave the execute recv-loop waiting forever.
        """
        for _ in range(attempts):
            msg_id = str(uuid.uuid4())
            ws.send(json.dumps({
                "header": {
                    "msg_id": msg_id,
                    "msg_type": "kernel_info_request",
                    "username": "",
                    "session": self._session_id,
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "content": {},
                "buffers": [],
                "channel": "shell",
            }))
            ws.settimeout(2)
            deadline = time.time() + 4
            try:
                while time.time() < deadline:
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        break  # re-send the request
                    if not raw:
                        return False  # close frame: connection is gone
                    msg = json.loads(raw)
                    if msg.get("parent_header", {}).get("msg_id") == msg_id:
                        return True
            finally:
                ws.settimeout(RECV_POLL_INTERVAL)
        return False

    def _get_exec_lock(self, kernel_id: str) -> threading.Lock:
        """Get (or create) the per-kernel execution lock."""
        with self._ws_lock:
            lock = self._exec_locks.get(kernel_id)
            if lock is None:
                lock = threading.Lock()
                self._exec_locks[kernel_id] = lock
            return lock

    def cancel_execution(self, kernel_id: str) -> None:
        """Abort an in-flight execution on this kernel.

        Closes the cached WebSocket (unblocking a thread stuck in recv)
        and marks the kernel cancelled so the execution thread does not
        reconnect and re-send the code.
        """
        with self._ws_lock:
            self._cancelled.add(kernel_id)
        self._close_ws(kernel_id)

    def execute(
        self, kernel_id: str, code: str, timeout: int | None = None,
        *, on_event=None, cancel_event=None,
    ) -> dict:
        """Execute once, with optional durable message capture and cancellation.

        Connections may be retried before sending code. Once a send is attempted,
        delivery is uncertain on failure and the execute_request is never resent.
        """
        with self._get_exec_lock(kernel_id):
            with self._ws_lock:
                self._cancelled.discard(kernel_id)
            for attempt in range(3):
                try:
                    ws = self._get_ws(kernel_id)
                    break
                except _KernelDiedOnProbe as exc:
                    error = _kernel_died_error(str(exc))
                    break
                except _WS_CONNECTION_ERRORS as exc:
                    self._close_ws(kernel_id)
                    if getattr(exc, "status_code", None) == 404:
                        error = _kernel_gone_error()
                        break
                    if self._was_cancelled(kernel_id):
                        error = _execution_cancelled_error()
                        break
                    if attempt == 2:
                        error = _request_not_delivered_error()
                        break
            else:
                raise AssertionError("unreachable")
            if "error" in locals():
                return {"outputs": [error], "execution_count": None,
                        "started": False, "completed": False,
                        "not_executed": True, "output_capture_complete": False}
            result = self._execute_on_ws(
                ws, kernel_id, code, timeout,
                on_event=on_event, cancel_event=cancel_event,
            )
            self._touch_ws(kernel_id)
            return result

    def execute_code(
        self, kernel_id: str, code: str, timeout: int | None = None
    ) -> list[dict]:
        """Execute code, returning just the output dicts (see execute())."""
        return self.execute(kernel_id, code, timeout)["outputs"]

    def _was_cancelled(self, kernel_id: str) -> bool:
        with self._ws_lock:
            return kernel_id in self._cancelled

    @staticmethod
    def _parse_png(png_base64: str) -> dict:
        """Wrap a base64 PNG image into an output dict (no resize)."""
        return {"type": "image", "content": png_base64}

    @staticmethod
    def _parse_jpeg(jpeg_base64: str) -> dict:
        """Decode a base64 JPEG, re-encode as PNG, return output dict.

        Downstream (_format_outputs) assumes PNG, so normalise here.
        """
        import io as _io

        from PIL import Image as _PILImage

        img = _PILImage.open(_io.BytesIO(base64.b64decode(jpeg_base64)))
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        return {"type": "image", "content": base64.b64encode(buf.getvalue()).decode("ascii")}

    def _execute_on_ws(
        self, ws, kernel_id: str, code: str, timeout: int | None,
        *, on_event=None, cancel_event=None,
    ) -> dict:
        """Capture parented messages until idle. Reconnects only listen."""
        outputs = []
        execution_count = None
        started = completed = gap = False
        connection_error = None
        msg_id = str(uuid.uuid4())
        kernel_session = None
        seen_messages = set()
        pending_clear = False

        def emit(kind, **fields):
            if on_event:
                on_event({"type": kind, "msg_id": msg_id, **fields})

        def result(**extra):
            return {
                "outputs": outputs, "execution_count": execution_count,
                "started": started, "completed": completed,
                "output_capture_complete": completed and not gap,
                "connection_error": connection_error, **extra,
            }

        def cancelled():
            return self._was_cancelled(kernel_id) or (
                cancel_event is not None and cancel_event.is_set()
            )

        if cancelled():
            outputs.append(_execution_cancelled_error())
            return result(not_executed=True)
        execute_msg = {
            "header": {
                "msg_id": msg_id, "msg_type": "execute_request",
                "username": "", "session": self._session_id,
                "version": "5.3",
            },
            "parent_header": {}, "metadata": {}, "buffers": [],
            "content": {
                "code": code, "silent": False, "store_history": True,
                "user_expressions": {}, "allow_stdin": False, "stop_on_error": True,
            },
            "channel": "shell",
        }
        # Persist the request identity before attempting delivery.
        emit("submitted")
        if cancelled():
            outputs.append(_execution_cancelled_error())
            return result(not_executed=True)
        try:
            ws.send(json.dumps(execute_msg))
        except _WS_CONNECTION_ERRORS:
            self._close_ws(kernel_id)
            outputs.append(_connection_lost_error())
            return result()

        poll_interval = 1 if cancel_event is not None else RECV_POLL_INTERVAL
        ws.settimeout(poll_interval)
        start_time = time.time()
        reconnects = 0
        cancel_time = None
        while True:
            if cancelled() and cancel_time is None:
                cancel_time = time.time()
                try:
                    self.interrupt_kernel(kernel_id)
                except Exception as exc:
                    logger.warning("Kernel interrupt failed: %s", exc)
                    emit("cancel_error", message=str(exc))
            if cancel_time is not None and time.time() - cancel_time >= 10:
                outputs.append({**_execution_cancelled_error(), "transient": True,
                                "evalue": "Interrupt requested; execution completion is unconfirmed."})
                break
            if timeout is not None:
                remaining = timeout - (time.time() - start_time)
                if remaining <= 0:
                    outputs.append(_execution_timeout_error(timeout))
                    break
                ws.settimeout(min(poll_interval, max(0.1, remaining)))
            try:
                raw = ws.recv()
                if not raw:
                    raise websocket.WebSocketConnectionClosedException("empty close frame")
            except websocket.WebSocketTimeoutException:
                elapsed = time.time() - start_time
                if gap or (not started and elapsed >= _SILENT_REQUEST_TIMEOUT):
                    state = self._kernel_exec_state(kernel_id)
                    if state is None:
                        outputs.append(_kernel_gone_error())
                        break
                    if state == "idle":
                        outputs.append(_connection_lost_error(still_running=False))
                        break
                continue
            except _WS_CONNECTION_ERRORS:
                self._close_ws(kernel_id)
                if self._was_cancelled(kernel_id):
                    outputs.append(_execution_cancelled_error())
                    break
                gap = True
                connection_error = "ConnectionLost"
                emit("connection_lost")
                state = self._kernel_exec_state(kernel_id)
                if state is None:
                    outputs.append(_kernel_gone_error())
                    break
                if state == "idle":
                    outputs.append(_connection_lost_error(still_running=False))
                    break
                # Readiness probes use shell requests, which wait behind a long
                # execution. Reconnect without a probe and keep the same parent id.
                if reconnects < _MAX_RECONNECTS:
                    reconnects += 1
                    try:
                        ws = self._get_ws(kernel_id, probe=False)
                        ws.settimeout(poll_interval)
                        continue
                    except _WS_CONNECTION_ERRORS:
                        pass
                outputs.append(_connection_lost_error())
                break

            try:
                msg = json.loads(raw)
            except (ValueError, TypeError):
                gap = True
                connection_error = "InvalidKernelMessage"
                emit("connection_lost")
                continue
            header = msg.get("header", {})
            msg_type = msg.get("msg_type") or header.get("msg_type", "")
            content = msg.get("content", {})
            if msg_type == "status" and content.get("execution_state") in ("restarting", "dead"):
                self._close_ws(kernel_id)
                outputs.append(_kernel_died_error(content["execution_state"]))
                break
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            incoming_session = header.get("session")
            if kernel_session and incoming_session and incoming_session != kernel_session:
                self._close_ws(kernel_id)
                outputs.append(_kernel_died_error("kernel session changed"))
                break
            kernel_session = incoming_session or kernel_session
            incoming_id = header.get("msg_id")
            if incoming_id:
                if incoming_id in seen_messages:
                    continue
                seen_messages.add(incoming_id)
            if not started:
                started = True
                emit("started")
            if msg_type in ("execute_input", "execute_reply", "execute_result"):
                count = content.get("execution_count")
                if count is not None:
                    execution_count = count
                    emit("execution_count", execution_count=count)
            if msg_type == "clear_output":
                pending_clear = content.get("wait", False)
                if not pending_clear:
                    outputs.clear()
                    emit("clear_output")
                continue
            new_outputs = []
            if msg_type == "stream" and content.get("text"):
                new_outputs.append({"type": "text", "content": content["text"],
                                    "name": content.get("name", "stdout")})
            elif msg_type in ("execute_result", "display_data", "update_display_data"):
                data = content.get("data", {})
                if "text/plain" in data and (msg_type == "execute_result" or not any(
                    mime in data for mime in ("image/png", "image/jpeg")
                )):
                    out = {"type": "text", "content": data["text/plain"]}
                    if msg_type == "execute_result":
                        out["result"] = True
                    new_outputs.append(out)
                if "image/png" in data:
                    new_outputs.append(self._parse_png(data["image/png"]))
                elif "image/jpeg" in data:
                    new_outputs.append(self._parse_jpeg(data["image/jpeg"]))
                # Keep display replacements in the capture history as received.
            elif msg_type == "error":
                new_outputs.append({"type": "error", "ename": content.get("ename", ""),
                                    "evalue": content.get("evalue", ""),
                                    "traceback": content.get("traceback", [])})
            elif msg_type == "execute_reply" and content.get("status") == "error":
                if not any(out["type"] == "error" for out in outputs):
                    new_outputs.append({"type": "error", "ename": content.get("ename", "Error"),
                                        "evalue": content.get("evalue", ""),
                                        "traceback": content.get("traceback", [])})
            elif msg_type == "execute_reply" and content.get("status") == "aborted":
                new_outputs.append({"type": "error", "ename": "ExecutionAborted",
                                    "evalue": "Kernel aborted this request.", "traceback": []})
            elif msg_type == "status" and content.get("execution_state") == "idle":
                completed = True
                emit("completed", output_capture_complete=not gap)
                break
            if new_outputs:
                if pending_clear:
                    outputs.clear()
                    emit("clear_output")
                    pending_clear = False
                outputs.extend(new_outputs)
                emit("outputs", outputs=new_outputs)
        return result()

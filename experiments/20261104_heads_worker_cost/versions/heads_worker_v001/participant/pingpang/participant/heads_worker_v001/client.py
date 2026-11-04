"""One bounded synchronous child: independent Torch threads, same release order."""
import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

MAX_LINE_BYTES = 262144
STARTUP_TIMEOUT = 60.
RESPONSE_TIMEOUT = 15.


class WorkerHeads:
    def __init__(self, weights_root, mode, stderr_path, *, startup_timeout=STARTUP_TIMEOUT,
                 response_timeout=RESPONSE_TIMEOUT, worker_script=None):
        if mode not in ("joint", "tcn"):
            raise ValueError("Unknown head mode")
        self.process = self.reader = self.writer = self.stderr = None
        self.closed = False
        self.lock = threading.Lock()
        self.messages = queue.Queue(maxsize=2)
        self.writes = queue.Queue(maxsize=1)
        self.inflight = False
        self.response_timeout = response_timeout
        self.requests = 0
        self.forward_seconds = self.roundtrip_seconds = 0.
        self.exit_code = None
        self.lifecycle_created = False
        self.worker_identity = uuid.uuid4().hex
        self.proc_start_ticks = None
        self.parent_thread_counts = self._parent_counts()
        script = Path(worker_script) if worker_script is not None else Path(__file__).with_name("worker.py")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        stderr_path = Path(stderr_path)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self.stderr = stderr_path.open("xb")
        self.lifecycle_path = stderr_path.with_name("lifecycle.json")
        started = time.perf_counter()
        try:
            self.process = subprocess.Popen([sys.executable, "-u", "-B", str(script),
                "--weights", str(Path(weights_root).resolve()), "--mode", mode, "--identity", self.worker_identity],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                env=env, bufsize=0)
            proc = Path(f"/proc/{self.process.pid}/stat")
            if proc.is_file():
                self.proc_start_ticks = int(proc.read_text().rsplit(") ", 1)[1].split()[19])
            with self.lifecycle_path.open("x", encoding="utf-8") as handle:
                json.dump(dict(pid=self.process.pid, proc_start_ticks=self.proc_start_ticks,
                               worker_identity=self.worker_identity, started=True), handle)
            self.lifecycle_created = True
            # Inherit the caller process group so an outer batch timeout also kills this child.
            self.reader = threading.Thread(target=self._read, name="heads-protocol-reader", daemon=True)
            self.reader.start()
            self.writer = threading.Thread(target=self._write, name="heads-protocol-writer", daemon=True)
            self.writer.start()
            ready = self._receive(startup_timeout)
            if (ready.get("kind") != "ready" or ready.get("pid") != self.process.pid or
                    ready.get("threads") != 2 or ready.get("cpu_only") is not True or
                    ready.get("worker_identity") != self.worker_identity or ready.get("proc_start_ticks") != self.proc_start_ticks):
                raise RuntimeError("Invalid worker ready contract")
            self.info = dict(ready["info"])
            self.info["worker"] = dict(pid=self.process.pid, startup_and_load_seconds=time.perf_counter()-started,
                worker_identity=self.worker_identity, proc_start_ticks=self.proc_start_ticks,
                reported_startup_seconds=ready["startup_seconds"], threads=2, interop_threads=ready["interop_threads"],
                starts=1, cpu_only=True, parent_threads_before=self.parent_thread_counts,
                parent_threads_after=self._parent_counts(), synchronous=True)
            self._assert_parent_counts()
            atexit.register(self.close)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _parent_counts():
        module = sys.modules.get("torch")
        return None if module is None else dict(intra=module.get_num_threads(), interop=module.get_num_interop_threads())

    def _assert_parent_counts(self):
        if self._parent_counts() != self.parent_thread_counts:
            raise RuntimeError("Parent Torch thread counts changed")

    def _read(self):
        try:
            while True:
                line = self.process.stdout.readline(MAX_LINE_BYTES+1)
                if not line:
                    self.messages.put((False, "Worker stdout closed"), timeout=1.)
                    return
                if len(line) > MAX_LINE_BYTES or not line.endswith(b"\n"):
                    raise ValueError("Oversized or incomplete worker response")
                self.messages.put((True, json.loads(line)), timeout=1.)
        except BaseException as error:
            try:
                self.messages.put((False, str(error)), timeout=1.)
            except queue.Full:
                pass

    def _receive(self, timeout):
        try:
            valid, result = self.messages.get(timeout=timeout)
        except queue.Empty as error:
            raise TimeoutError("CPU head worker response timeout") from error
        if not valid or result.get("kind") == "error":
            raise RuntimeError("CPU head worker failed: " + str(result))
        return result

    def _write(self):
        try:
            while True:
                payload = self.writes.get()
                if payload is None:
                    return
                remaining = memoryview(payload)
                while remaining:
                    written = self.process.stdin.write(remaining)
                    if written is None or written <= 0:
                        raise BrokenPipeError("Worker stdin short write made no progress")
                    remaining = remaining[written:]
                self.process.stdin.flush()
        except BaseException as error:
            try:
                self.messages.put((False, "Worker stdin write failed: " + str(error)), timeout=1.)
            except queue.Full:
                pass

    def __call__(self, feature):
        with self.lock:
            if self.closed:
                raise RuntimeError("CPU head worker is closed")
            try:
                self._assert_parent_counts()
                identity = self.requests + 1
                request = dict(id=identity, feature={key: feature[key] for key in ("sequence_2d", "summary_2d")})
                payload = (json.dumps(request, allow_nan=False, separators=(",", ":"))+"\n").encode("utf-8")
                if len(payload) > MAX_LINE_BYTES:
                    raise ValueError("Oversized worker request")
                started = time.perf_counter()
                self.inflight = True
                self.writes.put_nowait(payload)
                result = self._receive(self.response_timeout)
                if result.get("kind") != "result" or result.get("id") != identity:
                    raise RuntimeError("Worker response identity/order differs")
                self.requests = identity
                self.inflight = False
                self.roundtrip_seconds += time.perf_counter()-started
                self.forward_seconds += float(result["forward_seconds"])
                self._assert_parent_counts()
                return result["scores"]
            except BaseException:
                self.close()
                raise

    def receipt(self):
        return dict(pid=self.process.pid, requests=self.requests, starts=1, threads=2, cpu_only=True,
            worker_identity=self.worker_identity, proc_start_ticks=self.proc_start_ticks,
            elapsed_forward_seconds=self.forward_seconds, ipc_roundtrip_seconds=self.roundtrip_seconds,
            alive=self.process.poll() is None, parent_thread_counts=self._parent_counts(),
            closed=self.closed, exit_code=self.exit_code)

    def close(self):
        if self.closed:
            return
        started = time.perf_counter()
        self.closed = True
        atexit.unregister(self.close)
        if self.process is not None:
            # A stuck write/forward must not block close(stdin); terminate before closing that pipe.
            if self.inflight and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2.)
            try:
                self.writes.put_nowait(None)
            except queue.Full:
                pass
            if self.writer is not None:
                self.writer.join(timeout=1.)
            if self.process.stdin is not None:
                try:
                    self.process.stdin.close()
                except (OSError, ValueError):
                    pass
            try:
                self.process.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2.)
            self.exit_code = self.process.returncode
            if self.reader is not None:
                self.reader.join(timeout=1.)
            if self.process.stdout is not None:
                self.process.stdout.close()
            if self.stderr is not None:
                self.stderr.close()
            child_close = None
            while not self.messages.empty():
                valid, value = self.messages.get_nowait()
                if valid and value.get("kind") == "closed" and value.get("worker_identity") == self.worker_identity:
                    child_close = value
            if self.lifecycle_created:
                with self.lifecycle_path.open("w", encoding="utf-8") as handle:
                    json.dump(dict(pid=self.process.pid, proc_start_ticks=self.proc_start_ticks,
                                   worker_identity=self.worker_identity, started=True, closed=True,
                                   exit_code=self.exit_code, requests=self.requests,
                                   close_seconds=time.perf_counter()-started, child_close=child_close,
                                   reader_alive=self.reader.is_alive() if self.reader else False,
                                   writer_alive=self.writer.is_alive() if self.writer else False), handle)
        if self.stderr is not None:
            self.stderr.close()

    def __del__(self):
        try:
            self.close()
        except BaseException:
            pass

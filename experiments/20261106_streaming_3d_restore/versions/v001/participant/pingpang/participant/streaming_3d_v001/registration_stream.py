"""Old bounded registration scheduling around the current native-size kernel.

The scheduling lifecycle is derived from 20261021 static z_auto_v001/streaming.py.
Geometry, LK, QC, coordinates and motion configuration come from the frozen
reference_native_evidence_v001 parent. Workers retain no Solution or RGB frames.
"""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
import queue
import threading
import time

import cv2
import numpy as np

from ..reference_native_evidence_v001 import geometry


class _NativeKernel:
    def __init__(self, reference_image, reference, table_xy, width, height):
        self.width, self.height = width, height
        self.kernel = geometry.LKRegistrationKernel(
            geometry.RegistrationKernel(reference_image, reference, table_xy,
                                        geometry.motion_config(), (width, height)),
            reference_image)

    def one(self, frame_id, image):
        row = geometry.scalar(self.kernel.one(frame_id, image))
        if row.get("lk_diagnostics", {}).get("lk_reason") == "lk_opencv_error":
            raise RuntimeError(f"LK OpenCV execution failure at native frame {frame_id}")
        contract = row.get("coordinate_contract", {})
        if (contract.get("native_size") != [self.width, self.height] or
                contract.get("matrix_space") != "native_pixels"):
            raise ValueError("Registration coordinate identity mismatch")
        matrix = row.get("H_source_to_reference")
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
                    not np.array_equal(matrix[2], [0., 0., 1.])):
                raise ValueError("Invalid native affine output")
        return row


def _worker(tasks, kernel, stopped):
    while not stopped.is_set():
        try:
            item = tasks.get(timeout=.05)
        except queue.Empty:
            return
        try:
            if item is None:
                return
            frame_id, image, future = item
            if future.set_running_or_notify_cancel():
                started = time.perf_counter()
                try:
                    value = kernel.one(frame_id, image)
                except BaseException as error:
                    future.set_exception(error)
                else:
                    future.set_result((value, started, time.perf_counter()))
        finally:
            tasks.task_done()


class RegistrationStream:
    """At most 2*workers pending jobs; idle workers expire and finish joins all."""

    def __init__(self, grays, reference, table_xy, width, height, workers=16):
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("Registration workers must be an integer in [1, 16]")
        self.workers, self.capacity = workers, 2 * workers
        self.started = time.perf_counter()
        cv2.setNumThreads(1)
        self._validate_gray(grays, reference)
        self.kernel = _NativeKernel(grays[reference], reference, table_xy, width, height)
        self.reference_seconds = time.perf_counter() - self.started
        self.grays = grays
        self.tasks = queue.Queue(maxsize=self.capacity)
        self.stopped = threading.Event()
        self.threads, self.pending, self.deferred = [], {}, deque()
        self.offered = {reference}
        self.rows = {reference: self.kernel.one(reference, grays[reference])}
        self.maximum_pending = self.maximum_threads = self.threads_created = 0
        self.worker_sum_seconds = 0.
        self.first_submit_time = self.last_complete_time = None
        self.closed = False

    @staticmethod
    def _validate_gray(grays, frame_id):
        if frame_id not in grays:
            raise ValueError("Registration frame has not been received")
        image = grays[frame_id]
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.shape != (540, 960)):
            raise ValueError("Registration images must use the G1 960x540 uint8 grid")

    def _collect(self):
        for frame_id, future in list(self.pending.items()):
            if future.done():
                row, started, ended = future.result()
                self.rows[frame_id] = row
                self.worker_sum_seconds += ended - started
                self.last_complete_time = max(self.last_complete_time or ended, ended)
                del self.pending[frame_id]

    def pump(self):
        if self.closed:
            raise RuntimeError("Registration stream already closed")
        self._collect()
        alive = []
        for thread in self.threads:
            if thread.is_alive():
                alive.append(thread)
            else:
                thread.join()
        self.threads = alive
        while self.deferred and len(self.pending) < self.capacity:
            frame_id = self.deferred.popleft()
            future = Future()
            self.tasks.put_nowait((frame_id, self.grays[frame_id], future))
            self.pending[frame_id] = future
            if self.first_submit_time is None:
                self.first_submit_time = time.perf_counter()
        # A worker may expire while work arrives. Every add_frame and finish
        # pumps again, so no queue can remain stranded behind an expired worker.
        if not self.tasks.empty():
            while len(self.threads) < self.workers:
                thread = threading.Thread(target=_worker,
                    args=(self.tasks, self.kernel, self.stopped),
                    name="streaming_native_registration", daemon=False)
                thread.start()
                self.threads.append(thread)
                self.threads_created += 1
        self.maximum_pending = max(self.maximum_pending, len(self.pending))
        self.maximum_threads = max(self.maximum_threads, len(self.threads))

    def offer(self, frames):
        for frame_id in frames:
            self._validate_gray(self.grays, frame_id)
            if frame_id not in self.offered:
                self.offered.add(frame_id)
                self.deferred.append(frame_id)
        self.pump()

    def finish(self):
        started = time.perf_counter()
        try:
            while self.deferred or self.pending:
                self.pump()
                if self.pending:
                    wait(list(self.pending.values()), timeout=.1, return_when=FIRST_COMPLETED)
            result = [self.rows[f] for f in sorted(self.rows)]
            if set(self.rows) != self.offered:
                raise RuntimeError("Incomplete streaming registration results")
        finally:
            self.close()
        metrics = dict(workers=self.workers, pending_limit=self.capacity,
            maximum_pending=self.maximum_pending, maximum_live_threads=self.maximum_threads,
            threads_created=self.threads_created, worker_sum_sec=self.worker_sum_seconds,
            reference_features_sec=self.reference_seconds,
            finish_wait_sec=time.perf_counter() - started,
            registration_lifetime_sec=time.perf_counter() - self.started,
            first_submit_after_reference_sec=None if self.first_submit_time is None else self.first_submit_time-self.started,
            last_complete_after_reference_sec=None if self.last_complete_time is None else self.last_complete_time-self.started,
            completed_frames=len(self.rows), worker_threads_joined=True)
        return result, metrics

    def close(self):
        if self.closed:
            return
        self.stopped.set()
        for future in self.pending.values():
            future.cancel()
        while True:
            try:
                self.tasks.get_nowait()
                self.tasks.task_done()
            except queue.Empty:
                break
        for thread in self.threads:
            if thread.is_alive():
                self.tasks.put_nowait(None)
        for thread in self.threads:
            thread.join()
        while True:
            try:
                self.tasks.get_nowait()
                self.tasks.task_done()
            except queue.Empty:
                break
        self.pending.clear()
        self.deferred.clear()
        self.threads.clear()
        self.grays = self.kernel = None
        self.closed = True

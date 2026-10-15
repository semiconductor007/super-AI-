"""Bounded CPU registration while the original detector processes later frames.

Workers expire when idle. They hold only immutable registration inputs and a
finite task queue, not the Solution or the complete video. A decoder failure can
skip finish_video; idle expiry prevents abandoned persistent worker pools then.
Normal finish and reset explicitly join workers before releasing inputs.
"""
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, wait, FIRST_COMPLETED

import cv2
import numpy as np

from .motion_math import fit_frame
from .quality import quality


def scalar(x):
    if isinstance(x, dict): return {k: scalar(v) for k, v in x.items()}
    if isinstance(x, list): return [scalar(v) for v in x]
    return x.item() if hasattr(x, 'item') else x


class ReferenceSelection:
    def __init__(self, table, meta):
        self.table, self.meta = table, meta
        n = meta.n_frames
        self.requests = list(dict.fromkeys([n//2, n//4, 3*n//4, 0, n-1]))
        self.review, self.chosen = [], None
        self.seconds = 0.
        self.available_at_input_frame = None

    def advance(self, references, input_frame):
        while self.chosen is None and len(self.review) < len(self.requests):
            f = self.requests[len(self.review)]
            if f not in references: break
            started = time.perf_counter()
            if hasattr(self.table, 'infer_reference'):
                row = dict(frame_id=f, **self.table.infer_reference(references[f]))
                qc = row['geometry']
            else:
                xy, visible, peak = self.table.infer(references[f])
                qc = quality(xy, visible, self.meta.width, self.meta.height)
                row = dict(frame_id=f, keypoints_xy=xy.tolist(),
                           visibility=visible.astype(int).tolist(), raw_peak=peak.tolist(), geometry=qc)
            self.review.append(row)
            if qc['usable']:
                self.chosen = row
                self.available_at_input_frame = input_frame
            self.seconds += time.perf_counter()-started


class RegistrationKernel:
    """The same independent per-frame SIFT/BF/RANSAC calculation as v004."""
    def __init__(self, reference_image, reference, table_xy, config):
        self.reference, self.config = reference, config
        corners = np.asarray(table_xy)[[0, 1, 4, 5]]
        self.centroid = corners.mean(0)
        lo = np.maximum(corners.min(0)-[250, 180], [0, 100])
        hi = np.minimum(corners.max(0)+[250, 180], [1920, 980])
        self.mask = np.zeros((540, 960), np.uint8)
        a, b = np.floor(lo/2).astype(int), np.ceil(hi/2).astype(int)
        self.mask[a[1]:b[1], a[0]:b[0]] = 255
        self.kp, self.des = self.sift().detectAndCompute(reference_image, self.mask)

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=2500, contrastThreshold=.02, edgeThreshold=10, sigma=1.6)

    def one(self, f, image):
        cv2.setRNGSeed(self.config['seed']+f)
        if f == self.reference:
            r = dict(status='accepted', reason='reference_identity', H_source_to_reference=np.eye(3).tolist())
        else:
            kp, des = self.sift().detectAndCompute(image, self.mask)
            r = fit_frame(kp, des, self.kp, self.des, self.centroid, self.config, cv2.BFMatcher(cv2.NORM_L2))
        r.pop('validation_matches', None)
        return dict(frame_id=f, **scalar(r))


def _worker(tasks, kernel, stopped):
    # No closure over a registrar/Solution. Finite queue and idle expiry also
    # handle the official runner skipping finish_video after a decoder error.
    while not stopped.is_set():
        try: item = tasks.get(timeout=.05)
        except queue.Empty: return
        try:
            if item is None: return
            f, image, future = item
            if future.set_running_or_notify_cancel():
                started = time.perf_counter()
                try: value = kernel.one(f, image)
                except BaseException as ex: future.set_exception(ex)
                else: future.set_result((value, started, time.perf_counter()))
        finally: tasks.task_done()


class RegistrationStream:
    def __init__(self, gray, reference, table_xy, config, workers):
        self.workers = max(1, workers)
        self.capacity = 2*self.workers
        self.started = time.perf_counter()
        self.kernel = RegistrationKernel(gray[reference], reference, table_xy, config)
        self.reference_seconds = time.perf_counter()-self.started
        self.gray = gray
        # Allocate room for the optional finish phase; pending is still limited
        # to 2*current workers, so streaming submissions remain bounded by 16.
        self.tasks = queue.Queue(maxsize=32)
        self.stopped = threading.Event()
        self.threads, self.pending, self.deferred = [], {}, deque()
        self.offered, self.rows = {reference}, {reference: self.kernel.one(reference, gray[reference])}
        self.maximum_pending = self.maximum_threads = self.threads_created = 0
        self.worker_sum_seconds = 0.
        self.first_submit_time = self.last_complete_time = None
        self.closed = False
        self.streaming_workers = self.workers
        self.finish_workers = self.workers

    def _collect(self):
        for f, future in list(self.pending.items()):
            if future.done():
                row, started, ended = future.result()
                self.rows[f] = row
                self.worker_sum_seconds += ended-started
                self.last_complete_time = max(self.last_complete_time or ended, ended)
                del self.pending[f]

    def pump(self):
        if self.closed: raise RuntimeError('Registration stream already closed')
        self._collect()
        alive = []
        for thread in self.threads:
            if thread.is_alive(): alive.append(thread)
            else: thread.join()
        self.threads = alive
        while self.deferred and len(self.pending) < self.capacity:
            f = self.deferred.popleft()
            future = Future()
            self.tasks.put_nowait((f, self.gray[f], future))
            self.pending[f] = future
            if self.first_submit_time is None: self.first_submit_time = time.perf_counter()
        # A worker can expire just as work arrives. Subsequent pump/finish
        # retries this check, so queued work cannot strand the finish wait.
        if not self.tasks.empty():
            while len(self.threads) < self.workers:
                thread = threading.Thread(target=_worker, args=(self.tasks, self.kernel, self.stopped),
                                          name='z_registration', daemon=False)
                thread.start()
                self.threads.append(thread)
                self.threads_created += 1
        self.maximum_pending = max(self.maximum_pending, len(self.pending))
        self.maximum_threads = max(self.maximum_threads, len(self.threads))

    def offer(self, frames):
        for f in frames:
            if not 0 <= f < len(self.gray): raise ValueError('Registration frame outside video')
            if f not in self.offered:
                self.offered.add(f)
                self.deferred.append(f)
        self.pump()

    def finish(self, workers=None):
        started = time.perf_counter()
        streaming_pending, streaming_threads = self.maximum_pending, self.maximum_threads
        if workers is not None:
            if not self.workers <= workers <= 16: raise ValueError('Invalid finish worker limit')
            self.workers = workers
            self.capacity = 2*workers
            self.finish_workers = workers
        try:
            while self.deferred or self.pending:
                self.pump()
                if self.pending: wait(list(self.pending.values()), timeout=.1, return_when=FIRST_COMPLETED)
            result = [self.rows[f] for f in sorted(self.rows)]
            assert set(self.rows) == self.offered
        finally: self.close()
        metrics = dict(workers=self.streaming_workers, finish_workers=self.finish_workers,
                       streaming_maximum_pending=streaming_pending,
                       streaming_maximum_live_threads=streaming_threads,
                       pending_limit=self.capacity, maximum_pending=self.maximum_pending,
                       maximum_live_threads=self.maximum_threads, threads_created=self.threads_created,
                       worker_sum_sec=self.worker_sum_seconds, reference_features_sec=self.reference_seconds,
                       finish_wait_sec=time.perf_counter()-started,
                       registration_lifetime_sec=time.perf_counter()-self.started,
                       first_submit_after_reference_sec=None if self.first_submit_time is None else self.first_submit_time-self.started,
                       last_complete_after_reference_sec=None if self.last_complete_time is None else self.last_complete_time-self.started,
                       completed_frames=len(self.rows), worker_threads_joined=True)
        return result, metrics

    def close(self):
        if self.closed: return
        self.stopped.set()
        for future in self.pending.values(): future.cancel()
        # Drain queued jobs before sending wakes, so bounded put cannot block.
        # Running jobs remain finite and are joined, including failure/reset.
        while True:
            try: self.tasks.get_nowait(); self.tasks.task_done()
            except queue.Empty: break
        for thread in self.threads:
            if thread.is_alive(): self.tasks.put_nowait(None)
        for thread in self.threads: thread.join()
        while True:
            try: self.tasks.get_nowait(); self.tasks.task_done()
            except queue.Empty: break
        self.pending.clear()
        self.deferred.clear()
        self.threads.clear()
        self.gray = None
        self.closed = True


class VideoPipeline:
    def __init__(self, table, meta, config, workers, enabled, finish_workers=None):
        self.selector = ReferenceSelection(table, meta)
        self.config, self.workers, self.enabled = config, workers, enabled
        self.registration, self.raw_seen = None, 0
        self.main_seconds = 0.
        self.first_submission_input_frame = None
        self.finish_workers = workers if finish_workers is None else finish_workers

    def advance(self, gray, references, raw, input_frame):
        started = time.perf_counter()
        try:
            self.selector.advance(references, input_frame)
            chosen = self.selector.chosen
            if chosen is None or not self.enabled: return
            if self.registration is None:
                self.registration = RegistrationStream(gray, chosen['frame_id'], chosen['keypoints_xy'], self.config, self.workers)
            frames = []
            for row in raw[self.raw_seen:]:
                f, q = row['observed_frame_id'], row['detection']
                if not row['center_is_padding'] and 0 <= f < self.selector.meta.n_frames and q is not None and q['conf'] >= .75:
                    frames.append(f)
            self.raw_seen = len(raw)
            self.registration.offer(frames)
            if frames and self.first_submission_input_frame is None: self.first_submission_input_frame = input_frame
        except BaseException:
            self.close()
            raise
        finally: self.main_seconds += time.perf_counter()-started

    def finish(self, gray, references, raw):
        self.advance(gray, references, raw, self.selector.meta.n_frames-1)
        records, metrics = ([], {}) if self.registration is None else self.registration.finish(self.finish_workers)
        return dict(review=self.selector.review, chosen=self.selector.chosen, registration=records,
                    table_reference_sec=self.selector.seconds,
                    stream_metrics=dict(metrics, main_advance_sec=self.main_seconds,
                        reference_available_at_input_frame=self.selector.available_at_input_frame,
                        first_submission_input_frame=self.first_submission_input_frame,
                        timing_scope='Registration lifetime and worker sums overlap decode/detection; not additive FPS'))

    def close(self):
        if self.registration is not None: self.registration.close()

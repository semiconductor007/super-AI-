"""One finite inference thread; decisions and registration stay on main thread."""
from concurrent.futures import Future
from contextlib import nullcontext
import threading
import time

from ..z_auto_v001.streaming import ReferenceSelection, VideoPipeline


def _infer(table, image, frame, future):
    # No reference to the pipeline/Solution, queue, or full video. The existing
    # infer_reference performs CPU synchronization and inference_mode itself.
    try:
        device = getattr(table, "device", None)
        context = nullcontext()
        if device is not None and str(device).startswith("cuda"):
            import torch
            context = torch.cuda.device(device)
        started = time.perf_counter()
        with context:
            row = dict(frame_id=frame, **table.infer_reference(image))
        future.set_result((row, time.perf_counter()-started))
    except BaseException as ex:
        future.set_exception(ex)


class AsyncReferenceSelection(ReferenceSelection):
    def __init__(self, table, meta):
        super().__init__(table, meta)
        self.pending = None
        self.closed = False
        self.jobs = []

    def advance(self, references, input_frame):
        if self.closed:
            raise RuntimeError("Reference selector already closed")
        if self.pending is not None:
            future, thread, job = self.pending
            if not future.done():
                return
            thread.join()
            self.pending = None
            row, seconds = future.result()
            self.seconds += seconds
            self.review.append(row)
            job.update(collected_at_input_frame=input_frame, worker_sec=seconds)
            if row["geometry"]["usable"]:
                self.chosen = row
                self.available_at_input_frame = input_frame
        if self.chosen is not None or len(self.review) == len(self.requests):
            return
        frame = self.requests[len(self.review)]
        if frame not in references:
            return
        # The parent owns an RGB copy for each requested reference and never
        # mutates it. Holding it retains no additional video-sized RGB cache.
        future = Future()
        job = dict(frame_id=frame, submitted_at_input_frame=input_frame)
        thread = threading.Thread(target=_infer, args=(self.table, references[frame], frame, future),
                                  name="e07_table_reference", daemon=False)
        self.pending = (future, thread, job)
        self.jobs.append(job)
        thread.start()

    def drain(self, references, input_frame):
        # Finite priority chain, no speculative lower-priority work. This wait
        # remains inside official finish timing, including last-frame cases.
        while self.chosen is None and len(self.review) < len(self.requests):
            if self.pending is not None:
                self.pending[1].join()
            before = len(self.review)
            self.advance(references, input_frame)
            if self.pending is None and len(self.review) == before:
                break

    def close(self):
        if self.closed:
            return
        if self.pending is not None:
            self.pending[1].join()
            self.pending = None
        self.closed = True


class AsyncVideoPipeline(VideoPipeline):
    def __init__(self, table, meta, config, workers, enabled):
        super().__init__(table, meta, config, workers, enabled)
        self.selector = AsyncReferenceSelection(table, meta)

    def finish(self, gray, references, raw):
        self.selector.drain(references, self.selector.meta.n_frames-1)
        result = super().finish(gray, references, raw)
        result["stream_metrics"]["e07_reference_jobs"] = self.selector.jobs
        result["stream_metrics"]["e07_max_pending"] = 1 if self.selector.jobs else 0
        result["stream_metrics"]["e07_threads_joined"] = self.selector.pending is None
        return result

    def close(self):
        try:
            self.selector.close()
        finally:
            super().close()

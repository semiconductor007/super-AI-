"""Exercise the unmodified official runner with synthetic inputs and CPU work.

No real video, labels, trained model, CUDA or inference FPS measurement.
"""
from pathlib import Path
import json
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'versions/v001/participant/pingpang'))
import numpy as np
from core.types import Solution as Interface, VideoMeta, Landing
import core.runner as official
from participant.e07_async_reference_v001.streaming import AsyncReferenceSelection, AsyncVideoPipeline

class Table:
    def __init__(self, gate=None, fail=False):
        self.gate, self.fail = gate, fail
        self.started, self.ended = threading.Event(), threading.Event()
        self.calls = []
    def infer_reference(self, image):
        self.started.set()
        try:
            if self.gate is not None and not self.gate.wait(2):
                raise TimeoutError('synthetic test gate')
            self.calls.append(int(image[0, 0, 0]))
            if self.fail:
                raise ValueError('synthetic worker error')
            return dict(geometry=dict(usable=True))
        finally:
            self.ended.set()

class SyntheticSolution(Interface):
    def __init__(self, table):
        self.table, self.pipeline = table, None
        self.finish_called = False
    def prepare(self, context):
        pass
    def reset(self, meta):
        if self.pipeline is not None:
            self.pipeline.close()
        self.pipeline = AsyncVideoPipeline(self.table, meta, {}, 1, False)
        self.references, self.gray = {}, []
        self.requests = set(self.pipeline.selector.requests)
    def process_frame(self, rgb, frame_meta):
        frame = frame_meta['frame_id']
        self.gray.append(None)
        if frame in self.requests:
            self.references[frame] = rgb.copy()
        self.pipeline.advance(self.gray, self.references, [], frame)
        return []
    def finish_video(self, meta):
        self.finish_called = True
        try:
            result = self.pipeline.finish(self.gray, self.references, [])
            chosen = result['chosen']
            return [Landing(chosen['frame_id'], 1., 1.)] if chosen else []
        finally:
            self.pipeline.close()

class Writer:
    def __init__(self):
        self.rows = []
    def write(self, video_id, rows):
        self.rows.extend((video_id, p.to_dict()) for p in rows)
        return len(rows)

def meta(n=3):
    return VideoMeta('synthetic', 'unused', 'synthetic', 25, 4, 4, n)

def frames(info, *_):
    for f in range(info.n_frames):
        yield f, np.full((4, 4, 3), f, np.uint8)

def main():
    checks, observations = [], []
    original_decoder = official.decode_video
    try:
        # Dispatch must return while the worker is demonstrably still blocked.
        gate = threading.Event()
        table = Table(gate)
        selection = AsyncReferenceSelection(table, SimpleNamespace(n_frames=1))
        try:
            selection.advance({0: np.zeros((4, 4, 3), np.uint8)}, 0)
            assert table.started.wait(1) and not table.ended.is_set()
            assert selection.pending is not None
            selection.advance({0: np.zeros((4, 4, 3), np.uint8)}, 0)
            assert len(selection.jobs) == 1
        finally:
            gate.set()
            selection.close()
        checks.append('nonblocking_dispatch_and_at_most_one_worker')

        # Tail work remains within the actual official _infer call.
        gate = threading.Event()
        table = Table(gate)
        solution = SyntheticSolution(table)
        writer = Writer()
        runner = official.Runner(solution, '.', '.', None, decoder='cpu')
        official.decode_video = frames
        timer = threading.Timer(.08, gate.set)
        timer.start()
        started = time.monotonic()
        try:
            count, predictions, timing = runner._infer(meta(), writer, 'cpu')
        finally:
            gate.set()
            timer.join()
            solution.pipeline.close()
        elapsed = time.monotonic() - started
        assert count == 3 and predictions == 1 and solution.finish_called
        assert table.ended.is_set() and solution.pipeline.selector.pending is None
        assert elapsed >= .04 and timing['solution_sec'] >= .04
        assert writer.rows[0][1]['frame_id'] == 1
        checks.append('official_runner_finish_waits_before_timing_and_tail_output_return')

        # Worker error reaches official solution failure handling.
        solution = SyntheticSolution(Table(fail=True))
        runner = official.Runner(solution, '.', '.', None, decoder='cpu')
        try:
            runner._infer(meta(), Writer(), 'cpu')
        except ValueError as error:
            assert str(error) == 'synthetic worker error'
        else:
            raise AssertionError('worker error was hidden')
        finally:
            solution.pipeline.close()
        checks.append('worker_exception_propagates_through_official_runner')

        # Official decoder error skips finish; identify the actual boundary.
        gate = threading.Event()
        table = Table(gate)
        solution = SyntheticSolution(table)
        runner = official.Runner(solution, '.', '.', None, decoder='cpu')
        def broken(info, *_):
            yield 0, np.zeros((4, 4, 3), np.uint8)
            assert table.started.wait(1)
            raise official.DecoderError('synthetic decoder error')
        official.decode_video = broken
        try:
            runner._infer(meta(1), Writer(), 'cpu')
        except official.DecoderError:
            assert not solution.finish_called
            pending = solution.pipeline.selector.pending
            assert pending is not None and pending[1].is_alive()
            observations.append(dict(
                case='official_decoder_error_skips_finish',
                worker_still_active_at_error_return=True,
                next_reset_joins=True,
                scope='Bounded fake CPU worker; no proof of GPU cancellation or timing on failure.'))
        else:
            raise AssertionError('decoder error was hidden')
        finally:
            gate.set()
            solution.reset(meta(1))
            assert table.ended.is_set()
            solution.pipeline.close()
        checks.append('next_reset_joins_abandoned_worker_before_model_reuse')

        # Real parent pipeline closes the worker when process_frame fails.
        solution = SyntheticSolution(Table())
        solution.reset(meta(1))
        def failure(*_):
            raise ValueError('synthetic selector error')
        solution.pipeline.selector.advance = failure
        try:
            solution.process_frame(np.zeros((4, 4, 3), np.uint8), {'frame_id': 0})
        except ValueError:
            assert solution.pipeline.selector.closed
        else:
            raise AssertionError('pipeline failure hidden')
        checks.append('process_frame_pipeline_failure_closes_selector')
    finally:
        official.decode_video = original_decoder
    assert not any(t.name == 'e07_table_reference' for t in threading.enumerate())
    result = dict(status='passed_with_documented_failure_cleanup_boundary',
                  scope='Synthetic CPU contract checks; no real frames, models, GPU, accuracy or FPS.',
                  checks=checks, observations=observations, threads_left=0)
    dest = ROOT / 'analysis/runner_contract_checks.json'
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result, ensure_ascii=False))

if __name__ == '__main__':
    main()

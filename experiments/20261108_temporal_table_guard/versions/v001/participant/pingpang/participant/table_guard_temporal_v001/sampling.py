"""Native-time anchors and HSV cut hints; no model, decoder, or event labels."""
from collections import Counter
from math import isfinite
import time

import cv2
import numpy as np

SAMPLE_PERIOD_SECONDS = .48
HSV_WIDTH = 256
CUT_THRESHOLD = 27.
MAX_PTS_GAP_SECONDS = .72
TIME_EPSILON = 1e-12


def hsv_signature(rgb):
    height = max(1, round(rgb.shape[0]*HSV_WIDTH/rgb.shape[1]))
    return cv2.cvtColor(cv2.resize(rgb, (HSV_WIDTH, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)


def content_score(before, after):
    if before is None:
        return 0.
    return float(np.abs(after.astype(np.int16)-before.astype(np.int16)).mean(axis=(0, 1)).mean())


class TemporalSampler:
    """on_batch receives 1..3 unique RGB anchors and returns (observations, cost).

    The callback must not retain RGB. Observations need box/score; metadata is
    attached here. finish releases all image buffers but keeps compact evidence.
    """
    def __init__(self, width, height, on_batch):
        self.width, self.height, self.on_batch = width, height, on_batch
        self.anchors, self.segments, self.pending = [], [], []
        self.by_frame = {}
        self.tail = self.previous_hsv = None
        self.frames_seen = 0
        self.first_pts = self.last_pts = self.segment_start_pts = None
        self.next_tick = 1
        self.finished = False
        self.cost = Counter()
        self.peak_rgb_bytes = self.peak_rgb_arrays = self.peak_hsv_bytes = 0
        self.maximum_content_score = 0.

    def _memory(self, extra=()):
        samples = self.pending + ([] if self.tail is None else [self.tail]) + list(extra)
        arrays = {id(s['rgb']): s['rgb'] for s in samples}
        self.peak_rgb_bytes = max(self.peak_rgb_bytes, sum(a.nbytes for a in arrays.values()))
        self.peak_rgb_arrays = max(self.peak_rgb_arrays, len(arrays))
        self.peak_hsv_bytes = max(self.peak_hsv_bytes, 0 if self.previous_hsv is None else self.previous_hsv.nbytes)

    def _anchor(self, sample, reason):
        fid = sample['frame_id']
        if fid in self.by_frame:
            reasons = self.by_frame[fid]['reasons']
            if reason not in reasons:
                reasons.append(reason)
            return
        record = {k:v for k, v in sample.items() if k != 'rgb'}
        record['reasons'] = [reason]
        self.anchors.append(record)
        self.by_frame[fid] = record
        self.pending.append(sample)
        self._memory()
        if len(self.pending) == 3:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        observations, cost = self.on_batch(self.pending)
        if len(observations) != len(self.pending):
            raise ValueError('Incomplete temporal anchor batch')
        for sample, observation in zip(self.pending, observations):
            self.by_frame[sample['frame_id']].update(box=observation['box'], score=observation['score'])
        self.cost.update(cost)
        self.cost['anchor_batches'] += 1
        self.pending = []

    def _close_segment(self):
        if self.tail is None:
            return
        self._anchor(self.tail, 'segment_end')
        self.flush()
        self.segments[-1].update(end_frame=self.tail['frame_id'], end_pts_seconds=self.tail['pts_seconds'])

    def consume(self, frame_rgb, frame_id, pts_seconds):
        if (self.finished or frame_id != self.frames_seen or not isfinite(pts_seconds)
                or self.last_pts is not None and pts_seconds <= self.last_pts
                or frame_rgb.shape != (self.height, self.width, 3) or frame_rgb.dtype != np.uint8):
            raise ValueError('Expected contiguous RGB frames with strictly increasing native PTS')
        started = time.perf_counter()
        tick = time.perf_counter()
        hsv = hsv_signature(frame_rgb)
        change = content_score(self.previous_hsv, hsv)
        self.cost['hsv_seconds'] += time.perf_counter()-tick
        self.maximum_content_score = max(self.maximum_content_score, change)
        cut = self.previous_hsv is not None and change >= CUT_THRESHOLD
        gap = self.last_pts is not None and pts_seconds-self.last_pts > MAX_PTS_GAP_SECONDS+TIME_EPSILON
        if not self.segments or cut or gap:
            self._close_segment()
            self.segment_start_pts, self.next_tick = pts_seconds, 1
            self.segments.append(dict(segment_id=len(self.segments), start_frame=frame_id,
                start_pts_seconds=pts_seconds,
                start_reason='hsv_cut' if cut else 'native_pts_gap' if gap else 'video_start',
                hsv_cut=bool(cut), native_pts_gap=bool(gap), content_score=change))
        if self.first_pts is None:
            self.first_pts = pts_seconds
        self.previous_hsv = hsv
        tick = time.perf_counter()
        small = cv2.resize(frame_rgb, (320, 320), interpolation=cv2.INTER_LINEAR)
        # Include the transient replacement while the previous tail is alive.
        self._memory([{'rgb':small}])
        self.cost['rgb_resize_seconds'] += time.perf_counter()-tick
        self.cost['rgb_resize_calls'] += 1
        self.tail = dict(frame_id=frame_id, pts_seconds=pts_seconds,
            segment_id=self.segments[-1]['segment_id'],
            target_relative_seconds=pts_seconds-self.segment_start_pts, rgb=small)
        self._memory()
        if frame_id == self.segments[-1]['start_frame']:
            self._anchor(self.tail, 'segment_start')
        elif pts_seconds+TIME_EPSILON >= self.segment_start_pts+self.next_tick*SAMPLE_PERIOD_SECONDS:
            self._anchor(self.tail, 'periodic')
            while pts_seconds+TIME_EPSILON >= self.segment_start_pts+self.next_tick*SAMPLE_PERIOD_SECONDS:
                self.next_tick += 1
        self.last_pts = pts_seconds
        self.frames_seen += 1
        # This inclusive timer contains callback/model costs and is diagnostic.
        self.cost['consume_seconds_including_forward'] += time.perf_counter()-started

    def finish(self):
        if self.finished:
            raise ValueError('Temporal sampler already finished')
        self.finished = True
        self._close_segment()
        self.tail = self.previous_hsv = None
        return self.receipt()

    def receipt(self):
        return dict(frames_seen=self.frames_seen, sample_period_seconds=SAMPLE_PERIOD_SECONDS,
            selection='first native frame at or after each segment-relative target; unique frame IDs',
            hsv_width=HSV_WIDTH, hsv_threshold=CUT_THRESHOLD, cut_silence_frames=0,
            time_epsilon_seconds=TIME_EPSILON, max_pts_gap_seconds=MAX_PTS_GAP_SECONDS,
            cut_count=sum(s['hsv_cut'] for s in self.segments), segment_count=len(self.segments),
            pts_gap_count=sum(s['native_pts_gap'] for s in self.segments),
            segments=self.segments, anchors=self.anchors,
            anchor_images=len(self.anchors), cost=dict(self.cost),
            rgb_cache_peak_bytes=self.peak_rgb_bytes, rgb_cache_peak_arrays=self.peak_rgb_arrays,
            rgb_cache_limit_bytes=4*320*320*3, previous_hsv_peak_bytes=self.peak_hsv_bytes,
            maximum_content_score=self.maximum_content_score, extra_rgb_decode=False, nominal_fps_used=False,
            scene_detection_scope='HSV cut hint only; no complete transition-detection guarantee',
            timer_scope='consume_seconds includes HSV, resize and model callback; do not sum nested timers')

    def clear(self):
        self.pending, self.anchors, self.segments, self.by_frame = [], [], [], {}
        self.tail = self.previous_hsv = None

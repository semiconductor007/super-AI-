"""Complete MASKED decisions followed by same-segment, fresh table evidence."""
from bisect import bisect_left, bisect_right
from collections import Counter
import json
from pathlib import Path
import time

from ..table_guard_v001.model import TableDetector
from .sampling import TemporalSampler
from .spatial import Config, build_spatial_prior, neutral, select

MAX_SPAN_SECONDS = 1.20
MAX_NEIGHBOR_GAP_SECONDS = .72
TIME_EPSILON = 1e-12


def local_prior(at, anchors, width, height, config):
    nearest = sorted(anchors, key=lambda a:(abs(a['pts_seconds']-at), a['pts_seconds'], a['frame_id']))[:3]
    nearest.sort(key=lambda a:a['pts_seconds'])
    times = [a['pts_seconds'] for a in nearest]
    reason = None
    if len(nearest) != 3:
        reason = 'insufficient_local_anchors'
    elif not times[0]-TIME_EPSILON <= at <= times[-1]+TIME_EPSILON:
        reason = 'outside_observation_bracket'
    elif times[-1]-times[0] > MAX_SPAN_SECONDS+TIME_EPSILON:
        reason = 'local_span_expired'
    elif max(b-a for a, b in zip(times, times[1:])) > MAX_NEIGHBOR_GAP_SECONDS+TIME_EPSILON:
        reason = 'local_anchor_gap'
    observations = [{k:a[k] for k in ('frame_id', 'pts_seconds', 'box', 'score')} for a in nearest]
    prior = neutral(observations, reason) if reason else build_spatial_prior(observations, width, height, config)
    return prior, dict(anchor_frame_ids=[a['frame_id'] for a in nearest], anchor_pts_seconds=times,
                      anchor_span_seconds=times[-1]-times[0] if times else None,
                      anchor_neighbor_gaps_seconds=[b-a for a, b in zip(times, times[1:])],
                      valid_pts_range=[times[0], times[-1]] if prior['usable'] else None)


def retain_local_events(events, pts, sampler, width, height, config):
    grouped = {s['segment_id']:[] for s in sampler.segments}
    for anchor in sampler.anchors:
        grouped[anchor['segment_id']].append(anchor)
    for anchors in grouped.values():
        anchors.sort(key=lambda a:a['pts_seconds'])
    times = {segment:[a['pts_seconds'] for a in anchors] for segment, anchors in grouped.items()}
    starts = [s['start_frame'] for s in sampler.segments]
    selected, decisions = [], []
    for event in events:
        segment = bisect_right(starts, event.frame_id)-1
        if segment < 0 or not 0 <= event.frame_id < len(pts):
            raise ValueError('Parent event is outside processed native frames')
        at = pts[event.frame_id]
        index = bisect_left(times[segment], at)
        nearby = grouped[segment][max(0,index-3):index+3]
        table_prior, validity = local_prior(at, nearby, width, height, config)
        row = dict(frame_id=event.frame_id, x=event.x, y=event.y)
        _, detail = select([row], table_prior, config)
        decision = dict(detail['decisions'][0], segment_id=segment, pts_seconds=pts[event.frame_id],
                        prior=table_prior, **validity)
        if decision['kept']:
            selected.append(event)
        decisions.append(decision)
    return selected, dict(baseline_events=len(events), selected_events=len(selected), decisions=decisions,
        usable_events=sum(d['prior']['usable'] for d in decisions),
        neutral_reasons=dict(Counter(d['prior']['reason'] for d in decisions if not d['prior']['usable'])),
        post_gate=True, coordinate_adjustment=False, max_span_seconds=MAX_SPAN_SECONDS,
        max_neighbor_gap_seconds=MAX_NEIGHBOR_GAP_SECONDS, time_epsilon_seconds=TIME_EPSILON)


class TemporalTableMixin:
    def prepare(self, context):
        super().prepare(context)
        started = time.perf_counter()
        extra = getattr(context, 'extra', {})
        weights = extra.get('table_guard_weights', Path(__file__).resolve().parents[1]/
                            'weights/table_guard_v001/model_final.pth')
        self.table_detector = TableDetector(weights, extra.get('table_guard_metadata'),
                                            extra.get('table_guard_device', 'cuda:0'))
        self.table_config = Config()
        context.info['table_guard_temporal'] = dict(version='v001', parent='masked_gap_v001',
            placement='after_complete_parent_finish_video', model=self.table_detector.info,
            spatial_config=self.table_config.__dict__, whole_video_duration_gate=False,
            prepare_seconds=time.perf_counter()-started, existing_rgb_and_native_pts=True,
            model_batch_size=3, tail_padding_results_discarded=True)

    def _predict_anchors(self, samples):
        n = len(samples)
        observations, cost = self.table_detector.predict(samples+[samples[-1]]*(3-n),
            self.temporal_meta.width, self.temporal_meta.height)
        return observations[:n], dict(cost, padding_images=3-n, unique_anchor_images=n)

    def reset(self, video_meta):
        previous = getattr(self, 'table_samples', None)
        if previous is not None:
            previous.clear()
        self.temporal_meta = video_meta
        self.table_samples = TemporalSampler(video_meta.width, video_meta.height, self._predict_anchors)
        self.table_finished = False
        super().reset(video_meta)

    def process_frame(self, frame_rgb, frame_meta):
        if self.table_finished:
            raise ValueError('Reset before processing a new video')
        try:
            result = super().process_frame(frame_rgb, frame_meta)
            fid = frame_meta['frame_id']
            self.table_samples.consume(frame_rgb, fid, self.native_pts[fid])
            return result
        except BaseException:
            self.table_samples.clear()
            raise

    def finish_video(self, video_meta):
        if self.table_finished:
            raise ValueError('finish_video was already called')
        self.table_finished = True
        try:
            started = time.perf_counter()
            evidence = self.table_samples.finish()
            flush_seconds = time.perf_counter()-started
            events = super().finish_video(video_meta)
            started = time.perf_counter()
            pts = [self.native_pts[f] for f in range(video_meta.n_frames)]
            selected, decision = retain_local_events(events, pts, self.table_samples,
                video_meta.width, video_meta.height, self.table_config)
            receipt = dict(schema='table_guard_temporal_runtime.v1', video_id=video_meta.video_id,
                parent='masked_gap_v001', frame_count=len(pts), evidence=evidence, decision=decision,
                eof_flush_seconds=flush_seconds, post_gate_seconds=time.perf_counter()-started,
                model_weights_sha256=self.table_detector.info['weights_sha256'],
                cost_scope='Official inference includes parent, streaming HSV/anchors/forwards and EOF; timers overlap')
            directory = Path(self.context.output_dir)/'table_guard_temporal_v001'
            directory.mkdir(parents=True, exist_ok=True)
            (directory/(video_meta.video_id+'.json')).write_text(
                json.dumps(receipt, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
            return selected
        finally:
            self.table_samples.clear()

"""G2: native PTS for E03/E05 only; other clocks and all heads stay frozen."""
import json
import time

from ..generalization_geometry_v001.solution import Solution as GeometrySolution
from ..z_auto_v001.engine import scalar
from .native_time import NativeTime


class Solution(GeometrySolution):
    def _close_time_pipeline(self):
        pipeline = getattr(self, 'pipeline', None)
        if pipeline is not None:
            pipeline.close()

    def prepare(self, context):
        self.time2d_context = context
        super().prepare(context)
        context.info.update(generalization_time_version='v001',
            native_pts_consumers=['E03', 'E05'],
            other_clocks='unchanged legacy average-fps or frame policies',
            frozen_head_formulas_unchanged=True,
            frozen_head_input_values_may_change=True,
            g2_gpu_decoder_frame_mapping_verified=False)

    def reset(self, meta):
        try:
            super().reset(meta)
            self.time2d_clock = NativeTime(getattr(self, 'time2d_context', None), meta)
        except BaseException:
            self._close_time_pipeline()
            raise

    def process_frame(self, rgb, frame_meta):
        try:
            # Resolve INPUT fid here. E03 already maps previous_time to physical
            # fid-1, matching the original detector's middle temporal channel.
            # Lazy source indexing is inside official solution_sec timing.
            pts = self.time2d_clock.resolve(frame_meta)
            return super().process_frame(rgb, dict(frame_meta, pts=pts))
        except BaseException:
            # Index failures happen before the parent's existing cleanup scope.
            self._close_time_pipeline()
            raise

    def finish_video(self, meta):
        if self.finished:
            return []
        try:
            if len(self.time2d_clock.values) != meta.n_frames:
                raise ValueError('Native 2D clock input count differs from finish metadata')
            output = self.output
            try:
                self.output = None
                result = super().finish_video(meta)
            finally:
                self.output = output
            contract = dict(version='v001', **self.time2d_clock.receipt(),
                input_pts_origin_preserved=True,
                observation_alignment='previous input PTS belongs to physical fid-1',
                native_pts_consumers=['E03', 'E05'],
                legacy_clock_consumers=['B0 frame gap', 'E06 duration/sampling',
                    'Z', 'joint/plane/gap', 'contact heads', 'static revisit'],
                all_chain_clock_unified=False,
                head_formulas_weights_and_thresholds_unchanged=True,
                head_input_values_may_change=True,
                gpu_decoder_frame_mapping_verified=False)
            self.event_diagnostics['generalization_time_v001'] = contract
            self.runtime_metrics['g2_native_pts_index_sec'] = contract['pts_index_seconds']
            if self.trace_enabled:
                self.g1_trace['time_contract'] = contract
            if self.output is not None:
                writing_started = time.perf_counter()
                # Same optional participant diagnostics, never the official
                # predictions schema. Keep the inherited compact JSON format.
                (self.output / f'{meta.video_id}_events.json').write_text(
                    json.dumps(scalar(self.event_diagnostics), separators=(',', ':'))+'\n',
                    encoding='utf8')
                if self.trace_enabled:
                    (self.output / f'{meta.video_id}_event_trace.json').write_text(
                        json.dumps(scalar(self.g1_trace), separators=(',', ':'))+'\n',
                        encoding='utf8')
                self.runtime_metrics['g2_participant_diagnostic_write_sec'] = (
                    time.perf_counter()-writing_started)
                self.runtime_metrics['video_elapsed_before_performance_write_sec'] = (
                    time.perf_counter()-self.video_wall_started)
                (self.output / f'{meta.video_id}_performance.json').write_text(
                    json.dumps(self.runtime_metrics, indent=2)+'\n', encoding='utf8')
            return result
        except BaseException:
            self._close_time_pipeline()
            raise

"""Explicit G1: native registration geometry, frozen parent algorithms and heads."""
import json
import time

from ..static_revisit_v001.solution import Solution as Parent
from ..z_auto_v001.engine import scalar
from .trace import build_trace


class Solution(Parent):
    trace_enabled = True

    def prepare(self, context):
        super().prepare(context)
        context.info.update(generalization_geometry_version='v001',
            registration_fit_coordinates='1920x1080_reference_pixels',
            registration_output_coordinates='native_pixels',
            frozen_head_logic_unchanged=True, g1_event_trace=self.trace_enabled)

    def reset(self, meta):
        self.g1_trace = None
        return super().reset(meta)

    def finish_video(self, meta):
        if self.finished:
            return []
        final = super().finish_video(meta)
        started = time.perf_counter()
        if self.trace_enabled:
            self.g1_trace = build_trace(self.event_diagnostics, [p.to_dict() for p in final], meta)
            if self.output is not None:
                (self.output / f'{meta.video_id}_event_trace.json').write_text(
                    json.dumps(scalar(self.g1_trace), separators=(',', ':'))+'\n', encoding='utf8')
        self.runtime_metrics['g1_trace_sec'] = time.perf_counter()-started
        self.runtime_metrics['g1_trace_enabled'] = self.trace_enabled
        if self.output is not None:
            self.runtime_metrics['video_elapsed_before_performance_write_sec'] = (
                time.perf_counter()-self.video_wall_started)
            (self.output / f'{meta.video_id}_performance.json').write_text(
                json.dumps(self.runtime_metrics, indent=2)+'\n', encoding='utf8')
        return final

"""Explicit local experiment layered after the frozen three-class candidate."""
import json
import time

from core.types import Landing
from ..ds_unified_v001.solution import ThreeClassSolution as Parent
from ..z_auto_v001.engine import scalar
from .filter import CONFIG, apply_filter


class Solution(Parent):
    def prepare(self, context):
        super().prepare(context)
        context.info.update(static_revisit_version='v001', static_revisit_config=dict(CONFIG),
                            static_revisit_parent='participant.ds_unified_v001.solution:ThreeClassSolution',
                            static_revisit_new_gpu_forwards=0, static_revisit_training=False)

    def finish_video(self, meta):
        if self.finished:
            return []
        output = self.output
        try:
            self.output = None
            parent = [p.to_dict() for p in super().finish_video(meta)]
        finally:
            self.output = output
        started = time.perf_counter()
        final, report = apply_filter(parent, self.event_diagnostics.get('raw_detections', []),
                                     width=meta.width, height=meta.height,
                                     fps=self.actual_fps if self.actual_fps else meta.fps)
        self.event_diagnostics['static_revisit_v001'] = report
        self.runtime_metrics.update(static_revisit_sec=time.perf_counter()-started,
                                    static_revisit_deleted=len(report['deleted']))
        if output is not None:
            stage = time.perf_counter()
            text = json.dumps(scalar(self.event_diagnostics), separators=(',', ':'))+'\n'
            self.runtime_metrics['diagnostic_serialization_sec'] = time.perf_counter()-stage
            stage = time.perf_counter()
            (output/f'{meta.video_id}_events.json').write_text(text, encoding='utf8')
            self.runtime_metrics['diagnostic_write_sec'] = time.perf_counter()-stage
            self.runtime_metrics['video_elapsed_before_performance_write_sec'] = time.perf_counter()-self.video_wall_started
            (output/f'{meta.video_id}_performance.json').write_text(
                json.dumps(self.runtime_metrics, indent=2)+'\n', encoding='utf8')
        return [Landing(**p) for p in final]

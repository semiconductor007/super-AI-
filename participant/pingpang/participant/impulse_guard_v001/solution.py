"""Explicit candidate entry, overlaid onto a separate frozen V002 runtime.

Do not select this module in the old root runtime without V002 dependencies.
See README.md; the default official entry remains unchanged.
"""
import json
import time

from core.types import Landing
from ..z_gap_v001.solution import Solution as FrozenSolution
from .consistency import filter_events


class Solution(FrozenSolution):
    def finish_video(self, meta):
        if self.finished:
            return []
        output = self.output
        try:
            self.output = None
            original = [p.to_dict() for p in super().finish_video(meta)]
        finally:
            self.output = output
        start = time.perf_counter()
        final, decisions = filter_events(original, self.event_diagnostics, meta.fps)
        self.event_diagnostics['impulse_guard_v001'] = dict(
            policy='non_z_strictly_opposing_independent_impulses', original_output=original,
            final_output=final, decisions=decisions, coordinate_changes=False,
            temporal_refill=False, new_model_forwards=0)
        metrics = dict(self.runtime_metrics)
        metrics.update(impulse_guard_version='v001', impulse_guard_removed=len(original)-len(final),
                       impulse_guard_postprocess_sec=time.perf_counter()-start)
        if output is not None:
            # Frozen parent serializes scalar diagnostics; keep the same conversion.
            from ..z_auto_v001.engine import scalar
            start = time.perf_counter()
            text = json.dumps(scalar(self.event_diagnostics), indent=2)+'\n'
            metrics['diagnostic_serialization_sec'] = time.perf_counter()-start
            start = time.perf_counter()
            (output/f'{meta.video_id}_events.json').write_text(text, encoding='utf-8')
            metrics['diagnostic_write_sec'] = time.perf_counter()-start
            metrics['video_elapsed_before_performance_write_sec'] = time.perf_counter()-self.video_wall_started
            (output/f'{meta.video_id}_performance.json').write_text(json.dumps(metrics, indent=2)+'\n', encoding='utf-8')
        self.runtime_metrics = metrics
        return [Landing(**p) for p in final]

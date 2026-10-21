"""Keep z_joint_v001 except sustained, reliable outside-table 2D evidence."""
import json
import time
from core.types import Landing
from ..z_joint_v001.solution import Solution as JointSolution
from ..z_auto_v001.engine import scalar
from .evidence_filter import filter_events


class Solution(JointSolution):
    def prepare(self, context):
        super().prepare(context)
        context.info.update(z_plane_version='v001', z_plane_policy='plane3',
                            z_plane_unknown_evidence_kept=True,
                            z_plane_z_events_protected=True,
                            z_plane_new_model_forwards=0,
                            z_plane_coordinate_changes=False)

    def finish_video(self, meta):
        if self.finished:
            return []
        started = time.perf_counter()
        output = self.output
        try:
            self.output = None
            old = [p.to_dict() for p in super().finish_video(meta)]
        finally:
            self.output = output
        stage = time.perf_counter()
        kept, decisions = filter_events(old, self.event_diagnostics, 'plane3')
        self.event_diagnostics['z_plane_v001'] = dict(
            policy='plane3', original_output=old, final_output=kept,
            decisions=decisions, coordinates_unchanged=True,
            unknown_evidence_kept=True, new_model_forwards=0)
        metrics = dict(self.runtime_metrics)
        metrics.update(z_plane_version='v001',
                       z_plane_postprocess_sec=time.perf_counter()-stage,
                       z_plane_removed_count=len(old)-len(kept))
        if output is not None:
            stage = time.perf_counter()
            text = json.dumps(scalar(self.event_diagnostics), indent=2)+'\n'
            metrics['diagnostic_serialization_sec'] = time.perf_counter()-stage
            stage = time.perf_counter()
            (output/f'{meta.video_id}_events.json').write_text(text, encoding='utf-8')
            metrics['diagnostic_write_sec'] = time.perf_counter()-stage
            metrics['video_elapsed_before_performance_write_sec'] = time.perf_counter()-self.video_wall_started
            metrics['z_plane_finish_before_performance_write_sec'] = time.perf_counter()-started
            (output/f'{meta.video_id}_performance.json').write_text(
                json.dumps(metrics, indent=2)+'\n', encoding='utf-8')
        self.runtime_metrics = metrics
        return [Landing(**p) for p in kept]

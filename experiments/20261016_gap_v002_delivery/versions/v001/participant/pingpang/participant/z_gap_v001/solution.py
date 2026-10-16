"""Preserve baseline pipeline; reject only frozen observed outside-table evidence."""
import json
import time
from core.types import Landing
from ..z_plane_v001.solution import Solution as PlaneSolution
from ..z_auto_v001.engine import scalar
from .strategies import filter_events as short_filter
from .one_sided import filter_events as one_filter


class Solution(PlaneSolution):
    def prepare(self, context):
        super().prepare(context)
        context.info.update(z_gap_version='v001',
                            z_gap_policy='short_gap_plane_then_one_sided',
                            z_gap_unknown_evidence_kept=True,
                            z_gap_new_model_forwards=0,
                            z_gap_coordinate_changes=False,
                            z_gap_all_prior_outputs_preserved=False)

    def finish_video(self, meta):
        if self.finished:return []
        started=time.perf_counter();output=self.output
        try:
            self.output=None
            original=[p.to_dict() for p in super().finish_video(meta)]
        finally:self.output=output
        t=time.perf_counter();dimensions=dict(width=meta.width,height=meta.height)
        after_short,a=short_filter(original,self.event_diagnostics,dimensions,'short_gap_plane')
        final,b=one_filter(after_short,self.event_diagnostics,dimensions)
        self.event_diagnostics['z_gap_v001']=dict(policy='short_gap_plane_then_one_sided',
            original_output=original,after_short_gap=after_short,final_output=final,
            short_gap_decisions=a,one_sided_decisions=b,
            new_model_forwards=0,coordinates_unchanged=True)
        metrics=dict(self.runtime_metrics)
        metrics.update(z_gap_version='v001',z_gap_postprocess_sec=time.perf_counter()-t,
                       z_gap_removed_short=len(original)-len(after_short),
                       z_gap_removed_one_sided=len(after_short)-len(final))
        if output is not None:
            t=time.perf_counter();text=json.dumps(scalar(self.event_diagnostics),indent=2)+'\n'
            metrics['diagnostic_serialization_sec']=time.perf_counter()-t;t=time.perf_counter()
            (output/f'{meta.video_id}_events.json').write_text(text,encoding='utf-8')
            metrics['diagnostic_write_sec']=time.perf_counter()-t
            metrics['video_elapsed_before_performance_write_sec']=time.perf_counter()-self.video_wall_started
            metrics['z_gap_finish_before_performance_write_sec']=time.perf_counter()-started
            (output/f'{meta.video_id}_performance.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
        self.runtime_metrics=metrics
        return [Landing(**p) for p in final]

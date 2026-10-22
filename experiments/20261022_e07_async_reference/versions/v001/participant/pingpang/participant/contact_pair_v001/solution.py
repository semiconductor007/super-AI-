"""Explicit independent entry; the parent default and official framework stay fixed."""
import json
import time

from core.types import Landing
from ..z_auto_v001.engine import scalar
from ..z_gap_v001.solution import Solution as Parent
from .runtime import Head


class Solution(Parent):
    def prepare(self, context):
        super().prepare(context)
        self.contact_head = Head()
        context.info.update(contact_pair_version='v001',
                            contact_pair_checkpoint_sha256=self.contact_head.config['checkpoint_sha256'],
                            contact_pair_protocol_sha256=self.contact_head.config['confirmation_protocol_sha256'],
                            contact_pair_device='cpu', contact_pair_training_at_runtime=False,
                            contact_pair_policy=self.contact_head.config['selection'])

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
        fps = self.actual_fps if self.actual_fps else meta.fps
        final, diagnostic = self.contact_head.apply(
            self.event_diagnostics, meta.n_frames, meta.width, meta.height, fps, parent)
        self.event_diagnostics['contact_pair_v001'] = dict(
            diagnostic, original_output=parent, final_output=final,
            new_ball_or_table_forwards=0, output_count_unchanged=True)
        self.runtime_metrics.update(contact_pair_postprocess_sec=time.perf_counter()-started,
                                    contact_pair_substitutions=len(diagnostic['changes']),
                                    contact_pair_head_forwards=diagnostic['model_forwards'])
        if output is not None:
            started = time.perf_counter()
            text = json.dumps(scalar(self.event_diagnostics), separators=(',', ':'))+'\n'
            self.runtime_metrics['diagnostic_serialization_sec'] = time.perf_counter()-started
            started = time.perf_counter()
            (output/f'{meta.video_id}_events.json').write_text(text, encoding='utf8')
            self.runtime_metrics['diagnostic_write_sec'] = time.perf_counter()-started
            self.runtime_metrics['video_elapsed_before_performance_write_sec'] = time.perf_counter()-self.video_wall_started
            (output/f'{meta.video_id}_performance.json').write_text(
                json.dumps(self.runtime_metrics, indent=2)+'\n', encoding='utf8')
        return [Landing(**p) for p in final]

"""Original v005 model pipeline plus frozen conservative R2b event fusion."""
import json
import os
import time

from core.types import Landing
from ..z_auto_v001.solution import Solution as AutomaticSolution
from ..z_auto_v001.engine import scalar
from .fusion import baseline_fuse, supported_fuse


class Solution(AutomaticSolution):
    output_mode = 'fusion'
    requested_motion_workers = 16

    def prepare(self, context):
        super().prepare(context)
        # The parent creates its per-video worker pool in reset/advance, not
        # prepare. Only the worker budget changes; no model is loaded again.
        actual_workers = min(self.requested_motion_workers,
                             max(1, (os.cpu_count() or 1) // 2))
        self.engine.workers = actual_workers
        self.runtime_config = dict(self.runtime_config, motion_workers=actual_workers)
        context.info.update(
            z_auto_motion_workers=actual_workers,
            z_joint_version='v001',
            z_joint_fusion_policy='R2b_original_fusion_plus_z_supported_2d',
            z_joint_requested_motion_workers=self.requested_motion_workers,
            z_joint_original_outputs_preserved=True,
            z_joint_height_pass_required=True,
            z_joint_coordinate_changes=False,
            z_joint_new_model_forwards=0)

    def finish_video(self, meta):
        if self.finished:
            return []
        finish_started = time.perf_counter()
        output_dir = self.output
        # The complete parent computes all original results exactly once. Its
        # diagnostic writes are suppressed so only this final layer writes.
        try:
            self.output = None
            original = [p.to_dict() for p in super().finish_video(meta)]
        finally:
            self.output = output_dir
        stage = time.perf_counter()
        automatic = self.event_diagnostics['automatic_z']
        expected, _ = baseline_fuse(automatic['events'], automatic['current_2d'])
        if original != expected or original != automatic['fused']:
            raise ValueError('Original parent fusion and recorded event streams differ')
        final, additions, decisions = supported_fuse(
            automatic['events'], automatic['current_2d'],
            automatic.get('candidates', []), meta.width, meta.height)
        if not all(p in final for p in original):
            raise AssertionError('Original fusion output lost')
        self.event_diagnostics['z_joint_v001'] = dict(
            policy='R2b_original_fusion_plus_z_supported_2d',
            old_fusion=original,
            additions=additions,
            decisions=decisions,
            final_output=final,
            unchanged_old_outputs=True,
            unchanged_coordinates=True,
            support_radius_frames=1,
            xy_pass_required=True,
            original_height_pass_required=True,
            new_model_forwards=0)
        metrics = dict(self.runtime_metrics)
        metrics.update(
            z_joint_version='v001',
            z_joint_postprocess_sec=time.perf_counter()-stage,
            z_joint_original_count=len(original),
            z_joint_added_count=len(additions),
            z_joint_timing_scope='Official finish wall time includes parent, new fusion, serialization and all writes')
        if self.output is not None:
            stage = time.perf_counter()
            text = json.dumps(scalar(self.event_diagnostics), indent=2)+'\n'
            metrics['diagnostic_serialization_sec'] = time.perf_counter()-stage
            stage = time.perf_counter()
            (self.output/f'{meta.video_id}_events.json').write_text(text, encoding='utf-8')
            metrics['diagnostic_write_sec'] = time.perf_counter()-stage
            try:
                import resource
                metrics['process_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            except ImportError:
                metrics['process_peak_rss_kib'] = None
            metrics['memory_scope'] = 'Process high-water RSS on Linux, not per-video allocation'
            metrics['video_elapsed_before_performance_write_sec'] = time.perf_counter()-self.video_wall_started
            metrics['z_joint_finish_before_performance_write_sec'] = time.perf_counter()-finish_started
            (self.output/f'{meta.video_id}_performance.json').write_text(
                json.dumps(metrics, indent=2)+'\n', encoding='utf-8')
        self.runtime_metrics = metrics
        return [Landing(**p) for p in final]

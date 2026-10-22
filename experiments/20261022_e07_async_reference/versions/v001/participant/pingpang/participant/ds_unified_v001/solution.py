"""Explicit entries: ThreeClassSolution (default here), AndSolution, BinarySolution.

The official default module is untouched. Frozen parent TCN substitution occurs
before deletion. Central z_known is availability, not proof of physical height.
"""
import json
import time

from core.types import Landing
from ..contact_position_v001.solution import Solution as Parent
from ..contact_pair_v001.features import make_features, NAMES
from ..z_auto_v001.engine import scalar
from .gate import Gate


class Solution(Parent):
    policy = "threeclass"

    def prepare(self, context):
        super().prepare(context)
        self.ds_gate = Gate(self.policy)
        context.info.update(ds_unified_version="v001", ds_policy=self.policy,
                            ds_checkpoint_sha256=self.ds_gate.sha256,
                            ds_parent="participant.contact_position_v001.solution:Solution",
                            ds_training_at_runtime=False, ds_new_gpu_forwards=0,
                            ds_order="parent_TCN_substitution_then_deletion")

    def _conditional(self, features):
        # AND's additional CPU-only TCN call is measured and disclosed.
        # No change to the parent head or its selection logic.
        import torch
        head = self.contact_head
        with torch.backends.mkldnn.flags(enabled=False), torch.inference_mode():
            scores = torch.softmax(
                head.model((torch.from_numpy(features) - head.mean) / head.std), -1).numpy()
        return scores[:, 1]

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
        extra_tcn = 0
        if parent:
            fps = self.actual_fps if self.actual_fps else meta.fps
            features = make_features(self.event_diagnostics, meta.n_frames,
                                     width=meta.width, height=meta.height, fps=fps)
            conditional = self._conditional(features) if self.policy == "and" else None
            extra_tcn = int(self.policy == "and")
            final, report = self.ds_gate.apply(features, parent, conditional)
        else:
            final, report = [], dict(decisions=[], deleted=[], cpu_mlp_calls=0, cpu_mlp_frames=0)
        self.event_diagnostics["ds_unified_v001"] = dict(
            report, policy=self.policy, checkpoint_sha256=self.ds_gate.sha256,
            feature_schema=NAMES, original_output=parent, final_output=final,
            extra_cpu_tcn_calls=extra_tcn, new_gpu_forwards=0,
            coordinate_changes=False, adds_events=False,
            probabilities_are_not_calibrated=True)
        self.runtime_metrics.update(ds_unified_sec=time.perf_counter() - started,
                                    ds_policy=self.policy, ds_deleted=len(report["deleted"]),
                                    ds_cpu_mlp_calls=report["cpu_mlp_calls"],
                                    ds_cpu_mlp_frames=report["cpu_mlp_frames"],
                                    ds_extra_cpu_tcn_calls=extra_tcn)
        if output is not None:
            stage = time.perf_counter()
            text = json.dumps(scalar(self.event_diagnostics), separators=(",", ":")) + "\n"
            self.runtime_metrics["diagnostic_serialization_sec"] = time.perf_counter() - stage
            stage = time.perf_counter()
            (output / f"{meta.video_id}_events.json").write_text(text, encoding="utf8")
            self.runtime_metrics["diagnostic_write_sec"] = time.perf_counter() - stage
            self.runtime_metrics["video_elapsed_before_performance_write_sec"] = (
                time.perf_counter() - self.video_wall_started)
            (output / f"{meta.video_id}_performance.json").write_text(
                json.dumps(self.runtime_metrics, indent=2) + "\n", encoding="utf8")
        return [Landing(**p) for p in final]


class ThreeClassSolution(Solution):
    policy = "threeclass"


class AndSolution(Solution):
    policy = "and"


class BinarySolution(Solution):
    policy = "binary"

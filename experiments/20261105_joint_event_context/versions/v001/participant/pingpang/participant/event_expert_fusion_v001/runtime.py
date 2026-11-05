"""Share native candidate construction and features across two fixed experts.

Perception evidence is supplied explicitly. This is a reusable inference block,
not an official full-video Solution. Missing spatial evidence remains masked;
both models retain their trajectory information and original normalization.
"""
from ..event_decision_v001.runtime import Runtime as TrajectoryRuntime
from ..spatial_event_context_v001.runtime import Runtime as SpatialRuntime, build_inputs
from ..event_decision_v001.selection import select_events
from .ensemble import equal_probabilities


class Runtime:
    def __init__(self, *, trajectory_weights, trajectory_statistics,
                 spatial_weights, spatial_statistics, minimum_separation_seconds=.08):
        self.trajectory = TrajectoryRuntime(trajectory_weights, trajectory_statistics)
        self.spatial = SpatialRuntime(spatial_weights, spatial_statistics)
        self.minimum_separation_seconds = minimum_separation_seconds

    def probabilities(self, sequence, summary, context, masks):
        trajectory = self.trajectory.probabilities(sequence, summary)
        spatial = self.spatial.probabilities(sequence, summary, context, masks)
        return dict(trajectory=trajectory, spatial=spatial,
                    fusion=equal_probabilities(trajectory, spatial))

    def predict(self, video, observations, original_candidates, spatial_evidence,
                p1_emitted_frames):
        pool, sequence, summary, context, masks, diagnostics = build_inputs(
            video, observations, original_candidates, spatial_evidence, p1_emitted_frames)
        probabilities = self.probabilities(sequence, summary, context, masks)
        events = select_events(pool, probabilities["fusion"],
                               minimum_separation_seconds=self.minimum_separation_seconds)
        return dict(events=events, candidates=pool, probabilities=probabilities["fusion"],
                    expert_probabilities=probabilities, candidate_diagnostics=diagnostics)

"""Event decisions over real native observations and explicit spatial evidence.

This component consumes perception results; it is not the official whole-video
entry point. A source-held-out checkpoint is for its stated fold, not a model
selected for full-development deployment. No experiment or label files are read.
"""
import json
from pathlib import Path

import numpy as np
import torch

from ..event_decision_v001.candidates import build_pool
from ..event_decision_v001.native_features import extract_candidate
from ..event_decision_v001 import normalization as sequence_normalization
from ..event_decision_v001 import trajectory_features
from ..event_decision_v001.selection import select_events
from .candidates import nominate_3d
from .features import SpatialEvidence, source_features, FEATURE_NAMES, SOURCE_NAMES
from .model import SpatialEventModel, CLASSES
from . import normalization


def build_inputs(video, observations, original_candidates, spatial_evidence,
                 p1_emitted_frames):
    """Build exactly the candidate/feature inputs without reading a data set.

    ``p1_emitted_frames`` is the original P1 output membership for this video;
    None explicitly means unavailable. Missing 3D leaves the complete 2D path
    active. Passing None for all spatial evidence produces unavailable masks.
    """
    if spatial_evidence is None:
        spatial_evidence = dict(video_id=video["clip_id"],
            meta={k: video[k] for k in ("width", "height", "frame_count", "media_sha256")},
            reference=dict(status="unavailable", selected_frame_id=None, attempts=[]),
            registration=[], windows=[])
    index = spatial_evidence if isinstance(spatial_evidence, SpatialEvidence) else SpatialEvidence(spatial_evidence)
    if index.video_id != video["clip_id"] or any(
            index.meta[k] != video[k] for k in ("width", "height", "frame_count", "media_sha256")):
        raise ValueError("Spatial evidence and native video identities differ")
    emitted = None if p1_emitted_frames is None else set(p1_emitted_frames)
    if emitted is not None and any(type(f) is not int or not 0 <= f < video["frame_count"] for f in emitted):
        raise ValueError("P1 output membership must use real native frame IDs")
    proposals, proposal_diagnostics = nominate_3d(video, observations, index)
    pool, pool_diagnostics = build_pool(video, observations, original_candidates, proposals)
    diagnostics = dict(pool=pool_diagnostics, spatial_proposals=proposal_diagnostics,
                       context_names=list(FEATURE_NAMES) + list(SOURCE_NAMES))
    if not pool:
        return (pool, np.empty((0, 15, 23)), np.empty((0, 44)),
                np.empty((0, 28)), np.empty((0, 28)), diagnostics)
    observed = [{"frame_id": o["native_frame"], "pts": o["native_pts_seconds"], **o["detection"]}
                for o in observations if not o["center_is_padding"] and o["detection"] is not None]
    sequence, summary, context, masks = [], [], [], []
    for candidate in pool:
        feature = extract_candidate(observed, candidate["native_frame"], video["pts_seconds"],
                                    video["width"], video["height"])
        if feature["status_2d"] != "available" or feature["slots"][7]["native_frame"] != candidate["native_frame"]:
            raise ValueError("A candidate lacks its exact original observation")
        spatial = index.extract(candidate)
        source = source_features(candidate, p1_emitted=(candidate["native_frame"] in emitted)
                                 if emitted is not None else None)
        sequence.append(feature["sequence_2d"])
        summary.append(feature["summary_2d"])
        context.append(spatial["values"] + source["values"])
        masks.append(spatial["masks"] + source["masks"])
    sequence = np.asarray(sequence, dtype=np.float64)
    summary = trajectory_features.augment(sequence, np.asarray(summary, dtype=np.float64))
    return (pool, sequence, summary, np.asarray(context, dtype=np.float64),
            np.asarray(masks, dtype=np.float64), diagnostics)


class Runtime:
    def __init__(self, weights, statistics, *, minimum_separation_seconds=.08):
        checkpoint = torch.load(Path(weights), map_location="cpu", weights_only=True)
        if tuple(checkpoint["classes"]) != CLASSES:
            raise ValueError("Checkpoint class order differs")
        self.model = SpatialEventModel().cpu().eval()
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.statistics = json.loads(Path(statistics).read_text(encoding="utf-8"))
        self.minimum_separation_seconds = minimum_separation_seconds

    def probabilities(self, sequence, summary, context, context_masks):
        if not len(sequence):
            return np.empty((0, 3), dtype=np.float32)
        x = torch.from_numpy(sequence_normalization.transform(sequence, self.statistics["sequence"], "tcn"))
        z = np.concatenate((trajectory_features.transform(summary, self.statistics["summary"]),
                            normalization.transform(context, context_masks, self.statistics["context"])), axis=1)
        z = torch.from_numpy(z)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(x), 512):
                scores.append(torch.softmax(self.model(x[start:start+512], z[start:start+512]), -1).numpy())
        return np.concatenate(scores)

    def predict(self, video, observations, original_candidates, spatial_evidence,
                p1_emitted_frames):
        pool, sequence, summary, context, masks, diagnostics = build_inputs(
            video, observations, original_candidates, spatial_evidence, p1_emitted_frames)
        probabilities = self.probabilities(sequence, summary, context, masks)
        events = select_events(pool, probabilities,
                               minimum_separation_seconds=self.minimum_separation_seconds)
        return dict(events=events, candidates=pool, probabilities=probabilities,
                    candidate_diagnostics=diagnostics)

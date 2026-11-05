"""Two frozen experts and one residual arbiter, with shared native inputs."""
import json
from pathlib import Path
import time
import numpy as np
import torch

from ..event_decision_v001.runtime import Runtime as OldRuntime, build_inputs
from ..event_decision_v001.selection import select_events
from ..event_window_v001.runtime import Runtime as WindowRuntime
from ..event_window_v001.windows import build_windows
from .features import FEATURE_NAMES, build_features, transform
from .model import CLASSES, ResidualFusionModel


class Runtime:
    def __init__(self, old_weights, old_statistics, window_weights, window_statistics,
                 fusion_weights, fusion_statistics, *, minimum_separation_seconds=.08):
        if minimum_separation_seconds != .08:
            raise ValueError("This research protocol fixes the original 80ms selection")
        self.old = OldRuntime(old_weights, old_statistics)
        self.window = WindowRuntime(window_weights, window_statistics)
        checkpoint = torch.load(Path(fusion_weights), map_location="cpu", weights_only=True)
        if tuple(checkpoint["classes"]) != CLASSES or tuple(checkpoint["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Fusion checkpoint class or feature order differs")
        self.model = ResidualFusionModel().cpu().eval()
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.statistics = json.loads(Path(fusion_statistics).read_text(encoding="utf-8"))
        self.minimum_separation_seconds = minimum_separation_seconds

    def probabilities(self, features, base_logits):
        normalized = torch.from_numpy(transform(features, self.statistics))
        if not len(normalized):
            return np.empty((0, 3), dtype=np.float64)
        with torch.inference_mode():
            residual = torch.cat([self.model(normalized[start:start + 512])
                                  for start in range(0, len(normalized), 512)]).double()
            return torch.softmax(torch.from_numpy(np.asarray(base_logits, dtype=np.float64)) + residual, -1).numpy()

    def predict(self, video, observations, original_candidates, external_candidates=()):
        started = time.perf_counter()
        pool, sequence, summary, diagnostics = build_inputs(video, observations, original_candidates, external_candidates)
        windows = build_windows(video, observations, pool)
        old_probs = self.old.probabilities(sequence, summary)
        presence, location = self.window.scores(sequence, summary, windows)
        features, base, evidence = build_features(pool, windows, old_probs, presence, location)
        probabilities = self.probabilities(features, base)
        events = select_events(pool, probabilities, minimum_separation_seconds=self.minimum_separation_seconds)
        return dict(events=events, candidates=pool, windows=windows, candidate_diagnostics=diagnostics,
            features=features, base_logits=base, probabilities=probabilities,
            old_probabilities=old_probs, presence_probabilities=presence, location_logits=location,
            evidence=evidence, build_inputs_calls=1, decision_seconds=time.perf_counter()-started)

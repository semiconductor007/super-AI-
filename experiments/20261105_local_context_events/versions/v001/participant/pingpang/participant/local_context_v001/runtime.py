"""Original fold normalization, shared dense inputs, and one final decision."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..dense_context_v001.runtime import build_inputs
from ..event_decision_v001 import normalization, trajectory_features
from ..event_decision_v001.selection import select_events
from .model import CLASSES, LocalContextModel


class Runtime:
    def __init__(self, weights, statistics, *, minimum_separation_seconds=.08):
        checkpoint = torch.load(Path(weights), map_location="cpu", weights_only=True)
        if tuple(checkpoint["classes"]) != CLASSES:
            raise ValueError("Local/context checkpoint class order differs")
        self.model = LocalContextModel().cpu().eval()
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.statistics = json.loads(Path(statistics).read_text(encoding="utf-8"))
        self.minimum_separation_seconds = minimum_separation_seconds

    def probabilities_with_local(self, sequence, summary, windows):
        """Return corrected and unchanged local scores from one frozen encoding."""
        if not len(sequence):
            if windows:
                raise ValueError("Windows cannot exist without candidate observations")
            empty = np.empty((0, 3), dtype=np.float32)
            return empty, empty.copy()
        if len(windows) != len(sequence) or [w["center_row_index"] for w in windows] != list(range(len(sequence))):
            raise ValueError("One ordered context is required for every candidate")
        x = torch.from_numpy(normalization.transform(sequence, self.statistics["sequence"], "tcn"))
        z = torch.from_numpy(trajectory_features.transform(summary, self.statistics["summary"]))
        with torch.inference_mode():
            embeddings = torch.cat([self.model.encode(x[start:start+512], z[start:start+512])
                                    for start in range(0, len(x), 512)])
            context = self.model.context_features(embeddings, [w["member_rows"] for w in windows],
                                                  [w["center_row_index"] for w in windows])
            local = self.model.local_logits(context[:, :96])
            corrected = local + self.model.context_head(context)
            return torch.softmax(corrected, -1).numpy(), torch.softmax(local, -1).numpy()

    def probabilities(self, sequence, summary, windows):
        return self.probabilities_with_local(sequence, summary, windows)[0]

    def predict_from_inputs(self, pool, sequence, summary, windows, diagnostics):
        started = time.perf_counter()
        probabilities, local = self.probabilities_with_local(sequence, summary, windows)
        events = select_events(pool, probabilities, minimum_separation_seconds=self.minimum_separation_seconds)
        expanded_local_events = select_events(pool, local, minimum_separation_seconds=self.minimum_separation_seconds)
        return dict(events=events, expanded_local_events=expanded_local_events,
                    candidates=pool, windows=windows, probabilities=probabilities,
                    expanded_local_probabilities=local, candidate_diagnostics=diagnostics,
                    build_inputs_calls=0, decision_seconds=time.perf_counter()-started)

    def predict(self, video, observations, original_candidates, external_candidates=()):
        started = time.perf_counter()
        inputs = build_inputs(video, observations, original_candidates, external_candidates)
        result = self.predict_from_inputs(*inputs)
        result.update(build_inputs_calls=1, decision_seconds=time.perf_counter()-started)
        return result

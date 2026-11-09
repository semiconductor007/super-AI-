"""Rerank only frozen trajectory candidates using aligned RGB evidence."""
from time import perf_counter

import numpy as np
import torch

from participant.event_decision_v001.selection import select_events
from participant.event_union_v001.runtime import combine_events

from . import rgb
from .model import ContactVisualModel
from .shortlist import shortlist_ids


class Runtime:
    def __init__(self, base, frames, checkpoint):
        self.base = base
        self.frames = frames
        self.model = ContactVisualModel().eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])

    def predict(self, video, original_observations, augmented_observations, anchors):
        started = perf_counter()
        result = self.base.predict(video, original_observations, augmented_observations, anchors)
        pool = result['candidates']
        receipt = dict(frames_retained=len(self.frames), candidates=len(pool), shortlisted=0,
                       rgb_seconds=0.0, head_seconds=0.0, fallback='raw_frame_memory_limit' if not self.frames else None)
        result['input_receipt']['visual_shortlist'] = receipt
        try:
            if not self.frames:
                return result
            pts = video['pts_seconds']
            if len(self.frames) != len(pts):
                raise ValueError('Visual frame retention does not match the native clock')
            separation = self.base.minimum_separation_seconds
            ids = set(shortlist_ids(pool, result['probabilities'], result['dense_events'],
                                    result['window_events'], separation))
            indices = [i for i, row in enumerate(pool) if row['candidate_id'] in ids]
            receipt['shortlisted'] = len(indices)
            if not indices:
                return result
            tick = perf_counter()
            patches, times = rgb.inputs(self.frames, pts, [pool[i] for i in indices], video['height'])
            receipt['rgb_seconds'] = perf_counter() - tick
            tick = perf_counter()
            with torch.inference_mode():
                scores = torch.softmax(self.model(torch.from_numpy(patches), torch.from_numpy(times)), -1).numpy()
            receipt['head_seconds'] = perf_counter() - tick
            probabilities = result['probabilities'].copy()
            combined = np.sqrt(np.maximum(probabilities[indices], 1e-8) * np.maximum(scores.astype(np.float64), 1e-8))
            probabilities[indices] = combined / combined.sum(axis=1, keepdims=True)
            dense = select_events(pool, probabilities, minimum_separation_seconds=separation)
            result.update(dense_events=dense, probabilities=probabilities,
                          events=combine_events(dense, result['window_events'], minimum_separation_seconds=separation))
            return result
        finally:
            self.frames.clear()
            result['decision_seconds'] = perf_counter() - started

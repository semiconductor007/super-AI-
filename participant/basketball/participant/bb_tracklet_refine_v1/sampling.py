"""Retain the L2 samples and a bounded timeline for sustained appearance changes."""
from collections import defaultdict
from math import ceil

from ..bb_tracklet_link_v1.sampling import TrackletBank, encode_patches


class TimelineBank(TrackletBank):
    def __init__(self, video_id, frame_count):
        super().__init__(video_id)
        self.stride = max(12, ceil(frame_count / 64))
        self.timeline = defaultdict(dict)

    def observe(self, frame_rgb, track):
        super().observe(frame_rgb, track)
        tid = int(track.track_id)
        item = self.crops[tid]
        index = item.length - 1
        if index % self.stride == 0:
            self.timeline[tid][index] = item.last

    def extract(self, embedder):
        rows, patches = [], []
        for tid in sorted(self.rows):
            sampled = dict(self.crops[tid].samples())
            timeline = {**self.timeline[tid], self.crops[tid].length - 1: self.crops[tid].last}
            indices = {}
            for index, patch in sorted({**sampled, **timeline}.items()):
                indices[index] = len(patches)
                patches.append(patch)
            rows.append(dict(self.rows[tid], samples=[indices[i] for i in sorted(sampled)],
                             timeline=[[i, indices[i]] for i in sorted(timeline)]))
        self.peak_patch_bytes = sum(p.nbytes for p in patches if p is not None)
        return rows, encode_patches(embedder, patches)

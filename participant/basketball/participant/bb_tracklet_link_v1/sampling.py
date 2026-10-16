"""Bounded, deterministic streaming crops shared by calibration and inference."""
import cv2
import numpy as np


def priority(index):
    """SplitMix64 permutation, fixed independently of labels and appearance."""
    mask = (1 << 64) - 1
    value = (index + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def selected_indices(length):
    if length <= 5:
        return list(range(length))
    interior = sorted(range(1, length - 1), key=lambda i: (priority(i), i))[:3]
    return sorted([0, *interior, length - 1])


def crop(rgb, bbox):
    height, width = rgb.shape[:2]
    x1, y1 = np.floor(bbox[:2]).astype(int)
    x2, y2 = np.ceil(bbox[2:4]).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return cv2.resize(rgb[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR)


class SparseCrops:
    """First, last, and three smallest-priority interior observations (max five)."""
    def __init__(self):
        self.length = 0
        self.first = None
        self.last = None
        self.interior = {}

    def add(self, rgb, bbox):
        index = self.length
        if index >= 2:
            self.interior[index - 1] = self.last
            if len(self.interior) > 3:
                worst = max(self.interior, key=lambda i: (priority(i), i))
                del self.interior[worst]
        self.last = crop(rgb, bbox)
        if index == 0:
            self.first = self.last
        self.length += 1
        assert len(self.interior) <= 3

    def samples(self):
        if not self.length:
            return []
        patches = {0: self.first, **self.interior, self.length - 1: self.last}
        return [(i, patches[i]) for i in sorted(patches)]


def encode_patches(embedder, patches, batch_size=32):
    """Same preprocessing as Embedder.extract; bounded batches, invalid crops stay zero."""
    result = np.zeros((len(patches), 512), np.float32)
    indices = [i for i, patch in enumerate(patches) if patch is not None]
    for start in range(0, len(indices), batch_size):
        chosen = indices[start:start + batch_size]
        images = np.asarray([patches[i].astype(np.float32).transpose(2, 0, 1) / 255.
                             for i in chosen])
        values = embedder.session.run(None, {'images': (images - embedder.mean) / embedder.std})[0]
        values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        result[chosen] = values
    return result


class TrackletBank:
    def __init__(self, video_id):
        self.video_id = video_id
        self.rows = {}
        self.crops = {}
        self.peak_patch_bytes = 0

    def observe(self, frame_rgb, track):
        tid, frame = int(track.track_id), int(track.frame_id)
        if tid not in self.rows:
            self.rows[tid] = {'video_id': self.video_id, 'track_id': tid, 'start': frame,
                              'end': frame, 'length': 0, 'start_bbox': list(track.bbox),
                              'end_bbox': list(track.bbox), 'samples': []}
            self.crops[tid] = SparseCrops()
        row = self.rows[tid]
        assert row['length'] == 0 or frame > row['end']
        row.update(end=frame, end_bbox=list(track.bbox), length=row['length'] + 1)
        self.crops[tid].add(frame_rgb, track.bbox)

    def extract(self, embedder):
        tracks, patches, selections = [], [], []
        for tid in sorted(self.rows):
            row = dict(self.rows[tid], samples=[])
            index = len(tracks)
            samples = self.crops[tid].samples()
            assert [i for i, _ in samples] == selected_indices(row['length'])
            for observation, patch in samples:
                row['samples'].append(len(patches))
                patches.append(patch)
                selections.append({'track_index': index, 'observation_index': observation})
            tracks.append(row)
        self.peak_patch_bytes = sum(p.nbytes for p in patches if p is not None)
        return tracks, encode_patches(embedder, patches), selections

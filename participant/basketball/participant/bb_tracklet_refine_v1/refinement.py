"""Independent, label-free identity split and short observation gap repair."""
from collections import defaultdict

import numpy as np

from core.types import Track
from ..bb_tracklet_link_v1.linker import link_tracklets


def _cut_points(tracklet, features, config):
    """Cut only on a sustained shift between two internally consistent appearances."""
    indices = np.asarray(tracklet['timeline'], dtype=int)
    if len(indices) < 6:
        return []
    values = features[indices[:, 1]]
    sims = values @ values.T
    length = tracklet['length']
    options = []
    for j in range(3, len(indices) - 2):
        cut = int((indices[j - 1, 0] + indices[j, 0] + 1) // 2)
        if min(cut, length - cut) < config['min_split_observations']:
            continue
        left, right = sims[j-3:j, j-3:j], sims[j:j+3, j:j+3]
        intra = min(left[0, 1], left[0, 2], left[1, 2], right[0, 1], right[0, 2], right[1, 2])
        cross = float(sims[j-3:j, j:j+3].mean())
        if intra >= config['min_split_coherence'] and cross < config['max_split_cross_cosine']:
            options.append((cross, cut))
    accepted = []
    for _, cut in sorted(options):
        if all(abs(cut - other) >= config['min_split_observations'] for other in accepted):
            accepted.append(cut)
            if len(accepted) == config['max_splits_per_track']:
                break
    return sorted(accepted)


def refine_ids(tracklets, features, tracks, link_config, split_config=None):
    """Keep boxes/order intact; assign each resulting fragment a unique temporary ID."""
    if split_config is None:
        parents, edges = link_tracklets(tracklets, features, link_config)
        ids = {r['track_id']: tracklets[parents[i]]['track_id'] for i, r in enumerate(tracklets)}
        return [Track(t.frame_id, ids[t.track_id], t.bbox) for t in tracks], [], edges
    positions = defaultdict(list)
    for i, track in enumerate(tracks):
        positions[track.track_id].append(i)
    next_id = max((r['track_id'] for r in tracklets), default=0) + 1
    fragments, row_to_fragment, cuts = [], [None] * len(tracks), []
    for row in tracklets:
        tid = row['track_id']
        indices = positions[tid]
        assert len(indices) == row['length']
        boundaries = _cut_points(row, features, split_config)
        if not boundaries:
            for index in indices:
                row_to_fragment[index] = len(fragments)
            fragments.append(row)
            continue
        cuts.append({'track_id': tid, 'new_fragment_first_frames': [tracks[indices[i]].frame_id for i in boundaries]})
        for start, end in zip([0, *boundaries], [*boundaries, len(indices)]):
            source = indices[start:end]
            for index in source:
                row_to_fragment[index] = len(fragments)
            samples = [feat for i, feat in row['timeline'] if start <= i < end]
            if len(samples) > 5:
                samples = [samples[i] for i in np.linspace(0, len(samples)-1, 5, dtype=int)]
            first, last = tracks[source[0]], tracks[source[-1]]
            fragments.append(dict(row, track_id=tid if start == 0 else next_id,
                                  start=first.frame_id, end=last.frame_id, length=len(source),
                                  start_bbox=list(first.bbox), end_bbox=list(last.bbox), samples=samples))
            next_id += start != 0
    parents, edges = link_tracklets(fragments, features, link_config)
    return [Track(row.frame_id, fragments[parents[index]]['track_id'], row.bbox)
            for row, index in zip(tracks, row_to_fragment)], cuts, edges


def _geometry(left, right, config):
    a, b = np.asarray(left), np.asarray(right)
    dimensions = np.asarray([a[2:] - a[:2], b[2:] - b[:2]])
    if (dimensions <= 0).any():
        return False
    scale_change = np.max(np.abs(np.log(dimensions[0] / dimensions[1])))
    displacement = np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:]) / 2) / dimensions[:, 1].mean()
    return scale_change <= config['max_log_size_change'] and displacement <= config['max_motion_heights']


def _occupied(box, existing, threshold):
    if not existing:
        return False
    other = np.asarray([t.bbox for t in existing])
    a = np.asarray(box)
    overlap = np.prod(np.maximum(0, np.minimum(a[2:], other[:, 2:]) - np.maximum(a[:2], other[:, :2])), axis=1)
    area = np.prod(a[2:] - a[:2])
    areas = np.prod(other[:, 2:] - other[:, :2], axis=1)
    return bool(np.any(overlap > threshold * np.minimum(area, areas)))


def fill_short_gaps(original, linked, config):
    """Interpolate only inside one original track; no extrapolation or empty-scene boxes."""
    by_frame, by_source = defaultdict(list), defaultdict(list)
    for a, b in zip(original, linked, strict=True):
        assert a.frame_id == b.frame_id and a.bbox == b.bbox
        by_frame[b.frame_id].append(b)
        by_source[a.track_id].append(b)
    proposals = []
    for sequence in by_source.values():
        for a, b in zip(sequence, sequence[1:]):
            gap = b.frame_id - a.frame_id - 1
            if a.track_id != b.track_id or not 1 <= gap <= config['max_missing_frames']:
                continue
            if not _geometry(a.bbox, b.bbox, config):
                continue
            proposals.append((gap, a.frame_id, a.track_id, a, b))
    added = []
    counts = {f: len(rows) for f, rows in by_frame.items()}
    for gap, _, tid, a, b in sorted(proposals, key=lambda p: p[:3]):
        pending = []
        for offset in range(1, gap + 1):
            f = a.frame_id + offset
            existing = by_frame[f]
            weight = offset / (gap + 1)
            # A weighted sum can round a shared image-border coordinate above it.
            box = tuple(min(max(x, y), max(min(x, y), x + weight*(y-x)))
                        for x,y in zip(a.bbox, b.bbox))
            if (counts.get(f, 0) < config['min_observed_players'] or len(existing) >= 15
                    or any(t.track_id == tid for t in existing)
                    or _occupied(box, existing, config['max_overlap_smaller_area'])):
                break
            pending.append(Track(f, tid, box))
        if len(pending) == gap:
            for row in pending:
                by_frame[row.frame_id].append(row)
            added.extend(pending)
    return sorted([*linked, *added], key=lambda t: t.frame_id), added

"""Conservative chain consolidation using the original L2 crop embeddings."""
import numpy as np

from ..bb_tracklet_link_v1.linker import link_tracklets


def consolidate(tracklets, features, link_config, config):
    """Keep L2 links as anchors; merge only disjoint, mutually distinct chains."""
    original, edges = link_tracklets(tracklets, features, link_config)
    n = len(tracklets)
    # The optional stage is bounded even on highly fragmented or atypically long clips.
    if n < 2 or n > 256:
        return original, edges, []
    starts = np.asarray([t['start'] for t in tracklets])
    ends = np.asarray([t['end'] for t in tracklets])
    lengths = np.asarray([t['length'] for t in tracklets])
    vids = np.asarray([t['video_id'] for t in tracklets])
    gaps = np.maximum(starts[:, None] - ends[None, :], starts[None, :] - ends[:, None])
    means = np.asarray([features[t['samples']].mean(0) if t['samples'] else np.zeros(features.shape[1])
                        for t in tracklets], dtype=np.float32)
    norm = np.linalg.norm(means, axis=1)
    means /= np.maximum(norm[:, None], 1e-12)
    resemblance = means @ means.T
    groups = {}
    for i, root in enumerate(original):
        groups.setdefault(root, []).append(i)
    new = []
    while len(groups) > 1:
        keys = sorted(groups)
        member = [groups[key] for key in keys]
        sums = np.asarray([np.sum(means[ids] * np.sqrt(lengths[ids, None]), axis=0) for ids in member])
        sums /= np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
        scores = sums @ sums.T
        valid = np.zeros(scores.shape, dtype=bool)
        for i, left in enumerate(member):
            if lengths[left].sum() < link_config['min_tracklet_length'] or np.any(norm[left] < .5):
                continue
            for j in range(i+1, len(member)):
                right = member[j]
                if vids[left[0]] != vids[right[0]] or lengths[right].sum() < link_config['min_tracklet_length']:
                    continue
                if np.any(norm[right] < .5):
                    continue
                index = np.ix_(left, right)
                gap = gaps[index]
                if (gap.min() > 0 and gap.min() <= link_config['max_gap_frames']
                        and resemblance[index].min() >= config['min_cross_member_cosine']):
                    valid[i,j] = valid[j,i] = True
        scores[~valid] = -2.
        best = scores.argmax(1)
        alternatives = np.sort(scores, axis=1)[:, -2]
        possible = []
        for i, j in enumerate(best):
            if i >= j or best[j] != i:
                continue
            score = scores[i, j]
            if (score >= config['min_chain_cosine']
                    and score - max(alternatives[i], alternatives[j]) >= config['min_chain_margin']):
                possible.append((float(score), i, int(j)))
        if not possible:
            break
        score, i, j = max(possible, key=lambda item: (item[0], -item[1], -item[2]))
        left, right = keys[i], keys[j]
        if (starts[left], left) > (starts[right], right):
            left, right = right, left
        new.append({'from_tracklet_ids': [tracklets[k]['track_id'] for k in groups[left]],
                    'to_tracklet_ids': [tracklets[k]['track_id'] for k in groups[right]], 'cosine': score})
        groups[left].extend(groups.pop(right))
    parents = list(range(n))
    for root, ids in groups.items():
        for i in ids:
            parents[i] = root
    return parents, edges, new

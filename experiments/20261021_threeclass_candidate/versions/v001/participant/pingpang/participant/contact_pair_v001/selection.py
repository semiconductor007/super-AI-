"""Label-free pair substitution, never standalone class-score deletion/addition."""
from collections import Counter


def choose(candidates, context, frames, config, spatial_keep):
    parents = [r for r in candidates if 'final' in r['candidate']['stages']]
    others = [r for r in candidates if 'final' not in r['candidate']['stages']]
    counts = Counter()
    edges = []
    radius = config['context_radius']
    threshold = config['conditional_class_threshold']
    separation = config['parent_minimum_gap']

    def supported(row):
        f = row['candidate']['frame_id']
        return (radius <= f < frames - radius and
                context[f]['observed'] and context[f]['turn_known'])

    for i, old in enumerate(parents):
        if old['conditional_landing_score'] > 1. - threshold:
            continue
        counts['high_hit_parent'] += 1
        if not supported(old):
            counts['parent_missing_full_observed_context'] += 1
            continue
        for j, new in enumerate(others):
            f = new['candidate']['frame_id']
            gap = abs(f - old['candidate']['frame_id'])
            if not 0 < gap < separation:
                continue
            counts['nearby_unselected_pairs'] += 1
            if new['conditional_landing_score'] < threshold:
                continue
            counts['opposite_high_class_pairs'] += 1
            if not set(new['candidate']['stages']) & set(config['eligible_source_stages']):
                counts['alternative_has_no_thresholded_parent_source'] += 1
                continue
            point = new['candidate']
            key = (point['frame_id'], point['x'], point['y'])
            if not spatial_keep.get(key, False):
                counts['alternative_e06_rejected_or_unverified'] += 1
                continue
            if not supported(new):
                counts['alternative_missing_full_observed_context'] += 1
                continue
            # Preserve all other original temporal exclusions, even if the old
            # parent itself was already unusually close to a different parent.
            if any(abs(f - p['candidate']['frame_id']) < separation
                   for k, p in enumerate(parents) if k != i):
                counts['conflict_with_other_parent'] += 1
                continue
            edges.append((i, j))
    old_degree = Counter(i for i, _ in edges)
    new_degree = Counter(j for _, j in edges)
    unique = [(i, j) for i, j in edges if old_degree[i] == new_degree[j] == 1]
    # Simultaneous substitutions must also remain mutually non-conflicting.
    accepted = [(i, j) for i, j in unique
                if not any(abs(others[j]['candidate']['frame_id'] -
                               others[q]['candidate']['frame_id']) < separation
                           for k, q in unique if k != i)]
    replacements = {i: j for i, j in accepted}
    result = [others[replacements[i]] if i in replacements else p for i, p in enumerate(parents)]
    result.sort(key=lambda r: (r['candidate']['frame_id'], r['candidate']['x'], r['candidate']['y']))
    decisions = [dict(old=parents[i], new=others[j], reason='unique_supported_opposite_class_pair')
                 for i, j in accepted]
    counts.update(eligible_edges=len(edges), mutually_unique_pairs=len(unique), substitutions=len(decisions))
    assert len(result) == len(parents)
    return result, decisions, dict(counts)

import itertools,math
from collections import Counter

def coverage(events, predictions):
    landings = [e for e in events if e['kind'] == 'landing']
    hits = [e for e in events if e['kind'] == 'racket_hit']
    frames = [p['frame_id'] for p in predictions]
    edges = [[i for i, f in enumerate(frames) if f in e['frames']] for e in landings]
    occupied = {}

    def augment(k, seen):
        for i in edges[k]:
            if i in seen:
                continue
            seen.add(i)
            if i not in occupied or augment(occupied[i], seen):
                occupied[i] = k
                return True
        return False
    for k in range(len(landings)):
        augment(k, set())
    categories = Counter()
    for f in frames:
        bounce = any((f in e['frames'] for e in landings))
        hit = any((f in e['frames'] for e in hits))
        categories['both_intervals' if hit and bounce else 'landing_only_interval' if bounce else 'hit_only_interval' if hit else 'unlabelled_or_excluded'] += 1
    return dict(eligible_landings=len(landings), one_to_one_covered_landings=len(occupied), individually_covered_ids=[e['event_id'] for e, edge in zip(landings, edges) if edge], categories=dict(categories))

def clusters(events, unknown_frames=()):
    unknown = set(unknown_frames)
    usable = []
    excluded = []
    for e in events:
        if not e['label_eligible'] or not e['canonical_frames']:
            excluded.append(dict(event_id=e['event_id'], reason='ineligible_or_unsampled'))
            continue
        frames = sorted(set(e['canonical_frames']) - unknown)
        if not frames:
            excluded.append(dict(event_id=e['event_id'], reason='uncertain_interval_overlap'))
            continue
        usable.append(dict(event_id=e['event_id'], kind=e['kind'], frames=frames, native_interval=e['native_interval']))
    usable.sort(key=lambda e: (min(e['frames']), max(e['frames']), e['event_id']))
    groups = []
    for e in usable:
        if not groups or min(e['frames']) > max((max(r['frames']) for r in groups[-1])):
            groups.append([])
        groups[-1].append(e)
    output = []
    for group in groups:
        combinations = math.prod((len(e['frames']) for e in group))
        if combinations > 200000:
            raise ValueError('Interval assignment search too large; inspect labels')

        def compatible(path):
            if len(set(path)) != len(path):
                return False
            return all((not a['native_interval'][1] < b['native_interval'][0] or path[i] < path[j] for i, a in enumerate(group) for j, b in enumerate(group) if i != j))
        paths = [p for p in itertools.product(*(e['frames'] for e in group)) if compatible(p)]
        if not paths:
            excluded.extend((dict(event_id=e['event_id'], reason='no_distinct_ordered_sampling_assignment') for e in group))
            continue
        output.append(dict(events=group, paths=[list(p) for p in paths]))
    return (output, excluded)

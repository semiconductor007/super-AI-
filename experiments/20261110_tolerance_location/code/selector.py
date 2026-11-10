"""Frozen within-window expected hit utility; no labels or fitted constants."""
import math
import numpy as np


def choose_member(candidates, members, locations):
    """Use the training loss's softmax support, with fixed native scoring units."""
    logits = np.asarray([locations[i][0] for i in members], dtype=np.float64)
    weights = np.exp(logits - logits.max())
    posterior = weights / weights.sum()
    frames = np.asarray([candidates[i]['native_frame'] for i in members], dtype=np.int64)
    xy = np.asarray([[candidates[i]['center_observation'][k] for k in ('x', 'y')]
                     for i in members], dtype=np.float64)
    if not np.isfinite(xy).all():
        raise ValueError('Non-finite native candidate coordinate')
    covered = ((np.abs(frames[:, None] - frames[None, :]) <= 1)
               & (np.square(xy[:, None] - xy[None, :]).sum(axis=2) <= 50.0 ** 2))
    utility = covered @ posterior
    chosen = min(range(len(members)), key=lambda j: (-float(utility[j]), -float(logits[j]), int(frames[j])))
    original = min(range(len(members)), key=lambda j: (-float(logits[j]), int(frames[j])))
    return members[chosen], dict(original_frame=int(frames[original]), chosen_frame=int(frames[chosen]),
        original_utility=float(utility[original]), chosen_utility=float(utility[chosen]),
        original_logit=float(logits[original]), chosen_logit=float(logits[chosen]),
        candidate_frames=frames.tolist(), posterior=posterior.tolist(), utility=utility.tolist(),
        original_xy=xy[original].tolist(), chosen_xy=xy[chosen].tolist())


def select_window_events(candidates, windows, presence_probabilities, location_logits,
                         *, minimum_separation_seconds=.08, use_tolerance=True):
    """Original selector semantics, changing only each window's chosen member.

    Presence checks, same-frame ties, class margins, native-time competition and
    output metadata follow the frozen participant selector. use_tolerance=False
    is checked against that actual selector on every development video.
    """
    from participant.event_decision_v001.selection import select_events
    if len(windows) != len(presence_probabilities) or len(candidates) != len(location_logits):
        raise ValueError('Window presence or candidate location count differs')
    locations = [[float(v) for v in row] for row in location_logits]
    if any(len(row) != 2 or not all(math.isfinite(v) for v in row) for row in locations):
        raise ValueError('Expected finite two-class conditional location logits')
    winners, changes = {}, []
    passing = 0
    for window, raw in zip(windows, presence_probabilities):
        p = [float(v) for v in raw]
        if (len(p) != 3 or not all(math.isfinite(v) and 0 <= v <= 1 for v in p)
                or abs(sum(p) - 1) > 1e-5):
            raise ValueError('Expected finite normalized window presence probabilities')
        if p[0] <= max(p[1:]):
            continue
        passing += 1
        members = window['member_rows']
        if not members or any(i < 0 or i >= len(candidates) for i in members):
            raise ValueError("Window members must use this video's local candidate rows")
        if use_tolerance:
            chosen, detail = choose_member(candidates, members, locations)
            if detail['chosen_frame'] != detail['original_frame']:
                changes.append(dict(window_id=window['window_id'], **detail))
        else:
            chosen = min(members, key=lambda i: (-locations[i][0], candidates[i]['native_frame']))
        candidate = candidates[chosen]
        reward = math.log(max(p[0], 1e-30)) - math.log(max(p[1], p[2], 1e-30))
        key = (reward, -int(window['center_frame']), -int(window['window_index']))
        previous = winners.get(candidate['native_frame'])
        if previous is None or key > previous['key']:
            winners[candidate['native_frame']] = dict(candidate=candidate, probabilities=p, key=key,
                window_id=window['window_id'], window_center_frame=window['center_frame'])
    ordered = [winners[frame] for frame in sorted(winners)]
    selected = select_events([w['candidate'] for w in ordered], [w['probabilities'] for w in ordered],
                             minimum_separation_seconds=minimum_separation_seconds)
    for event in selected:
        origin = winners[event['frame_id']]
        event.update(window_id=origin['window_id'], window_center_frame=origin['window_center_frame'])
    return selected, dict(windows=len(windows), presence_passed=passing,
        changed_window_winners=len(changes), changes=changes, deduplicated_nominations=len(winners),
        selected_window_events=len(selected))


def semantic_checks():
    def row(frame, x):
        return dict(native_frame=frame, center_observation=dict(x=x, y=0.0))
    candidates = [row(0, 0), row(1, 5), row(2, 10)]
    logits = [[math.log(p), 0.0] for p in (.45, .30, .25)]
    assert choose_member(candidates, [0, 1, 2], logits)[0] == 1
    distant = [row(0, 0), row(1, 500), row(2, 1000)]
    assert choose_member(distant, [0, 1, 2], logits)[0] == 0
    assert choose_member(candidates, [2], logits)[0] == 2
    assert choose_member(candidates, [0, 1], [[0.0, 0.0]] * 3)[0] == 0
    # 50 native pixels is inclusive; frame differences use frame IDs, not FPS.
    boundary = [row(3, 0), row(4, 50), row(6, 50)]
    _, detail = choose_member(boundary, [0, 1, 2], [[0.0, 0.0]] * 3)
    assert detail['utility'] == [2 / 3, 2 / 3, 1 / 3]
    return dict(posterior_mass_center=True, native_pixel_cutoff=True, singleton=True,
                tie_original_logit_then_frame=True, inclusive_50px_and_native_frame=True)

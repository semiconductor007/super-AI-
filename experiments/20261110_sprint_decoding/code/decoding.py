"""Two fixed generic event-decoding alternatives; no labels or fitted constants."""
import numpy as np


def binary_view(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    result = np.column_stack((p[:, 0], p[:, 1] + p[:, 2], np.zeros(len(p), dtype=p.dtype)))
    # Float32 softmax can sum to slightly more than one; preserve the
    # probability ratios while satisfying the existing strict [0, 1] API.
    return result / result.sum(axis=1, keepdims=True)


def decode(pool, parent_rows, parent_windows, dense, presence, location, *, late, binary,
           separation=.08):
    from participant.event_decision_v001.selection import select_events
    from participant.event_window_v001.selection import select_window_events
    from participant.event_union_v001.runtime import combine_events

    dense_p = binary_view(dense) if binary else dense
    window_p = binary_view(presence) if binary else presence
    # The original selectors already deduplicate exact same-frame nominations.
    # Positive epsilon disables branch time suppression without bypassing validation.
    branch_separation = 1e-12 if late else separation
    dense_events = select_events(pool, dense_p, minimum_separation_seconds=branch_separation)
    window_events = select_window_events([pool[i] for i in parent_rows], parent_windows,
        window_p, location, minimum_separation_seconds=branch_separation)
    events = combine_events(dense_events, window_events, minimum_separation_seconds=separation)
    return events, dict(dense_nominations=len(dense_events), window_nominations=len(window_events),
                        union_events=len(events))

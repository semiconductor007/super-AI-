"""Keep frozen veto/NMS; use continuous wrist clearance for ordering only."""
import math


def rank_candidates(candidates, infer_batch, classify, batch_size=4, min_gap=6):
    if batch_size < 1 or min_gap < 1:
        raise ValueError('Invalid candidate scheduling configuration')
    ordered = sorted(candidates, key=lambda c: c['frame_id'])
    eligible = []
    poses = {}
    evidence = []
    rejected = 0
    batches = 0
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        current = infer_batch(batch)
        poses.update(current)
        batches += 1
        for candidate in batch:
            keep, detail = classify(candidate, current)
            ratio = detail['nearest_wrist_distance_over_forearm']
            if ratio is not None and (not math.isfinite(ratio) or ratio < 0):
                raise ValueError('Invalid wrist clearance evidence')
            if not math.isfinite(candidate['score']):
                raise ValueError('Invalid original ranking score')
            factor = 1.0 if ratio is None else ratio / (1.0 + ratio)
            ranked = {**candidate, 'rank_score': candidate['score'] * factor}
            evidence.append({**detail, 'original_score': candidate['score'],
                             'clearance_factor': factor, 'rank_score': ranked['rank_score']})
            if keep:
                eligible.append(ranked)
            else:
                rejected += 1
    accepted = []
    for candidate in sorted(eligible, key=lambda c: (-c['rank_score'], -c['score'], c['frame_id'])):
        if all(abs(candidate['frame_id'] - other['frame_id']) >= min_gap for other in accepted):
            accepted.append(candidate)
    accepted.sort(key=lambda c: c['frame_id'])
    return accepted, dict(candidates=len(candidates), pose_frames=len(poses),
                         pose_batches=batches, rejected_near_wrist=rejected,
                         suppressed_candidates=len(eligible) - len(accepted),
                         queried_frame_ids=sorted(poses), evidence=evidence, poses=poses,
                         method='original_score_times_d_over_1_plus_d_then_frozen_temporal_nms')

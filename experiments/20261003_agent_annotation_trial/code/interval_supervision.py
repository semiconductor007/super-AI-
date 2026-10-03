"""Weak event supervision; interval marginalization, no fabricated midpoint labels.

Assumes exactly one contact of the proposed type inside each disjoint interval.
Use agent labels only on the training side of a separately frozen source split.
Unlabelled and occluded frames receive no background supervision.
"""
import json
from pathlib import Path
import numpy as np

CLASSES = {'background': 0, 'bounce': 1, 'racket': 2}


def build_plan(proposals):
    n = proposals['decoded_frames']
    accepted, excluded, occupied = [], [], set()
    for e in proposals['events']:
        a, b = e['start_frame_id'], e['end_frame_id']
        if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a <= b < n:
            raise ValueError('Invalid event interval')
        if e['event_type'] not in ('bounce', 'racket'):
            raise ValueError('Unknown contact class')
        if e['evidence_level'] != 'image_and_motion_supported':
            excluded.append({'event_id': e['event_id'], 'start_frame_id': a, 'end_frame_id': b,
                             'reason': 'context_inferred_not_supervision'})
            continue
        if e['timestamp_end'] - e['timestamp_start'] > 0.15:
            excluded.append({'event_id': e['event_id'], 'start_frame_id': a, 'end_frame_id': b,
                             'reason': 'interval_exceeds_150ms_trial_limit'})
            continue
        if any(t in occupied for t in range(a, b + 1)):
            raise ValueError('Overlapping accepted intervals require separate handling')
        occupied.update(range(a, b + 1))
        accepted.append({'event_id': e['event_id'], 'class_id': CLASSES[e['event_type']],
                         'start_frame_id': a, 'end_frame_id': b,
                         'timestamp_start': e['timestamp_start'], 'timestamp_end': e['timestamp_end'],
                         'label_source': 'agent_visual_weak_label', 'human_verified': False})
    # An inferred interval must not leak into a loss-bearing interval.
    if any(t in occupied for e in excluded for t in range(e['start_frame_id'], e['end_frame_id'] + 1)):
        raise ValueError('Excluded region overlaps accepted event supervision')
    return {'schema_version': 1, 'kind': 'interval_supervision_trial', 'clip_id': proposals['clip_id'],
            'video_sha256': proposals['video_sha256'], 'decoded_frames': n, 'classes': CLASSES,
            'events': accepted, 'excluded_events': excluded,
            'ignore_frames': [i for i in range(n) if i not in occupied],
            'certified_background_intervals': [], 'coordinates_supervised': False,
            'label_source': 'agent_visual_weak_labels_not_ground_truth',
            'event_split': 'UNASSIGNED', 'production_training_ready': False,
            'remaining_gates': ['Freeze source-separated training and evaluation data',
                                'Prepare actual detector features and reliable flight negatives',
                                'Verify torch backward and train head against frozen A0'],
            'loss': 'negative_log_probability_exactly_one_contact_within_interval',
            'midpoint_conversion': False}


def numpy_loss_and_gradient(logits, plan):
    """CPU reference, including analytic gradient for the autograd contract."""
    z = np.asarray(logits, dtype=np.float64)
    if z.shape != (plan['decoded_frames'], 3) or not np.isfinite(z).all():
        raise ValueError('Expected finite logits [frames,3]')
    logp = z - np.logaddexp.reduce(z, axis=1)[:, None]
    p = np.exp(logp)
    grad, losses = np.zeros_like(z), []
    for e in plan['events']:
        a, b, c = e['start_frame_id'], e['end_frame_id'], e['class_id']
        lp = logp[a:b + 1]
        # Disjoint alternatives: one c contact at t, background at the other times.
        scores = lp[:, c] - lp[:, 0] + lp[:, 0].sum()
        norm = np.logaddexp.reduce(scores)
        q = np.exp(scores - norm)
        g = p[a:b + 1].copy()
        g[:, c] -= q
        g[:, 0] -= 1 - q
        grad[a:b + 1] += g
        losses.append(-norm)
    if not losses:
        return 0.0, grad
    return float(np.mean(losses)), grad / len(losses)


def torch_interval_loss(logits, plan):
    """Consume TemporalEventHead's [T,3] logits. Torch is imported only on use.

    This is a training utility, not an inference module or complete trainer.
    Local checks exercise the NumPy reference; torch backward awaits server use.
    """
    import torch
    if tuple(logits.shape) != (plan['decoded_frames'], 3):
        raise ValueError('Expected logits [frames,3]')
    lp = logits.log_softmax(dim=-1)
    losses = []
    for e in plan['events']:
        part = lp[e['start_frame_id']:e['end_frame_id'] + 1]
        scores = part[:, e['class_id']] - part[:, 0] + part[:, 0].sum()
        losses.append(-torch.logsumexp(scores, dim=0))
    return torch.stack(losses).mean() if losses else logits.sum() * 0


def main():
    exp = Path(__file__).resolve().parents[1]
    plan = build_plan(json.loads((exp / 'agent_proposals.json').read_text(encoding='utf-8')))
    output = exp / 'analysis/interval_supervision.json'
    if output.exists():
        raise FileExistsError('Preserve completed supervision plan')
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({'events': len(plan['events']), 'excluded': len(plan['excluded_events']),
                      'ignored_frames': len(plan['ignore_frames']), 'training_runs': 0}))


if __name__ == '__main__':
    main()

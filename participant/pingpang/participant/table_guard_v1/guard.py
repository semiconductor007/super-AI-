"""Avoid a hard spatial veto when confident table observations disagree.

Agreement does not prove that a box contains the whole table. This guard only
detects inconsistent observations; a consistently detected half table can remain.
"""
from math import isfinite


def iou(a, b):
    inter = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/max(union, 1e-8)


def guard_bounds(bounds, diagnostic, agreement_iou=0.5):
    if agreement_iou != 0.5:
        raise ValueError('Use the existing fixed agreement threshold')
    observations = diagnostic.get('observations', [])
    report = dict(policy='all_confident_observations_pairwise_agree',
                  agreement_iou=agreement_iou, original_bounds=bounds,
                  observation_count=len(observations), disabled=False,
                  proves_whole_table=False)
    if bounds is None:
        report['reason'] = 'original_locator_already_uncertain'
        return None, report
    boxes = [o['box'] for o in observations]
    valid = len(boxes) >= 2 and all(len(b) == 4 and all(isfinite(v) for v in b)
        and b[0] < b[2] and b[1] < b[3] for b in boxes)
    if not valid:
        report.update(disabled=True, reason='invalid_or_insufficient_observations')
        return None, report
    pairs = [dict(i=i, j=j, iou=iou(a, b)) for i, a in enumerate(boxes)
             for j, b in enumerate(boxes) if j > i]
    report['pairs'] = pairs
    if any(p['iou'] < agreement_iou for p in pairs):
        report.update(disabled=True, reason='confident_observations_disagree')
        return None, report
    report['reason'] = 'all_observations_agree'
    return bounds, report


class GuardedLocator:
    def __init__(self, original):
        self.original = original

    def locate(self, frames):
        bounds, diagnostic = self.original.locate(frames)
        bounds, report = guard_bounds(bounds, diagnostic)
        return bounds, dict(diagnostic, agreement_guard=report)


def install_guard(solution, context):
    import json
    solution.locator = GuardedLocator(solution.locator)
    context.info.update(table_agreement_guard='participant.table_guard_v1.guard',
        candidate_status='experimental_not_adopted',
        table_guard_public_and_external_development_used=True)
    (solution.output/'effective_config.json').write_text(json.dumps(context.info, ensure_ascii=False, indent=2))

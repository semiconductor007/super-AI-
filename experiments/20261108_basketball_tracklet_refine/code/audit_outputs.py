"""Separate extra-box and identity changes using already sealed predictions."""
import argparse
from collections import Counter
import pathlib

from common import check_manifest, metrics, read, recorded_run, save, sha


def main(a):
    manifest = check_manifest(a.dev, 'dev')
    baseline = a.root/'dev_frozen/D1_L2_predictions.jsonl'
    gap = a.root/'dev_frozen/GAP3_predictions.jsonl'
    candidate = a.root/'dev_clusters/C01_predictions.jsonl'
    sealed = read(a.root/'dev_frozen/sealed_before_GT.json')
    assert sha(baseline) == sealed['D1_L2']['sha256'] and sha(gap) == sealed['GAP3']['sha256']
    assert sha(candidate) == read(a.root/'dev_clusters/sealed_before_GT.json')['C01']['prediction_sha256']

    def boxes(p):
        return Counter((r['video_id'], r['frame_id'], tuple(r['bbox'])) for r in metrics.rows(p))

    originals, repaired, linked = map(boxes, [baseline, gap, candidate])
    assert not originals-repaired and repaired == linked
    extra = repaired-originals
    gt = metrics.group(metrics.rows(a.dev/'gt.jsonl'))
    extra_on_empty = sum(n for (vid, f, _), n in extra.items() if not gt[vid][f])
    l2 = read(a.root/'dev_frozen/results.json')['variants']['D1_L2']
    new = read(a.root/'dev_clusters/results.json')['variants']['C01']
    deltas = {g: {k: (100 if k in ('IDF1','MOTA') else 1)*(v[k]-l2['games'][g][k])
                  for k in ['IDF1','MOTA','FN','FP','IDSW']} for g,v in new['games'].items()}
    for r in metrics.rows(candidate):
        assert r['track_id'] > 0 and 0 <= r['frame_id'] < 750
    report = {'retained_all_original_boxes_exactly': True, 'chain_stage_did_not_change_any_box': True,
              'added_boxes': extra.total(), 'added_boxes_in_GT_empty_frames': extra_on_empty,
              'IDF1_and_MOTA_units': 'percentage points', 'per_game_delta': deltas,
              'GT_used_only_for_audit': True, 'old_holdout_read': False, 'dev_frames': sum(v['n_frames'] for v in manifest['videos'])}
    save(a.output/'verification.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['root','dev','output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))

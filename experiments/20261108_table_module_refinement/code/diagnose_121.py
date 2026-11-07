"""Describe existing development-only table predictions; no inference or event scoring."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / 'experiments/20261108_table_prior_potential'
TRAIN = PRIOR / ('runs/server_full_runtime_v001/collection_20261107T184109911707Z/'
                 'extracted/runs/table_training_v001/training')
OUT = Path(__file__).resolve().parents[1] / 'analysis/diagnosis121_v001.json'
INPUTS = []


def read(path, jsonl=False):
    path = path.resolve()
    assert path.is_relative_to(PRIOR) or path == ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'
    raw = path.read_bytes()
    INPUTS.append({'path': path.relative_to(ROOT).as_posix(),
                   'sha256': hashlib.sha256(raw).hexdigest()})
    text = raw.decode('utf-8-sig')
    return [json.loads(line) for line in text.splitlines() if line] if jsonl else json.loads(text)


def iou(a, b):
    if a is None or b is None:
        return 0.0
    intersect = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersect
    return intersect / union if union > 0 else 0.0


def mean(xs):
    return statistics.mean(xs) if xs else None


def corr(xs, ys):
    mx, my = mean(xs), mean(ys)
    denom = math.sqrt(sum((x - mx)**2 for x in xs) * sum((y - my)**2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else None


def summary(rows):
    valid = [r for r in rows if r['iou'] is not None]
    predicted_valid = [r for r in valid if r['predicted']]
    return dict(anchors=len(rows), videos=len({r['video_id'] for r in rows}),
                gt_annotated_anchors=len(valid), missing_predictions=sum(not r['predicted'] for r in rows),
                mean_iou_missing_prediction_as_zero=mean([r['iou'] for r in valid]),
                mean_iou_predicted_only=mean([r['iou'] for r in predicted_valid]),
                iou_lt_05=sum(r['iou'] < .5 for r in valid),
                iou_ge_075=sum(r['iou'] >= .75 for r in valid),
                mean_confidence=mean([r['score'] for r in rows]),
                mean_predicted_to_gt_area_ratio=mean([r['area_ratio'] for r in predicted_valid]),
                mean_signed_xyxy_error_in_320=[mean([r['signed_error_320'][k] for r in predicted_valid]) for k in range(4)])


def main():
    whitelist = read(ROOT / 'experiments/20261102_research_foundation/data/development_videos.json')['video_ids']
    expected = set(whitelist)
    assert len(expected) == len(whitelist) == 121
    samples = read(PRIOR / 'runs/table_images_v001/samples.json')
    evidence = read(PRIOR / 'runs/table_evidence_v001/table_evidence.json')
    plan = read(PRIOR / 'runs/packet_v001/bundle/training_plan.json')
    protocol = read(PRIOR / 'training_protocol_v001.json')
    assert set(plan['expected_video_ids']) == expected
    assert {v['video_id'] for v in evidence['videos']} == expected
    train_rows, anchor_rows = samples['training_rows'], samples['anchor_rows']
    for rows, n in [(train_rows, 4), (anchor_rows, 3)]:
        counts = Counter(r['video_id'] for r in rows)
        assert set(counts) == expected and set(counts.values()) == {n}
    anchors = {(r['video_id'], r['frame_id']): r for r in anchor_rows}
    gt = {(v['video_id'], s['frame_id']): s for v in evidence['videos'] for s in v['samples']}
    assert set(gt) == set(anchors) and len(anchors) == 363
    durations = {v['video_id']: v['duration_seconds'] for v in evidence['videos']}
    by_video, folded, seen, validations = defaultdict(list), [], set(), set()
    for fold in plan['folds']:
        prefix = TRAIN / 'folds' / fold['fold_id']
        membership = read(prefix / 'membership.json')
        training, validation = set(membership['train_video_ids']), set(membership['validation_video_ids'])
        assert training == set(fold['train_video_ids']) and validation == set(fold['validation_video_ids'])
        assert not training & validation and training | validation == expected
        assert not validation & validations
        validations |= validation
        preds = read(prefix / 'anchor_predictions.jsonl', jsonl=True)
        assert {p['video_id'] for p in preds} == validation and len(preds) == 3 * len(validation)
        for pred in preds:
            key = (pred['video_id'], pred['frame_id'])
            assert key not in seen and key in anchors
            seen.add(key)
            a, g = anchors[key], gt[key]
            assert a['camera_family'] == pred['camera_family'] == fold['held_out_family']
            assert a['image']['sha256'] == pred['image_sha256']
            assert a['boxes_original'] == g['valid_boxes']
            value = max((iou(pred['box'], b) for b in g['valid_boxes']), default=None)
            assert (value is None and pred['gt_best_iou'] is None) or abs(value - pred['gt_best_iou']) < 1e-5
            r = dict(video_id=key[0], frame_id=key[1], family=pred['camera_family'],
                     target_seconds=pred['target_relative_seconds'], score=pred['score'],
                     iou=value, predicted=pred['box'] is not None, area_ratio=None, signed_error_320=None)
            if value is not None and pred['box'] is not None:
                assert len(g['valid_boxes']) == 1
                box, target = pred['box'], g['valid_boxes'][0]
                r['area_ratio'] = ((box[2] - box[0]) * (box[3] - box[1]) /
                                   ((target[2] - target[0]) * (target[3] - target[1])))
                r['signed_error_320'] = [(box[k] - target[k]) * 320 /
                                         (a['width'] if k % 2 == 0 else a['height']) for k in range(4)]
            folded.append(r)
            by_video[key[0]].append(dict(r, box=pred['box']))
    assert validations == expected and seen == set(anchors)
    full_membership = read(TRAIN / 'full121/membership.json')
    assert set(full_membership['train_video_ids']) == expected and not full_membership['validation_video_ids']
    assert not (TRAIN / 'full121/anchor_predictions.jsonl').exists()
    epochs = read(TRAIN / 'full121/epochs.jsonl', jsonl=True)
    assert [r['epoch'] for r in epochs] == list(range(1, 13))
    family_videos = defaultdict(set)
    family_images = Counter()
    geometry_pairs = []
    for r in train_rows:
        family_videos[r['camera_family']].add(r['video_id'])
        family_images[r['camera_family']] += 1
    for vid in whitelist:
        boxes = [r['boxes_original'][0] for r in train_rows if r['video_id'] == vid]
        vals = [iou(a, b) for a, b in itertools.combinations(boxes, 2)]
        geometry_pairs.append(dict(video_id=vid, min_pair_iou=min(vals), mean_pair_iou=mean(vals)))
    family_summaries = []
    sqrt_total = sum(math.sqrt(n) for n in family_images.values())
    for family in sorted(family_images):
        rows = [r for r in folded if r['family'] == family]
        family_summaries.append(dict(family=family,
                                    training_images=family_images[family],
                                    training_image_share=family_images[family] / len(train_rows),
                                    sqrt_balance_expected_image_share=math.sqrt(family_images[family]) / sqrt_total,
                                    low_confidence_or_missing=sum(r['score'] < .5 for r in rows), **summary(rows)))
    bins = [('missing', lambda r: not r['predicted']),
            ('present_score_lt_0.5', lambda r: r['predicted'] and r['score'] < .5),
            ('score_0.5_to_0.9', lambda r: .5 <= r['score'] < .9),
            ('score_0.9_to_0.99', lambda r: .9 <= r['score'] < .99),
            ('score_ge_0.99', lambda r: r['score'] >= .99)]
    confidence = {name: summary([r for r in folded if predicate(r)]) for name, predicate in bins}
    reasons, fallback = Counter(), []
    for vid in whitelist:
        rows = by_video[vid]
        minimum = min(iou(a['box'], b['box']) for a, b in itertools.combinations(rows, 2))
        reason = ('duration_gt_10' if durations[vid] > 10 else
                  'missing_or_score_lt_0.5' if any(r['box'] is None or r['score'] < .5 for r in rows) else
                  'pair_iou_lt_0.5' if minimum < .5 else 'usable')
        reasons[reason] += 1
        if reason != 'usable':
            fallback.append(dict(video_id=vid, family=rows[0]['family'], reason=reason,
                                 duration=durations[vid], min_pair_iou=minimum,
                                 anchors=[{k: r[k] for k in ('frame_id', 'score', 'iou', 'predicted')} for r in rows]))
    valid = [r for r in folded if r['iou'] is not None]
    predicted_valid = [r for r in valid if r['predicted']]
    total = len(train_rows)
    overlaps = {(r['video_id'], r['frame_id']) for r in train_rows} & set(anchors)
    result = dict(
        schema='table_development_diagnosis.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        scope={'videos': 121, 'sources': 10, 'new_model_inference': 0, 'training': 0,
               'event_scoring': 0, 'public15_used': False, 'protected33_used': False,
               'meaning': 'Existing source-held-out development predictions; descriptive box diagnosis, no threshold search or independent-test claim'},
        verification={'whitelist_exact': True, 'fold_source_isolation': True, 'sample_image_hash_identity': True,
                      'gt_anchor_identity': True, 'recomputed_iou_matches_saved': True,
                      'full121_has_no_validation_predictions': True},
        total=summary(folded), confidence_bins=confidence,
        confidence_iou_pearson={'all_annotated_with_missing_zero': corr([r['score'] for r in valid], [r['iou'] for r in valid]),
                               'predicted_annotated_only': corr([r['score'] for r in predicted_valid], [r['iou'] for r in predicted_valid]),
                               'caution': 'Descriptive correlation across dependent anchors and ten different fold models; not calibrated event safety'},
        low_confidence_or_missing=[r for r in folded if r['score'] < .5],
        confident_poor_boxes=[r for r in valid if r['score'] >= .5 and r['iou'] < .5],
        fixed_prior_availability=dict(reasons), fixed_prior_fallbacks=fallback,
        weak_confidence_short_videos_with_gt=[r['video_id'] for r in fallback
                                             if r['reason'] == 'missing_or_score_lt_0.5'
                                             and all(a['iou'] is not None for a in r['anchors'])],
        sources=family_summaries,
        sampling={'training_images': total, 'training_videos': len(expected), 'images_per_video': 4,
                  'source_image_max_to_min_ratio': max(family_images.values()) / min(family_images.values()),
                  'top_3_source_image_share': sum(sorted(family_images.values(), reverse=True)[:3]) / total,
                  'effective_sources_from_shares': 1 / sum((n / total)**2 for n in family_images.values()),
                  'exact_anchor_training_pool_overlap': len(overlaps),
                  'overlap_is_not_lofo_leakage': True,
                  'videos_whose_four_gt_boxes_all_pair_iou_ge_0.9': sum(r['min_pair_iou'] >= .9 for r in geometry_pairs),
                  'median_min_four_training_gt_box_iou': statistics.median(r['min_pair_iou'] for r in geometry_pairs),
                  'caution': 'Repeated frames do not create independent cameras; GT box stability does not prove pixel redundancy'},
        original_recipe=protocol['training'],
        full121_training={'epoch_rows': epochs, 'last_over_epoch10_loss_ratio': epochs[-1]['loss'] / epochs[9]['loss'],
                          'note': 'Training loss only. The last-epoch rise does not identify overfitting, better held-out epoch, or a confidence cause.'},
        recommendations=[
            {'priority': 1, 'change': 'Keep the lightweight model and all spatial gates fixed; add a modest fixed image augmentation recipe to the same training videos.',
             'rationale': 'No original augmentation and only four frames per video; prioritize camera/appearance robustness over more near-duplicate frames. Audit transformed boxes and preserve source-held-out evaluation.',
             'status': 'Candidate hypothesis, not demonstrated gain; exact recipe requires pre-registration and primary-source check.'},
            {'priority': 2, 'change': 'Use modest source-aware balancing for the fixed training candidate rather than treating all 484 images as equally independent.',
             'rationale': 'Sources contribute 1 to 35 videos. Tempered balancing can reduce domination without giving the single-video source the same full weight as a 35-video source.',
             'status': 'Candidate hypothesis. Do not over-sample weak-score cases or change inference confidence thresholds from these diagnostics.'}],
        limitations=['No full121 model inference was performed, so its confidence behavior is not measured here.',
                     'Low detector confidence is not equivalent to an inaccurate rectangle, and high confidence is not proof of event-safe geometry.',
                     'The fixed 0.5 gate is described, never optimized. The 0.75 IoU bins are descriptive and do not change runtime rules.',
                     'Training-loss traces cannot establish why a held-out source fails; no validation curve exists across epochs.'],
        inputs=INPUTS,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('total', 'confidence_bins', 'sources', 'sampling', 'fixed_prior_availability')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Seal 60 cases and a 12-case blinded pilot using only existing dev121 evidence."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RES = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001'
BASE = ROOT / 'experiments/20261108_table_prior_potential/runs/table_prediction_evaluation_v001/LOFO/MASKED'
MEDIA = ROOT / 'experiments/20261102_research_foundation/cache/native121'
PATHS = {
    'allowed': ROOT/'experiments/20261102_research_foundation/data/development_videos.json',
    'timeline': RES/'training/timeline.json', 'observations': RES/'runtime/observations.jsonl',
    'videos': RES/'runtime/videos.json', 'native_index': MEDIA/'native_index.json',
    'strict': BASE/'strict.json', 'predictions': BASE/'predictions.jsonl',
    'predictions_by_video': BASE/'predictions_by_video.json',
    'candidate_identity': ROOT/'experiments/20261108_table_module_refinement/analysis/candidate_identity_v001.json',
    'protocol': EXP/'protocol_v001.json',
}

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def digest(seed, stage, category, identity):
    return hashlib.sha256(f'{seed}|{stage}|{category}|{identity}'.encode()).hexdigest()

def choose(pool, quotas, seed, *, pilot=False):
    selected = []
    counts = Counter()
    categories = Counter()
    errors = Counter()
    for category, count in quotas.items():
        for _ in range(count):
            eligible = []
            for item in pool:
                family = item['camera_family']
                if item['category'] != category or item in selected:
                    continue
                if not pilot:
                    if category == 'tp' and categories[category, family] >= 2:
                        continue
                    if category != 'tp' and errors[family] >= 6:
                        continue
                    if any(s['clip_id'] == item['clip_id'] and
                           abs(s['center_seconds']-item['center_seconds']) <= .8+1e-8 for s in selected):
                        continue
                rank = digest(seed, 'pilot' if pilot else 'sample60', category, item['stable_id'])
                balance = ((counts[family], categories[category, family]) if pilot else
                           (categories[category, family], counts[family]))
                eligible.append(((*balance, rank), item))
            if not eligible:
                raise ValueError(f'No admissible candidate for {category}: {len(selected)} already selected')
            item = min(eligible, key=lambda row: row[0])[1]
            selected.append(item)
            counts[item['camera_family']] += 1
            categories[category, item['camera_family']] += 1
            if category != 'tp':
                errors[item['camera_family']] += 1
    if pilot and len(counts) < 6:
        raise ValueError('Pilot has fewer than six sources')
    return selected

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    protocol = read(PATHS['protocol'])
    allowed = set(read(PATHS['allowed'])['video_ids'])
    assert len(allowed) == 121
    timeline = {c['clip_id']: c for c in read(PATHS['timeline'])['clips']}
    videos = {c['clip_id']: c for c in read(PATHS['videos'])['clips']}
    native = {c['clip_id']: c for c in read(PATHS['native_index'])['clips']}
    assert set(timeline) == set(videos) == set(native) == allowed
    observations = defaultdict(dict)
    with PATHS['observations'].open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            assert row['video_id'] in allowed
            if not row['center_is_padding']:
                fid = row['native_frame']
                assert abs(row['native_pts_seconds']-videos[row['video_id']]['pts_seconds'][fid]) < 1e-8
                observations[row['video_id']][fid] = row
    score = read(PATHS['strict'])
    expected = dict(tp=593, fp=116, fn=87, precision=593/709, recall=593/680, f1=1186/1389)
    assert all(abs(score['metrics_on_evaluable_regions'][key]-value) < 1e-12
               for key, value in expected.items())
    assert {p['clip_id'] for p in score['per_clip']} == allowed
    source_pred = {row['video_id']: row['events'] for row in read(PATHS['predictions_by_video'])}
    assert set(source_pred) == allowed
    pairs = {p['prediction_id']: p['event_id'] for p in score['matching']['pairs']}
    events = {e['event_id']: dict(e, clip_id=clip['clip_id'])
              for clip in timeline.values() for e in clip['events']}
    pool = []
    for prediction in score['event_outcomes']:
        vid = prediction['clip_id']
        matches = [p for p in source_pred[vid]
                   if p['candidate_id'] == prediction['candidate_id']]
        assert len(matches) == 1
        assert all(prediction[key] == value for key, value in matches[0].items())
        pid = prediction['prediction_id']
        assessment = prediction['assessment']
        if pid in pairs:
            category = 'tp'
        elif assessment == 'fp_in_evaluable_range':
            hits = [e for e in timeline[vid]['events'] if e['kind'] == 'racket_hit' and
                    not e.get('exclusion_reasons') and
                    e['frame_interval'][0] <= prediction['frame_id'] <= e['frame_interval'][1]]
            category = 'hit_fp' if hits else 'other_fp'
        else:
            continue
        pool.append(dict(stable_id='prediction:'+pid, category=category, clip_id=vid,
            camera_family=timeline[vid]['camera_family'], center_frame=prediction['frame_id'],
            center_seconds=prediction['pts_seconds'], prediction_id=pid,
            original_prediction=prediction, matched_event_id=pairs.get(pid),
            hit_interval_event_ids=[e['event_id'] for e in hits] if category == 'hit_fp' else []))
    for eid in score['missed_event_ids']:
        event = events[eid]
        vid = event['clip_id']
        lo, hi = event['frame_interval']
        reliable = [r for f, r in observations[vid].items() if lo <= f <= hi and
                    r['detection'] is not None and r['detection']['conf'] >= .75]
        if not reliable:
            continue
        midpoint = sum(event['pts_interval_seconds'])/2
        center = min(reliable, key=lambda r: (abs(r['native_pts_seconds']-midpoint), r['native_frame']))
        pool.append(dict(stable_id='missed:'+eid, category='fn_observed', clip_id=vid,
            camera_family=timeline[vid]['camera_family'], center_frame=center['native_frame'],
            center_seconds=center['native_pts_seconds'], missed_event_id=eid,
            original_event=event, reliable_interval_frames=[r['native_frame'] for r in reliable]))
    seed = protocol['selection_seed']
    selected = choose(pool, protocol['sample60'], seed)
    for sample in selected:
        sample['review_id'] = 'R'+digest(seed, 'blind', '', sample['stable_id'])[:8].upper()
    assert len({r['review_id'] for r in selected}) == 60
    pilot = choose(selected, protocol['pilot12'], seed, pilot=True)
    pilot = sorted(pilot, key=lambda r: digest(seed, 'display', '', r['stable_id']))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    secrets = root/'secret'
    identities = {key: dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)
                  for key, path in PATHS.items()}
    media_identity = {}
    for vid in sorted({s['clip_id'] for s in selected}):
        path = MEDIA/native[vid]['path']
        actual = sha(path)
        assert actual == native[vid]['media_sha256'] == videos[vid]['media_sha256'] == timeline[vid]['media_sha256']
        media_identity[vid] = dict(path=str(path), sha256=actual, bytes=path.stat().st_size)
    plan = []
    for sample in pilot:
        vid, center = sample['clip_id'], sample['center_seconds']
        times = videos[vid]['pts_seconds']
        frames = sorted({min(range(len(times)), key=lambda f: (abs(times[f]-(center+i*.04)), f))
                         for i in range(-10, 11) if times[0]-1e-8 <= center+i*.04 <= times[-1]+1e-8})
        window = [r for r in observations[vid].values() if abs(r['native_pts_seconds']-center) <= .4+1e-8]
        measured = [r for r in window if r['detection'] is not None]
        assert measured
        roi = []
        width, height = videos[vid]['width'], videos[vid]['height']
        side = min(max(224, round(.4*height)), width, height)
        for fid in frames:
            row = min(measured, key=lambda r: (abs(r['native_pts_seconds']-times[fid]), r['native_frame']))
            x, y = row['detection']['x'], row['detection']['y']
            left = min(max(0, round(x-side/2)), width-side)
            top = min(max(0, round(y-side/2)), height-side)
            roi.append(dict(frame_id=fid, xyxy=[left, top, left+side, top+side],
                            observation_frame=row['native_frame'], gt_xy_used=False))
        plan.append(dict(review_id=sample['review_id'], clip_id=vid, center_seconds=center,
            center_frame=sample['center_frame'], media=media_identity[vid], width=width, height=height,
            frame_ids=frames, pts_seconds=[times[f] for f in frames],
            relative_seconds=[times[f]-center for f in frames], roi=roi,
            observations=window))
    save(secrets/'input_seal.json', dict(inputs=identities, media=media_identity,
        code_sha256={p.name: sha(p) for p in sorted((EXP/'code').glob('*.py'))}))
    save(secrets/'sample60.json', selected)
    save(secrets/'pilot12.json', pilot)
    save(secrets/'render_plan.json', plan)
    save(secrets/'candidate_inventory.json', dict(
        category_counts=dict(Counter(r['category'] for r in pool)),
        by_source={g: dict(Counter(r['category'] for r in pool if r['camera_family']==g))
                   for g in sorted({r['camera_family'] for r in pool})}))
    save(root/'review_manifest.json', dict(schema='blind_visual_pilot.v1',
        ids=[r['review_id'] for r in pilot], center_meaning='t=0 is the review reference, not a GT annotation',
        stage1='Read only trajectory/', stage2='Only after stage1 decisions are saved, read rgb/',
        questions=['Central event: table_contact/racket_hit/other/indeterminate',
                   'Estimated event time relative to t=0; if not central, state offset',
                   'Confidence low/medium/high; which observable evidence supports the judgment?',
                   'After RGB only: what new evidence changed or confirmed your judgment?'],
        no_precise_xy_annotation=True, no_whole_window_any_contact_credit=True))
    summary = dict(schema='local_visual_probe_preparation.v1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        baseline_metrics=score['metrics_on_evaluable_regions'],
        sample60=dict(Counter(r['category'] for r in selected)),
        sample60_sources=len({r['camera_family'] for r in selected}),
        pilot12=dict(Counter(r['category'] for r in pilot)),
        pilot_sources=len({r['camera_family'] for r in pilot}),
        selected_videos=len(media_identity), pilot_videos=len({r['clip_id'] for r in pilot}),
        total_planned_frames=sum(len(r['frame_ids']) for r in plan),
        sample60_sha256=sha(secrets/'sample60.json'), pilot12_sha256=sha(secrets/'pilot12.json'),
        protocol_sha256=sha(PATHS['protocol']), input_seal_sha256=sha(secrets/'input_seal.json'),
        wall_seconds=time.perf_counter()-started, model_forwards=0, training=0,
        new_event_scoring=0, ssh=0, protected33_used=False)
    save(root/'preparation_receipt.json', summary)
    print(json.dumps(summary, ensure_ascii=False))

if __name__ == '__main__':
    main()

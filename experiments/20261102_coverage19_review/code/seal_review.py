"""Seal independently reviewed source windows before reading any predictions."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FOUND = HERE.parent / '20261102_research_foundation'
EVALUATOR = HERE.parent / '20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py'
EXPECTED_EVALUATOR = '051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def evaluator_module():
    assert sha(EVALUATOR) == EXPECTED_EVALUATOR
    spec = importlib.util.spec_from_file_location('sealed_temporal', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def interval(value, n):
    assert (isinstance(value, list) and len(value) == 2 and
            all(isinstance(v, int) and not isinstance(v, bool) for v in value) and
            0 <= value[0] <= value[1] < n), value
    return set(range(value[0], value[1]+1))


def view_proof(paths, vid, expected_mode, hashes, source):
    seen_frames, seen_paths = set(), set()
    for relative in paths:
        path = (HERE / relative).resolve()
        assert path.is_relative_to(HERE.resolve()) and path not in seen_paths
        seen_paths.add(path)
        receipt_path = path.parent / 'receipt.json'
        receipt = load(receipt_path)
        assert receipt['video_id'] == vid and receipt['mode'] == expected_mode
        assert receipt['media_sha256'] == source['media_sha256']
        assert receipt['frame_count'] == source['frame_count']
        assert receipt['source_pts_exact'] and receipt['prediction_or_label_inputs'] == []
        matches = [r for r in receipt['sheets'] if (HERE/r['path']).resolve() == path]
        assert len(matches) == 1 and sha(path) == matches[0]['sha256']
        fids = matches[0]['frames']
        assert all(isinstance(f, int) and not isinstance(f, bool) and 0 <= f < source['frame_count'] for f in fids)
        assert matches[0]['source_pts'] == [source['pts_seconds'][f] for f in fids]
        seen_frames.update(matches[0]['frames'])
        hashes[str(receipt_path.relative_to(HERE))] = sha(receipt_path)
    return seen_frames


def main():
    target = HERE / 'runs/annotation_seal_v001'
    assert not target.exists(), 'Keep previous seal'
    protocol = load(HERE / 'analysis/protocol_v001.json')
    for key, source in protocol['source_inputs'].items():
        p = HERE/'runs/record_before_review.md' if key == 'review_record' else ROOT/source['path']
        assert sha(p) == source['sha256'], key
    queue = load(FOUND / 'data/asset_next_coverage_audit_v001.json')['selected']
    ids = {r['video_id'] for r in queue}
    allowed = set(load(FOUND / 'data/development_videos.json')['video_ids'])
    denied = set(load(FOUND / 'data/protected_videos.json')['video_ids'])
    assert len(ids) == 19 and ids <= allowed and not ids & denied
    index = {r['clip_id']: r for r in load(FOUND / 'cache/native121/native_index.json')['clips']}
    annotation_paths = sorted((HERE / 'annotation').glob('*/*.json'))
    assert len(annotation_paths) == 19 and {p.stem for p in annotation_paths} == ids
    checks_path = HERE / 'analysis/root_second_checks_v001.json'
    root_checks = load(checks_path)
    assert set(root_checks['clips']) == {'23_001','05_001','20_002'}
    assert root_checks['before_scoring'] and not root_checks['predictions_viewed']
    clips, summaries, hashes = [], [], {str(checks_path.relative_to(HERE)): sha(checks_path)}
    for path in annotation_paths:
        a = load(path)
        vid = a['video_id']
        c = index[vid]
        n, pts = c['frame_count'], c['pts_seconds']
        assert vid == path.stem and a['media_sha256'] == c['media_sha256'] and a['frame_count'] == n
        assert a['prediction_blind'] and a['prior_label_blind'] and a['authority'] == 'agent_visual'
        assert view_proof(a['viewed_sheets'], vid, 'overview', hashes, c) == set(range(n))
        detailed = view_proof(a['detail_sheets'], vid, 'detail', hashes, c)
        states = ['unknown'] * n
        for span in a['evaluable_intervals']:
            frames = interval(span['frame_interval'], n)
            assert frames <= detailed, (vid, 'Evaluable frames not all viewed at native detail')
            assert span['evidence'].strip()
            for fid in frames:
                states[fid] = 'evaluable'
        forced_unknown = set()
        for item in a['uncertain_intervals']:
            forced_unknown.update(interval(item['frame_interval'], n))
        for event in a['events']:
            frames = interval(event['frame_interval'], n)
            if event['kind'] == 'unknown_contact' or event['confidence'] != 'high':
                forced_unknown.update(frames)
        if vid in root_checks['clips']:
            check = root_checks['clips'][vid]
            assert check['outcome'] in ('agree', 'uncertain_close_window', 'no_evaluable_interval')
            if check['outcome'] == 'no_evaluable_interval':
                assert not a['evaluable_intervals']
            else:
                assert check['frame_interval'] == min(a['evaluable_intervals'], key=lambda r:r['frame_interval'][0])['frame_interval']
                root_seen = view_proof(check['viewed_sheets'], vid, 'detail', hashes, c)
                assert interval(check['frame_interval'], n) <= root_seen
                if check['outcome'] == 'uncertain_close_window':
                    forced_unknown.update(interval(check['frame_interval'], n))
        for fid in forced_unknown:
            states[fid] = 'unknown'
        events, proposals = [], []
        for i, event in enumerate(a['events']):
            lo, hi = event['frame_interval']
            kind = event['kind']
            assert kind in ('table_contact','racket_hit','unknown_contact','other_contact','no_table_contact')
            row = {'event_id': f'VIS19_{vid}_{i:03d}', 'kind': kind,
                   'frame_interval': [lo,hi], 'pts_interval_seconds': [pts[lo],pts[hi]],
                   'authority': 'agent_visual', 'evidence': event['evidence'], 'reviewer': a['reviewer']}
            if event['confidence'] == 'high' and all(states[f] == 'evaluable' for f in range(lo,hi+1)):
                events.append(row)
            else:
                # Close the whole unresolved proposal, including any interval
                # portion initially claimed evaluable. Never score it negative.
                for f in range(lo,hi+1): states[f] = 'unknown'
                proposals.append(row)
        # A later unresolved interval can overlap an earlier accepted event.
        for row in list(events):
            lo,hi = row['frame_interval']
            if any(states[f] == 'unknown' for f in range(lo,hi+1)):
                events.remove(row); proposals.append(row)
                for f in range(lo,hi+1): states[f] = 'unknown'
        # Propagate overlapping unresolved event intervals to a fixed point.
        while True:
            bad = [e for e in events if any(states[f]=='unknown' for f in interval(e['frame_interval'],n))]
            if not bad: break
            for row in bad:
                events.remove(row); proposals.append(row)
                for f in interval(row['frame_interval'],n): states[f] = 'unknown'
        partitions = []
        for fid, state in enumerate(states):
            if partitions and partitions[-1]['state'] == state:
                partitions[-1]['frame_interval'][1] = fid
            else:
                partitions.append({'frame_interval': [fid,fid], 'state': state})
        gaps = [{'pts_interval_seconds': [g['before_pts_seconds'], g['after_pts_seconds']],
                 'reason': 'Existing native acquisition-gap metadata; endpoints are real observations'}
                for g in c.get('source_pts_gaps', [])]
        clips.append({'clip_id': vid, 'media_sha256': c['media_sha256'], 'frame_count': n,
                      'pts_seconds': pts, 'camera_family': c['camera_family'], 'partition': partitions,
                      'events': events, 'partial_positive_diagnostics': proposals, 'unknown_time_gaps': gaps,
                      'reviewer': a['reviewer'], 'annotation_sha256': sha(path)})
        summaries.append({'video_id': vid, 'family': c['camera_family'], 'frames': n,
                          'detail_viewed_frames': len(detailed), 'evaluable_frames': states.count('evaluable'),
                          'unknown_frames': states.count('unknown'), 'events_by_kind': dict(Counter(e['kind'] for e in events)),
                          'unresolved_proposals': len(proposals)})
        hashes[str(path.relative_to(HERE))] = sha(path)
    timeline = {'schema':'temporal_development_timeline.v1', 'scope': 'Preselected19, prediction-blind agent visual review; provisional',
                'clips': clips, 'prediction_outputs_seen_before_seal': False}
    evaluator = evaluator_module()
    validated = evaluator.validate_timeline(timeline)
    cov = evaluator.coverage(validated)
    save(target/'timeline.json', timeline)
    seal = {'created_utc':datetime.now(timezone.utc).isoformat(), 'timeline_sha256':sha(target/'timeline.json'),
            'protocol_sha256':sha(HERE/'analysis/protocol_v001.json'), 'seal_code_sha256':sha(Path(__file__)),
            'evaluator_sha256':EXPECTED_EVALUATOR, 'annotation_and_media_receipt_hashes':hashes,
            'videos':19, 'frames':sum(c['frame_count'] for c in clips), 'per_video':summaries,
            'coverage':cov, 'prediction_outputs_read':False, 'full121_f1':None,
            'limits':['All new labels are provisional agent_visual, not expert human GT.',
                      'Only reviewed native-detail windows with complete event accounting are evaluable; other frames remain unknown.',
                      'A fixed second review checks three first windows only, not all provisional labels.']}
    save(HERE/'analysis/review_seal_v001.json', seal)
    print(json.dumps({'videos':19,'coverage':cov['total'],'events':sum(len(c['events']) for c in clips),
                      'timeline_sha256':seal['timeline_sha256']},ensure_ascii=False))


if __name__ == '__main__':
    main()

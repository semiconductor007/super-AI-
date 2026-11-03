"""Describe exact output/match changes in this completed public15 comparison."""
from pathlib import Path
import hashlib
import json


def main():
    exp = Path(__file__).resolve().parents[1]
    run = exp / 'runs/server_public15_v001/extracted/runs/public15_v001'
    evaluation = exp / 'runs/evaluation_v001'
    load = lambda p: json.loads(p.read_text(encoding='utf-8'))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    states = []
    inputs = []
    for arm, score_name in [('S0', 'official'), ('S1', 'p1')]:
        pred_path = run / arm / 'predictions.jsonl'
        score_path = evaluation / f'{score_name}_public_score.json'
        inputs.extend([pred_path, score_path])
        receipt = load(run / arm / 'arm_receipt.json')
        assert receipt['completed'] and receipt['predictions_sha256'] == sha(pred_path)
        events = [json.loads(line) for line in pred_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        rows = {i + 1: e for i, e in enumerate(events)}
        scores = load(score_path)
        by_key = {}
        matched_gt = set()
        for video in scores['per_video']:
            matches = {m['prediction_line']: m for m in video['matches']}
            fp, ignored = set(video['fp_prediction_lines']), set(video['ignored_prediction_lines'])
            for line, event in rows.items():
                if event['video_id'] != video['video_id']:
                    continue
                key = (event['video_id'], event['frame_id'], event['x'], event['y'])
                assert key not in by_key, 'Duplicate exact outputs need multiset treatment'
                kind = 'tp' if line in matches else 'fp' if line in fp else 'ignored' if line in ignored else None
                assert kind is not None
                match = matches.get(line)
                by_key[key] = {'kind': kind, 'match': match}
                if match:
                    matched_gt.add((video['video_id'], match['gt_line']))
        states.append((by_key, matched_gt, scores))
    a, agt, ascore = states[0]
    b, bgt, bscore = states[1]
    common = set(a) & set(b)
    common_counts = {kind: sum(a[k]['kind'] == kind for k in common) for kind in ('tp', 'fp', 'ignored')}
    assert all(a[k]['kind'] == b[k]['kind'] for k in common)
    fields = ('gt_line', 'prediction_frame', 'gt_frame', 'frame_error', 'position_error_px')
    assert all(all(a[k]['match'][f] == b[k]['match'][f] for f in fields)
               for k in common if a[k]['kind'] == 'tp')
    changes = []
    for old, new in zip(ascore['per_video'], bscore['per_video']):
        vid = old['video_id']
        assert vid == new['video_id']
        removed = [{'frame_id': k[1], 'kind': a[k]['kind']} for k in sorted(set(a)-set(b)) if k[0] == vid]
        added = [{'frame_id': k[1], 'kind': b[k]['kind']} for k in sorted(set(b)-set(a)) if k[0] == vid]
        if removed or added:
            changes.append({'video_id': vid, 'angle': old['angle'], 'removed': removed, 'added': added,
                            'official': {k: old[k] for k in ('tp', 'fp', 'fn')},
                            'p1': {k: new[k] for k in ('tp', 'fp', 'fn')}})
    report = {'schema': 'public15_exact_delta.v1', 'common_predictions': len(common),
              'common_prediction_classes': common_counts, 'unchanged_videos': 15-len(changes),
              'common_matched_frame_xy_and_pairing_identical': True,
              'previous_gt_hits_preserved': len(agt & bgt), 'gt_hits_added': sorted(bgt-agt),
              'gt_hits_lost': sorted(agt-bgt), 'changes': changes,
              'interpretation': 'Net TP gain does not mean all prior TP survived. Different matched-only averages do not imply common-output coordinate degradation.',
              'inputs': {str(p.relative_to(exp)): sha(p) for p in inputs},
              'script_sha256': sha(Path(__file__)), 'model_calls': 0, 'training_runs': 0}
    output = exp / 'analysis/public_delta_audit_v001.json'
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(report, ensure_ascii=True))


if __name__ == '__main__':
    main()

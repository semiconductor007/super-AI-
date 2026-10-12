"""Read-only ROI diagnostic on frozen B0; not an E06 inference candidate.

Existing bounds and thresholds only. No GT-dependent region or parameter fit.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import zipfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def module(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def distance(p, box):
    if box is None:
        return None
    return math.hypot(max(box[0]-p['x'], 0, p['x']-box[2]),
                      max(box[1]-p['y'], 0, p['y']-box[3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    root = a.data_root
    src = root/'participant/pingpang/participant/solution.py'
    manifest = root/'participant/pingpang/public_data/manifest.json'
    gt_path = root/'participant/pingpang/public_data/gt_public.jsonl'
    receipt_path = root/'experiments/20261008_detector_foundation/analysis/result_receipt_full_v2.json'
    pred_path = root/'experiments/20261008_detector_foundation/runs/full_v2/official_native_public/predictions.jsonl'
    replay_path = root/'experiments/20261011_e03_official_trial/code/replay.py'
    scorer_path = a.code_root/'experiments/blurball_20260929/code/scoring/score.py'
    guard_path = root/'participant/pingpang/participant/table_guard_v1/guard.py'
    archive = root/'participant.zip'
    assert sha(archive) == '93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    with zipfile.ZipFile(archive) as z:
        for p in (src, manifest, gt_path):
            assert z.read(p.relative_to(root).as_posix()) == p.read_bytes()
    assert sha(scorer_path) == '2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    evidence = {}
    receipt = load(receipt_path)['files']

    def verified(p):
        digest = sha(p)
        assert digest == receipt[p.relative_to(root).as_posix()]['sha256'], str(p)
        evidence[p.relative_to(root).as_posix()] = digest
        return p

    predictions = lines(verified(pred_path))
    gt = lines(gt_path)
    rp, sc, guard = module('replay', replay_path), module('score', scorer_path), module('guard', guard_path)
    ns = rp.native_emit(src.read_text(encoding='utf8'))
    diag = root/'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics'
    config = load(verified(diag/'effective_config.json'))
    assert config['actual_ball']['sha256'] == 'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
    assert config['config']['table']['sha256'] == '484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f'
    videos = []
    for m in load(manifest)['videos']:
        vid = m['video_id']
        tr = lines(verified(diag/f'{vid}_track.jsonl'))
        assert [p['frame_id'] for p in tr] == list(range(m['n_frames']))
        base = rp.native_replay(tr, m['n_frames'], ns)
        assert base == [{k:p[k] for k in ('frame_id','x','y')} for p in predictions if p['video_id']==vid]
        td = load(verified(diag/f'{vid}_events.json'))['diagnostics']
        bounds, table = td['table_bounds'], td['table']
        guarded, gr = guard.guard_bounds(bounds, table)
        g = [dict(p, _line=i+1) for i,p in enumerate(gt) if p['video_id']==vid]
        bs = sc.score_events(base, g)
        tp = {p['prediction_line'] for p in bs['matches']}
        ignored = set(bs['ignored_prediction_lines'])
        annotated = [dict(p, kind='TP' if i in tp else 'ignored' if i in ignored else 'FP',
                          outside_distance_px=distance(p,bounds)) for i,p in enumerate(base,1)]
        # These two removals expose where existing rectangle evidence sits.
        # They are not proposed soft scores or new model performance.
        hard = [p for p in base if bounds is None or distance(p,bounds)==0]
        hard_guard = [p for p in base if guarded is None or distance(p,guarded)==0]
        videos.append(dict(video_id=vid,angle=m['angle'],bounds=bounds,table=table,guard=gr,
            baseline=bs,post_gate_hard_diagnostic=sc.score_events(hard,g),
            post_gate_guarded_hard_diagnostic=sc.score_events(hard_guard,g),
            baseline_events=annotated,
            valid_gt_outside=[dict(p,outside_distance_px=distance(p,bounds)) for p in g
                              if p['valid'] and bounds is not None and distance(p,bounds)>0]))
    def aggregate(key):
        c = {k:sum(v[key][k] for v in videos) for k in ('tp','fp','fn','predictions','ignored_predictions')}
        angles=[]
        for angle in sc.ANGLES:
            counts={k:sum(v[key][k] for v in videos if v['angle']==angle) for k in ('tp','fp','fn')}
            angles.append(dict(angle=angle,**sc.prf(**counts)))
        return dict(**c,per_angle=angles,accuracy_out_of_75=sum(25*p['f1'] for p in angles))
    result=dict(status='ok',started_at=started,finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        scope='15 reused public development videos; fixed historical bounds; diagnostic only',
        baseline=aggregate('baseline'),post_gate_hard_diagnostic=aggregate('post_gate_hard_diagnostic'),
        post_gate_guarded_hard_diagnostic=aggregate('post_gate_guarded_hard_diagnostic'),
        roi_available=sum(v['bounds'] is not None for v in videos),
        guard_disabled=[v['video_id'] for v in videos if v['guard']['disabled']],
        outside_counts={kind:sum(p['kind']==kind and p['outside_distance_px'] is not None and p['outside_distance_px']>0
                               for v in videos for p in v['baseline_events']) for kind in ('TP','FP','ignored')},
        valid_gt_outside_count=sum(len(v['valid_gt_outside']) for v in videos),videos=videos,
        receipt_verified_inputs=evidence,
        source_hashes={str(p):sha(p) for p in (src,manifest,gt_path,receipt_path,replay_path,scorer_path,guard_path,Path(__file__))},
        training_runs=0,GPU_inference_runs=0,SSH_connections=0,full_inference_fps=None,
        limitations=['Rectangle coverage is not independently verified.',
                    'High detector confidence and agreement do not establish whole-table coverage.',
                    'No soft-prior runtime implemented or evaluated; no hidden-set conclusion.'])
    assert (result['baseline']['tp'],result['baseline']['fp'],result['baseline']['fn'])==(61,44,31)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('videos','source_hashes','receipt_verified_inputs')},ensure_ascii=False))
    for v in videos:
        outside=[p for p in v['baseline_events'] if p['outside_distance_px'] is not None and p['outside_distance_px']>0]
        if outside or v['valid_gt_outside']:
            print(v['video_id'],json.dumps(dict(outside=outside,valid_gt_outside=v['valid_gt_outside']),ensure_ascii=False))


if __name__=='__main__':
    main()

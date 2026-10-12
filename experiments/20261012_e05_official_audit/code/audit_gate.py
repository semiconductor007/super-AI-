"""Audit B0 candidate coverage and gate conflicts; no candidate implementation.

The gate-free stream is a diagnostic, not a proposed inference solution.
GT is used only after candidate extraction for accounting.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import zipfile


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    root, mirror = args.data_root, args.code_root
    paths = {
        'solution': root/'participant/pingpang/participant/solution.py',
        'manifest': root/'participant/pingpang/public_data/manifest.json',
        'gt': root/'participant/pingpang/public_data/gt_public.jsonl',
        'receipt': root/'experiments/20261008_detector_foundation/analysis/result_receipt_full_v2.json',
        'predictions': root/'experiments/20261008_detector_foundation/runs/full_v2/official_native_public/predictions.jsonl',
        'replay': root/'experiments/20261011_e03_official_trial/code/replay.py',
        'scorer': mirror/'experiments/blurball_20260929/code/scoring/score.py',
        'script': Path(__file__),
    }
    archive = root/'participant.zip'
    assert sha(archive) == '93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    with zipfile.ZipFile(archive) as z:
        for key in ('solution','manifest','gt'):
            assert paths[key].read_bytes() == z.read(paths[key].relative_to(root).as_posix())
    assert sha(paths['scorer']) == '2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    receipt = load(paths['receipt'])['files']
    assert sha(paths['predictions']) == receipt[paths['predictions'].relative_to(root).as_posix()]['sha256']
    sc = module('scorer', paths['scorer'])
    rp = module('replay', paths['replay'])
    ns = rp.native_emit(paths['solution'].read_text(encoding='utf8'))
    manifest = load(paths['manifest'])['videos']
    gt, predictions = lines(paths['gt']), lines(paths['predictions'])
    videos, track_hashes, close_gt = [], {}, []
    for m in manifest:
        vid = m['video_id']
        p = root/f'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl'
        assert sha(p) == receipt[p.relative_to(root).as_posix()]['sha256']
        track_hashes[str(p)] = sha(p)
        track = lines(p)
        assert [r['frame_id'] for r in track] == list(range(m['n_frames']))
        assert not track[-1]['visible']
        base = rp.native_replay(track, m['n_frames'], ns)
        expected = [{k:r[k] for k in ('frame_id','x','y')} for r in predictions if r['video_id']==vid]
        assert base == expected, vid
        traj = [dict(r, processing_frame_id=r['frame_id']+1) for r in track[:-1]
                if r['visible'] and r['confidence']>=ns['CONF_TH']]
        all_candidates = []
        for j in range(1, len(traj)-1):
            a,b,c = traj[j-1:j+2]
            down, up = b['y']-a['y'], b['y']-c['y']
            if b['y']>a['y'] and b['y']>=c['y'] and down>=ns['FALL_AMP'] and up>=ns['RISE_AMP']:
                all_candidates.append(dict(frame_id=b['frame_id'],x=b['x'],y=b['y'],
                    conf=b['confidence'],fall=down,rise=up,
                    prev_frame=a['frame_id'],next_frame=c['frame_id']))
        # MIN_GAP=1 prevents re-emitting an identical candidate on the next call,
        # while keeping every distinct Y maximum. This validates extraction
        # against the actual unmodified function and its finish-video behavior.
        ungated_ns = rp.native_emit(paths['solution'].read_text(encoding='utf8'))
        ungated_ns['MIN_GAP'] = 1
        assert rp.native_replay(track,m['n_frames'],ungated_ns) == [
            {k:r[k] for k in ('frame_id','x','y')} for r in all_candidates]
        g = [dict(r,_line=i+1) for i,r in enumerate(gt) if r['video_id']==vid]
        valid = [r for r in g if r['valid']]
        bs, cs = sc.score_events(base,g), sc.score_events(all_candidates,g)
        bm, cm = ({r['gt_line'] for r in s['matches']} for s in (bs,cs))
        blocked = []
        for r in all_candidates:
            if any(r['frame_id']==q['frame_id'] for q in base):
                continue
            blockers = [q for q in base if 0<r['frame_id']-q['frame_id']<10]
            assert len(blockers)==1
            q = blockers[0]
            idx = next(i+1 for i,pred in enumerate(base) if pred['frame_id']==q['frame_id'])
            kind = ('TP' if idx in {p['prediction_line'] for p in bs['matches']} else
                    'ignored' if idx in bs['ignored_prediction_lines'] else 'FP')
            matching = [t for t in valid if sc.matches(r,t)]
            blocked.append(dict(candidate=r,blocker=q,blocker_kind=kind,
                frame_gap=r['frame_id']-q['frame_id'],distance_px=math.hypot(r['x']-q['x'],r['y']-q['y']),
                matches_gt=[t['_line'] for t in matching],
                matches_previously_missed_gt=[t['_line'] for t in matching if t['_line'] not in bm]))
        duplicates = [i for i in bs['fp_prediction_lines'] if any(sc.matches(base[i-1],t)
                      for t in valid if t['_line'] in bm)]
        for a,b in zip(valid,valid[1:]):
            if 0<b['frame_id']-a['frame_id']<10:
                close_gt.append(dict(video_id=vid,frames=[a['frame_id'],b['frame_id']],
                    gap=b['frame_id']-a['frame_id'],distance_px=math.hypot(a['x']-b['x'],a['y']-b['y']),
                    both_available_in_Y_candidates=all(any(sc.matches(p,t) for p in all_candidates) for t in (a,b)),
                    gt_lines=[a['_line'],b['_line']]))
        videos.append(dict(video_id=vid,angle=m['angle'],baseline=bs,all_Y_candidates=cs,
            gained_gt_lines=sorted(cm-bm),lost_gt_lines=sorted(bm-cm),blocked=blocked,
            baseline_duplicate_FP_within_scoring_tolerance=duplicates))
    def aggregate(key):
        counts = {k:sum(v[key][k] for v in videos) for k in ('tp','fp','fn','predictions','ignored_predictions')}
        per_angle = []
        for angle in sc.ANGLES:
            c = {k:sum(v[key][k] for v in videos if v['angle']==angle) for k in ('tp','fp','fn')}
            per_angle.append(dict(angle=angle,**sc.prf(**c)))
        return dict(**counts,per_angle=per_angle,accuracy_out_of_75=sum(25*p['f1'] for p in per_angle))
    result = dict(status='ok',started_at=started,finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        exit_code=0,scope='public15 reused development cache, read-only audit diagnostic',
        baseline=aggregate('baseline'),all_Y_candidates_diagnostic=aggregate('all_Y_candidates'),
        videos=videos,close_valid_GT_pairs=close_gt,
        no_training=True,no_GPU_inference=True,no_server_connection=True,no_new_runtime_candidate=True,
        full_inference_fps=None,unknown='Hidden-test benefit, physical error classes, current server state',
        provenance={k:dict(path=str(p),sha256=sha(p)) for k,p in paths.items()},
        track_hashes=track_hashes,archive_sha256=sha(archive))
    assert (result['baseline']['tp'],result['baseline']['fp'],result['baseline']['fn']) == (61,44,31)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(json.dumps({k:result[k] for k in ('baseline','all_Y_candidates_diagnostic','close_valid_GT_pairs')},ensure_ascii=False))
    print(json.dumps(dict(blocked=sum(len(v['blocked']) for v in videos),
        missed_hits_recoverable=[dict(video_id=v['video_id'],**p) for v in videos for p in v['blocked'] if p['matches_previously_missed_gt']],
        existing_duplicate_FP=sum(len(v['baseline_duplicate_FP_within_scoring_tolerance']) for v in videos)),ensure_ascii=False))


if __name__=='__main__':
    main()

"""Read-only cached baseline replay and observation-support audit for E03 design.

No candidate algorithm, threshold search, training, or new detector inference.
The original _emit method is executed from verified official source via AST.
"""
import argparse
import ast
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo
import zipfile


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def near(p, g):
    return abs(p['frame_id']-g['frame_id']) <= 1 and (p['x']-g['x'])**2+(p['y']-g['y'])**2 <= 50**2


def matched_gt(pred, gt):
    owner = {}
    def augment(j, seen):
        for i, p in enumerate(pred):
            if i in seen or not near(p, gt[j]):
                continue
            seen.add(i)
            if i not in owner or augment(owner[i], seen):
                owner[i] = j
                return True
        return False
    for j in range(len(gt)):
        augment(j, set())
    return sorted(owner.values())


def support(points, j, count, max_span=4, max_gap=2):
    left = points[max(0, j-count):j]
    right = points[j+1:j+1+count]
    if len(left) != count or len(right) != count:
        return False
    center = points[j]['frame_id']
    if center-left[0]['frame_id'] > max_span or right[-1]['frame_id']-center > max_span:
        return False
    seq = left+[points[j]]+right
    return all(b['frame_id']-a['frame_id'] <= max_gap for a, b in zip(seq, seq[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument('--code-root', type=Path)
    args = ap.parse_args()
    root = args.data_root.resolve()
    code_root = (args.code_root or root).resolve()
    exp = Path(__file__).resolve().parents[1]
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    hist = root/'experiments/20261008_detector_foundation'
    receipt_path = hist/'analysis/result_receipt_full_v2.json'
    receipt = read(receipt_path)['files']
    used = {str(receipt_path): sha(receipt_path)}
    def verified(rel):
        p = root/rel
        actual = sha(p)
        assert actual == receipt[rel]['sha256'], (rel, 'historical receipt mismatch')
        used[rel] = actual
        return p
    archive = root/'participant.zip'
    assert sha(archive) == '93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    used['participant.zip'] = sha(archive)
    official_sources = {}
    with zipfile.ZipFile(archive) as z:
        for rel in ('participant/pingpang/participant/solution.py',
                    'participant/pingpang/participant/ball_detector.py',
                    'participant/pingpang/public_data/manifest.json',
                    'participant/pingpang/public_data/gt_public.jsonl'):
            p = root/rel if (root/rel).is_file() else code_root/rel
            assert p.read_bytes() == z.read(rel), (rel, 'differs from original ZIP')
            used[rel] = sha(p)
            official_sources[rel] = p
    source = official_sources['participant/pingpang/participant/solution.py'].read_text(encoding='utf8')
    tree = ast.parse(source)
    constants = [n for n in tree.body if isinstance(n, ast.Assign)]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Solution')
    emit = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_emit')
    minimal = ast.Module(body=constants+[emit], type_ignores=[])
    ns = {'Landing': SimpleNamespace}
    exec(compile(ast.fix_missing_locations(minimal), '<verified official _emit>', 'exec'), ns)
    pred_path = verified('experiments/20261008_detector_foundation/runs/full_v2/official_native_public/predictions.jsonl')
    original_pred = lines(pred_path)
    meta = read(official_sources['participant/pingpang/public_data/manifest.json'])['videos']
    gt_all = lines(official_sources['participant/pingpang/public_data/gt_public.jsonl'])
    videos = []
    for m in meta:
        vid = m['video_id']
        assert m['fps'] == 25
        cache_rel = f'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl'
        track = lines(verified(cache_rel))
        assert [p['frame_id'] for p in track] == list(range(m['n_frames']))
        points = [p for p in track if p['visible'] and p['confidence'] >= ns['CONF_TH']]
        obj = SimpleNamespace(traj=[], last_emit=-10000)
        replay = []
        # Cache IDs are already f-1. Restore processing IDs for native _emit.
        # First padding result is unavailable; use None and verify final equivalence.
        for processing_fid in range(m['n_frames']):
            p = track[processing_fid-1] if processing_fid else None
            if p and p['visible'] and p['confidence'] >= ns['CONF_TH']:
                obj.traj.append((processing_fid, p['x'], p['y'], p['confidence']))
            replay.extend(vars(e) for e in ns['_emit'](obj, need_future=2))
        replay.extend(vars(e) for e in ns['_emit'](obj, need_future=1))
        expected = [{k:p[k] for k in ('frame_id','x','y')} for p in original_pred if p['video_id']==vid]
        assert replay == expected, (vid, 'native replay differs', replay, expected)
        gt = [g for g in gt_all if g['video_id']==vid and g['valid']]
        pools = {'any_official_point': points}
        for count in (1,2,3):
            pools[f'{count}_each_side'] = [p for j,p in enumerate(points) if support(points,j,count)]
        y_candidates = [p for j,p in enumerate(points) if 0 < j < len(points)-1
            and p['y'] > points[j-1]['y'] and p['y'] >= points[j+1]['y']
            and p['y']-points[j-1]['y'] >= ns['FALL_AMP']
            and p['y']-points[j+1]['y'] >= ns['RISE_AMP']]
        pools['native_y_before_gap'] = y_candidates
        pools['native_final'] = replay
        count_by_pool = {k:len(matched_gt(p,gt)) for k,p in pools.items()}
        gt_diagnostics = []
        for g in gt:
            gt_diagnostics.append(dict(gt=g, matchable_frames={
                k:[p['frame_id'] for p in pool if near(p,g)] for k,pool in pools.items()}))
        videos.append(dict(video_id=vid,angle=m['angle'],n_frames=m['n_frames'],valid_gt=len(gt),
            official_replay_exact=True,official_predictions=len(replay),official_observations=len(points),
            pool_sizes={k:len(p) for k,p in pools.items()},matchable_gt=count_by_pool,gt_diagnostics=gt_diagnostics))
    def aggregate(rows):
        return dict(valid_gt=sum(r['valid_gt'] for r in rows),
            official_predictions=sum(r['official_predictions'] for r in rows),
            official_observations=sum(r['official_observations'] for r in rows),
            matchable_gt={k:sum(r['matchable_gt'][k] for r in rows) for k in videos[0]['matchable_gt']})
    summary = aggregate(videos)
    per_angle = {a:aggregate([v for v in videos if v['angle']==a]) for a in sorted({m['angle'] for m in meta})}
    report = dict(status='completed',scope='official-native baseline replay and observation support, not an E03 score',
        started_at=started,ended_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        code_sha256=sha(Path(__file__)),inputs=used,summary=summary,per_angle=per_angle,by_video=videos,
        support_contract=dict(confidence=0.75,side_max_span_frames=4,adjacent_gap_max_frames=2,
            center_in_side_fit=False,fps=25,matching='one-to-one, frame tolerance1 and distance50px'),
        limitations=['public development set, not independent generalization evidence',
            'GT-assisted observation opportunity counts, not candidate algorithm TP/FP',
            'official cache extracted in hybrid historical run; native replay exactly verified on all15 videos',
            'discarded padding detection not cached; equality proves these15 output equivalences only'],
        new_training_runs=0,new_gpu_inference_runs=0,server_access=False,final_E03_scores=None)
    out=exp/'analysis/official_start.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(summary=summary,per_angle=per_angle,exact_replay_videos=len(videos)),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

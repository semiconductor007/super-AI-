"""Independent, standard-library numerical audit. Does not import project scorers.

This verifies arithmetic under declared labels, not the correctness of those labels.
Threshold sensitivity is diagnostic only; the official 50px threshold stays fixed.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / 'experiments/20261010_window_comparison'
MIRROR = Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/annotation-interval-20261003')

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def close(p, g, radius):
    return abs(p['frame_id']-g['frame_id']) <= 1 and (radius is None or
        (p['x']-g['x'])**2+(p['y']-g['y'])**2 <= radius**2)

def stats(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)

def score(pred, gt, lo, hi, radius=50):
    # Separate eligible predictions and priority: prefer a genuine core FP over
    # neutral/context predictions when either can match the same valid target.
    pred = [p for p in pred if lo-1 <= p['frame_id'] < hi+1]
    valid = [g for g in gt if g.get('valid', True) and lo <= g['frame_id'] < hi]
    neutral_gt = [g for g in gt if not g.get('valid', True) or not lo <= g['frame_id'] < hi]
    neutral = [not lo <= p['frame_id'] < hi or any(close(p,g,radius) for g in neutral_gt) for p in pred]
    edges = [[j for j,g in enumerate(valid) if close(p,g,radius)] for p in pred]
    assigned = {}
    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = i
                return True
        return False
    for i in sorted(range(len(pred)), key=lambda i: neutral[i]):
        augment(i, set())
    used = set(assigned.values())
    result = stats(len(used), sum(i not in used and not neutral[i] for i in range(len(pred))), len(valid)-len(used))
    result['context_matches'] = sum(not lo <= pred[i]['frame_id'] < hi for i in used)
    return result

def pooled(rows):
    return stats(*(sum(r[k] for r in rows) for k in ('tp','fp','fn')))

def main():
    contract = read(OLD/'analysis/five_window_contract.json')
    gt_path = ROOT/contract['ground_truth']['path']
    assert sha(gt_path) == contract['ground_truth']['sha256']
    gt = lines(gt_path)
    paths = {n:ROOT/f'experiments/20261008_detector_foundation/runs/full_v2/{n}_external/predictions.jsonl'
             for n in ('official_native','trained_with_ours','official_with_ours')}
    paths.update({n:OLD/f'runs/guard_full_v1/{n}_external/predictions.jsonl' for n in ('trained_guard','official_guard')})
    reports = {}
    spatial_cases = []
    old_expected = read(OLD/'runs/cached_v2/comparison.json')['reports']
    new_expected = read(OLD/'runs/guard_full_v1/comparison.json')['reports']
    for name,path in paths.items():
        pred = lines(path)
        if name == 'official_with_ours':
            for g in gt:
                if not g.get('valid',True):
                    continue
                nearby = [p for p in pred if p['video_id']==g['video_id'] and abs(p['frame_id']-g['frame_id'])<=1]
                if nearby and not any(close(p,g,50) for p in nearby):
                    p = min(nearby,key=lambda p:(p['x']-g['x'])**2+(p['y']-g['y'])**2)
                    evidence = sorted((ROOT/'experiments/20261009_continuous_review/runs').rglob(g['evidence']))
                    spatial_cases.append(dict(gt=g,prediction=p,frame_delta=p['frame_id']-g['frame_id'],
                        distance_pixels=((p['x']-g['x'])**2+(p['y']-g['y'])**2)**0.5,
                        existing_visual_evidence=[p.relative_to(ROOT).as_posix() for p in evidence],
                        cause='UNRESOLVED: time selection / detection position / GT timing-position / wrong nearby event'))
        results = {}
        for radius in (25,50,75,None):
            by_video = {}
            for row in contract['videos']:
                vid = row['video_id']
                by_video[vid] = score([p for p in pred if p['video_id']==vid], [g for g in gt if g['video_id']==vid], *row['frame_range'], radius)
            results[str(radius)] = dict(by_video=by_video, pooled=pooled(by_video.values()))
        actual = results['50']
        expected = old_expected[name] if name in old_expected else new_expected[name+'_external']
        for vid,row in actual['by_video'].items():
            for key in ('tp','fp','fn'):
                assert row[key]==expected['by_video'][vid][key], (name,vid,key)
        loo = {vid:pooled([r for v,r in actual['by_video'].items() if v!=vid]) for vid in actual['by_video']}
        reports[name] = dict(predictions_sha256=sha(path), thresholds=results, leave_one_window_out=loo)
    public = {}
    meta = read(ROOT/'participant/pingpang/public_data/manifest.json')['videos']
    public_gt = lines(ROOT/'participant/pingpang/public_data/gt_public.jsonl')
    for name in ('trained_guard_public','official_guard_public'):
        path = OLD/f'runs/guard_full_v1/{name}/predictions.jsonl'
        pred = lines(path)
        rows = {v['video_id']:score([p for p in pred if p['video_id']==v['video_id']],
                [g for g in public_gt if g['video_id']==v['video_id']],0,v['n_frames']) for v in meta}
        angles = {a:pooled([rows[v['video_id']] for v in meta if v['angle']==a]) for a in set(v['angle'] for v in meta)}
        acc = sum(r['f1']*25 for r in angles.values())
        assert abs(acc-new_expected[name]['scores']['accuracy_out_of_75']) < 1e-10
        public[name] = dict(predictions_sha256=sha(path), pooled=pooled(rows.values()), per_angle=angles, accuracy_out_of_75=acc)
    original = dict(zip_sha256=sha(ROOT/'participant.zip'), checked=[], unavailable=[], changed=[])
    assert original['zip_sha256']=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    with zipfile.ZipFile(ROOT/'participant.zip') as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            name = item.filename
            if not item.flag_bits & 0x800:
                try: name = name.encode('cp437').decode('utf-8')
                except (UnicodeError,LookupError): pass
            if Path(name).suffix.lower() not in ('.py','.sh','.json','.jsonl','.md','.txt') and Path(name).name!='Dockerfile':
                continue
            options = [ROOT/name, MIRROR/name]
            existing = [p for p in options if p.is_file()]
            if not existing:
                original['unavailable'].append(name)
                continue
            expected = hashlib.sha256(z.read(item)).hexdigest()
            for path in existing:
                row = dict(path=str(path), sha256=sha(path), original_sha256=expected)
                original['checked'].append(row)
                if row['sha256'] != expected:
                    original['changed'].append(row)
    out = dict(scope='Local read-only audit; no server access, training or inference',
        scorer_dependencies='Python standard library only; no prior scoring imports',
        contract_sha256=sha(OLD/'analysis/five_window_contract.json'),
        labels_independently_visually_verified=False,
        ignore_policy='Unmatched predictions near ignored GT are neutral: existing local assumption, not hidden scorer confirmation',
        external=reports, public=public, original_package=original)
    out['spatial_cases_official_with_ours'] = spatial_cases
    dst=EXP/'analysis/independent_recount.json'
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(external={n:{k:r['pooled'] for k,r in v['thresholds'].items()} for n,v in reports.items()},
        public=public, original={k:len(v) if isinstance(v,list) else v for k,v in original.items()}),ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()

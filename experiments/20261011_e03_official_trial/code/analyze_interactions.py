"""Read-only source/output audit and in-memory event selection diagnostics.

No detector inference, deployed candidate, fitting, or parameter search. All
methods use the already fixed R/12 peaks and frozen public development scorer.
GT is read only by the scorer and the post-hoc failure classification.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    root, mirror = args.data_root, args.code_root
    exp = root/'experiments/20261011_e03_official_trial'
    run = exp/'runs/r_fixed12'
    paths = dict(manifest=root/'participant/pingpang/public_data/manifest.json',
        gt=root/'participant/pingpang/public_data/gt_public.jsonl',
        B0=run/'B0/predictions.jsonl', R12=run/'E03_R/predictions.jsonl',
        diagnostics=run/'event_diagnostics.json', changes=run/'changes.json',
        scorer=mirror/'experiments/blurball_20260929/code/scoring/score.py')
    spec = importlib.util.spec_from_file_location('frozen_scorer', paths['scorer'])
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    manifest = read(paths['manifest'])['videos']
    gt, base, predicted = (lines(paths[k]) for k in ('gt', 'B0', 'R12'))
    diag, changes = read(paths['diagnostics']), read(paths['changes'])
    methods = {k:[] for k in ('B0', 'R12_chronological10', 'R12_no_gap',
        'R12_score_order10', 'B0_unchanged_add_R12_outside10', 'exact_dedup_union')}
    stages = {k:[] for k in ('estimable', 'threshold12', 'peaks_before_gap', 'selected')}
    loss, overlap, blocker_counts = Counter(), Counter(), Counter()
    loss_details, blocker_details = [], []
    for meta in manifest:
        vid = meta['video_id']
        g = [p for p in gt if p['video_id'] == vid]
        b = [p for p in base if p['video_id'] == vid]
        r = [p for p in predicted if p['video_id'] == vid]
        d = diag[vid]
        centers = [p for p in d['centers'] if p.get('score') is not None]
        peaks, selected = d['candidates'], d['selected']
        assert [{k:p[k] for k in ('frame_id','x','y')} for p in selected] == [
            {k:p[k] for k in ('frame_id','x','y')} for p in r]
        ranked = []
        for p in sorted(peaks, key=lambda p:(-p['score'],p['frame_id'])):
            if all(abs(p['frame_id']-q['frame_id']) >= 10 for q in ranked):
                ranked.append(p)
        additions = []
        for p in peaks:
            if all(abs(p['frame_id']-q['frame_id']) >= 10 for q in b+additions):
                additions.append(p)
        union = list({(p['frame_id'],p['x'],p['y']):p for p in b+r}.values())
        for key, preds in dict(B0=b, R12_chronological10=selected, R12_no_gap=peaks,
            R12_score_order10=ranked, B0_unchanged_add_R12_outside10=b+additions,
            exact_dedup_union=union).items():
            methods[key].append(dict(video_id=vid, angle=meta['angle'], **sc.score_events(preds,g)))
        for key, preds in dict(estimable=centers, threshold12=[p for p in centers if p['score']>=12],
            peaks_before_gap=peaks, selected=selected).items():
            stages[key].append(sc.score_events(preds,g))
        bs, rs = sc.score_events(b,g), sc.score_events(selected,g)
        bm = {p['gt_line'] for p in bs['matches']}
        rm = {p['gt_line'] for p in rs['matches']}
        overlap.update(both=len(bm&rm), base_only=len(bm-rm), R_only=len(rm-bm),
            neither=sum(p['valid'] for p in g)-len(bm|rm))
        matched_indices = {p['prediction_line']-1 for p in rs['matches']}
        ignored_indices = {p-1 for p in rs['ignored_prediction_lines']}
        item = next(p for p in changes['by_video'] if p['video_id'] == vid)
        for target in item['lost_gt']:
            possible = [p for p in centers if sc.matches(p,target)]
            raw = [p for p in possible if p['raw_score']>=12]
            strong = [p for p in possible if p['score']>=12]
            peak = [p for p in peaks if sc.matches(p,target)]
            final = [p for p in selected if sc.matches(p,target)]
            reason = ('no_estimable_center' if not possible else 'raw_below12' if not raw
                else 'R_attenuated_below12' if not strong else 'peak_not_selected' if not peak
                else 'ten_frame_gate' if not final else 'matching_conflict')
            loss[reason] += 1
            loss_details.append(dict(video_id=vid, gt=target, reason=reason,
                usable_centers=[dict(frame_id=p['frame_id'], raw_score=p['raw_score'],
                    R_score=p['score'], extra_support=p['extra_support']) for p in possible]))
            for p in d['suppressed_gap']:
                if not sc.matches(p,target):
                    continue
                earlier = [(i,q) for i,q in enumerate(selected) if 0<p['frame_id']-q['frame_id']<10]
                assert len(earlier) == 1
                i, blocker = earlier[0]
                kind = 'TP' if i in matched_indices else 'ignored' if i in ignored_indices else 'FP'
                blocker_counts[kind] += 1
                blocker_details.append(dict(video_id=vid, gt_frame=target['frame_id'],
                    blocked_frame=p['frame_id'], blocker_frame=blocker['frame_id'],
                    blocker_kind=kind, blocker_score=blocker['score'], true_candidate_score=p['score']))
    def aggregate(rows):
        return {k:sum(p[k] for p in rows) for k in ('tp','fp','fn','predictions','ignored_predictions')}
    reports = {}
    for name, rows in methods.items():
        angles = []
        for angle in sc.ANGLES:
            counts = aggregate([p for p in rows if p['angle']==angle])
            metric = sc.prf(**{k:counts[k] for k in ('tp','fp','fn')})
            angles.append(dict(angle=angle, **counts, f1=metric['f1'], accuracy_points=25*metric['f1']))
        reports[name] = dict(aggregate=aggregate(rows), per_angle=angles,
            accuracy_out_of_75=sum(p['accuracy_points'] for p in angles), per_video=rows)
    assert (reports['B0']['aggregate']['tp'],reports['B0']['aggregate']['fp']) == (61,44)
    assert (reports['R12_chronological10']['aggregate']['tp'],reports['R12_chronological10']['aggregate']['fp']) == (60,50)
    assert sum(loss.values()) == 15 and overlap['R_only'] == 14
    result = dict(status='ok', started_at=started,
        finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), pid=os.getpid(), exit_code=0,
        execution_type='in_memory_cached_development_diagnostic', methods=reports,
        stages={k:aggregate(v) for k,v in stages.items()}, lost_B0_hits=dict(loss),
        lost_hit_details=loss_details, blockers=dict(blocker_counts), blocker_details=blocker_details,
        overlap=dict(overlap), new_training_runs=0, new_GPU_inference_runs=0, server_access=False,
        deployed_candidate=False, full_inference_fps=None, total_out_of_100=None,
        warning='Already used public development data. No independent validation or algorithm adoption.',
        provenance={k:dict(path=str(p),sha256=sha(p)) for k,p in paths.items()}, script_sha256=sha(Path(__file__)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(json.dumps(dict(methods={k:dict(aggregate=v['aggregate'], accuracy_out_of_75=v['accuracy_out_of_75'])
        for k,v in reports.items()}, stages=result['stages'], loss=dict(loss), blockers=dict(blocker_counts),
        overlap=dict(overlap)),ensure_ascii=False))


if __name__ == '__main__':
    main()

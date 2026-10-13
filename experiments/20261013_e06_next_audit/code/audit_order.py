"""Fixed design diagnostics, not a participant runtime or submission module."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile


def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p): return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, value): p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
def module(name, p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m
def key(p): return p['frame_id'],p['x'],p['y']
def compact(p): return {k:p[k] for k in ('frame_id','x','y')}
def gate(candidates):
    out=[];last=-10000
    for p in candidates:
        if p['processing_frame_id']-last>=10:
            out.append(p);last=p['processing_frame_id']
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,required=True)
    ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--run-id',required=True)
    a=ap.parse_args();root=a.data_root;exp=Path(__file__).resolve().parents[1]
    if Path(a.run_id).name!=a.run_id or a.run_id in ('.','..'):raise ValueError('Bad run ID')
    run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),exit_code=None,execution_type='fixed_cached_design_diagnostic',
               training_runs=0,model_inference_runs=0,server_access=False,full_inference_fps=None)
    dump(run/'run_status.json',state)
    try:
        protocol=load(exp/'protocol.json');inputs={}
        def record(p): inputs[str(p)]=sha(p);return p
        for p in (exp/'protocol.json',Path(__file__)):record(p)
        trial=root/'experiments/20261013_e06_official_trial'
        prior_path=trial/'versions/v001/participant/pingpang/participant/e06_v001/prior.py'
        sel_path=root/'experiments/20261012_e05_official_trial/versions/v001/participant/pingpang/participant/e05_v001/selection.py'
        replay_path=root/'experiments/20261011_e03_official_trial/code/replay.py'
        scorer_path=a.code_root/'experiments/blurball_20260929/code/scoring/score.py'
        assert sha(scorer_path)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
        for t in (trial,root/'experiments/20261012_e05_official_trial'):
            lock=load(record(t/'versions/v001/source_manifest.json'))
            for rel,h in lock['version_sources'].items():assert sha(t/'versions/v001'/rel)==h,rel
        pr=module('audit_prior',record(prior_path));sel=module('audit_selector',record(sel_path))
        rp=module('audit_replay',record(replay_path));sc=module('audit_score',record(scorer_path))
        cfg=pr.Config(**load(record(trial/'versions/v001/participant/pingpang/participant/e06_v001/config.json')))
        cfg5=sel.Config(**load(record(root/'experiments/20261012_e05_official_trial/versions/v001/participant/pingpang/participant/e05_v001/config.json')))
        source=record(root/'participant/pingpang/participant/solution.py')
        manifest_path=record(root/'participant/pingpang/public_data/manifest.json')
        gt_path=record(root/'participant/pingpang/public_data/gt_public.jsonl')
        archive=record(root/'participant.zip')
        assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
        with zipfile.ZipFile(archive) as z:
            for p in (source,manifest_path,gt_path):assert p.read_bytes()==z.read(p.relative_to(root).as_posix())
        hist=root/'experiments/20261008_detector_foundation'
        receipt=load(record(hist/'analysis/result_receipt_full_v2.json'))['files']
        def verified(p):
            assert sha(p)==receipt[p.relative_to(root).as_posix()]['sha256'];return record(p)
        expected=rows(verified(hist/'runs/full_v2/official_native_public/predictions.jsonl'))
        previous_post=rows(record(trial/'runs/fixed_v001/E06_v001/predictions.jsonl'))
        previous_e05=rows(record(root/'experiments/20261012_e05_official_trial/runs/fixed_v001/E05_v001/predictions.jsonl'))
        manifest=load(manifest_path)['videos'];gt=rows(gt_path)
        diag=hist/'runs/full_v2/official_with_ours_public/diagnostics'
        cache_cfg=load(verified(diag/'effective_config.json'))
        p6=load(record(trial/'protocol.json'))
        assert cache_cfg['actual_ball']['sha256']==p6['weights']['ball']['sha256']
        assert cache_cfg['config']['table']['sha256']==p6['weights']['table']['sha256']
        outputs={name:[] for name in protocol['arms']};detail=[];scored={name:[] for name in outputs}
        for m in manifest:
            vid=m['video_id'];track=rows(verified(diag/f'{vid}_track.jsonl'))
            obs=load(verified(diag/f'{vid}_events.json'))['diagnostics']['table']['observations']
            assert [p['frame_id'] for p in track]==list(range(m['n_frames'])) and not track[-1]['visible']
            ns=rp.native_emit(source.read_text(encoding='utf8'))
            base=rp.native_replay(track,m['n_frames'],ns)
            assert base==[compact(p) for p in expected if p['video_id']==vid]
            traj=[(p['frame_id']+1,p['x'],p['y'],p['confidence']) for p in track[:-1]
                  if p['visible'] and p['confidence']>=ns['CONF_TH']]
            cand=sel.candidates_from_traj(traj)
            assert [compact(p) for p in gate(cand)]==base
            ns_all=rp.native_emit(source.read_text(encoding='utf8'));ns_all['MIN_GAP']=1
            assert [compact(p) for p in cand]==rp.native_replay(track,m['n_frames'],ns_all)
            prior=pr.build_prior(obs,m['width'],m['height'],m['fps'],m['n_frames'],cfg)
            post,_=pr.select(base,prior,cfg)
            assert post==[compact(p) for p in previous_post if p['video_id']==vid]
            surviving,cdiag=pr.select(cand,prior,cfg)
            pre=[compact(p) for p in gate(surviving)]
            anchors=[p for p in cand if key(p) in {key(q) for q in post}]
            additions=[]
            for p in surviving:
                if key(p) in {key(q) for q in anchors}:continue
                if all(abs(p['processing_frame_id']-q['processing_frame_id'])>=10 for q in anchors+additions):
                    additions.append(p)
            anchor_fill=[compact(p) for p in sorted(anchors+additions,key=key)]
            e05,_=sel.select(traj,base,cfg5)
            assert e05==[compact(p) for p in previous_e05 if p['video_id']==vid]
            combo,_=pr.select(e05,prior,cfg)
            arms=dict(B0=base,E06_post=post,E06_pre_greedy=pre,E06_anchor_fill=anchor_fill,E05=e05,E05_then_E06=combo)
            g=[dict(p,_line=i+1) for i,p in enumerate(gt) if p['video_id']==vid]
            reports={n:sc.score_events(ps,g) for n,ps in arms.items()}
            for n,ps in arms.items():
                outputs[n].extend(dict(video_id=vid,**p) for p in ps)
                scored[n].append(dict(video_id=vid,angle=m['angle'],**reports[n]))
            post_gt={p['gt_line'] for p in reports['E06_post']['matches']}
            differences={}
            for n,ps in arms.items():
                match={p['gt_line'] for p in reports[n]['matches']}
                differences[n]=dict(added_vs_post=[p for p in ps if key(p) not in {key(q) for q in post}],
                    removed_vs_post=[p for p in post if key(p) not in {key(q) for q in ps}],
                    gained_gt=sorted(match-post_gt),lost_gt=sorted(post_gt-match))
            recoverable=[]
            base_gt={p['gt_line'] for p in reports['B0']['matches']}
            for p in cand:
                matched=[q['_line'] for q in g if q['valid'] and q['_line'] not in base_gt and sc.matches(p,q)]
                if matched:
                    blockers=[q for q in base if 0<p['frame_id']-q['frame_id']<10]
                    recoverable.append(dict(candidate=p,gt_lines=matched,blockers=blockers,
                        spatial=next(q for q in cdiag['decisions'] if key(q['event'])==key(p)),
                        blocker_spatial=pr.select(blockers,prior,cfg)[1]['decisions'],
                        selected_by={n:any(key(q)==key(p) for q in ps) for n,ps in arms.items()}))
            detail.append(dict(video_id=vid,prior=prior,all_candidates=cand,spatial_decisions=cdiag['decisions'],
                               differences=differences,recoverable=recoverable,reports=reports))
        summaries={}
        for n,reports in scored.items():
            counts={k:sum(r[k] for r in reports) for k in ('tp','fp','fn','predictions','ignored_predictions')}
            angle=[]
            for v in sc.ANGLES:
                c={k:sum(r[k] for r in reports if r['angle']==v) for k in ('tp','fp','fn')}
                angle.append(dict(angle=v,**sc.prf(**c)))
            summaries[n]=dict(**counts,accuracy_out_of_75=sum(25*p['f1'] for p in angle),per_angle=angle,
                 gained_gt_vs_post=sum(len(v['differences'][n]['gained_gt']) for v in detail),
                 lost_gt_vs_post=sum(len(v['differences'][n]['lost_gt']) for v in detail))
        assert (summaries['B0']['tp'],summaries['B0']['fp'])==(61,44)
        assert (summaries['E06_post']['tp'],summaries['E06_post']['fp'])==(61,34)
        assert (summaries['E05']['tp'],summaries['E05']['fp'])==(62,55)
        # Counterexample: removing a rejected occupant can let an earlier FP
        # occupy the next true event's slot. No real clip or GT used here.
        synthetic=[dict(frame_id=f,processing_frame_id=f+1,x=0.,y=0.) for f in (0,6,12)]
        assert [p['frame_id'] for p in gate(synthetic)]==[0,12]
        assert [p['frame_id'] for p in gate(synthetic[1:])]==[6]
        for n,preds in outputs.items():
            folder=run/n;folder.mkdir()
            (folder/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in preds),encoding='utf8')
        dump(run/'details.json',detail)
        dump(run/'comparison.json',dict(scope=protocol['scope'],arms=summaries,independent_validation=False,
            parameter_search=False,total_score=None,full_inference_fps=None,
            synthetic_cascade=dict(original=[0,12],remove_0_then_regate=[6],truth_hypothesis=[12]),
            recoverable=[dict(video_id=v['video_id'],**p) for v in detail for p in v['recoverable']]))
        dump(run/'input_identity.json',inputs)
        state.update(status='ok',finished_at=now(),exit_code=0,videos=len(manifest),
                     original_B0_exact=True,E06_post_exact=True,E05_exact=True)
        print(json.dumps(summaries,ensure_ascii=False))
    except Exception as e:
        state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}');raise
    finally:
        dump(run/'run_status.json',state)
        (run/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='utf8')


if __name__=='__main__':main()

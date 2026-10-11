"""Frozen official cache replay; precision only, never full inference speed.

Imports the inner participant event generator. Labels are read only by the
unchanged scorer and post-hoc diagnostics, not by the prediction generator.
"""
import argparse
import ast
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo
import zipfile


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def native_emit(source):
    tree=ast.parse(source)
    constants=[n for n in tree.body if isinstance(n,ast.Assign)]
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Solution')
    emit=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_emit')
    ns={'Landing':SimpleNamespace}
    exec(compile(ast.fix_missing_locations(ast.Module(body=constants+[emit],type_ignores=[])),
                 '<unchanged official _emit>','exec'),ns)
    return ns


def native_replay(track,n_frames,ns):
    obj=SimpleNamespace(traj=[],last_emit=-10000)
    out=[]
    for f in range(n_frames):
        p=track[f-1] if f else None
        if p and p['visible'] and p['confidence']>=ns['CONF_TH']:
            obj.traj.append((f,p['x'],p['y'],p['confidence']))
        out.extend(vars(e) for e in ns['_emit'](obj,need_future=2))
    out.extend(vars(e) for e in ns['_emit'](obj,need_future=1))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,required=True)
    ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--run-id',required=True)
    ap.add_argument('--config',type=Path)
    args=ap.parse_args()
    root=args.data_root.resolve();code=args.code_root.resolve();exp=Path(__file__).resolve().parents[1]
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):
        raise ValueError('Run ID must be one safe directory component')
    run=exp/'runs'/args.run_id
    run.mkdir(parents=True,exist_ok=False)
    started=now();start=time.perf_counter()
    status=dict(status='running',started_at=started,pid=os.getpid(),exit_code=None,
        execution_type='cached_event_replay',new_training_runs=0,new_GPU_inference_runs=0,server_access=False)
    dump(run/'run_status.json',status)
    try:
        hist=root/'experiments/20261008_detector_foundation'
        receipt_path=hist/'analysis/result_receipt_full_v2.json';receipt=read(receipt_path)['files']
        provenance={str(receipt_path):sha(receipt_path)}
        def verified(rel):
            p=root/rel
            assert sha(p)==receipt[rel]['sha256'],(rel,'historical receipt mismatch')
            provenance[rel]=sha(p);return p
        archive=root/'participant.zip'
        assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
        provenance['participant.zip']=sha(archive)
        with zipfile.ZipFile(archive) as z:
            for rel in ('participant/pingpang/participant/solution.py','participant/pingpang/participant/ball_detector.py',
                        'participant/pingpang/core/runner.py','participant/pingpang/public_data/manifest.json',
                        'participant/pingpang/public_data/gt_public.jsonl'):
                p=root/rel if (root/rel).is_file() else code/rel
                assert p.read_bytes()==z.read(rel),(rel,'original changed')
                # Solution imports the code-root version, which must also be original.
                if (code/rel).is_file():assert (code/rel).read_bytes()==z.read(rel)
                provenance[rel]=sha(p)
        source=(code/'participant/pingpang/participant/solution.py').read_text(encoding='utf8')
        ns=native_emit(source)
        sys.path.insert(0,str(code/'participant/pingpang'))
        from participant.e03_events import EventConfig,generate_events
        from core.types import VideoMeta
        cfg_path=args.config or code/'participant/pingpang/participant/configs/e03_s.json'
        cfg=EventConfig(**read(cfg_path))
        arm='E03_'+cfg.variant
        scorer_path=code/'experiments/blurball_20260929/code/scoring/score.py'
        spec=importlib.util.spec_from_file_location('frozen_public_scorer',scorer_path)
        scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        v_spec=importlib.util.spec_from_file_location('official_output_validator',code/'participant/pingpang/validate.py')
        validator=importlib.util.module_from_spec(v_spec);v_spec.loader.exec_module(validator)
        for p in (cfg_path,scorer_path,code/'participant/pingpang/participant/e03_events.py',
                  code/'participant/pingpang/participant/solution_e03.py',Path(__file__)):
            provenance[str(p)]=sha(p)
        if cfg.variant=='R':
            p=code/'participant/pingpang/participant/solution_e03_r.py';provenance[str(p)]=sha(p)
        manifest_path=root/'participant/pingpang/public_data/manifest.json'
        gt_path=root/'participant/pingpang/public_data/gt_public.jsonl'
        manifest=read(manifest_path)['videos']
        gt=lines(gt_path)
        expected=lines(verified('experiments/20261008_detector_foundation/runs/full_v2/official_native_public/predictions.jsonl'))
        observations={};baseline=[];candidate=[];diagnostics={}
        for m in manifest:
            vid=m['video_id'];assert (m['fps'],m['width'],m['height'])==(25,1920,1080)
            track=lines(verified(f'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl'))
            assert [p['frame_id'] for p in track]==list(range(m['n_frames']))
            assert not track[-1]['visible'],'Cache must mark official unobserved final frame'
            rows=[dict(p,timestamp_sec=p['frame_id']/m['fps']) for p in track]
            observations[vid]=rows
            base=native_replay(track,m['n_frames'],ns)
            assert base==[{k:p[k] for k in ('frame_id','x','y')} for p in expected if p['video_id']==vid],vid
            selected,diag=generate_events(rows,cfg)
            diagnostics[vid]=diag
            baseline.extend(dict(video_id=vid,**p) for p in base)
            candidate.extend(dict(video_id=vid,frame_id=p['frame_id'],x=p['x'],y=p['y']) for p in selected)
        dump(run/'effective_config.json',dict(config=cfg.to_dict(),inputs=provenance,base_native_replay_exact_videos=len(manifest),
            timestamp_source='original observed frame_id / manifest 25fps; framework PTS is None',
            detector_inference_reexecuted=False,full_inference_fps=None,total_score=None))
        reports={}
        for name,preds in [('B0',baseline),(arm,candidate)]:
            folder=run/name;folder.mkdir()
            pred_path=folder/'predictions.jsonl'
            pred_path.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in preds),encoding='utf8')
            validation=validator.validate_predictions(pred_path,[VideoMeta.from_entry(m) for m in manifest])
            assert validation['n_errors']==0,(name,validation)
            arm_status=dict(status='ok',execution_type='cached_event_replay',actual_detector_inference=False,
                performance={},timing={},validation=validation,
                videos=[dict(video_id=m['video_id'],status='ok',frames=m['n_frames'],
                    predictions=sum(p['video_id']==m['video_id'] for p in preds)) for m in manifest],
                totals=dict(predictions=len(preds)))
            dump(folder/'run_status.json',arm_status)
            result=scorer.evaluate(manifest_path,gt_path,pred_path,folder/'run_status.json')
            assert result['scores']['total_out_of_100'] is None
            assert result['scores']['performance_out_of_25'] is None
            dump(folder/'public_score.json',result)
            reports[name]=result
        assert tuple(reports['B0']['aggregate_event_metrics'][k] for k in ('tp','fp','fn','ignored_predictions'))==(61,44,31,5)
        diff=[]
        for m in manifest:
            vid=m['video_id']
            rows={n:next(r for r in result['per_video'] if r['video_id']==vid) for n,result in reports.items()}
            matched={n:{x['gt_line'] for x in r['matches']} for n,r in rows.items()}
            gained=sorted(matched[arm]-matched['B0']);lost=sorted(matched['B0']-matched[arm])
            diff.append(dict(video_id=vid,angle=m['angle'],gained_gt=[gt[i-1] for i in gained],lost_gt=[gt[i-1] for i in lost],
                base={k:rows['B0'][k] for k in ('tp','fp','fn')},candidate={k:rows[arm][k] for k in ('tp','fp','fn')},
                candidate_count=len(diagnostics[vid]['candidates']),
                suppressed_gap=len(diagnostics[vid]['suppressed_gap']),
                peak_context_incomplete_selected=diagnostics[vid]['incomplete_context_selected']))
        false_rows=[]
        for r in reports[arm]['per_video']:
            vid=r['video_id'];selected={p['frame_id']:p for p in diagnostics[vid]['selected']}
            for lineno in r['fp_prediction_lines']:
                p=candidate[lineno-1];detail=selected[p['frame_id']]
                previous=[b for b in baseline if b['video_id']==vid and scorer.matches(p,b)]
                false_rows.append(dict(prediction=p,score=detail['score'],details=detail,
                    also_near_B0_prediction=bool(previous),physical_error_class='UNKNOWN: visual review pending'))
        dump(run/'event_diagnostics.json',diagnostics)
        dump(run/'changes.json',dict(by_video=diff,candidate_false_predictions=false_rows,
            gained_gt=sum(len(r['gained_gt']) for r in diff),lost_gt=sum(len(r['lost_gt']) for r in diff)))
        comparison=dict(scope='complete public15 frozen cache event replay, development data',
            reports={n:dict(aggregate=r['aggregate_event_metrics'],per_angle=r['per_angle'],
                           accuracy_out_of_75=r['scores']['accuracy_out_of_75'],
                           full_inference_fps=None,total_out_of_100=None) for n,r in reports.items()},
            accuracy_delta=reports[arm]['scores']['accuracy_out_of_75']-reports['B0']['scores']['accuracy_out_of_75'],
            gained_gt=sum(len(r['gained_gt']) for r in diff),lost_gt=sum(len(r['lost_gt']) for r in diff),
            parameter_search=False,new_training_runs=0,new_GPU_inference_runs=0,server_access=False)
        dump(run/'comparison.json',comparison)
        status.update(status='ok',finished_at=now(),exit_code=0,cache_replay_wall_sec=time.perf_counter()-start,
                      full_inference_fps=None,total_out_of_100=None,complete_videos=len(manifest))
        dump(run/'run_status.json',status)
        print(json.dumps(comparison,ensure_ascii=False,indent=2))
    except Exception as e:
        status.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}')
        dump(run/'run_status.json',status)
        raise


if __name__=='__main__':main()

"""Four fixed actual entry lifecycles with identical recorded detections."""
import argparse
from dataclasses import replace
from datetime import datetime,timezone,timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.now(timezone(timedelta(hours=8))).isoformat()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def eventkey(p):return p['frame_id'],p['x'],p['y']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    if Path(a.run_id).name!=a.run_id or a.run_id in ('.','..'):raise ValueError('Unsafe run id')
    run=EXP/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),exit_code=None,execution_type='recorded_lifecycle_comparison',
                training_runs=0,model_forwards=0,server_access=False,prepare_tested=False,full_inference_fps=None)
    dump(run/'run_status.json',status);log=[]
    try:
        v=EXP/'versions/v001';task=v/'participant/pingpang';lock=load(v/'source_manifest.json')
        assert sha(EXP/'protocol.json')==lock['protocol_sha256']
        for rel,h in lock['sources'].items():assert sha(v/rel)==h,rel
        for rel,h in lock['auxiliary'].items():assert sha(EXP/rel)==h,rel
        protocol=load(EXP/'protocol.json')
        sys.path.insert(0,str(task))
        stub=types.ModuleType('participant.ball_detector')
        def forbidden(*args,**kwargs):raise AssertionError('No real detector in replay')
        stub.BallDetector=forbidden;sys.modules['participant.ball_detector']=stub
        from participant.solution import Solution as B0
        from participant.e03_e06_v001.solution import Solution as Combo
        from participant.e03_e06_v001.supplement import supplement
        from participant.e03_events import generate_events
        from core.types import VideoMeta
        from validate import validate_predictions
        hist=ROOT/'experiments/20261008_detector_foundation'
        receipt_path=hist/'analysis/result_receipt_full_v2.json';receipt=load(receipt_path)['files'];inputs={}
        def verified(rel):
            p=ROOT/rel;assert sha(p)==receipt[rel]['sha256'],rel
            inputs[rel]=sha(p);return p
        diagbase='experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics'
        cfg=load(verified(diagbase+'/effective_config.json'))
        assert cfg['actual_ball']['sha256']=='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
        assert cfg['config']['table']['sha256']=='484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f'
        assert cfg['config']['table_sample_frames']==[0,12,24]
        native=rows(verified('experiments/20261008_detector_foundation/runs/full_v2/official_native_public/predictions.jsonl'))
        e03old=ROOT/'experiments/20261011_e03_official_trial'
        diag3path=e03old/'runs/r_fixed12/event_diagnostics.json';diag3=load(diag3path)
        expected3=load(e03old/'analysis/interactions_v1.json')['provenance']['diagnostics']['sha256']
        assert sha(diag3path)==expected3
        priorrun=ROOT/'experiments/20261013_e06_official_trial/runs/fixed_v001'
        expected6=rows(priorrun/'E06_v001/predictions.jsonl')
        manifest_path=task/'public_data/manifest.json';gtpath=task/'public_data/gt_public.jsonl'
        manifest=load(manifest_path)['videos']
        assert sha(manifest_path)=='2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4'
        assert sha(gtpath)=='f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98'
        scorer=a.code_root/'experiments/blurball_20260929/code/scoring/score.py'
        assert sha(scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
        spec=importlib.util.spec_from_file_location('scorer',scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
        outputs={k:[] for k in protocol['arms']};diagnostics={};checks=[]
        class Frame:
            def copy(self):return self
        for m in manifest:
            vid=m['video_id'];meta=VideoMeta.from_entry(m)
            track=rows(verified(diagbase+f'/{vid}_track.jsonl'))
            tab=load(verified(diagbase+f'/{vid}_events.json'))['diagnostics']['table']
            assert [p['frame_id'] for p in track]==list(range(meta.n_frames)) and not track[-1]['visible']
            class Detector:
                def reset(self):self.calls=0
                def detect(self,img,w,h):
                    f=self.calls;self.calls+=1
                    if f==0:return None
                    p=track[f-1]
                    return dict(x=p['x'],y=p['y'],conf=p['confidence']) if p['visible'] else None
            class Locator:
                def __init__(self):self.calls=0
                def locate(self,frames):
                    assert len(frames)==3;self.calls+=1;return None,tab
            for arm in protocol['arms']:
                s=B0() if arm=='B0' else Combo();s.det=Detector()
                if arm!='B0':
                    s.use_e03=arm!='E06_v001';s.use_e06=arm!='B0_R12_supplement'
                    if not s.use_e06:s.config=replace(s.config,enabled=False)
                    s.locator=Locator()
                s.reset(meta);out=[]
                for f in range(meta.n_frames):
                    out.extend(p.to_dict() for p in s.process_frame(Frame(),dict(frame_id=f,width=meta.width,height=meta.height,pts=None)))
                out.extend(p.to_dict() for p in s.finish_video(meta))
                assert s.det.calls==meta.n_frames
                if arm!='B0':
                    assert s.finish_video(meta)==[]
                    assert s.locator.calls==int(s.use_e06)
                    assert s.event_diagnostics['e03']['candidates']==diag3[vid]['candidates']
                    diagnostics.setdefault(vid,{})[arm]=s.event_diagnostics
                outputs[arm].extend(dict(video_id=vid,**p) for p in out)
                if arm=='B0':assert out==[{k:p[k] for k in ('frame_id','x','y')} for p in native if p['video_id']==vid]
                if arm=='E06_v001':assert out==[{k:p[k] for k in ('frame_id','x','y')} for p in expected6 if p['video_id']==vid]
                checks.append(dict(video_id=vid,arm=arm,frames=meta.n_frames,recorded_detector_calls=s.det.calls))
            # Both candidate entry and independent historic rule must agree.
            b=[{k:p[k] for k in ('frame_id','x','y')} for p in outputs['B0'] if p['video_id']==vid]
            original_add=[]
            for p in diag3[vid]['candidates']:
                if all(abs(p['frame_id']-q['frame_id'])>=10 for q in b+original_add):original_add.append(p)
            expected=sorted(b+[{k:p[k] for k in ('frame_id','x','y')} for p in original_add],key=lambda p:p['frame_id'])
            actual=[{k:p[k] for k in ('frame_id','x','y')} for p in outputs['B0_R12_supplement'] if p['video_id']==vid]
            assert actual==expected
            assert all(p in actual for p in b)
            log.append(f'{vid}: '+', '.join(f'{k}={sum(p["video_id"]==vid for p in v)}' for k,v in outputs.items()))
        # Only now read labels for evaluation; no GT reaches any candidate.
        reports={}
        for arm,pred in outputs.items():
            folder=run/arm;folder.mkdir()
            ppath=folder/'predictions.jsonl';ppath.write_text(''.join(json.dumps(p)+'\n' for p in pred),encoding='utf-8',newline='\n')
            val=validate_predictions(ppath,[VideoMeta.from_entry(m) for m in manifest]);assert val['n_errors']==0
            dump(folder/'run_status.json',dict(status='ok',execution_type=status['execution_type'],validation=val,
                performance={},timing={},videos=[dict(video_id=m['video_id'],status='ok',frames=m['n_frames']) for m in manifest]))
            reports[arm]=sc.evaluate(manifest_path,gtpath,ppath,folder/'run_status.json')
            assert reports[arm]['scores']['total_out_of_100'] is None
            dump(folder/'public_score.json',reports[arm])
        for arm,expected in [('B0',(61,44,31)),('B0_R12_supplement',(67,53,25)),('E06_v001',(61,34,31))]:
            assert tuple(reports[arm]['aggregate_event_metrics'][k] for k in ('tp','fp','fn'))==expected
        changes=[];combo='B0_R12_supplement_E06_v001'
        for m in manifest:
            vid=m['video_id'];by={k:next(r for r in rep['per_video'] if r['video_id']==vid) for k,rep in reports.items()}
            matched={k:{r['gt_line'] for r in rep['matches']} for k,rep in by.items()}
            adds=diagnostics[vid][combo]['additions'];before=by['B0_R12_supplement']
            matched_lines={r['prediction_line'] for r in before['matches']};ignore=set(before['ignored_prediction_lines'])
            before_events=outputs['B0_R12_supplement'];after_keys={eventkey(p) for p in outputs[combo] if p['video_id']==vid}
            addition_rows=[]
            for p in adds:
                line=next(i for i,q in enumerate(before_events,1) if q['video_id']==vid and eventkey(q)==eventkey(p))
                addition_rows.append(dict(**p,before_filter_kind='TP' if line in matched_lines else 'ignored' if line in ignore else 'FP',
                                          retained=eventkey(p) in after_keys))
            changes.append(dict(video_id=vid,angle=m['angle'],new_gt_vs_E06=sorted(matched[combo]-matched['E06_v001']),
                 lost_gt_vs_E06=sorted(matched['E06_v001']-matched[combo]),added_points=addition_rows))
        comparison=dict(qualification=protocol['qualification'],reports={k:dict(aggregate=r['aggregate_event_metrics'],
            per_angle=r['per_angle'],accuracy_out_of_75=r['scores']['accuracy_out_of_75']) for k,r in reports.items()},
            delta_combo_vs_B0=reports[combo]['scores']['accuracy_out_of_75']-reports['B0']['scores']['accuracy_out_of_75'],
            delta_combo_vs_E06=reports[combo]['scores']['accuracy_out_of_75']-reports['E06_v001']['scores']['accuracy_out_of_75'],
            full_inference_fps=None,total_out_of_100=None,parameter_search=False,independent_validation=False)
        dump(run/'comparison.json',comparison);dump(run/'changes.json',changes);dump(run/'event_diagnostics.json',diagnostics)
        inputs.update({str(p.relative_to(ROOT)):sha(p) for p in (diag3path,priorrun/'E06_v001/predictions.jsonl',manifest_path,gtpath)})
        dump(run/'effective_config.json',dict(protocol_sha256=sha(EXP/'protocol.json'),source_manifest_sha256=sha(v/'source_manifest.json'),
            verified_inputs=inputs,receipt_sha256=sha(receipt_path),scorer_sha256=sha(scorer),lifecycle_checks=checks,
            negative_prefill_replayed=False,final_frame_unobserved=True,full_inference_prepare_tested=False))
        status.update(status='ok',finished_at=now(),exit_code=0,videos=15,frames_per_arm=2109,actual_entry_lifecycles=60,
                      baseline_exact=True,historical_R_peaks_exact=True,historical_E06_exact=True)
        log.append(json.dumps(comparison,ensure_ascii=False));print(json.dumps(comparison,ensure_ascii=False))
    except Exception as e:
        status.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}')
        log.append(status['error']);raise
    finally:
        dump(run/'run_status.json',status)
        (run/'run.log').write_text('\n'.join(log)+'\n',encoding='utf-8',newline='\n')
        (run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='utf-8',newline='\n')

if __name__=='__main__':main()

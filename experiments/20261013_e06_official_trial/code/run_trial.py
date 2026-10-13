"""Replay actual B0/E06 lifecycle with frozen recorded ball/table observations."""
import argparse
from collections import Counter
from dataclasses import asdict,replace
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from zoneinfo import ZoneInfo


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,required=True)
    ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--run-id',required=True)
    a=ap.parse_args();exp=Path(__file__).resolve().parents[1];v=exp/'versions/v001'
    if Path(a.run_id).name!=a.run_id or a.run_id in ('.','..'):raise ValueError('Unsafe run ID')
    run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),exit_code=None,prepare_tested=False,
                detector_inference_runs=0,table_inference_runs=0,training_runs=0,server_access=False,
                execution_type='recorded_ball_and_table_lifecycle_replay',full_inference_fps=None)
    dump(run/'run_status.json',status);log=[]
    try:
        lock=load(v/'source_manifest.json');protocol=load(exp/'protocol.json')
        assert sha(exp/'protocol.json')==lock['protocol_sha256']
        for rel,h in lock['version_sources'].items():assert sha(v/rel)==h,rel
        assert sha(Path(__file__))==lock['auxiliary_sources']['code/run_trial.py']
        task=v/'participant/pingpang';sys.path.insert(0,str(task))
        stub=types.ModuleType('participant.ball_detector')
        def unavailable(*a,**k):raise AssertionError('Actual detector unavailable in replay')
        stub.BallDetector=unavailable;sys.modules['participant.ball_detector']=stub
        from participant.solution import Solution as B0
        from participant.e06_v001.solution import Solution as E06
        from core.types import VideoMeta
        from validate import validate_predictions
        scorer=a.code_root/'experiments/blurball_20260929/code/scoring/score.py'
        assert sha(scorer)==protocol['data']['scorer_sha256']
        spec=importlib.util.spec_from_file_location('score',scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
        mpath=task/'public_data/manifest.json';gtpath=task/'public_data/gt_public.jsonl'
        manifest=load(mpath)['videos'];old=a.data_root/'experiments/20261008_detector_foundation'
        receipt_path=old/'analysis/result_receipt_full_v2.json';receipt=load(receipt_path)['files'];inputs={}
        def verified(p):
            h=sha(p);assert h==receipt[p.relative_to(a.data_root).as_posix()]['sha256']
            inputs[str(p)]=h;return p
        expected=rows(verified(old/'runs/full_v2/official_native_public/predictions.jsonl'))
        diag=old/'runs/full_v2/official_with_ours_public/diagnostics'
        cache_cfg=load(verified(diag/'effective_config.json'))
        assert cache_cfg['actual_ball']['sha256']==protocol['weights']['ball']['sha256']
        assert cache_cfg['config']['table']['sha256']==protocol['weights']['table']['sha256']
        assert cache_cfg['config']['table_sample_frames']==protocol['table_sample_frames']
        outputs={k:[] for k in protocol['arms']};diagnostics={};calls=0
        class Frame:
            # Only .copy() is used by E06; actual table images are NOT replayed.
            # The locator stub returns verified independent table observations.
            def copy(self):return self
        for m in manifest:
            vid=m['video_id'];meta=VideoMeta.from_entry(m)
            track=rows(verified(diag/f'{vid}_track.jsonl'))
            table=load(verified(diag/f'{vid}_events.json'))['diagnostics']['table']
            assert [p['frame_id'] for p in track]==list(range(meta.n_frames)) and not track[-1]['visible']
            for arm in protocol['arms']:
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
                        assert len(frames)==3;self.calls+=1
                        return None,table
                s=B0() if arm=='B0' else E06();s.det=Detector()
                if arm!='B0':
                    assert asdict(s.config)==protocol['config']
                    if arm=='E06_disabled':s.config=replace(s.config,enabled=False)
                    s.locator=Locator()
                s.reset(meta);events=[]
                for f in range(meta.n_frames):
                    out=s.process_frame(Frame(),dict(frame_id=f,width=meta.width,height=meta.height,pts=None))
                    if arm!='B0':assert out==[]
                    events.extend(p.to_dict() for p in out)
                events.extend(p.to_dict() for p in s.finish_video(meta))
                assert s.det.calls==meta.n_frames;calls+=s.det.calls
                if arm in ('B0','E06_disabled'):
                    assert events==[{k:p[k] for k in ('frame_id','x','y')} for p in expected if p['video_id']==vid]
                if arm!='B0':
                    assert s.finish_video(meta)==[]
                    assert s.locator.calls==int(arm=='E06_v001')
                    if arm=='E06_v001':diagnostics[vid]=s.event_diagnostics
                outputs[arm].extend(dict(video_id=vid,**p) for p in events)
            base=[p for p in outputs['B0'] if p['video_id']==vid]
            cand=[p for p in outputs['E06_v001'] if p['video_id']==vid]
            assert all(p in base for p in cand)
            log.append(f'{vid}: B0={len(base)}, E06={len(cand)}, disabled exact')
        reports={}
        for arm,preds in outputs.items():
            folder=run/arm;folder.mkdir();predpath=folder/'predictions.jsonl'
            predpath.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in preds),encoding='utf8')
            validation=validate_predictions(predpath,[VideoMeta.from_entry(m) for m in manifest]);assert validation['n_errors']==0
            dump(folder/'run_status.json',dict(status='ok',execution_type=status['execution_type'],
                 prepare_tested=False,performance={},timing={},validation=validation,
                 videos=[dict(video_id=m['video_id'],status='ok',frames=m['n_frames']) for m in manifest]))
            reports[arm]=sc.evaluate(mpath,gtpath,predpath,folder/'run_status.json')
            assert reports[arm]['scores']['total_out_of_100'] is None
            dump(folder/'public_score.json',reports[arm])
        assert outputs['B0']==outputs['E06_disabled']
        assert tuple(reports['B0']['aggregate_event_metrics'][k] for k in ('tp','fp','fn'))==(61,44,31)
        changes=[];gt=rows(gtpath)
        for m in manifest:
            vid=m['video_id'];before=next(p for p in reports['B0']['per_video'] if p['video_id']==vid)
            after=next(p for p in reports['E06_v001']['per_video'] if p['video_id']==vid)
            bm={p['gt_line'] for p in before['matches']};cm={p['gt_line'] for p in after['matches']}
            changes.append(dict(video_id=vid,angle=m['angle'],lost_gt=[gt[i-1] for i in sorted(bm-cm)],
                gained_gt=[gt[i-1] for i in sorted(cm-bm)],
                removed=[p for p in outputs['B0'] if p['video_id']==vid and p not in outputs['E06_v001']]))
        comparison=dict(scope='reused public15 development cache',config_count=1,parameter_search=False,
            reports={k:dict(aggregate=v['aggregate_event_metrics'],per_angle=v['per_angle'],
                  accuracy_out_of_75=v['scores']['accuracy_out_of_75']) for k,v in reports.items()},
            accuracy_delta=reports['E06_v001']['scores']['accuracy_out_of_75']-reports['B0']['scores']['accuracy_out_of_75'],
            removed_outputs=len(outputs['B0'])-len(outputs['E06_v001']),
            lost_gt=sum(len(p['lost_gt']) for p in changes),gained_gt=sum(len(p['gained_gt']) for p in changes),
            fallback_reasons=dict(Counter(p['prior']['reason'] for p in diagnostics.values())),
            prepare_tested=False,full_inference_fps=None,total_out_of_100=None,independent_validation=False)
        dump(run/'comparison.json',comparison);dump(run/'changes.json',changes);dump(run/'event_diagnostics.json',diagnostics)
        dump(run/'effective_config.json',dict(protocol_sha256=sha(exp/'protocol.json'),version_manifest_sha256=sha(v/'source_manifest.json'),
             config=protocol['config'],verified_inputs=inputs,receipt_sha256=sha(receipt_path),scorer_sha256=sha(scorer),
             actual_module=str(task/'participant/e06_v001/solution.py'),observations='verified table/ball stubs; no model inference'))
        status.update(status='ok',finished_at=now(),exit_code=0,baseline_exact=True,disabled_exact=True,
                      processing_frames=sum(m['n_frames'] for m in manifest),recorded_detector_calls=calls)
        dump(run/'run_status.json',status);log.append(json.dumps(comparison,ensure_ascii=False));print(json.dumps(comparison,ensure_ascii=False))
    except Exception as e:
        status.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}')
        dump(run/'run_status.json',status);log.append(status['error']);raise
    finally:
        (run/'run.log').write_text('\n'.join(log)+'\n',encoding='utf8')
        (run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='utf8')


if __name__=='__main__':main()

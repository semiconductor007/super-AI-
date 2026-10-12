"""Actual B0/E05 lifecycle replay with recorded detector results; no inference."""
import argparse
from collections import Counter
from dataclasses import asdict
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
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def verify_version(version):
    receipt=load(version/'source_manifest.json')
    for rel,h in receipt['version_sources'].items():
        assert sha(version/rel)==h,('Frozen source changed',rel)
    return receipt


def install_stub():
    stub=types.ModuleType('participant.ball_detector')
    def unusable(*a,**k):raise AssertionError('Model prepare/inference unavailable in cache replay')
    stub.BallDetector=unusable
    sys.modules['participant.ball_detector']=stub


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,required=True)
    ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--run-id',required=True)
    args=ap.parse_args()
    exp=Path(__file__).resolve().parents[1]
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):raise ValueError('Unsafe run ID')
    run=exp/'runs'/args.run_id
    run.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),exit_code=None,execution_type='recorded_detector_lifecycle_replay',
        training_runs=0,detector_inference_runs=0,server_access=False,prepare_tested=False,full_inference_fps=None)
    dump(run/'run_status.json',status)
    log=[]
    try:
        version=exp/'versions/v001'
        source_receipt=verify_version(version)
        assert sha(Path(__file__))==source_receipt['auxiliary_sources']['code/run_trial.py']
        protocol=load(exp/'protocol.json')
        assert sha(exp/'protocol.json')==source_receipt['protocol_sha256']
        task=version/'participant/pingpang'
        sys.path.insert(0,str(task))
        install_stub()
        from participant.solution import Solution as B0
        from participant.e05_v001.solution import Solution as E05
        from core.types import VideoMeta
        from validate import validate_predictions
        scorer_path=args.code_root/'experiments/blurball_20260929/code/scoring/score.py'
        assert sha(scorer_path)==protocol['data']['scorer_sha256']
        spec=importlib.util.spec_from_file_location('scorer',scorer_path)
        sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
        manifest_path=task/'public_data/manifest.json';gt_path=task/'public_data/gt_public.jsonl'
        manifest=load(manifest_path)['videos']
        old=args.data_root/'experiments/20261008_detector_foundation'
        receipt_path=old/'analysis/result_receipt_full_v2.json'
        receipt=load(receipt_path)['files']
        expected_path=old/'runs/full_v2/official_native_public/predictions.jsonl'
        assert sha(expected_path)==receipt[expected_path.relative_to(args.data_root).as_posix()]['sha256']
        expected=rows(expected_path)
        output={'B0':[],'E05_v001':[]};diags={};inputs={}
        detector_calls=0
        for m in manifest:
            vid=m['video_id'];meta=VideoMeta.from_entry(m)
            path=old/f'runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl'
            assert sha(path)==receipt[path.relative_to(args.data_root).as_posix()]['sha256']
            inputs[str(path)]=sha(path)
            track=rows(path)
            assert [p['frame_id'] for p in track]==list(range(meta.n_frames)) and not track[-1]['visible']
            for arm,cls in [('B0',B0),('E05_v001',E05)]:
                class RecordedDetector:
                    def reset(self):self.calls=0
                    def detect(self,image,width,height):
                        f=self.calls;self.calls+=1
                        if f==0:return None # historical replay verified against actual B0 outputs
                        p=track[f-1]
                        return dict(x=p['x'],y=p['y'],conf=p['confidence']) if p['visible'] else None
                solution=cls();solution.det=RecordedDetector();solution.reset(meta)
                events=[]
                for f in range(meta.n_frames):
                    result=solution.process_frame(None,dict(frame_id=f,width=meta.width,height=meta.height,pts=None))
                    if arm=='E05_v001':assert result==[]
                    events.extend(p.to_dict() for p in result)
                events.extend(p.to_dict() for p in solution.finish_video(meta))
                assert solution.det.calls==meta.n_frames
                detector_calls+=solution.det.calls
                if arm=='B0':
                    assert events==[{k:p[k] for k in ('frame_id','x','y')} for p in expected if p['video_id']==vid]
                else:
                    assert asdict(solution.config)==protocol['config']
                    assert solution.finish_video(meta)==[]
                    diags[vid]=solution.event_diagnostics
                output[arm].extend(dict(video_id=vid,**p) for p in events)
            b={(p['frame_id'],p['x'],p['y']) for p in output['B0'] if p['video_id']==vid}
            c={(p['frame_id'],p['x'],p['y']) for p in output['E05_v001'] if p['video_id']==vid}
            assert b.issubset(c)
            log.append(f'{vid}: B0={len(b)}, E05={len(c)}, preserved={b.issubset(c)}')
        reports={}
        for arm,preds in output.items():
            folder=run/arm;folder.mkdir()
            predpath=folder/'predictions.jsonl'
            predpath.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in preds),encoding='utf8')
            validation=validate_predictions(predpath,[VideoMeta.from_entry(m) for m in manifest])
            assert validation['n_errors']==0
            arm_status=dict(status='ok',execution_type=status['execution_type'],validation=validation,
                prepare_tested=False,detector_inference_runs=0,performance={},timing={},
                videos=[dict(video_id=m['video_id'],status='ok',frames=m['n_frames']) for m in manifest],
                totals=dict(predictions=len(preds)))
            dump(folder/'run_status.json',arm_status)
            reports[arm]=sc.evaluate(manifest_path,gt_path,predpath,folder/'run_status.json')
            assert reports[arm]['scores']['total_out_of_100'] is None
            dump(folder/'public_score.json',reports[arm])
        assert tuple(reports['B0']['aggregate_event_metrics'][k] for k in ('tp','fp','fn'))==(61,44,31)
        changes=[]
        gt=rows(gt_path)
        for m in manifest:
            v=m['video_id']
            before=next(p for p in reports['B0']['per_video'] if p['video_id']==v)
            after=next(p for p in reports['E05_v001']['per_video'] if p['video_id']==v)
            bm={p['gt_line'] for p in before['matches']};cm={p['gt_line'] for p in after['matches']}
            assert after['tp']>=before['tp'] # old assignment remains feasible; identities may differ
            changes.append(dict(video_id=v,angle=m['angle'],gained_gt=[gt[i-1] for i in sorted(cm-bm)],
                lost_gt=[gt[i-1] for i in sorted(bm-cm)],
                new_outputs=[p for p in output['E05_v001'] if p['video_id']==v and p not in output['B0']]))
        reasons=Counter()
        for d in diags.values():
            for decision in d['decisions']:
                for pair in decision.get('pairs',[]):
                    r=pair['evidence'];reasons[r.get('reason',r['relation'])]+=1
        comparison=dict(scope='public15 already used development cache; actual classes, stub detector',
            config_count=1,parameter_search=False,
            reports={k:dict(aggregate=v['aggregate_event_metrics'],per_angle=v['per_angle'],
                accuracy_out_of_75=v['scores']['accuracy_out_of_75'],full_inference_fps=None) for k,v in reports.items()},
            accuracy_delta=reports['E05_v001']['scores']['accuracy_out_of_75']-reports['B0']['scores']['accuracy_out_of_75'],
            added_outputs=len(output['E05_v001'])-len(output['B0']),gained_gt=sum(len(p['gained_gt']) for p in changes),
            lost_gt=sum(len(p['lost_gt']) for p in changes),retained_all_baseline=True,
            pair_reason_counts=dict(reasons),new_training_runs=0,new_GPU_inference_runs=0,
            full_inference_fps=None,total_out_of_100=None,prepare_tested=False,independent_validation=False)
        dump(run/'comparison.json',comparison);dump(run/'changes.json',changes);dump(run/'event_diagnostics.json',diags)
        dump(run/'effective_config.json',dict(protocol_sha256=sha(exp/'protocol.json'),config=protocol['config'],
            version_manifest_sha256=sha(version/'source_manifest.json'),inputs=inputs,
            baseline_predictions_sha256=sha(expected_path),receipt_sha256=sha(receipt_path),scorer_sha256=sha(scorer_path),
            module_path=str(task/'participant/e05_v001/solution.py'),frame_alignment='inherited official processing_f to observed_f-1'))
        status.update(status='ok',finished_at=now(),exit_code=0,videos=len(manifest),
            processing_frames=sum(m['n_frames'] for m in manifest),recorded_detector_calls_across_two_arms=detector_calls,
            actual_detector_inference=False,baseline_exact=True)
        dump(run/'run_status.json',status)
        log.append(json.dumps(comparison,ensure_ascii=False))
        print(json.dumps(comparison,ensure_ascii=False))
    except Exception as e:
        status.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}')
        dump(run/'run_status.json',status);log.append(status['error']);raise
    finally:
        (run/'run.log').write_text('\n'.join(log)+'\n',encoding='utf8')
        (run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='utf8')


if __name__=='__main__':main()

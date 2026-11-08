"""Score unique public outputs and report long-video runtime after one fixed batch."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback

EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
SCORER=ROOT/'experiments/20261103_public15_baseline/code/frozen_scorer.py'
GT=ROOT/'participant/pingpang/public_data/gt_public.jsonl'
PUBLIC=['PUBLIC_BASE_A','PUBLIC_TEMPORAL_A','PUBLIC_TEMPORAL_B','PUBLIC_BASE_B']

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def hits(score):return {(v['video_id'],m['gt_line']) for v in score['per_video'] for m in v['matches']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--bundle',type=Path,default=EXP/'runs/packet_v001/bundle')
    p.add_argument('--output',type=Path,default=EXP/'runs/runtime_summary_v001')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    state=dict(completed=False,exit_code=1,scoring_runs=0,training_runs=0,protected33_used=False,
        started_utc=datetime.now(timezone.utc).isoformat())
    try:
        batch=read(args.run_root/'batch_receipt.json');plan=read(args.bundle/'data/temporal_plan.json')
        assert batch['completed'] and batch['exit_code']==0 and batch['model_runs_started']==6
        assert all(batch['parent_identity'].values())
        assert sha(SCORER)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
        assert sha(GT)=='f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98'
        spec=importlib.util.spec_from_file_location('temporal_public_fixed_scorer',SCORER)
        scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        manifest=args.bundle/plan['datasets']['public15']['manifest']
        input_paths=[SCORER,GT,manifest,args.run_root/'batch_receipt.json',args.bundle/'PAYLOAD_MANIFEST.json']
        rows={};unique={};scores={}
        for arm in PUBLIC+['LONG_BASE','LONG_TEMPORAL']:
            folder=args.run_root/arm;receipt=read(folder/'arm_receipt.json');status=read(folder/'run_status.json')
            prediction=folder/'predictions.jsonl'
            assert receipt['completed'] and receipt['predictions_sha256']==sha(prediction)
            assert receipt['run_status_sha256']==sha(folder/'run_status.json')
            input_paths += [prediction,folder/'run_status.json',folder/'arm_receipt.json']
            row=dict(timing=status['timing'],performance=status['performance'],
                process_wall_seconds=receipt['process_wall_seconds'],
                resources=receipt.get('resource_observed_peaks'),
                table_usable_events=receipt['validation']['table_usable_events'],
                table_cost=receipt['validation']['table_cost'],predictions_sha256=sha(prediction))
            if arm in PUBLIC:
                digest=sha(prediction)
                if digest not in unique:
                    state['scoring_runs']+=1
                    score=scorer.evaluate(manifest,GT,prediction,folder/'run_status.json')
                    assert score['performance']['complete_run_verified']
                    save(args.output/(arm+'_public_score.json'),score);unique[digest]=score
                score=unique[digest];scores[arm]=score
                accuracy=score['scores']['accuracy_out_of_75']
                speed=scorer.performance_points(status['performance']['infer_fps'])
                row.update(metrics=score['aggregate_event_metrics'],per_angle=score['per_angle'],
                    accuracy_out_of_75=accuracy,speed_out_of_25=speed,local_total=accuracy+speed)
            else:
                row['scope']='CPU/native-PTS long6 runtime only; full121 deployment weights, no held-out score'
            rows[arm]=row
        old,new=hits(scores['PUBLIC_BASE_A']),hits(scores['PUBLIC_TEMPORAL_A'])
        report=dict(completed=True,scope='Exposed public15 local score and measured complete runtime; long6 cost/applicability only',
            arms=rows,public_repeats_equal=batch['public_repeats_equal'],parent_identity=batch['parent_identity'],
            recovered_public_gt=sorted(new-old),lost_public_gt=sorted(old-new),
            scoring_runs=state['scoring_runs'],training_runs=0,protected33_used=False,
            input_sha256={str(q):sha(q) for q in input_paths})
        save(args.output/'report.json',report);save(EXP/'analysis/runtime_result_v001.json',report)
        state.update(completed=True,exit_code=0)
        print(json.dumps({arm:row.get('metrics',row['performance']) for arm,row in rows.items()}))
    except Exception:
        state['error']=traceback.format_exc();raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-started)
        save(args.output/'run_status.json',state);(args.output/'exit_code.txt').write_text(str(state['exit_code'])+'\n')


if __name__=='__main__':main()

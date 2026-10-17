"""Frozen local scoring of completed full runs and same-stream parent counterfactual."""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone, timedelta
from frozen_scorer import evaluate

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())


def main():
    out=EXP/'runs/full_v001';report=out/'public_scores.json'
    if report.exists():raise FileExistsError(report)
    data=ROOT/'participant/pingpang/public_data'
    for rel,h in json.loads((out/'public_input_hashes.json').read_text(encoding='utf8')).items():
        assert sha(data/rel)==h
    candidate=out/'candidate';inherited=[];changes=[];head_times=[]
    for p in sorted((candidate/'diagnostics').glob('*_events.json')):
        d=json.loads(p.read_text(encoding='utf8'));vid=p.name.removesuffix('_events.json')
        inherited.extend(dict(video_id=vid,**v) for v in d['z_gap_v001']['final_output'])
        changes.extend(dict(video_id=vid,**v) for v in d['contact_pair_v001']['changes'])
        timing=json.loads(p.with_name(vid+'_performance.json').read_text(encoding='utf8'))
        head_times.append(timing['contact_pair_postprocess_sec'])
    path=candidate/'inherited_parent_predictions.jsonl'
    if path.exists():raise FileExistsError(path)
    path.write_bytes(''.join(json.dumps(p)+'\n' for p in inherited).encode())
    scores={}
    for arm,pred,status in [('parent_full',out/'parent/predictions.jsonl',out/'parent/run_status.json'),
                            ('candidate_full',candidate/'predictions.jsonl',candidate/'run_status.json'),
                            ('candidate_same_stream_parent',path,candidate/'run_status.json')]:
        raw=evaluate(data/'manifest.json',data/'gt_public.jsonl',pred,status)
        if arm=='candidate_same_stream_parent':
            # This is an accuracy counterfactual on the candidate's detector stream.
            # It was not independently timed; retain no fabricated speed or total.
            scores[arm]=dict(accuracy_out_of_75=raw['scores']['accuracy_out_of_75'],
                  aggregate_event_metrics=raw['aggregate_event_metrics'],per_angle=raw['per_angle'],
                  inputs=raw['inputs'],full_fps=None,total_score=None)
        else:
            scores[arm]=dict(scores=raw['scores'],performance=raw['performance'],
                  aggregate_event_metrics=raw['aggregate_event_metrics'],per_angle=raw['per_angle'],inputs=raw['inputs'])
    dump(report,dict(evaluated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        runs=scores,changes=changes,new_training_runs=0,
        head_total_postprocess_sec=sum(head_times),head_postprocess_sec_by_video=head_times,
        score_scope='Public local reproduction; neither official hidden score nor new untouched generalization proof',
        classifier_and_selection_unchanged_from_confirmation=True,scorer_sha256=sha(Path(__file__).parent/'frozen_scorer.py')))
    print(json.dumps({arm:dict(score=v.get('scores'),accuracy=v.get('accuracy_out_of_75'),
                event_metrics=v['aggregate_event_metrics'],performance=v.get('performance')) for arm,v in scores.items()},ensure_ascii=False))


if __name__=='__main__':main()

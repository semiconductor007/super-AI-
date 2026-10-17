"""One frozen consistency-guard comparison on exact V002 replay outputs."""
import argparse
import json
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_p1 as h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve()
    assert out.is_relative_to(h.EXP/'runs')
    out.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat();wall=time.perf_counter()
    h.write(out/'command.json',dict(argv=sys.argv,python=sys.executable,cwd=str(Path.cwd())))
    protocol=h.read(h.EXP/'N2_frozen_protocol.json')
    guard_path=h.ROOT/'participant/pingpang/participant/impulse_guard_v001/consistency.py'
    guard=h.load('guard_candidate',guard_path)
    intake=h.EXP/'cache/p1_server_intake_20261017';archive=intake/'full_v001_results.tar.gz'
    assert h.sha(archive)=='6e80976c84e29fcd2ca82e89b4886726c67d057d012a46ca984479a71f806734'
    manifest=h.read(intake/'manifest.json')['videos'];mods,hashes=h.modules()
    gt=mods['scorer'].load_events(intake/'gt_public.jsonl',{v['video_id']:v for v in manifest},ground_truth=True)
    baseline={};candidate={};changes=[];timings={};decision_count=0
    with tarfile.open(archive) as t:
        for meta in manifest:
            vid=meta['video_id'];d=json.load(t.extractfile('runs/full_v001/V2_A/diagnostics/'+vid+'_events.json'))
            baseline[vid],_=h.replay(d,meta,mods,check=True)
            start=time.perf_counter()
            candidate[vid],decisions=guard.filter_events(baseline[vid],d,meta['fps'])
            timings[vid]=time.perf_counter()-start;decision_count+=len(decisions)
            assert all(p in baseline[vid] for p in candidate[vid])
            assert [p for p in baseline[vid] if p in candidate[vid]] == candidate[vid]
            for p in d['automatic_z']['events']:
                if p in baseline[vid]:assert p in candidate[vid]
            s=mods['scorer'].score_events(baseline[vid],gt[vid])
            for i,p in enumerate(baseline[vid],1):
                if p not in candidate[vid]:
                    changes.append(dict(video_id=vid,angle=meta['angle'],event=p,
                        classification='TP' if any(m['prediction_line']==i for m in s['matches']) else 'FP' if i in s['fp_prediction_lines'] else 'ignored'))
            h.write(out/'diagnostics'/(vid+'_decisions.json'),decisions)
    base=h.score(baseline,manifest,gt,mods['scorer']);cand=h.score(candidate,manifest,gt,mods['scorer'])
    assert [base['aggregate'][k] for k in ('tp','fp','fn')] == [78,27,14]
    lost=[]
    for b,c in zip(base['per_video'],cand['per_video']):
        bm={m['gt_line'] for m in b['matches']};cm={m['gt_line'] for m in c['matches']}
        lost.extend(dict(video_id=b['video_id'],gt_line=g) for g in sorted(bm-cm))
    passed=(not lost and cand['aggregate']['fp']<base['aggregate']['fp']
            and all(c['f1']>=b['f1'] for b,c in zip(base['per_angle'],cand['per_angle'])))
    improved_videos=[c['video_id'] for b,c in zip(base['per_video'],cand['per_video']) if c['fp']<b['fp']]
    single_scene=len(improved_videos)==1
    status='single_scene_candidate_stop_before_N3' if passed and single_scene else 'offline_candidate_passed' if passed else 'failed_acceptance_stop'
    h.write(out/'baseline_score.json',base);h.write(out/'candidate_score.json',cand)
    h.write_predictions(out/'baseline_predictions.jsonl',manifest,baseline)
    h.write_predictions(out/'candidate_predictions.jsonl',manifest,candidate)
    h.write(out/'comparison.json',dict(status=status,baseline=base['aggregate'],candidate=cand['aggregate'],
        baseline_accuracy=base['accuracy_out_of_75'],candidate_accuracy=cand['accuracy_out_of_75'],
        accuracy_delta=cand['accuracy_out_of_75']-base['accuracy_out_of_75'],
        changes=changes,lost_baseline_matched_gt=lost,improved_videos=improved_videos,
        single_scene_only=single_scene,formal_default_changed=False,parameters=protocol,
        guard_sha256=h.sha(guard_path),protocol_sha256=h.sha(h.EXP/'N2_frozen_protocol.json'),
        helper_sha256=hashes,script_sha256=h.sha(__file__),archive_sha256=h.sha(archive),
        current_development_only=True,complete_inference_fps=None,official_total_score=None))
    h.write(out/'run_status.json',dict(status='ok',candidate_acceptance=status,started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),offline_wall_seconds=time.perf_counter()-wall,
        guard_seconds_per_video=timings,decisions=decision_count,new_model_forwards=0,training=0,ssh=0,
        full_inference_fps=None,scope='offline cached output postfilter; not complete inference'))
    print(json.dumps(dict(status=status,baseline=base['aggregate'],candidate=cand['aggregate'],
        accuracy_delta=cand['accuracy_out_of_75']-base['accuracy_out_of_75'],changed_events=changes),ensure_ascii=True,indent=2))


if __name__=='__main__':main()

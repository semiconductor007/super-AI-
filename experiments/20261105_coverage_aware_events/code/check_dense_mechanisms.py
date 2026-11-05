"""One small synthetic contract check; no real data, fitting or event scoring."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
from participant.dense_context_v001.runtime import build_inputs
from participant.dense_context_v001.model import DenseContextModel
from participant.event_decision_v001.candidates import build_pool as parent_pool


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261103)
    pts=[0.,.033,.08,.14,.19,.25,.28,.34]
    video=dict(clip_id='synthetic',width=320,height=240,frame_count=len(pts),pts_seconds=pts)
    observations=[]
    for fid,t in enumerate(pts):
        native=fid-1 if fid else None
        detection=None if native is None else dict(x=20.+native,y=100.,conf=.5 if native==3 else .95)
        observations.append(dict(video_id='synthetic',input_frame=fid,input_pts_seconds=t,
            native_frame=native,native_pts_seconds=pts[native] if native is not None else None,
            width=320,height=240,center_is_padding=native is None,detection=detection))
    def anchor(frame):
        return dict(candidate_id=f'synthetic:{frame}',video_id='synthetic',native_frame=frame,
            native_pts_seconds=pts[frame],width=320,height=240,
            center_observation=dict(input_frame=frame+1,**observations[frame+1]['detection']))
    original=[anchor(1)]
    external=[dict(anchor(3),sources=['synthetic_external'],source_evidence={'synthetic_external':{'synthetic':True}})]
    old,_=parent_pool(video,observations,original,external)
    pool,sequence,summary,windows,diagnostics=build_inputs(video,observations,original,external)
    by_frame={c['native_frame']:c for c in pool}
    empty=[dict(o,detection=None) for o in observations]
    ep,es,ez,ew,ed=build_inputs(video,empty,[])
    retained=all(by_frame[c['native_frame']]==c for c in old)
    raw=all(c['native_pts_seconds']==pts[c['native_frame']] and
        all(c['center_observation'][k]==observations[c['native_frame']+1]['detection'][k] for k in ('x','y','conf')) for c in pool)
    model=DenseContextModel().eval()
    captures=[]
    hook=model.head.register_forward_pre_hook(lambda module,args:captures.append(args[0].detach().clone()))
    embeddings=torch.randn(4,96)
    with torch.inference_mode():
        duplicate=model.candidate_logits(embeddings,[[0,1,2],[2,0,1]],[1,1])
        model.candidate_logits(embeddings,[[0],[0,1,2]],[0,1])
        full=model(torch.from_numpy(sequence.astype(np.float32)),torch.from_numpy(summary.astype(np.float32)),
                   [w['member_rows'] for w in windows],[w['center_row_index'] for w in windows])
        zero=model.candidate_logits(torch.empty((0,96)),[],[])
    hook.remove()
    first,second=captures[:2]
    checks=dict(parameter_count_31651=sum(p.numel() for p in model.parameters())==31651,
        parent_candidates_and_sources_exact=retained,raw_native_centers_preserved=raw,
        all_reliable_observations_added=set(by_frame)==set(range(7)),
        inherited_low_confidence_anchor_preserved=by_frame[3]['center_observation']['conf']==.5,
        low_confidence_context_singleton=next(w for w in windows if w['center_frame']==3)['member_rows']==[3],
        no_last_frame_fabrication=7 not in by_frame,
        variable_native_intervals_preserved=len({round(b-a,6) for a,b in zip(pts,pts[1:])})>1 and raw,
        empty_candidates=not ep and not ew and es.shape==(0,15,23) and ez.shape==(0,44),
        identical_member_sets_order_invariant=bool(torch.equal(duplicate[0],duplicate[1]) and torch.equal(first[0],first[1])),
        padded_members_do_not_change_mean_max=bool(torch.equal(second[0,96:192],embeddings[0]) and
            torch.equal(second[0,192:],embeddings[0]) and torch.equal(second[1,96:192],embeddings[:3].mean(0)) and
            torch.equal(second[1,192:],embeddings[:3].amax(0))),
        complete_finite_candidate_logits=full.shape==(len(pool),3) and bool(torch.isfinite(full).all()),
        zero_candidate_logits=zero.shape==(0,3))
    sources=[Path(__file__)]+list((EXP/'versions/v001/participant/pingpang/participant/dense_context_v001').glob('*.py'))
    return dict(passed=all(checks.values()),checks=checks,parameters=sum(p.numel() for p in model.parameters()),
        synthetic_candidates=len(pool),synthetic_parent_candidates=len(old),synthetic_windows=len(windows),
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        real_videos_read=0,training_runs=0,scoring_runs=0,public15_used=False,protected33_used=False,
        scope='One synthetic mechanism check only; no fit, deployment weights or benchmark')


def main():
    out=EXP/'runs/mechanisms_v001'
    summary=EXP/'analysis/mechanisms_v001.json'
    if out.exists() or summary.exists():
        raise FileExistsError('Preserve previous output')
    out.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(out/'run_status.json',status)
    tick=time.perf_counter()
    try:
        report=execute()
        save(out/'report.json',report);save(summary,report)
        status.update(completed=True,exit_code=0 if report['passed'] else 1)
        message=json.dumps({k:v for k,v in report.items() if k!='source_sha256'},ensure_ascii=False)
        (out/'console.log').write_text(message+'\n',encoding='utf-8');print(message)
    except BaseException:
        status['error']=traceback.format_exc();(out/'console.log').write_text(status['error'],encoding='utf-8');raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(out/'run_status.json',status);(out/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')
    return status['exit_code']


if __name__=='__main__':
    raise SystemExit(main())

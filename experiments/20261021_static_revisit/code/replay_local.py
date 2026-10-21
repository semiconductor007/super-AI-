"""One frozen public arm; original-training-only safety probe, not internal F1."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
from participant.static_revisit_v001.filter import apply_filter
from allowed_data import header, select_objects

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf8'))

def jsonl(path):
    result={}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            p=json.loads(line)
            result.setdefault(p['video_id'],[]).append(p)
    return result

def nearby_training_labels(seg, local_frame):
    # Inventory event bags are segment-local, just like feature array rows.
    return [dict(event_id=e['event_id'],kind=e['kind'],
                 canonical_frames=[g+seg['canonical_offset'] for g in e['canonical_frames']],
                 label_eligible=e.get('label_eligible'),has_sampling_support=e.get('has_sampling_support'))
            for e in seg['events'] if any(abs(local_frame-g)<=1 for g in e['canonical_frames'])]

def public(run):
    pub=ROOT/'participant/pingpang/public_data'
    cache=ROOT/'deepseek_audit/experiments/20261021_45degree_weakness/data/runs/full_v001/threeclass'
    scorer=ROOT/'experiments/20261021_threeclass_candidate/received/code/frozen_scorer.py'
    spec=importlib.util.spec_from_file_location('frozen_scorer',scorer)
    fs=importlib.util.module_from_spec(spec);spec.loader.exec_module(fs)
    assert sha(cache/'predictions.jsonl')=='f6650d2ce67617b5e7243b9bac7905990dccd7ad4ed08579b28490610a65eead'
    videos=json.loads((pub/'manifest.json').read_text(encoding='utf8'))['videos']
    gt,preds=jsonl(pub/'gt_public.jsonl'),jsonl(cache/'predictions.jsonl')
    before,after,decisions={}, {}, []
    output=[]
    for v in videos:
        vid=v['video_id']
        path=cache/f'diagnostics/{vid}_events.json'
        d=json.loads(path.read_text(encoding='utf8'))
        fps=d['automatic_z'].get('actual_container_fps') or v['fps']
        ts=time.perf_counter()
        kept,r=apply_filter(preds.get(vid,[]),d['raw_detections'],width=v['width'],height=v['height'],fps=fps)
        sec=time.perf_counter()-ts
        old,new=fs.score_events(preds.get(vid,[]),gt.get(vid,[])),fs.score_events(kept,gt.get(vid,[]))
        for target,score in ((before,old),(after,new)):
            q=target.setdefault(v['angle'],[0,0,0])
            for i,k in enumerate(('tp','fp','fn')):q[i]+=score[k]
        label={m['prediction_line']:'TP' for m in old['matches']}
        label.update({i:'FP' for i in old['fp_prediction_lines']})
        label.update({i:'ignored' for i in old['ignored_prediction_lines']})
        for row in r['deleted']:
            event=row['event']
            index=next(i for i,p in enumerate(preds[vid],1) if all(p[k]==event[k] for k in ('frame_id','x','y')))
            row['original_public_label']=label[index]
        assert all(p in preds.get(vid,[]) for p in kept)
        decisions.append(dict(video_id=vid, cached_input_sha256=sha(path),filter_cpu_sec=sec,**r))
        output.extend(kept)
    points=lambda d:sum(25*2*t/(2*t+f+n) for t,f,n in d.values())
    summary=dict(scope='public development cached replay; no complete inference or FPS',
                 before=dict(points=points(before),angle_tp_fp_fn=before),
                 after=dict(points=points(after),angle_tp_fp_fn=after),
                 deleted=[dict(video_id=v['video_id'],**d) for v in decisions for d in v['deleted']],
                 scorer_sha256=sha(scorer),filter_cpu_total_sec=sum(v['filter_cpu_sec'] for v in decisions))
    summary['passes_public_no_tp_deletion']=all(d['original_public_label']!='TP' for d in summary['deleted'])
    save(run/'public_summary.json',summary)
    save(run/'public_decisions.json',decisions)
    (run/'predictions.jsonl').write_bytes((''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in output)).encode('utf8'))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def training(run):
    split_path=ROOT/'experiments/20261016_event_verifier/analysis/split.json'
    frozen_path=ROOT/'experiments/20261021_evaluation_freeze/protected_videos.json'
    split=json.loads(split_path.read_text(encoding='utf8'))
    protected=json.loads(frozen_path.read_text(encoding='utf8'))
    allow={v for fam in split['families']['train'] for v in fam['video_ids']}
    frozen=set(protected['original_development']+protected['original_confirmation'])
    assert len(allow)==88 and len(frozen)==66 and not allow&frozen
    base=ROOT/'experiments/20261016_event_verifier/runs/pilot_v001_features'
    index=base/'index.json'
    h=header(index,'segments')
    names={n:i for i,n in enumerate(h['features'])}
    segments=list(select_objects(index,'segments',allow,frozen))
    opened=[]; triggers=[]; old_outputs=old_deleted=possible=0
    for seg in segments:
        assert seg['video_id'] in allow and seg['video_id'] not in frozen
        path=(base/seg['path']).resolve()
        assert path.parent== (base/'features').resolve()
        assert path.stem==seg['segment_id'] and path.stem.startswith(seg['video_id']+'__')
        digest=sha(path)
        assert digest==seg['sha256'],f'Feature input changed: {seg["segment_id"]}'
        with np.load(path,allow_pickle=False) as archive:
            f=archive['features']
        opened.append(dict(video_id=seg['video_id'],segment_id=seg['segment_id'],sha256=digest))
        assert f.shape==(seg['frames'],len(names))
        raw=[]; events=[]
        selected={int(i) for i in np.flatnonzero(f[:,names['parent_selected']]>0)}
        old_outputs+=len(selected)
        for i in np.flatnonzero(f[:,names['observed']]>0):
            i=int(i)
            d=dict(x=float(f[i,names['x']])*1920,y=float(f[i,names['y']])*1080,conf=float(f[i,names['confidence']]))
            raw.append(dict(observed_frame_id=i,center_is_padding=False,detection=d))
            events.append(dict(frame_id=i,x=d['x'],y=d['y']))
        _,r=apply_filter(events,raw,width=1920,height=1080,fps=25)
        for decision in r['deleted']:
            i=decision['event']['frame_id']; cf=i+seg['canonical_offset']
            nearby=nearby_training_labels(seg,i)
            if i in selected:old_deleted+=1
            if any(e['kind']=='landing' for e in nearby):possible+=1
            triggers.append(dict(video_id=seg['video_id'],segment_id=seg['segment_id'],
                                 canonical_offset=seg['canonical_offset'],canonical_frame=cf,
                                 old_v002_output=i in selected,nearby_training_labels=nearby,**decision))
    save(run/'training_triggers.json',triggers)
    summary=dict(scope='original 88 training videos only; old V002 normalized raw-feature mechanism probe, not current-chain evaluation',
                 input_format='select permitted IDs before decoding segment objects or opening feature arrays; skip protected inventory bodies',
                 allowed_video_count=len(allow),visited_video_count=len({s['video_id'] for s in segments}),
                 segments=len(segments),feature_files_opened=len(opened),protected_feature_files_opened=0,
                 protected_label_objects_decoded=0,trigger_observations=len(triggers),
                 old_v002_outputs=old_outputs,old_v002_output_deletions=old_deleted,
                 trigger_observations_within_one_frame_of_landing_label=possible,
                 limitations=['Old cached selected output is not current three-class output',
                              'Feature float32 coordinates; not a strict raw-diagnostic replay',
                              'Unmatched outputs are unknown, not false positives',
                              'Training observations and labels cannot prove independent generalization'],
                 inputs=dict(split_sha256=sha(split_path),protected_ids_sha256=sha(frozen_path),
                             inventory_sha256=sha(index)),opened_feature_manifest=opened)
    save(run/'training_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='opened_feature_manifest'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['public','training']);parser.add_argument('--run',required=True)
    args=parser.parse_args();run=Path(args.run)
    run.mkdir(parents=True,exist_ok=True)
    target=run/f'{args.stage}_summary.json'
    if target.exists():raise FileExistsError('Do not overwrite or repeat an arm: '+str(target))
    lock=json.loads((EXP/'protocol.json').read_text(encoding='utf8'))
    assert sha(EXP/'versions/v001/participant/pingpang/participant/static_revisit_v001/filter.py')==lock['filter_sha256']
    globals()[args.stage](run)

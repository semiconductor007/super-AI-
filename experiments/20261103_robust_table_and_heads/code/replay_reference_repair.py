"""One fixed CPU replay of all 46 stored reference attempts, never a model call."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def same_values(a, b):
    if isinstance(a, dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same_values(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b,list) and len(a)==len(b) and all(same_values(x,y) for x,y in zip(a,b))
    if isinstance(a, (int,float)) and not isinstance(a,bool):
        return isinstance(b,(int,float)) and math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-9)
    return a==b


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checks-receipt',type=Path,required=True)
    parser.add_argument('--dependency-root',type=Path)
    args=parser.parse_args()
    exp=Path(__file__).resolve().parents[1]
    workspace=exp.parents[1]
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    receipt=dict(schema='reference_repair.fixed_replay.v1',passed=False,
                 started_utc=datetime.now(timezone.utc).isoformat(),
                 model_calls=0,GT_reads=0,ssh=0,training_runs=0,parameter_search=False,
                 automatic_retries=False,interpretation='reference availability only; no 3D or event accuracy')
    input_hashes={}
    try:
        if args.dependency_root:sys.path.insert(0,str(args.dependency_root.resolve()))
        package_parent=exp/'versions/reference_v001/participant/pingpang'
        package=package_parent/'participant/robust_table_reference_v001'
        sys.path.insert(0,str(package_parent))
        import numpy as np
        import cv2
        from participant.robust_table_reference_v001 import geometry as g
        protocol_path=exp/'data/reference_repair_protocol_v001.json'
        if digest(protocol_path)!=g.PROTOCOL_SHA256:raise ValueError('Frozen protocol SHA mismatch')
        protocol=load(protocol_path)
        if digest(package/'_legacy_quality.py')!=g.LEGACY_SHA256:raise ValueError('Legacy source SHA mismatch')
        checks=load(args.checks_receipt)
        if not checks.get('passed') or checks.get('tests_run',0)<12:raise ValueError('Synthetic checks not passed')
        for rel,expected in checks['source_sha256'].items():
            path=exp/rel
            if digest(path)!=expected:raise ValueError('Source changed since synthetic checks: '+rel)
        sources=[*sorted(package.glob('*.py')),Path(__file__),protocol_path,args.checks_receipt]
        snapshot=args.output/'source';snapshot.mkdir()
        for path in sources:shutil.copyfile(path,snapshot/path.name)
        input_hashes={str(p.resolve()):digest(p) for p in sources}
        run=(workspace/protocol['fixed_cpu_replay']['source']).resolve()
        if not run.is_relative_to(workspace.resolve()):raise ValueError('Source escaped workspace')
        batch_path=run/'batch_status.json';batch=load(batch_path)
        input_hashes[str(batch_path)]=digest(batch_path)
        ids=protocol['fixed_cpu_replay']['video_ids']
        if len(ids)!=10 or len(set(ids))!=10:raise ValueError('Invalid fixed video set')
        if not batch['completed'] or batch['exit_code']!=0:raise ValueError('Parent batch incomplete')
        if [v['video_id'] for v in batch['videos']]!=ids:raise ValueError('Parent video order mismatch')
        stored=[]
        for video_id, v in zip(ids,batch['videos']):
            # Exact allowed IDs choose each separate file before parsing; no
            # directory scan or mixed-data payload is read.
            path=run/'videos'/video_id/'evidence.json'
            if digest(path)!=v['evidence_sha256']:raise ValueError('Parent evidence SHA mismatch')
            input_hashes[str(path)]=digest(path)
            evidence=load(path)
            if evidence['video_id']!=video_id or evidence['meta']['video_id']!=video_id:
                raise ValueError('Evidence identity mismatch')
            n=evidence['meta']['frame_count']
            priority=list(dict.fromkeys([n//2,n//4,3*n//4,0,n-1]))
            attempts=evidence['reference']['attempts']
            if [x['frame_id'] for x in attempts]!=priority[:len(attempts)]:
                raise ValueError('Reference attempts are not fixed priority prefix')
            stored.append((video_id,evidence))
        if sum(len(e['reference']['attempts']) for _,e in stored)!=46:
            raise ValueError('Expected all 46 stored attempts')
        rows=[];summaries=[];branches=Counter();legacy_reasons=Counter();outlier_counts=Counter()
        for video_id,evidence in stored:
            first_old=first_new=None
            for old in evidence['reference']['attempts']:
                result=g.evaluate_reference(old['keypoints_xy'],old['visibility'],
                    width=evidence['meta']['width'],height=evidence['meta']['height'])
                if not same_values(old['geometry'],result['strict_geometry']):
                    raise ValueError('Local legacy geometry differs from sealed parent '+video_id)
                if old['geometry']['usable'] and first_old is None:first_old=old['frame_id']
                if result['usable'] and first_new is None:first_new=old['frame_id']
                legacy_reasons[old['geometry']['reason']]+=1
                branches[result['branch']+'_'+('accepted' if result['usable'] else 'rejected')]+=1
                if result['branch']=='repair' and result['usable']:
                    outlier_counts.update(result['excluded_planar_ids'])
                rows.append({'video_id':video_id,'native_frame_id':old['frame_id'],
                             'pts_seconds':old['pts_seconds'],'result':result})
            summaries.append({'video_id':video_id,'stored_attempts':len(evidence['reference']['attempts']),
                'original_first_accepted_frame':first_old,'candidate_first_accepted_frame':first_new,
                'selection_scope':'same stored fixed-priority prefix; no new reference inference'})
        if len(rows)!=46:raise AssertionError('Replay count mismatch')
        for path,expected in input_hashes.items():
            if digest(Path(path))!=expected:raise ValueError('Input mutated during replay: '+path)
        report={'schema':'reference_repair.fixed_replay_report.v1','reference_attempts':len(rows),
            'legacy_reasons':dict(legacy_reasons),'candidate_branches':dict(branches),
            'original_videos_with_reference':sum(x['original_first_accepted_frame'] is not None for x in summaries),
            'candidate_videos_with_reference':sum(x['candidate_first_accepted_frame'] is not None for x in summaries),
            'masked_planar_ids_in_accepted_repairs':dict(outlier_counts),'per_video':summaries,
            'limitations':['availability only, not physical accuracy','same-model extra points held out of H fitting, not independent ground truth',
                          'nonplanar points 9/10 unchanged and not verified by this gate','no new registration or lifting; all candidate-window 3D states remain sealed parent states'],
            'attempts':rows}
        report_path=args.output/'report.json'
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        receipt.update(passed=True,exit_code=0,reference_attempts=46,legacy_reasons=dict(legacy_reasons),
            candidate_branches=dict(branches),original_videos_with_reference=report['original_videos_with_reference'],
            candidate_videos_with_reference=report['candidate_videos_with_reference'],per_video=summaries,
            report_sha256=digest(report_path),numpy=np.__version__,opencv=cv2.__version__,python=sys.version)
    except BaseException as exc:
        receipt.update(exit_code=1,error=f'{type(exc).__name__}: {exc}')
        (args.output/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
    receipt.update(input_sha256=input_hashes,finished_utc=datetime.now(timezone.utc).isoformat(),
                   wall_seconds=time.perf_counter()-started,replay_script_sha256=digest(Path(__file__)))
    (args.output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (args.output/'run_status.json').write_text(json.dumps({k:receipt.get(k) for k in ('passed','exit_code','started_utc','finished_utc','wall_seconds','error')},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:receipt.get(k) for k in ('passed','reference_attempts','candidate_branches','wall_seconds','error')}))
    return receipt['exit_code']


if __name__=='__main__':
    raise SystemExit(main())

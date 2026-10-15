"""Check a proposed corner-first decode against frozen heat; no model forward."""
import ast, hashlib, json, sys
from pathlib import Path

W=Path(sys.argv[1]);E=W/'experiments/20261015_z_auto_trial';V=E/'versions/v005'
sys.path.insert(0,sys.argv[2])
import numpy as np, torch, cv2
from scipy.optimize import minimize
torch.set_num_threads(4);cv2.setNumThreads(1)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=V/'participant/pingpang/participant/z_auto_v001/vendor/table_source/tabledetection/helper_tabledetection.py'
node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='extract_position_torch_gaussian')
scope=dict(np=np,torch=torch,F=torch.nn.functional,minimize=minimize,THRESHOLD=.1,KEYPOINT_VISIBLE=1,KEYPOINT_INVISIBLE=0)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope);decode=scope[node.name]
base=read(E/'analysis/remaining_cost_audit_v001.json');result=dict(scope='Audit proof only, not a candidate implementation or speed acceptance',event_GT_read=False,model_forwards=0,decoder_sha256=sha(source),samples=[],arms={})
corners=[0,1,4,5];remaining=[i for i in range(13) if i not in corners]
for row in base['cpu_samples']:
    p=E/'runs/remaining_cost_audit_v001'/(row['video_id']+'_heat.npy');assert sha(p)==row['heat_sha256'];heat=torch.from_numpy(np.load(p));gold=np.array(row['output_xy'])
    a=decode(heat[:,corners],1920,1080);b=decode(heat[:,remaining],1920,1080);joined=np.empty_like(gold);joined[:,corners]=a;joined[:,remaining]=b
    assert np.array_equal(joined,gold)
    result['samples'].append(dict(video_id=row['video_id'],split_4_plus_9_exact=True,heat_sha256=sha(p)))
for arm in ['New_A','New_B']:
    records=[]
    for p in sorted((E/'runs/streaming_full_v001'/arm/'diagnostics').glob('*_events.json')):
        for r in read(p)['automatic_z']['reference_review']:
            points=np.array(r['keypoints_xy']);visible=r['visibility'];quad=points[[0,1,5,4]].astype(np.float32)
            first=all(visible[i] and 0<=points[i,0]<1920 and 0<=points[i,1]<1080 for i in corners)
            second=bool(cv2.isContourConvex(quad) and abs(cv2.contourArea(quad))>=1) if first else False
            rejected=not(first and second)
            if rejected: assert r['geometry']['reason'] in ['four_confident_in_image_corners_unavailable','degenerate_or_crossed_corners']
            records.append(dict(video_id=p.stem.replace('_events',''),frame_id=r['frame_id'],corner_gate_rejects=rejected,original_reason=r['geometry']['reason'],optimizer_calls_avoidable=9 if rejected else 0))
    timing=base['timings'][arm];rows=timing['videos']
    meta={x['video_id']:x for x in read(W/'participant/pingpang/public_data/manifest.json')['videos']}
    last=[r for r in rows if r['reference_available']==meta[r['video_id']]['n_frames']-1]
    result['arms'][arm]=dict(reference_attempts=len(records),corner_gate_rejects=sum(x['corner_gate_rejects'] for x in records),fits_before=len(records)*13,fits_after=len(records)*13-sum(x['optimizer_calls_avoidable'] for x in records),last_frame_reference_videos=[x['video_id'] for x in last],last_frame_reference_finish_wait_sec=sum(x['finish_wait_sec'] for x in last),all_finish_wait_sec=timing['totals']['finish_wait_sec'],after_last_worker_to_metrics_sec=timing['totals']['after_last_worker_to_metrics_sec'],references=records)
result['status']='ok';p=E/'analysis/remaining_routes_audit_v001.json';assert not p.exists();p.write_bytes((json.dumps(result,indent=2)+'\n').encode());print(json.dumps({k:{x:y for x,y in v.items() if x!='references'} for k,v in result['arms'].items()},indent=2))

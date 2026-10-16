"""Verify sealed artifacts, recompute local scores and summarize paired speed."""
import hashlib
import json
import statistics
import sys
from pathlib import Path
from frozen_scorer import evaluate
from run_server import policy_decisions

sys.dont_write_bytecode=True
E=Path(__file__).resolve().parents[1];r=E/'runs/full_v001'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
identity=read(r/'evidence_identity.json')
for rel,h in identity['files'].items():assert sha(E/rel)==h,rel
batch=read(r/'batch_status.json');assert batch['completed']==6
assert batch['status']=='failed' and batch['error']=="AssertionError(('V1_A', 'v000001_events.json', 'z_joint_v001'))"
assert read(r/'same_input_and_heat.json')['status']=='ok'
assert len(read(r/'same_input_and_heat.json')['samples'])==47
assert read(r/'engine_hashes_before.json')==read(r/'engine_hashes_after.json')
data=E/'versions/baseline/participant/pingpang/public_data'
gold=(r/'Base_A/predictions.jsonl').read_bytes();result=dict(status='ok',scope='Full public-development regression, not hidden-set validation',
    runs={},versions={},all_final_predictions_byte_exact=True,sealed_result_files_verified=len(identity['files']),
    original_batch_status_preserved=batch,
    review_fix='Exclude only diagnostic old_xyz_m array from decision projection; preserve frame lists, all booleans and reasons',
    decision_checks={},independent_forward_coordinate_differences={})
for name in ['Base_A','V1_A','V2_A','V2_B','V1_B','Base_B']:
    s=read(r/name/'run_status.json');assert s['status']=='ok' and s['totals']['frames']==2109
    assert s['validation']['n_errors']==0 and (r/name/'predictions.jsonl').read_bytes()==gold
    score=evaluate(data/'manifest.json',data/'gt_public.jsonl',r/name/'predictions.jsonl',r/name/'run_status.json')
    assert score['scores']==read(r/name/'score.json')['scores']
    result['runs'][name]=dict(timing=s['timing'],performance=s['performance'],scores=score['scores'])
    checked=0;xyz_delta=[];reference_delta=[]
    for p in sorted((r/name/'diagnostics').glob('*_events.json')):
        x=read(r/'Base_A/diagnostics'/p.name);y=read(p);a,b=x['automatic_z'],y['automatic_z']
        assert x['raw_detections']==y['raw_detections']
        def reference_decisions(z):return [(q['frame_id'],q['visibility'],q['geometry']['usable'],q['geometry']['reason']) for q in z['reference_review']]
        assert reference_decisions(a)==reference_decisions(b) and a['reference_frame']==b['reference_frame']
        def project(rows,keys):return [{k:q.get(k) for k in keys} for q in rows]
        assert project(a['registration'],['frame_id','status','reason','gates','registration_method'])==project(b['registration'],['frame_id','status','reason','gates','registration_method'])
        assert project(a['windows'],['center','frames','status','center_is_valley'])==project(b['windows'],['center','frames','status','center_is_valley'])
        assert project(a['candidates'],['frame_id','height_pass','xy_pass'])==project(b['candidates'],['frame_id','height_pass','xy_pass'])
        for key in ['current_2d','events','fused']:assert a[key]==b[key],(name,p.name,key)
        for key in ['z_joint_v001','z_plane_v001','z_gap_v001']:
            assert policy_decisions(x[key])==policy_decisions(y[key]),(name,p.name,key)
        assert x['z_gap_v001']['final_output']==y['z_gap_v001']['final_output']
        if b['reference_frame'] is not None:assert b['streaming']['worker_threads_joined']
        for before,after in zip(a['reference_review'],b['reference_review']):
            for u,v in zip(before['keypoints_xy'],after['keypoints_xy']):
                if u is not None and v is not None:reference_delta.extend(abs(i-j) for i,j in zip(u,v))
        def collect_xyz(u,v):
            if isinstance(u,dict) and isinstance(v,dict):
                for k in u.keys()&v.keys():
                    if k=='old_xyz_m':xyz_delta.extend(abs(i-j) for i,j in zip(u[k],v[k]))
                    else:collect_xyz(u[k],v[k])
            elif isinstance(u,list) and isinstance(v,list):
                for i,j in zip(u,v):collect_xyz(i,j)
        collect_xyz(x['z_joint_v001'],y['z_joint_v001']);checked+=1
    assert checked==15
    result['decision_checks'][name]=dict(videos=checked,all_decisions_exact=True)
    result['independent_forward_coordinate_differences'][name]=dict(max_old_xyz_component_delta_m=max(xyz_delta or [0]),
        max_computed_reference_component_delta_px=max(reference_delta or [0]))
for version,names in [('baseline',['Base_A','Base_B']),('v001',['V1_A','V1_B']),('v002',['V2_A','V2_B'])]:
    seconds=[result['runs'][n]['timing']['infer_sec'] for n in names]
    result['versions'][version]=dict(infer_seconds=seconds,recorded_fps=[result['runs'][n]['performance']['infer_fps'] for n in names],
        median_infer_seconds=statistics.median(seconds),median_including_prepare_seconds=statistics.median(result['runs'][n]['timing']['total_sec'] for n in names))
old=result['versions']['baseline']['median_infer_seconds'];new=result['versions']['v002']['median_infer_seconds']
result.update(v002_median_seconds_saved=old-new,v002_median_time_reduction=1-new/old,
    v002_both_runs_faster_than_both_baselines=max(result['versions']['v002']['infer_seconds'])<min(result['versions']['baseline']['infer_seconds']),
    v002_budget_below_50fps_limit_seconds=2109/50-new,
    v001_speed_improvement_established=max(result['versions']['v001']['infer_seconds'])<min(result['versions']['baseline']['infer_seconds']))
out=E/'analysis/full_v001_verified_summary.json';assert not out.exists()
out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
print(json.dumps(result,ensure_ascii=False,indent=2))

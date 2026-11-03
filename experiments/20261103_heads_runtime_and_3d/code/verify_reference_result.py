"""Independent fixed10 two-arm 3D evidence acceptance; no labels/model execution."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

from reference_bundle import SMOKE_IDS, PROTOCOL_SHA, PLAN_SHA, verify_bundle, load, sha, require

EXP=Path(__file__).resolve().parents[1]
WORK=EXP.parents[1]
PRIOR=WORK/'experiments/20261103_native_dual_evidence/runs/server_smoke_v001/collection_20261103T053128630780Z/extracted/runs/smoke_v001'
PRIOR_STATUS_SHA='f86d5adb27eadbda12aa98a63464cf2be294f119b576012086b0fd2035215a83'
PAYLOAD_SHA='0d8257d8f8fcb00dfcb2e891a13c06fa1d064e8fbbbac4c063b33db69a38ecbe'
KEYS=('table_model_attempts','table_model_completed','lifting_model_attempts','lifting_model_completed','lifting_windows_attempted','lifting_windows_completed')
IDENTITY=('table_sha256','lifting_sha256','dependency_sha256','copied_sources','device','torch','numpy','opencv','batch_size','torch_threads','cv_threads','lifting_config','strict_load','warmup_calls','position_only_optimization')
TOLERANCES=dict(native_pts_abs_seconds=1e-9,geometry_abs=1e-6,geometry_rel=1e-9,
                 xyz_conversion_abs_m=1e-6,xyz_conversion_rel=5e-7,xyz_comparison_abs_m=1e-5,xyz_comparison_rel=1e-5)

def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s]

def fixed_inputs(bundle):
    """Select only fixed10 payload by source ID before content validation."""
    selected=set(SMOKE_IDS)
    videos={v['clip_id']:v for v in load(bundle/'data/videos.json')['clips'] if v['clip_id'] in selected}
    require(set(videos)==selected and sum(v['frame_count'] for v in videos.values())==3080,'Fixed10 native index differs')
    observations={v:[] for v in selected};by_input={}
    for o in lines(bundle/'data/observations.jsonl'):
        vid=o['video_id']
        if vid not in selected:continue
        fid=o['input_frame'];m=videos[vid]
        require(fid==len(observations[vid]) and 0<=fid<m['frame_count'],'Fixed10 observation order')
        require((o['width'],o['height'])==(m['width'],m['height']) and o['input_pts_seconds']==m['pts_seconds'][fid],'Fixed10 observation dimensions/PTS')
        require(o['native_frame']==(fid-1 if fid else None) and o['center_is_padding']==(fid==0),'Fixed10 original ch1 identity')
        require(o['native_pts_seconds']==(m['pts_seconds'][fid-1] if fid else None),'Fixed10 observation source PTS')
        observations[vid].append(o);by_input[vid,fid]=o
    require(len(by_input)==3080 and all(len(observations[v])==videos[v]['frame_count'] for v in selected),'Fixed10 incomplete raw stream')
    seen=set()
    for raw in lines(bundle/'data/probe_raw_ball.jsonl'):
        if raw['video_id'] not in selected:continue
        key=(raw['video_id'],raw['input_frame_id'])
        require(key in by_input and key not in seen,'Fixed10 raw identity/order')
        o=by_input[key];seen.add(key)
        require(raw['detection']==o['detection'] and (raw['width'],raw['height'])==(o['width'],o['height']),'Fixed10 source raw association')
    require(seen==set(by_input),'Fixed10 raw incomplete')
    candidates={v:[] for v in selected};ids=set()
    for c in lines(bundle/'data/candidates.jsonl'):
        vid=c['video_id']
        if vid not in selected:continue
        f=c['native_frame'];cid=c['candidate_id'];center=c['center_observation']
        require(cid==f'{vid}:{f}' and cid not in ids,'Fixed10 candidate identity/duplicate');ids.add(cid)
        o=by_input[vid,center['input_frame']]
        require(o['native_frame']==f and o['native_pts_seconds']==c['native_pts_seconds'] and o['detection']=={k:center[k] for k in ('x','y','conf')},'Fixed10 candidate/raw/native mapping')
        candidates[vid].append(c)
    require(len(ids)==143,'Fixed10 candidate count')
    return videos,observations,candidates

def finite(v):
    if isinstance(v,float):require(math.isfinite(v),'Nonfinite output')
    elif isinstance(v,dict):
        for x in v.values():finite(x)
    elif isinstance(v,list):
        for x in v:finite(x)

def close_tree(a,b,*,atol=1e-6,rtol=1e-9):
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(close_tree(a[k],b[k],atol=atol,rtol=rtol) for k in a)
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(close_tree(x,y,atol=atol,rtol=rtol) for x,y in zip(a,b))
    if type(a) is bool or type(b) is bool:return type(a) is type(b) and a==b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,abs_tol=atol,rel_tol=rtol)
    return a==b

def seconds(x):
    require(type(x) in (int,float) and math.isfinite(x) and x>=0,'Invalid timing');return x

def counts(r,identity):
    require(all(r[k]==identity[k] for k in IDENTITY),'Model identity changed')
    c=r['counts'];require(set(c)==set(KEYS) and all(type(c[k]) is int and c[k]>=0 for k in KEYS),'Bad counters')
    return c

def xyz_difference(left,right):
    import numpy as np
    a,b=np.asarray(left,dtype=float),np.asarray(right,dtype=float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'XYZ comparison shapes/nonfinite')
    return dict(max_abs_m=float(np.max(np.abs(a-b))) if a.size else 0.,
        equal_within_tolerance=bool(np.allclose(a,b,atol=TOLERANCES['xyz_comparison_abs_m'],rtol=TOLERANCES['xyz_comparison_rel'])))

def execution(bundle,run,status,loaded):
    require((run/'exit_code.txt').read_text().strip()=='0' and (run.parent/'launcher_exit_code.txt').read_text().strip()=='0','Actual inner/outer exit not0')
    outer=load(run.parent/'launcher_timing.json');require(outer['exit_code']==0,'Outer timing exit')
    require(seconds(outer['process_wall_seconds'])>=seconds(status['runner_wall_seconds'])>0,'Wall timing scope')
    plan=load(run/'plan.json')
    require(plan['arm_order']==['strict','repair'] and plan['videos']==SMOKE_IDS and plan['candidates_per_arm']==143 and plan['frames_per_arm']==3080 and plan['total_decoded_frames']==6160 and plan['execute'] is True,'Executed scope differs')
    require(plan['model_loads']==1 and plan['table_calls_max']==100 and plan['lifting_windows_max']==286 and plan['timeout_seconds']==1200,'Execution budget differs')
    cmds=plan['commands'];require(len(cmds)==6 and cmds[:2]==[['nvidia-smi','-L'],['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader']],'Preflight command scope')
    python=cmds[2][0];expected=[]
    for task in ('pingpang','basketball'):
        expected.extend([[python,'-B',f'/mnt/storage/participant/{task}/integrity.py','--verify'],[python,'-B',f'/mnt/storage/participant/{task}/scripts/check_env.py']])
    require(cmds[2:]==expected,'Official preflight command mismatch')
    for i,cmd in enumerate(cmds):
        stem=run/'checks'/f'preflight_{i:02d}'
        require(load(stem.with_suffix('.command.json'))['argv']==cmd and load(stem.with_suffix('.receipt.json'))['exit_code']==0,'Preflight command or exit failure')
        require(stem.with_suffix('.log').is_file(),'Preflight log absent')
        if i==1:require(not stem.with_suffix('.log').read_text().strip(),'Existing GPU workload preflight')
    env=load(run/'environment.json');require(env['torch'].split('+')[0]=='2.1.2' and env['numpy']=='1.26.4' and env['pyav']=='17.1.0','Environment changed')
    protocol=load(bundle/'data/evidence_protocol_v001.json')
    require(loaded['table_sha256']==protocol['models']['table_public_sha256'] and loaded['lifting_sha256']==protocol['models']['lifting_public_sha256'] and loaded['dependency_sha256']==protocol['models']['dependencies_sha256'],'Model asset identity')
    require(loaded['device']=='cuda:0' and loaded['batch_size']==16 and loaded['torch_threads']==2 and loaded['cv_threads']==1 and loaded['strict_load'] is True and loaded['warmup_calls']==0 and loaded['position_only_optimization'] is False,'Runtime resources/mode changed')
    require(all(v==0 for v in loaded['counts'].values()),'Warmup/unaccounted early calls')
    return dict(outer_process_wall_seconds=outer['process_wall_seconds'],runner_wall_seconds=status['runner_wall_seconds'],
                model_load_seconds=loaded['model_load_seconds'],official_checks=6,outer_exit=0,inner_exit=0)

def video_check(folder,entry,arm,meta,candidates,observations,e,g,np):
    receipt=load(folder/'receipt.json');result=load(folder/'evidence.json');finite(result)
    require(receipt==entry and entry['status']=='completed','Video receipt/status mismatch')
    require(entry['evidence_sha256']==sha(folder/'evidence.json') and entry['rgb_hashes_sha256']==sha(folder/'rgb_frames.jsonl'),'Output file SHA mismatch')
    require(result['video_id']==meta['clip_id'] and result['reference_policy']==arm,'Wrong video/arm')
    require(result['meta']==dict(video_id=meta['clip_id'],width=meta['width'],height=meta['height'],frame_count=meta['frame_count'],media_sha256=meta['media_sha256']),'Native meta mismatch')
    require(result['resource_policy']['per_video_caches_released'] is True and 'events' not in result,'Lifecycle/event scope')
    pts=meta['pts_seconds'];n=meta['frame_count'];width,height=meta['width'],meta['height']
    rgb=lines(folder/'rgb_frames.jsonl');require(len(rgb)==n,'Decoded count')
    for i,row in enumerate(rgb):
        require(row['frame_id']==i and abs(row['pts_seconds']-pts[i])<=1e-9 and len(row['rgb_sha256'])==64,'RGB native frame/PTS')
    decoded=load(folder/'rgb_frames.receipt.json')
    require(decoded['completed'] is True and decoded['frames']==n and decoded['rgb_hash_file_sha256']==sha(folder/'rgb_frames.jsonl'),'Decode receipt')
    require(result['image_identity']['frame_count']==n and result['image_identity']['media_sha256']==meta['media_sha256'],'Image identity')
    require(entry['rgb_sequence_sha256']==result['image_identity']['rgb_sequence_sha256'],'Receipt sequence SHA differs')
    for source in result['image_identity']['source_frames']:
        require(source['rgb_sha256']==rgb[source['frame_id']]['rgb_sha256'] and source['pts_seconds']==pts[source['frame_id']],'Cached image source identity')
    refs=result['reference'];priority=list(dict.fromkeys([n//2,n//4,3*n//4,0,n-1]));attempts=refs['attempts']
    require([a['frame_id'] for a in attempts]==priority[:len(attempts)] and 1<=len(attempts)<=5,'Reference ordering/budget')
    chosen=None
    for i,a in enumerate(attempts):
        require(a['pts_seconds']==pts[a['frame_id']] and a['reference_policy']==arm,'Reference PTS/policy')
        strict=g.reference_quality(a['keypoints_xy'],a['visibility'],width,height)
        require(close_tree(strict,a['strict_geometry']),'Strict geometry output differs')
        raw=e._table_output(dict(keypoints_xy=a['keypoints_xy'],visibility=a['visibility'],raw_peak=a['raw_peak']),width,height,arm)
        for k,v in raw.items():require(close_tree(a[k],v),'Frozen reference/mask recomputation differs: '+k)
        if strict['usable']:
            require(a['branch']=='strict' and a['effective_visibility']==a['visibility'],'Strict accepted branch/mask changed')
        if a['geometry']['usable']:
            require(i==len(attempts)-1,'Reference search continued after accepted frame');chosen=a
    require((chosen is not None)==(refs['status']=='available'),'Reference availability mismatch')
    require(refs['selected_frame_id']==(chosen['frame_id'] if chosen else None),'Selected reference differs')
    require([r['frame_id'] for r in refs['requests']]==priority,'Requested reference set differs')
    for i,request in enumerate(refs['requests']):
        if i<len(attempts):require(request['status']==('available' if attempts[i]['geometry']['usable'] else 'unavailable'),'Request status')
        else:require(request['status']=='not_attempted' and chosen is not None,'Unexplained unattempted reference')
    obs={o['native_frame']:o['detection'] for o in observations if not o['center_is_padding'] and o['detection'] is not None}
    wanted={c['candidate_id']:c for c in candidates};seen=set();states=Counter();reasons=Counter();needed=set()
    reg={r['frame_id']:r for r in result['registration']};require(len(reg)==len(result['registration']),'Duplicate registration')
    for f,r in reg.items():
        require(0<=f<n and r['pts_seconds']==pts[f],'Registration PTS')
        if chosen:
            require(r['coordinate_contract']['native_size']==[width,height] and r['coordinate_contract']['matrix_space']=='native_pixels','Registration coordinate space')
            require(r.get('lk_diagnostics',{}).get('lk_reason')!='lk_opencv_error','Execution failure disguised as missing')
            if r['status']=='accepted':
                h=np.asarray(r['H_source_to_reference'],float);require(h.shape==(3,3) and np.isfinite(h).all() and np.array_equal(h[2],[0,0,1]),'Invalid affine')
        else:require(r['status']=='not_attempted','Registration attempted without reference')
    for w in result['windows']:
        cid=w['candidate_id'];require(cid in wanted and cid not in seen,'Candidate extra/duplicate');seen.add(cid)
        c=wanted[cid];f=c['native_frame'];t=pts[f]
        require(w['center_frame_id']==f and w['center_pts_seconds']==t and w['center_xy']==[c['center_observation']['x'],c['center_observation']['y']],'Candidate native XY/PTS changed')
        axis=[i for i,x in enumerate(pts) if abs(x-t)<=.16+1e-9]
        qualified=[i for i in axis if i in obs and obs[i]['conf']>=.75];needed.update(qualified)
        require(w['axis_frame_ids']==axis and w['axis_pts_seconds']==[pts[i] for i in axis] and w['observed_mask']==[i in obs for i in axis] and w['confidence_mask']==[i in qualified for i in axis],'Window axis/observation masks')
        require(w['quality']['qualified_observation_frame_ids']==qualified and w['quality']['gap_rejection_applied'] is False,'Observation support changed')
        expected_frames=[i for i in qualified if i in reg and reg[i]['status']=='accepted'] if chosen else []
        if chosen:
            require(w['native_frames']==expected_frames and w['actual_times_seconds']==[pts[i] for i in expected_frames],'Window real tokens differ')
            require(w['registration_mask']==[(reg[i]['status']=='accepted') if i in reg else None for i in axis],'Registration mask differs')
            require(w['native_xy']==[[obs[i]['x'],obs[i]['y']] for i in expected_frames],'Native ball XY changed')
            projected=[(np.asarray(reg[i]['H_source_to_reference'])@np.array([obs[i]['x'],obs[i]['y'],1.]))[:2].tolist() for i in expected_frames]
            require(close_tree(w['registered_xy'],projected),'Registered XY differs')
        left=sum(i<f for i in expected_frames);right=sum(i>f for i in expected_frames)
        reason=('no_usable_table_reference' if not chosen else 'center_unobserved' if f not in obs else
                'center_low_confidence' if obs[f]['conf']<.75 else 'center_registration_unavailable' if f not in expected_frames else
                'insufficient_registered_context' if len(expected_frames)<5 or left<2 or right<2 else None)
        state='unavailable' if reason else 'inferred'
        require(w['status']==state and w['model_available']==(state=='inferred'),'Window disposition/support mismatch')
        if reason:
            require(w['reason']==reason and w['raw_xyz_m'] is None and w['legacy_world_xyz_m'] is None and w['legacy_z_bottom_m'] is None,'Unavailable fabricated values/reason');reasons[reason]+=1
        else:
            require(w['center_token_index']==expected_frames.index(f),'Center token shifted')
            xyz=np.asarray(w['raw_xyz_m'],float);world=np.asarray(w['legacy_world_xyz_m'],float)
            require(xyz.shape==world.shape==(len(expected_frames),3),'XYZ dimensions')
            expected=np.stack([.7625-xyz[:,1],xyz[:,0]+1.37,xyz[:,2]-.76],axis=-1)
            require(np.allclose(world,expected,atol=1e-6,rtol=5e-7) and np.allclose(w['legacy_z_bottom_m'],world[:,2]-.02,atol=1e-6,rtol=5e-7),'World/bottom conversion')
        states[state]+=1
    require(seen==set(wanted) and set(reg)==(needed|{chosen['frame_id']} if chosen else needed),'Candidate/registration coverage')
    require([r['frame_id'] for r in result['image_identity']['source_frames']]==sorted(needed|set(priority)),'Model source RGB coverage differs')
    require(dict(states)==entry['window_statuses'] and dict(reasons)==entry['unavailable_reasons'],'Video summaries differ')
    if chosen:
        submitted=refs['lifting_input']
        require(submitted==dict(selected_frame_id=chosen['frame_id'],keypoints_xy=chosen['keypoints_xy'],raw_visibility=chosen['visibility'],effective_visibility=chosen['effective_visibility'],branch=chosen['branch'],policy=arm,windows_submitted=states['inferred'],consumer='PublicModels.predict_positions/pack_windows'),'Actual submitted raw/effective mask record mismatch')
    else:require('lifting_input' not in refs,'Unexpected lifting submission without reference')
    require(result['counts']['candidates']==len(wanted) and result['counts']['reference_model_calls']==len(attempts) and result['counts']['inferred_windows']==states['inferred'] and result['counts']['unavailable_windows']==states['unavailable'],'Runtime counts')
    return result,rgb,dict(video_id=meta['clip_id'],frames=n,candidates=len(seen),states=dict(states),unavailable_reasons=dict(reasons),
        reference_frame=refs['selected_frame_id'],reference_branch=chosen['branch'] if chosen else None,reference_attempts=len(attempts),
        reference_attempt_reasons=dict(Counter(a['geometry']['reason'] for a in attempts)),
        excluded_planar_ids=chosen['repair_diagnostics']['excluded_planar_ids'] if chosen and chosen['repair_diagnostics'] else [],wall_seconds=seconds(entry['wall_seconds']))

def compare_windows(a,b):
    wa={w['candidate_id']:w for w in a['windows']};wb={w['candidate_id']:w for w in b['windows']}
    require(wa.keys()==wb.keys(),'Comparison candidate identity differs')
    transitions=Counter();comparisons=[];not_comparable=Counter()
    for cid,left in wa.items():
        right=wb[cid];transitions[left['status']+'->'+right['status']]+=1
        if left['status']==right['status']=='inferred':
            if left['native_frames']!=right['native_frames']:not_comparable['different_registered_frames']+=1;continue
            comparisons.append(dict(candidate_id=cid,**xyz_difference(left['raw_xyz_m'],right['raw_xyz_m'])))
    return dict(state_transitions=dict(transitions),same_token_xyz_windows=len(comparisons),
        xyz_within_tolerance=sum(r['equal_within_tolerance'] for r in comparisons),
        xyz_max_abs_m=max((r['max_abs_m'] for r in comparisons),default=None),
        xyz_not_within_tolerance=[r for r in comparisons if not r['equal_within_tolerance']],not_comparable=dict(not_comparable))

def verify(bundle,run):
    require(sha(bundle/'PAYLOAD_MANIFEST.json')==PAYLOAD_SHA,'Wrong sealed comparison payload')
    manifest,plan=verify_bundle(bundle);videos,observations,candidates=fixed_inputs(bundle)
    require(sha(Path(__file__).with_name('reference_bundle.py'))==sha(bundle/'code/reference_bundle.py'),'Local identity helper differs from frozen payload')
    sys.path.insert(0,str(bundle/'version/participant/pingpang'))
    import numpy as np
    from participant.reference_native_evidence_v001 import evidence as e,geometry as g
    status=load(run/'batch_status.json');finite(status)
    require(status['completed'] is True and status['exit_code']==0 and status['execute_requested'] is True,'Batch not completed')
    require(status['protocol_sha256']==PROTOCOL_SHA and status['payload_manifest_sha256']==PAYLOAD_SHA and status['plan_sha256']==PLAN_SHA,'Executed source/protocol seal differs')
    require(status['model_load_attempts']==1 and status['models_closed'] is True and status['input_identity_verified'] is True and status['arm_rgb_equal'] is True and status['training_runs']==status['scoring_runs']==0 and status['event_outputs'] is False and status['automatic_expansion'] is False and status['automatic_retries']==0,'Execution scope/lifecycle')
    loaded=load(run/'models_loaded.json');ex=execution(bundle,run,status,loaded)
    require(loaded['copied_sources']['manifest_sha256']==sha(bundle/'version/participant/pingpang/participant/reference_native_evidence_v001/source_assets.json'),'Executed copied-source manifest differs')
    require(loaded['copied_sources']['files_verified']==len(load(bundle/'version/participant/pingpang/participant/reference_native_evidence_v001/source_assets.json')['files']),'Copied source verification count')
    previous=counts(loaded,loaded);require([a['arm'] for a in status['arms']]==['strict','repair'],'Arm order')
    arms={};evidence={};rgb_by_arm={};input_hashes={'batch_status.json':sha(run/'batch_status.json')}
    for arm in status['arms']:
        name=arm['arm'];require(arm['status']=='completed' and [v['video_id'] for v in arm['videos']]==SMOKE_IDS,'Arm incomplete/video order')
        require(load(run/'arms'/name/'receipt.json')==arm,'Arm receipt mismatch')
        before=counts(arm['model_receipt_before'],loaded);require(before==previous,'Arm count chain')
        rows=[];states=Counter();reasons=Counter();reference_reasons=Counter();evidence[name]={};rgb_by_arm[name]={}
        for v in arm['videos']:
            vid=v['video_id'];folder=run/'arms'/name/'videos'/vid
            result,rgb,row=video_check(folder,v,name,videos[vid],candidates[vid],observations[vid],e,g,np)
            require(counts(v['model_receipt_before'],loaded)==previous,'Video count chain')
            after=counts(v['model_receipt_after'],loaded);ni=row['states'].get('inferred',0);calls=(ni+15)//16
            delta=dict(zip(KEYS,[row['reference_attempts']]*2+[calls]*2+[ni]*2))
            require(all(after[k]-previous[k]==delta[k] for k in KEYS),'Per-video call counts/batch16')
            previous=after;rows.append(row);states.update(row['states']);reasons.update(row['unavailable_reasons']);reference_reasons.update(row['reference_attempt_reasons'])
            evidence[name][vid]=result;rgb_by_arm[name][vid]=rgb
            input_hashes[(folder/'evidence.json').relative_to(run).as_posix()]=sha(folder/'evidence.json')
        after=counts(arm['model_receipt_after'],loaded);require(after==previous,'End arm counter')
        delta={k:after[k]-before[k] for k in KEYS};require(delta==arm['model_count_delta'] and delta['table_model_attempts']<=50 and delta['lifting_windows_attempted']<=143,'Arm budgets')
        require(sum(r['frames'] for r in rows)==3080 and sum(r['candidates'] for r in rows)==143,'Arm totals')
        require(seconds(arm['wall_seconds'])>=sum(r['wall_seconds'] for r in rows),'Arm timing scope')
        arms[name]=dict(videos=10,native_frames=3080,candidates=143,states=dict(states),unavailable_reasons=dict(reasons),
            reference_attempt_reasons=dict(reference_reasons),
            reference_videos=sum(r['reference_frame'] is not None for r in rows),per_video=rows,model_counts=delta,wall_seconds=arm['wall_seconds'])
    require(counts(status['models_final'],loaded)==previous and previous['table_model_attempts']<=100 and previous['lifting_windows_attempted']<=286,'Final counters/budget')
    comparisons=[];unchanged_strict=[]
    for vid in SMOKE_IDS:
        a,b=evidence['strict'][vid],evidence['repair'][vid]
        require(rgb_by_arm['strict'][vid]==rgb_by_arm['repair'][vid] and a['image_identity']['rgb_sequence_sha256']==b['image_identity']['rgb_sequence_sha256'],'Cross-arm RGB or PTS differs')
        item=dict(video_id=vid,**compare_windows(a,b));comparisons.append(item)
        selected=b['reference']['selected_frame_id']
        if selected is not None and selected==a['reference']['selected_frame_id']:
            chosen=b['reference']['attempts'][-1]
            if chosen['branch']=='strict':
                same_inputs=(a['reference']['attempts'][-1]['keypoints_xy']==chosen['keypoints_xy'] and a['reference']['attempts'][-1]['visibility']==chosen['visibility'] and close_tree(a['registration'],b['registration']))
                if same_inputs:
                    require(item['state_transitions'].get('inferred->unavailable',0)==0 and not item['xyz_not_within_tolerance'],'Unchanged strict path numerical divergence')
                unchanged_strict.append(dict(video_id=vid,same_reference_and_strict_branch=True,same_recorded_model_inputs=same_inputs,comparison=item))
    require(sha(PRIOR/'batch_status.json')==PRIOR_STATUS_SHA,'Prior fixed10 baseline identity changed')
    prior=load(PRIOR/'batch_status.json');require(prior['completed'] is True and [v['video_id'] for v in prior['videos']]==SMOKE_IDS,'Prior scope differs')
    historical=[]
    for old in prior['videos']:
        vid=old['video_id'];folder=PRIOR/'videos'/vid
        require(sha(folder/'evidence.json')==old['evidence_sha256'] and sha(folder/'rgb_frames.jsonl')==old['rgb_hashes_sha256'],'Prior evidence changed')
        old_evidence=load(folder/'evidence.json');new=evidence['strict'][vid]
        historical.append(dict(video_id=vid,rgb_rows_equal=lines(folder/'rgb_frames.jsonl')==rgb_by_arm['strict'][vid],
            selected_reference_equal=old_evidence['reference']['selected_frame_id']==new['reference']['selected_frame_id'],**compare_windows(old_evidence,new)))
    for path,digest in input_hashes.items():require(sha(run/path)==digest,'Output changed during verification')
    samples=lines(run/'resource_samples.jsonl');require(len(samples)==status['resource_samples'],'Resource sample count differs')
    require(status['resource_observed_peaks']=={k:max((s[k] for s in samples if k in s),default=None) for k in ('VmRSS_mb','VmHWM_mb','device_memory_used_mb','device_gpu_utilization_percent')},'Resource summary differs')
    return dict(schema='reference_result_independent_review.v1',passed=True,protocol_sha256=PROTOCOL_SHA,payload_manifest_sha256=PAYLOAD_SHA,
        run_root=str(run),actual_input_hashes=input_hashes,arms=arms,cross_arm_candidate_comparison=comparisons,
        strict_path_unchanged_checks=unchanged_strict,prior_strict_comparison=historical,
        newly_available_reference_videos=[v for v in SMOKE_IDS if evidence['strict'][v]['reference']['selected_frame_id'] is None and evidence['repair'][v]['reference']['selected_frame_id'] is not None],
        execution=ex,model_counts=previous,model_timing_seconds=status['models_final']['timing_seconds'],resource_observed_peaks=status['resource_observed_peaks'],resource_scope=status['resource_scope'],tolerances=TOLERANCES,
        verified_runtime_sources={r['path']:r['sha256'] for r in manifest['files'] if r['path'].endswith(('/evidence.py','/models.py','/geometry.py','/source_assets.json','/server_reference_batch.py'))},
        mask_consumption_evidence='Raw/effective selected-reference and lifting_input submission records match recomputed frozen geometry, bound to sealed actual PublicModels.predict_positions/pack_windows consumer source. No independent GPU input tensor dump was captured.',
        prior_scope='Only original fixed10 same143 candidate outputs; no other111/protected payload',labels_read=False,event_scoring=False,model_calls=0,
        limits=['inferred means finite computation, not physically correct 3D','Two-arm evidence extraction cost is not complete event inference FPS',
                'Ordinary unavailable candidates remain retained; execution errors cannot become successful missing rows',
                'Same-token XYZ comparisons across repaired references may differ legitimately; numerical closeness is not physical accuracy',
                'Old ball-cache per-frame RGB identity was not recorded; this checks actual new arms and previous fixed10 evidence RGB only'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-root',type=Path,required=True);ap.add_argument('--run-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    require(not a.output.exists(),'Preserve previous result review')
    report=dict(schema='reference_result_independent_review.v1',passed=False,argv=sys.argv,verifier_sha256=sha(Path(__file__)),started_utc=datetime.now(timezone.utc).isoformat())
    try:report.update(verify(a.bundle_root.resolve(),a.run_root.resolve()));report['exit_code']=0
    except BaseException:report.update(exit_code=1,traceback=traceback.format_exc())
    report['finished_utc']=datetime.now(timezone.utc).isoformat();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:report.get(k) for k in ('passed','exit_code','newly_available_reference_videos','traceback')},ensure_ascii=False))
    return report['exit_code']

if __name__=='__main__':raise SystemExit(main())

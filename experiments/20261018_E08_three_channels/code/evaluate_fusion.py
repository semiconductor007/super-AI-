"""Evaluate one fixed fusion, using annotations only after predictions are written."""
import argparse,collections,datetime,hashlib,importlib.util,json,pathlib,time
import numpy as np
from analyze_channels import targets,metric,read,save


def errors(predictions,truth,confidence):
    values=[]
    for f in sorted(truth):
        if f>=len(predictions):continue
        p=predictions[f]
        values.append(float(np.linalg.norm(np.array([p['x'],p['y']])-truth[f])) if p and p['conf']>=confidence else None)
    return values


def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    mapping=read(a.mapping/'mapping_and_coverage.json')
    assert mapping['mapping_supported'] and mapping['complementarity_passes_predeclared_10_frames_3_sources']
    spec=importlib.util.spec_from_file_location('fixed_fusion',a.module);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    manifest=read(a.manifest);results={};all_errors={p:{'baseline':[],'candidate':[]} for p in ['.7','.75']};saved=[]
    save(a.output/'protocol.json',{'at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'fusion_source_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),'mapping_passed':True,
        'one_prototype':'equal mean in same real frame, unchanged.7centroid; no GT-based choice',
        'confidence_checks':[.7,.75],'no_new_last_physical_frame_prediction':True,'training':0,'public_used':False})
    # First write every candidate prediction, without consulting any ball annotations.
    for video in manifest['videos']:
        vid=video['video_id'];heat=np.load(a.capture/vid/'heatmaps.npy',mmap_mode='r');points=np.load(a.capture/vid/'decoded_channels.npy');n=len(heat);output=[];original=[];seconds=0.
        for f in range(n-1):
            windows={end:heat[end] for end in range(max(0,f),min(n,f+3))}
            started=time.perf_counter();q,sources=module.same_frame_heat(windows,f);p=module.decode(q,512,288);seconds+=time.perf_counter()-started
            output.append(p);point=points[f+1,1]
            original.append({'x':float(point[0]),'y':float(point[1]),'conf':float(point[2])} if np.isfinite(point[:2]).all() else None)
        file=a.output/(vid+'_predictions.json');save(file,{'video_id':vid,'candidate':output,'baseline':original,'domain':'512x288 heatmap coordinates'})
        saved.append({'video':video,'file':file,'fusion_cpu_sec':seconds})
    save(a.output/'predictions_sealed_before_GT.json',{'at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'files':{v['file'].name:hashlib.sha256(v['file'].read_bytes()).hexdigest() for v in saved}})
    for row in saved:
        video=row['video'];vid=video['video_id'];truth,ambiguous=targets(video);pred=read(row['file']);details={}
        for name,confidence in [('.7',.7),('.75',.75)]:
            b=errors(pred['baseline'],truth,confidence);c=errors(pred['candidate'],truth,confidence)
            gain=sum((bb is None or bb>3) and cc is not None and cc<=3 for bb,cc in zip(b,c))
            loss=sum(bb is not None and bb<=3 and (cc is None or cc>3) for bb,cc in zip(b,c))
            details[name]={'baseline':metric(b),'candidate':metric(c),'gained_frames':gain,'lost_frames':loss,'net_hits':gain-loss}
            all_errors[name]['baseline'].extend(b);all_errors[name]['candidate'].extend(c)
        results[vid]={'metrics':details,'fusion_CPU_sec':row['fusion_cpu_sec'],'fusion_frames':len(pred['candidate'])}
    summary={confidence:{'baseline':metric(v['baseline']),'candidate':metric(v['candidate']),
        'gained_frames':sum(r['metrics'][confidence]['gained_frames'] for r in results.values()),
        'lost_frames':sum(r['metrics'][confidence]['lost_frames'] for r in results.values()),
        'per_source_net':{k:r['metrics'][confidence]['net_hits'] for k,r in results.items()}} for confidence,v in all_errors.items()}
    save(a.output/'summary.json',{'summary':summary,'per_source':results,'same_source_exploration_not_independent_validation':True,
        'no_landing_event_or_false_positive_claims':True,'full_system_FPS_measured':False})
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','capture','mapping','module','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

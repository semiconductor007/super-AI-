"""Complete official runs, numerical comparison and original-file integrity."""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_sg_timefit'
DATA=ROOT/'participant/pingpang/public_data'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.table_contact_v2.events import detect_events
from participant.table_contact_v2.wrists import WristFilter
from participant.contact_lazy_v3.scheduling import lazy_nms


def main():
    assert (EXP/'logs/full.exit_code.txt').read_text().strip()=='0'
    results={};status={}
    for name,out in [('control',EXP/'runs/full_control/outputs'),('lazy',EXP/'runs/full_lazy/outputs/pingpang')]:
        p=subprocess.run([sys.executable,str(ROOT/'experiments/blurball_20260929/code/scoring/score.py'),'--manifest',str(DATA/'manifest.json'),'--gt',str(DATA/'gt_public.jsonl'),'--predictions',str(out/'predictions.jsonl'),'--run-status',str(out/'run_status.json'),'--output',str(out/'score.json')],text=True,capture_output=True)
        assert p.returncode==0,p.stderr
        score=json.loads((out/'score.json').read_text());results[name]=dict(metrics=score['aggregate_event_metrics'],scores=score['scores'],performance=score['performance'],per_angle=score['per_angle'])
        status[name]=json.loads((out/'run_status.json').read_text());assert status[name]['status']=='ok' and status[name]['validation']['n_errors']==0
    bb=json.loads((EXP/'runs/full_lazy/outputs/basketball/run_status.json').read_text());assert bb['status']=='ok' and bb['validation']['n_errors']==0
    def load(path):return [json.loads(line) for line in path.read_text().splitlines()]
    old=load(EXP/'runs/full_control/outputs/predictions.jsonl');new=load(EXP/'runs/full_lazy/outputs/pingpang/predictions.jsonl')
    pairs={(p['video_id'],p['frame_id']):p for p in old};other={(p['video_id'],p['frame_id']):p for p in new}
    shifts=[float(np.hypot(p['x']-other[k]['x'],p['y']-other[k]['y'])) for k,p in pairs.items() if k in other]
    numerical=dict(prediction_rows_exactly_equal=old==new,event_video_frame_sets_equal=set(pairs)==set(other),max_coordinate_difference_pixels=max(shifts,default=0),baseline_events=len(old),lazy_events=len(new))
    cfg=json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text());wrist=WristFilter.__new__(WristFilter);wrist.config=cfg['pose']
    rows=[]
    for v in json.loads((DATA/'manifest.json').read_text())['videos']:
        vid=v['video_id'];base=EXP/'runs/full_control/outputs';out=EXP/'runs/full_lazy/outputs/pingpang'
        prior=json.loads((base/'diagnostics'/f'{vid}_events.json').read_text());saved=json.loads((out/'diagnostics'/f'{vid}_events.json').read_text())
        # Genuine baseline pose cache gives an exact isolated scheduling test.
        raw=load(base/'diagnostics'/f'{vid}_track.jsonl');d=prior['diagnostics'];poses={int(k):r for k,r in d['candidate_filter']['poses'].items()}
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw]);candidates=[]
        def capture(c):candidates.extend(c);return c,{}
        detect_events(a,d['table_bounds'],'independent_wrists',capture)
        def infer(c):return {p['frame_id']:poses[p['frame_id']] for p in c}
        def classify(c,pose):
            kept,detail=wrist.filter_with_poses([c],pose,(v['width'],v['height']));return bool(kept),detail['evidence'][0]
        events,_=lazy_nms(candidates,infer,classify,4,6);assert events==prior['events'],vid
        query=saved['diagnostics']['candidate_filter'];full=d['candidate_filter']
        rows.append(dict(video_id=vid,scheduling_replay_exactly_equal=True,baseline_pose_frames=full['pose_frames'],lazy_pose_frames=query['pose_frames'],baseline_pose_seconds=full['pose_seconds'],lazy_pose_seconds=query['pose_seconds']))
    results['numerical_comparison']=numerical;results['pose_scheduling']=dict(old_frames=sum(r['baseline_pose_frames'] for r in rows),new_frames=sum(r['lazy_pose_frames'] for r in rows),old_seconds=sum(r['baseline_pose_seconds'] for r in rows),new_seconds=sum(r['lazy_pose_seconds'] for r in rows),rows=rows)
    (EXP/'analysis/full_comparison.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    files=[];changed=[];missing=[]
    with zipfile.ZipFile(ROOT/'participant.zip') as z:
        for info in z.infolist():
            if info.is_dir():continue
            name=info.filename
            if not info.flag_bits&0x800:
                try:name=name.encode('cp437').decode('utf-8')
                except UnicodeError:pass
            path=ROOT/name
            if not path.is_file():missing.append(name);continue
            original=hashlib.sha256(z.read(info)).hexdigest();actual=hashlib.sha256(path.read_bytes()).hexdigest()
            files.append(dict(path=name,sha256=actual,original_sha256=original,unchanged=actual==original))
            if original!=actual:changed.append(name)
    audit=dict(original_files=len(files),changed=changed,missing=missing,files=files)
    (EXP/'analysis/official_original_hash_check.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));assert not changed and not missing
    print(json.dumps({k:dict(metrics=results[k]['metrics'],scores=results[k]['scores'],performance=results[k]['performance']) for k in ('control','lazy')},ensure_ascii=False,indent=2))
    print('NUMERICAL',json.dumps(numerical),flush=True);print('POSE',{k:v for k,v in results['pose_scheduling'].items() if k!='rows'},flush=True);print('ORIGINAL',len(files),'unchanged')


if __name__=='__main__':main()

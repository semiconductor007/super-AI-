"""Full official-flow results and exact-track causal ablations; no training."""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_contact_geometry'
DATA=ROOT/'participant/pingpang/public_data'
sys.path.insert(0,str(ROOT/'participant/pingpang'));sys.path.insert(0,str(EXP/'code'))
from participant.table_contact_v2.events import detect_events
from participant.table_contact_v2.wrists import WristFilter
from evaluate_cached import summarize
from score import load_events


def main():
    joint=EXP/'logs/full.exit_code.txt'
    if joint.exists():assert joint.read_text().strip()=='0'
    else:print('JOINT STILL RUNNING; collecting completed pingpang results only',flush=True)
    rows=[]
    for name,out in [('baseline_control',EXP/'runs/baseline_control/outputs'),('full_candidate',EXP/'runs/full_candidate/outputs/pingpang')]:
        args=[sys.executable,str(ROOT/'experiments/blurball_20260929/code/scoring/score.py'),'--manifest',str(DATA/'manifest.json'),'--gt',str(DATA/'gt_public.jsonl'),'--predictions',str(out/'predictions.jsonl'),'--run-status',str(out/'run_status.json'),'--output',str(out/'score.json')]
        p=subprocess.run(args,text=True,capture_output=True);assert p.returncode==0,p.stderr
        score=json.loads((out/'score.json').read_text());print(name,json.dumps(dict(metrics=score['aggregate_event_metrics'],scores=score['scores'],performance=score['performance']),ensure_ascii=False),flush=True)
        rows.append(dict(name=name,**score['aggregate_event_metrics'],accuracy=score['scores']['accuracy_out_of_75'],speed=score['scores']['performance_out_of_25'],total=score['scores']['total_out_of_100'],fps=score['performance']['primary_fps']))
    (EXP/'analysis/full_comparison.json').write_text(json.dumps(rows,indent=2))
    full=EXP/'runs/full_candidate/outputs/pingpang';videos=json.loads((DATA/'manifest.json').read_text())['videos']
    gt=load_events(DATA/'gt_public.jsonl',{v['video_id']:v for v in videos},ground_truth=True)
    config=json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text())
    wrist=WristFilter.__new__(WristFilter);wrist.config=config['pose']
    records={mode:[] for mode in ('baseline','independent_sides','independent_wrists')};diagnostics=[]
    for v in videos:
        vid=v['video_id'];raw=[json.loads(line) for line in (full/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        saved=json.loads((full/'diagnostics'/f'{vid}_events.json').read_text());d=saved['diagnostics']
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        poses={int(k):row for k,row in d['candidate_filter']['poses'].items()}
        size=(v['width'],v['height']) if 'width' in v else (1920,1080)
        row=dict(video_id=vid)
        for mode in records:
            callback=(lambda c:wrist.filter_with_poses(c,poses,size)) if mode=='independent_wrists' else None
            events,details=detect_events(a,d['table_bounds'],mode,callback)
            if mode=='independent_wrists':assert events==saved['events'],vid
            row[mode]=details
            records[mode].extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        diagnostics.append(row)
    out=EXP/'analysis/full_track_ablations';out.mkdir(exist_ok=True);summary={}
    for mode,events in records.items():
        path=out/f'{mode}_predictions.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        result=summarize(path,videos,gt);(out/f'{mode}_score_accuracy_only.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));summary[mode]=dict(accuracy=result['accuracy_out_of_75'],totals=result['totals'],per_angle=result['per_angle'])
    (out/'diagnostics_summary.json').write_text(json.dumps(diagnostics,indent=2))
    (EXP/'analysis/paired_full_tracks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print('PAIRED',json.dumps(summary,ensure_ascii=False),flush=True)
    files=[];missing=[];changed=[]
    with zipfile.ZipFile(ROOT/'participant.zip') as archive:
        for info in archive.infolist():
            if info.is_dir():continue
            name=info.filename
            if not info.flag_bits&0x800:
                try:name=name.encode('cp437').decode('utf-8')
                except UnicodeError:pass
            path=ROOT/name
            if not path.exists():missing.append(name);continue
            expected=hashlib.sha256(archive.read(info)).hexdigest();actual=hashlib.sha256(path.read_bytes()).hexdigest()
            files.append(dict(path=name,sha256=actual,original_sha256=expected,unchanged=actual==expected))
            if actual!=expected:changed.append(name)
    check=dict(original_files=len(files),missing=missing,changed=changed,files=files)
    (EXP/'analysis/official_original_hash_check.json').write_text(json.dumps(check,ensure_ascii=False,indent=2));assert not missing and not changed,check
    print('ORIGINAL',len(files),'unchanged',flush=True)


if __name__=='__main__':main()

"""Verify transferred evidence and compare frozen historical predictions locally."""
import hashlib,json,tarfile,math
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    receipt=load(EXP/'delivery/acceptance_v001_results_receipt.json')
    archive=EXP/'delivery/acceptance_v001_results.tar.gz'
    assert archive.stat().st_size==receipt['bytes']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
    destination=EXP/'delivery/acceptance_v001_evidence';destination.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        members=tar.getmembers();assert len(members)==receipt['files']
        manifest=json.load(tar.extractfile('analysis/acceptance_collection_v001/manifest.json'))['files']
        for m in members:
            assert m.isfile() and not m.name.startswith('/')
            target=(destination/m.name).resolve();assert target.is_relative_to(destination.resolve())
            data=tar.extractfile(m).read()
            if m.name in manifest:
                entry=manifest[m.name];assert len(data)==entry['bytes']
                assert hashlib.sha256(data).hexdigest()==entry['sha256'],m.name
            else:assert m.name=='analysis/acceptance_collection_v001/manifest.json'
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.read_bytes()==data,target
            else:target.write_bytes(data)
    old=EXP.parent/'20261016_gap_speed/runs/full_v001/V2_A/predictions.jsonl'
    historical=[json.loads(line) for line in old.read_text(encoding='utf-8').splitlines()]
    runs={}
    for name,relative in (
        ('first_acceptance','acceptance_v001/joint/pingpang'),
        ('repeat410','speed_alignment_v001/opencv410_repeat'),
        ('repeat411_A','speed_alignment_v001/opencv411_A'),
        ('repeat411_B','speed_alignment_v001/opencv411_B'),
        ('joint_recheck_v001','joint_recheck_v001/joint/pingpang'),
        ('joint_recheck_v002','joint_recheck_v002/joint/pingpang')):
        p=destination/'runs'/relative;s=load(p/'run_status.json')
        current=[json.loads(line) for line in (p/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        equal=current==historical
        runs[name]={'performance':s['performance'],'timing':s['timing'],'validation':s['validation'],
                    'equal_to_historical_V2_A':equal,'status':s['status']}
        identities=lambda data:[(x['video_id'],x['frame_id']) for x in data]
        same_events=identities(current)==identities(historical)
        runs[name]['event_ids_equal_to_historical']=same_events
        if same_events:
            runs[name]['max_coordinate_distance_to_historical_pixels']=max(math.hypot(a['x']-b['x'],a['y']-b['y']) for a,b in zip(current,historical))
        assert s['status']=='ok' and s['validation']['n_errors']==0
    for name in ('joint_recheck_v001','joint_recheck_v002'):
        p=destination/'runs'/name;runs[name]['scores']=load(p/'public_score.json')['scores']
        runs[name]['resource_scope']=load(p/'resource_samples.json')['scope']
        runs[name]['joint_status']=load(p/'run_status.json')['status']
    summary={'archive':receipt,'verified_members':len(members),'runs':runs,
             'historical_prediction_source':str(old),'all_predictions_equal_to_historical':all(r['equal_to_historical_V2_A'] for r in runs.values()),
             'causal_conclusion':'First 43 FPS cause unproven; OpenCV alone cannot explain it because 4.10 repeat was 50.6 FPS. No algorithm or threshold changes.'}
    (EXP/'analysis/acceptance_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'verified_members':len(members),'all_predictions_equal_to_historical':summary['all_predictions_equal_to_historical'],'runs':{k:v['performance']['infer_fps'] for k,v in runs.items()}},ensure_ascii=False))
if __name__=='__main__':main()

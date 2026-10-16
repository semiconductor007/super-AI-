"""Seal local preparation and produce a server bundle without models/videos."""
import ast,hashlib,json,tarfile
from common import ROOT,EXP,VERSION,read,dump,sha,now

def main():
    lockpath=EXP/'analysis/source_lock.json'
    if lockpath.exists():raise FileExistsError(lockpath)
    checks=read(EXP/'analysis/local_checks.json');replay=read(EXP/'analysis/cache_replay.json')
    assert checks['status']=='ok' and len(checks['checks'])==13
    assert replay['status']=='ok' and replay['predictions_semantically_exact'] and replay['videos']==15
    parent=ROOT/'experiments/20261016_gap_speed/versions/v002'
    old=read(parent/'source_manifest.json')['sources']
    for rel,h in old.items():
        assert sha(parent/rel)==h and sha(VERSION/rel)==h,rel
    delivery=ROOT/'experiments/20261016_gap_v002_delivery/delivery/gap_v002_85.17_20261016.zip'
    assert sha(delivery)=='59a54aafbb2d8d945384a3c9eac7f08a1052b5dd8eae6e10353c278b9bd16c9b'
    files=[]
    for top in ('code','versions'):
        for p in (EXP/top).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or 'weights' in p.parts or 'public_data' in p.parts:continue
            if p.name=='runtime_dependencies.zip':continue
            if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'))
            files.append(p)
    files.extend([EXP/'protocol.json',EXP/'EXTERNAL_ASSETS.json',EXP/'analysis/split.json'])
    lock=dict(created_at=now(),files={p.relative_to(EXP).as_posix():sha(p) for p in sorted(files)},
              parent_files_verified=len(old),parent_manifest_sha256=sha(parent/'source_manifest.json'),
              external_assets='EXTERNAL_ASSETS.json',no_new_production_solution=True)
    dump(lockpath,lock)
    data=read(EXP/'prepared/dataset.json');from extract import local_events
    import sys
    from common import TASK
    sys.path.insert(0,str(TASK));from participant.event_verifier_v001.interval_loss import clusters
    assigned={};sampling_exclusions=[]
    for v in data['videos']:
        ids=set()
        for frames in v['continuous_segments']:
            events,unknown,excluded=local_events(v,frames);groups,removed=clusters(events,unknown)
            for g in groups:
                for event in g['events']:
                    assert event['event_id'] not in ids,(v['video_id'],event['event_id']);ids.add(event['event_id'])
            sampling_exclusions.extend(dict(video_id=v['video_id'],**row) for row in excluded)
        assigned[v['video_id']]=len(ids)
    receipt=dict(status='local_ready_for_server_pilot',completed_at=now(),source_lock_sha256=sha(lockpath),
        dataset_sha256=sha(EXP/'prepared/dataset.json'),valid_canonical_frames=sum(q['valid'] for v in data['videos'] for q in v['mapping']),
        segments=sum(len(v['continuous_segments']) for v in data['videos']),supervised_events_assigned_to_segments=sum(assigned.values()),
        segmentation_exclusions=sampling_exclusions,per_video_supervised_events=assigned,
        parent_replay=replay,contract_checks=len(checks['checks']),parent_134_files_unchanged=True,delivery_zip_unchanged=True,
        real_data_training_runs=0,pretrained_model_forwards=0,server_connections=0,confirmation_evaluated=False,
        pending='Actual GPU feature extraction on 154 clips, two CPU pilot trainings, development comparison; no final event policy adopted')
    dump(EXP/'analysis/ready_receipt.json',receipt)
    folder=EXP/'delivery';folder.mkdir(exist_ok=True);archive=folder/'event_verifier_local_ready.tar.gz'
    if archive.exists():raise FileExistsError(archive)
    extras=[lockpath,EXP/'analysis/ready_receipt.json',EXP/'analysis/data_preparation.json',EXP/'analysis/cache_replay.json',
            EXP/'analysis/local_checks.json',EXP/'prepared/dataset.json']
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(set(files+extras)):tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    dump(folder/'receipt.json',dict(sha256=sha(archive),bytes=archive.stat().st_size,
        contents='Complete small source snapshot, canonical mapping and interval labels, frozen configs/receipts; no videos, weights, public GT or secrets'))
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('per_video_supervised_events','parent_replay','segmentation_exclusions')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

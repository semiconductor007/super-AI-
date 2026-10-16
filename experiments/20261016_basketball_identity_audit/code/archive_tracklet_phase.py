"""Archive small original evidence and normalized console logs; keep bulky outputs outside Git."""
import argparse, datetime, hashlib, json, pathlib, shutil

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))

def main(a):
    target=a.experiment/'analysis'/a.name; target.mkdir(parents=True,exist_ok=False)
    stages={
        'L1_uniform_pilot':a.root/'tracklet_link/L1_fixed_pilot',
        'L2_stream_pilot':a.root/'tracklet_link/L2_stream_pilot',
        'features_uniform':a.root/'calibration_tracking/tracklets_sparse_R2',
        'features_stream':a.root/'calibration_tracking/tracklets_stream_R2',
        'D1_cal':a.root/'calibration_tracking/D1_A',
        'runtime_verify':a.root/'tracklet_link/runtime_verify',
        'D1_L2_cal':a.root/'tracklet_link/D1_L2_cal',
        'D1_L2_dev':a.root/'tracklet_link/D1_L2_dev',
    }
    evidence=[]; completed=[]
    for label,source in stages.items():
        if not (source/'process.json').exists(): continue
        process=read(source/'process.json')
        if 'exit_code' not in process: continue
        dest=target/label; dest.mkdir(); completed.append({'stage':label,'source':str(source),'process':process})
        for p in source.glob('*.json'):
            if p.name in ['tracklets.json','samples.json']: continue
            assert p.stat().st_size<2_000_000
            shutil.copy2(p,dest/p.name)
            evidence.append({'source':str(p),'archive':str((dest/p.name).relative_to(target)),
                             'sha256':sha(p),'bytes':p.stat().st_size})
    for label,path in {
        'D1_cal':a.root/'detector_training/launch_D1_cal',
        'runtime_verify':a.root/'tracklet_link/launch_runtime_verify',
        'D1_L2_cal':a.root/'tracklet_link/launch_D1_L2_cal',
        'D1_L2_dev':a.root/'tracklet_link/launch_D1_L2_dev',
    }.items():
        if not path.exists() or not (target/label).exists(): continue
        for p in path.iterdir():
            if p.name=='launch.json':
                shutil.copy2(p,target/label/'launch.json')
                evidence.append({'source':str(p),'archive':f'{label}/launch.json','sha256':sha(p),'bytes':p.stat().st_size})
            elif p.suffix=='.log':
                raw=p.read_bytes()
                try: content=raw.decode('utf-8'); encoding='utf-8'
                except UnicodeDecodeError: content=raw.decode('gb18030'); encoding='gb18030'
                converted=target/label/(p.stem+'_console.txt')
                content=content.replace('\r\n','\n').replace('\r','\n')
                converted.write_text(content,encoding='utf-8',newline='\n')
                evidence.append({'source':str(p),'archive':str(converted.relative_to(target)),'raw_sha256':sha(p),
                                 'raw_bytes':len(raw),'source_encoding':encoding,'archive_sha256':sha(converted),
                                 'archive_line_endings':'LF'})
    (target/'archive_manifest.json').write_text(json.dumps({'created_at':datetime.datetime.now().astimezone().isoformat(),
        'stages':completed,'files':evidence,'scope':'small evidence only; full predictions and embeddings remain at source paths',
        'initial_pilot_console':'Direct exec tool output, not independently captured to a raw console file',
        'holdout_used':False},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'archive':str(target),'stages':len(completed),'files':len(evidence)},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','experiment']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--name',required=True)
    main(p.parse_args())

"""Archive completed detector/calibration evidence; large assets remain external and hashed."""
import argparse,datetime,hashlib,json,pathlib,re,shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); assets=[]
    groups=[('training',a.root/'detector_training/D1_fixed20_resume1',['process.json','protocol.json','checkpoint.json','resume_effective.json']),
        ('export',a.root/'models/D1_trained_export',['process.json','export_report.json']),
        ('D1_A_dev',a.root/'runs/D1_A_dev',['process.json','protocol.json','verification.json','metrics.json']),
        ('D1_R2_dev',a.root/'runs/D1_R2_dev_utf8',['process.json','protocol.json','verification.json','comparison.json','integrity_before.txt','integrity_after.txt']),
        ('cal_A',a.root/'calibration_tracking/A_original_resume1',['process.json','protocol.json','verification.json','metrics.json']),
        ('cal_R2',a.root/'calibration_tracking/R2_fixed',['process.json','protocol.json','verification.json','comparison.json','integrity_before.txt','integrity_after.txt'])]
    for label,directory,names in groups:
        assert read(directory/'process.json')['exit_code']==0
        for name in names:
            p=directory/name; shutil.copyfile(p,a.output/(label+'_'+name)); assets.append(p)
    p=a.root/'detector_training/D1_fixed20_resume1/fit/results.csv'
    assert len(p.read_text(encoding='utf-8').splitlines())==21
    shutil.copyfile(p,a.output/'training_results.csv'); assets.append(p)
    for name in ['runtime_D1_verification.json','runtime_D1_R2_verification.json','package_D1_report.json']:
        p=a.root/name; shutil.copyfile(p,a.output/name); assets.append(p)
    for name in ['collect_tracking_calibration_completed_resume_source.py','run_reid_before_utf8_fix.py']:
        p=a.root/name; shutil.copyfile(p,a.output/name); assets.append(p)
    failed=a.root/'runs/D1_R2_dev/failure_receipt.json'; shutil.copyfile(failed,a.output/'D1_R2_startup_failure.json'); assets.append(failed)
    for name in ['launch_D1_resume1','launch_D1_export','launch_D1_dev','launch_D1_R2_dev','launch_D1_R2_dev_utf8']:
        directory=a.root/'detector_training'/name
        for p in directory.glob('*'):
            assert p.is_file()
            content=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',p.read_text(encoding='utf-8',errors='replace'))
            content='\n'.join(s.rstrip() for s in content.splitlines()).rstrip()+'\n'
            (a.output/(name+'_'+p.name.replace('.log','.txt'))).write_text(content,encoding='utf-8'); assets.append(p)
    for p in [a.root/'detector_training/D1_fixed20_resume1/fit/weights/best.pt',a.root/'models/D1_trained_export/player_d1.onnx',
        a.root/'runs/D1_A_dev/detections.jsonl',a.root/'runs/D1_A_dev/predictions.jsonl',a.root/'runs/D1_R2_dev_utf8/R_ReID_predictions.jsonl',
        a.root/'calibration_tracking/A_original_resume1/detections.jsonl',a.root/'calibration_tracking/R2_fixed/R_ReID_predictions.jsonl']:
        assets.append(p)
    save(a.output/'asset_locations.json',[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in assets])
    save(a.output/'snapshot.json',{'at':datetime.datetime.now().astimezone().isoformat(),'D1_training_completed_epochs':20,
        'dev_frames':6750,'cal_frames':9000,'holdout_used':False,'official_score':False,
        'GPU_batch':'separate server process; not completed by this snapshot','preserved_startup_failure':True})
    print('Archived completed D1/calibration evidence',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

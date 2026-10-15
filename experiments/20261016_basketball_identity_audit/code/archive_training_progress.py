"""One explicit nonfinal training snapshot with completed CPU controls and live-PID evidence."""
import argparse,datetime,hashlib,json,pathlib,re,shutil

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    training=a.root/'reid_training/R2_fixed20'; history=read(training/'history.json')
    protocol=read(training/'protocol.json'); live=read(a.root/'training_live_snapshot.json')
    assert 'train_reid.py' in live['process']['CommandLine'] and 'R2_fixed20' in live['process']['CommandLine']
    assert sha(pathlib.Path(__file__).with_name('train_reid.py'))==protocol['script_sha256']
    assert 'exit_code' not in read(training/'process.json'),'Use a final archive for a terminal run'
    pairs=[('GPU_preflight',a.root/'GPU_preflight_v1',['report.json','pip_freeze.txt','basketball_check_env.txt','pingpang_check_env.txt']),
        ('initial_comparison',a.root/'detector_initialization_comparison',['process.json','summary.json','named_weights.json','interpretation.json']),
        ('initial_calibration',a.root/'detector_initial_calibration_cpu',['process.json','initial_calibration.json']),
        ('initial_calibration80',a.root/'detector_initial_calibration_coco80_cpu',['process.json','initial_calibration.json']),
        ('transfer_failed',a.root/'detector_transfer_audit',['process.json']),
        ('transfer',a.root/'detector_transfer_audit_v2',['process.json','summary.json']),
        ('training',training,['process.json','protocol.json','calibration_epoch00.json'])]
    paths=[]
    for prefix,directory,names in pairs:
        for name in names:
            p=directory/name; assert p.is_file(),p
            shutil.copyfile(p,a.output/f'{prefix}_{name}'); paths.append(p)
    for entry in history:
        p=training/f'calibration_epoch{entry["epoch"]:02d}.json'
        shutil.copyfile(p,a.output/p.name); paths.append(p)
    save(a.output/'training_history_snapshot.json',history); save(a.output/'training_live_snapshot.json',live)
    for relative in ['reid_io_profile.json','reid_io_profile.txt','detector_pilot_data/data_coco80.yaml']:
        p=a.root/relative
        if p.suffix=='.txt': (a.output/p.name).write_text(p.read_text(encoding='utf-8').rstrip()+'\n',encoding='utf-8')
        else: shutil.copyfile(p,a.output/p.name)
        paths.append(p)
    for name in ['install_training_localwheel.log','install_ultralytics_cpu.log','GPU_preflight_v1.log',
        'compare_detector_initialization.log','validate_initial_cpu.log','validate_initial_coco80_cpu.log',
        'audit_detector_transfer.log','audit_detector_transfer_v2.log','train_reid_R2_fixed20.log']:
        p=a.root/name; text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',p.read_text(encoding='utf-8'))
        (a.output/(p.stem+'_console_snapshot.txt')).write_text('\n'.join(x.rstrip() for x in text.splitlines())+'\n',encoding='utf-8')
        paths.append(p)
    one=read(a.root/'detector_initial_calibration_cpu/initial_calibration.json')['metrics']
    eighty=read(a.root/'detector_initial_calibration_coco80_cpu/initial_calibration.json')['metrics']
    assert one==eighty,'Record any descriptor effect before choosing a detector pilot'
    save(a.output/'snapshot.json',{'captured_at':datetime.datetime.now().astimezone().isoformat(),
        'our_ReID_training_runs_started':1,'completed_epochs_at_snapshot':len(history),'training_terminal':False,
        'model_checkpoint_not_finalized':True,'train_source_unchanged':True,'holdout_accessed':False,'detector_training_runs':0,
        'initial_calibration_descriptor_metrics_identical':True,'console_copy_normalization':'ANSI and trailing whitespace removed; raw logs retained',
        'assets':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in paths]})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['root','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())

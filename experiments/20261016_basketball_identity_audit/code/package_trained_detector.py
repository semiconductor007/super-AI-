"""Package an independent, completed D1 model; preserve all original weights."""
import argparse,hashlib,json,pathlib,shutil

def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main(a):
    report=read(a.model.with_name('export_report.json')); checkpoint=read(a.training/'checkpoint.json')
    assert read(a.training/'process.json')['exit_code']==read(a.model.with_name('process.json'))['exit_code']==0
    assert report['completed_epochs']==checkpoint['completed_epochs']==20
    assert report['checkpoint_sha256']==checkpoint['sha256'] and report['class_count']==80
    assert not report['dev_or_holdout_accessed'] and sha(a.model)==report['onnx_sha256']
    destination=a.task_root/'participant/weights/player_basketball_D1.onnx'
    if destination.exists(): assert sha(destination)==sha(a.model),'Keep existing different D1 weights'
    else: shutil.copyfile(a.model,destination)
    card={'entrypoint':'participant.bb_detector_finetuned_v1.solution:Solution',
        'weight':'weights/player_basketball_D1.onnx','weight_sha256':sha(destination),'completed_epochs':20,
        'checkpoint_sha256':checkpoint['sha256'],'initial_checkpoint_sha256':report['initial_sha256'],
        'data_frames_sha256':report['data_frames_sha256'],'training_protocol_sha256':report['training_protocol_sha256'],
        'tracking_config_sha256':sha(a.task_root/'participant/configs/bb_low_recovery_v1.json'),
        'selection':checkpoint['selection'],'data':'original train 18 fit games/6 calibration games',
        'head':'COCO80 preserved; classes=[0]','association':'A unchanged','dev_or_holdout_used_for_training':False,
        'GPU_runtime_validated':False,'source':'Ultralytics YOLO26n, initial state numerically compared to official detector',
        'license':'Ultralytics AGPL-3.0 model provenance; do not relabel as MIT'}
    target=a.task_root/'participant/bb_detector_finetuned_v1/model_card.json'
    target.write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding='utf-8')
    a.output.write_text(json.dumps({'card':str(target),'card_sha256':sha(target),'weight':str(destination),'weight_sha256':sha(destination)},indent=2),encoding='utf-8')
    print('Packaged D1 with independent weight and fixed-A model card',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','training','model','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

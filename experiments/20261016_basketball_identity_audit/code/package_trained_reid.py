"""Finalize the prepared runtime only from a completed training and verified export/calibration."""
import argparse,hashlib,json,pathlib,shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(a):
    export=read(a.model.with_name('export_report.json')); retrieval=read(a.retrieval/'retrieval_report.json')
    training=read(a.training/'checkpoint.json')
    assert read(a.training/'process.json').get('exit_code')==0 and training['completed_epochs']==20
    assert export['our_training_runs']==1 and export['completed_epochs']==20
    assert export['checkpoint_sha256']==training['sha256'] and export['selected_epoch']==training['best_epoch']
    assert not export['dev_or_holdout_accessed']
    assert sha(a.model)==export['onnx_sha256']==retrieval['model_sha256']
    assert read(a.retrieval/'process.json')['exit_code']==0
    directory=a.task_root/'participant/bb_reid_finetuned_v1'; path=directory.parent/'weights/osnet_x0_25_basketball_v1.onnx'
    existing=read(directory/'model_card.json')
    assert existing['status']=='awaiting_finished_training' or existing['weight_sha256']==sha(a.model)
    if path.exists(): assert sha(path)==sha(a.model),'Keep an already packaged different candidate'
    else: shutil.copyfile(a.model,path)
    card={'entrypoint':'participant.bb_reid_finetuned_v1.solution:Solution','status':'trained; MOT and full deployment validation required',
        'weight':'weights/osnet_x0_25_basketball_v1.onnx','weight_sha256':sha(path),'our_training_runs':1,
        'completed_epochs':20,'selected_epoch':training['best_epoch'],'source_checkpoint_sha256':export['checkpoint_sha256'],
        'author_initialization':'OSNet_x0_25 MSMT17, author commit f8cd150fdf77e8d9e1ed143b7f308c2c609ded50',
        'training_protocol_sha256':sha(a.training/'protocol.json'),'calibration_rank1':retrieval['rank1'],'calibration_mAP':retrieval['mAP'],
        'scope':'original18 fit games/6 calibration; video-local identities','holdout_used':False,
        'association':'R1 unchanged; only embedding weights change','GPU_runtime_validated':False,
        'license':'MIT; inherited bb_reid_v1 licenses and provenance retained'}
    (directory/'model_card.json').write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding='utf-8')
    a.output.write_text(json.dumps({'card':str(directory/'model_card.json'),'card_sha256':sha(directory/'model_card.json'),
        'deployed_weight':str(path),'weight_sha256':sha(path)},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(card,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','model','training','retrieval','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())

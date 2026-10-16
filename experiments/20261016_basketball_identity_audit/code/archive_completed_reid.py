"""Archive completed R2 evidence and explicit nonterminal D1/calibration recovery snapshots."""
import argparse,datetime,hashlib,json,pathlib,re,shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); paths=[]
    train=a.root/'reid_training/R2_fixed20'; run=a.root/'runs/R2_trained_fixed'
    assert read(train/'process.json')['exit_code']==read(run/'process.json')['exit_code']==0
    assert read(train/'checkpoint.json')['completed_epochs']==20
    groups=[('training',train,['process.json','protocol.json','checkpoint.json','history.json','calibration_epoch00.json','calibration_epoch18.json','calibration_epoch20.json']),
        ('export',a.root/'models/R2_trained_export',['process.json','export_report.json']),
        ('retrieval',a.root/'reid_calibration/R2_trained',['process.json','retrieval_report.json','queries.json']),
        ('MOT',run,['process.json','protocol.json','comparison.json','verification.json','integrity_before.txt','integrity_after.txt']),
        ('review',a.root/'R2_review',['verification.json']),
        ('calibration_input',a.root/'calibration_tracking/input',['process.json','manifest.json','verification.json']),
        ('D1_interrupted',a.root/'detector_training/D1_fixed20',['process.json','protocol.json']),
        ('D1_resume_snapshot',a.root/'detector_training/D1_fixed20_resume1',['process.json','protocol.json','resume_effective.json']),
        ('D1_launch',a.root/'detector_training/launch_D1_resume1',['launch.json']),
        ('cal_interrupted',a.root/'calibration_tracking/A_original',['process.json','protocol.json']),
        ('cal_resume_snapshot',a.root/'calibration_tracking/A_original_resume1',['process.json','protocol.json','progress.json']),
        ('cal_launch',a.root/'calibration_tracking/launch_A_resume1',['launch.json'])]
    for prefix,directory,names in groups:
        for name in names:
            p=directory/name; assert p.is_file(),p
            shutil.copyfile(p,a.output/f'{prefix}_{name}'); paths.append(p)
    for name in ['runtime_R2_verification.json','package_R2_report.json']:
        p=a.root/name; shutil.copyfile(p,a.output/name); paths.append(p)
    source=a.root/'collect_tracking_calibration_before_resume.py'
    shutil.copyfile(source,a.output/'interrupted_cal_collector_source.py'); paths.append(source)
    for name in ['train_reid_R2_fixed20.log','export_R2_trained.log','evaluate_R2_trained.log','run_R2_trained.log',
        'verify_R2_runtime.log','render_R2_review.log','install_ultralytics_training.log']:
        p=a.root/name; text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',p.read_text(encoding='utf-8'))
        (a.output/(p.stem+'_console.txt')).write_text('\n'.join(s.rstrip() for s in text.splitlines()).rstrip()+'\n',encoding='utf-8'); paths.append(p)
    static=[train/'best.pth',a.root/'models/R2_trained_export/osnet_x0_25_basketball.onnx',run/'R_ReID_predictions.jsonl',
        a.root/'calibration_tracking/input/gt.jsonl']
    save(a.output/'asset_locations_at_snapshot.json',[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in [*paths,*static]])
    save(a.output/'snapshot.json',{'at':datetime.datetime.now().astimezone().isoformat(),'R2_completed':True,
        'D1_and_continuous_calibration':'recovery in progress, snapshots are not completion evidence',
        'interruption_evidence':'12:07 original exec sessions unknown; no matching processes found; exit cause unknown',
        'original_outputs_preserved':True,'holdout_accessed':False,'server_or_platform_used':False})
    save(a.output/'video_assets.json',read(a.root/'R2_review/verification.json'))
    data=read(run/'comparison.json')['variants']; table=[]
    for name,r in data.items():
        c=r['combined']; table.append(f'| {name} | {c["Identity"]["IDF1"]*100:.2f}% | {c["CLEAR"]["MOTA"]*100:.2f}% | {c["CLEAR"]["CLR_FN"]} | {c["CLEAR"]["CLR_FP"]} | {c["CLEAR"]["IDSW"]} |')
    (a.root/'R2结果摘要.md').write_text('\n'.join(['# 最终外观模型的固定跟踪对照','',
        '训练20轮，按6场cal mAP选第18轮；9段dev的检测缓存和关联规则保持A/R1不变。不是独立留出或平台成绩。','',
        '| 方案 | IDF1 | 标准MOTA | FN | FP | IDSW |','|---|---:|---:|---:|---:|---:|',*table,'',
        'R2相对A有小幅提升；相对作者外观R1的IDF1只再增约0.66个百分点。检索mAP84.21%不能当跟踪准确率。',
        '9段对照视频完整解码验证、实际新权重入口首帧/重置一致性通过。整体目标尚未达到。'])+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['root','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())

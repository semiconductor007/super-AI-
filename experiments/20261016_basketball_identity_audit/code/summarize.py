"""Small reproducible archive of diagnosis, unsuccessful GMC and training readiness."""
import argparse, hashlib, json, pathlib, shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    a.archive.mkdir(parents=True,exist_ok=False); run=a.root/'runs/M_GMC_fixed'
    assert read(run/'process.json')['exit_code']==read(a.root/'audit_A/process.json')['exit_code']==0
    sources=[]
    for prefix,directory,names in [('audit',a.root/'audit_A',['process.json','summary.json','videos.json','fragment_gap_examples.json']),
        ('GMC',run,['process.json','protocol.json','comparison.json','verification.json','integrity_before.txt','integrity_after.txt']),
        ('detector_data',a.root/'detector_pilot_data',['process.json','verification.json','data.yaml'])]:
        for name in names:
            p=directory/name
            if p.exists(): shutil.copyfile(p,a.archive/f'{prefix}_{name}'); sources.append(p)
    for name in ['audit.log','gmc.log','prepare_detector.log']:
        p=a.root/name; shutil.copyfile(p,a.archive/(p.stem+'_console.txt'))
    shutil.copyfile(a.root/'research/ultralytics_8.4.131_metadata.json',a.archive/'ultralytics_8.4.131_metadata.json')
    shutil.copyfile(a.root/'train_GT_review/samples.json',a.archive/'train_GT_review_samples.json')
    research={str(p):sha(p) for p in (a.root/'research/bot_sort').iterdir() if p.is_file()}; save(a.archive/'research_hashes.json',research)
    assets=[*sources,*run.glob('*predictions.jsonl'),run/'camera_motion.jsonl',a.root/'detector_pilot_data/frames.jsonl']
    save(a.archive/'asset_locations.json',[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in assets if p.exists()])
    r=read(run/'comparison.json')['variants']; table=[]
    for n,x in r.items():
        c=x['combined']; table.append(f'| {n} | {c["Identity"]["IDF1"]*100:.2f}% | {c["CLEAR"]["MOTA"]*100:.2f}% | {c["CLEAR"]["CLR_FN"]} | {c["CLEAR"]["CLR_FP"]} | {c["CLEAR"]["IDSW"]} | {c["empty_GT_predictions"]} |')
    (a.root/'GMC结果摘要.md').write_text('\n'.join(['# 镜头运动补偿单项对照','',
        '固定9段开发回归，检测缓存不变、无门控。未采用M_GMC：IDF1、MOTA、FN、FP、IDSW均退步。此结果不等于完整BoT-SORT/ReID无效。','',
        '| 方案 | IDF1 | 标准MOTA | FN | FP | IDSW | 空GT框 |','|---|---:|---:|---:|---:|---:|---:|',*table,
        '','A恒等变换6750帧重放逐字节一致，合成平移及XYAH均值/协方差已知答案通过；官方完整性和格式通过。标准TrackEval，不是官方分数。未看内部留出。'])+'\n',encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['root','archive']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())

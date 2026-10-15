"""Archive complete R1 evidence and evaluated runtime snapshot before execution-only patch."""
import argparse, datetime, hashlib, json, pathlib, shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.archive.mkdir(parents=True,exist_ok=False)
    ordinary=a.root/'runs/R_ReID_fixed'; fast=a.root/'runs/R_ReID_FTZ'
    assert read(ordinary/'process.json')['exit_code']==read(fast/'process.json')['exit_code']==0
    assert read(fast/'full_execution_parity.json')['full_predictions_byte_identical']
    items=[]
    groups=[
        ('data',a.root/'reid_pilot_data',['process.json','verification.json']),
        ('export_failed',a.root/'models/OSNet_author_export',['process.json']),
        ('export',a.root/'models/OSNet_author_export_v2',['process.json','export_report.json']),
        ('retrieval',a.root/'reid_calibration/author_model',['process.json','retrieval_report.json','queries.json']),
        ('smoke',a.root/'reid_training_smoke_v2',['process.json','smoke.json']),
        ('ordinary',ordinary,['process.json','protocol.json','comparison.json','verification.json','integrity_before.txt','integrity_after.txt']),
        ('FTZ',fast,['process.json','protocol.json','verification.json','execution_variant.json','ordinary_prefix_parity.json','full_execution_parity.json']),
        ('denormal_off',a.root/'reid_denormal_benchmark/off',['report.json']),
        ('denormal_on',a.root/'reid_denormal_benchmark/on',['report.json'])]
    for prefix,directory,names in groups:
        for name in names:
            p=directory/name
            assert p.is_file(),p
            shutil.copyfile(p,a.archive/f'{prefix}_{name}'); items.append(p)
    for name in ['reid_denormal_benchmark/parity.json','retrieval_review/cases.json','reid_thread_benchmark.json',
        'profile_reid_frame.json','profile_reid_sequence.json','profile_reid_late.json']:
        p=a.root/name
        shutil.copyfile(p,a.archive/name.replace('/','_')); items.append(p)
    for name in ['run_reid.log','run_reid_ftz.log','export_osnet.log','export_osnet_v2.log',
        'install_torch_cpu.log','install_torch_cpu_retry.log','train_reid_smoke.log','train_reid_smoke_v2.log','install_export_pillow.log']:
        p=a.root/name
        if p.exists():
            (a.archive/(p.stem+'_console.txt')).write_text('\n'.join(s.rstrip() for s in p.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
            items.append(p)
    package=a.task_root/'participant/bb_reid_v1'
    frozen=read(ordinary/'protocol.json')['hashes']
    snapshot={str(p.relative_to(a.task_root)):p.read_text(encoding='utf-8') for p in package.iterdir() if p.is_file()}
    assert all(sha(a.task_root/path)==frozen[str((a.task_root/path).resolve())] for path in snapshot)
    save(a.archive/'evaluated_runtime_source_snapshot.json',snapshot)
    assets=[*items,*ordinary.glob('*predictions.jsonl'),*fast.glob('*predictions.jsonl'),
        a.root/'initial_weights/osnet_x0_25_msmt17.pth',a.root/'models/OSNet_author_export_v2/osnet_x0_25_msmt17.onnx',
        a.root/'reid_pilot_data/crops.jsonl',a.root/'reid_pilot_data/calibration_queries.json',
        a.root/'reid_calibration/author_model/calibration_embeddings.npz']
    save(a.archive/'asset_locations.json',[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in assets])
    variants=read(ordinary/'comparison.json')['variants']; table=[]
    for name,r in variants.items():
        c=r['combined']; table.append(f'| {name} | {100*c["Identity"]["IDF1"]:.2f}% | {100*c["CLEAR"]["MOTA"]:.2f}% | {c["CLEAR"]["CLR_FN"]} | {c["CLEAR"]["CLR_FP"]} | {c["CLEAR"]["IDSW"]} |')
    (a.root/'ReID结果摘要.md').write_text('\n'.join(['# 预训练外观特征固定对照','',
        '固定9段开发视频，检测缓存不变、无门控、未训练外观模型。五场IDF1均略增，总体仍不足。','',
        '| 方案 | IDF1 | 标准MOTA | FN | FP | IDSW |','|---|---:|---:|---:|---:|---:|',*table,'',
        '两种ORT数值执行设置的6750帧、51481行输出逐字节一致；时间只含解码、外观模型和缓存跟踪，不是完整检测FPS。',
        '6场训练侧校准121查询：Rank1 50.41%、mAP32.85%，同人与异人相似度重叠明显。',
        '下一步为固定训练侧外观微调或检测微调，不继续按开发GT扫参数；8段留出未使用。'])+'\n',encoding='utf-8')
    save(a.archive/'archive.json',{'at':datetime.datetime.now().astimezone().isoformat(),
        'runtime_snapshot_scope':'evaluated before enabling FTZ in candidate defaults','our_ReID_training_runs':0,'holdout_accessed':False,
        'console_copy_normalization':'trailing whitespace stripped; exact raw logs retained at original paths with SHA in asset_locations.json'})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['root','archive','task-root']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())

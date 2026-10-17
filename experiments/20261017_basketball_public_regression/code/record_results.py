"""Verify and record six public regressions without changing the frozen candidate."""
import argparse,datetime,hashlib,json,pathlib,re,shutil


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def append(p,text):
    with p.open('ab') as f:f.write(('\n\n'+text.rstrip()+'\n').encode('utf-8'))


def main(a):
    assert read(a.raw/'download_verification.json')['all_member_SHA_exact']
    source=a.raw/'runs/GPU_public_L2_v2';state=read(source/'process.json');post=read(a.raw/'postflight.json')
    assert state['status']=='completed' and state['completed']==6 and state['exit_code']==0
    assert not post['GPU_compute_apps'] and not post['batch_pid_live'] and not post['frozen_mismatches']
    assert all(v['exit_code']==0 for v in post['integrity'].values())
    trials=read(source/'trials.json');result=read(source/'comparison.json');assets=[]
    for label in ['B0','D1_A','D1_L2']:
        assert trials[label+'_1']['predictions_sha256']==trials[label+'_2']['predictions_sha256']
        for i in [1,2]:
            name=f'{label}_{i}';p=source/name/'predictions.jsonl'
            assert sha(p)==trials[name]['predictions_sha256']
            run=read(source/name/'run_status.json');assert run['status']=='ok' and run['totals']['frames']==1500
            assert read(source/name/'process.json')['exit_code']==0
            assert run['totals']['cpu_fallback']==0 and run['validation']['n_errors']==run['validation']['n_warnings']==0
            assert trials[name]['engine_hashes']==trials[label+'_1']['engine_hashes']
            assets.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
    assert trials['D1_A_1']['engine_hashes']==trials['D1_L2_1']['engine_hashes']
    evidence=a.experiment/'analysis/public_L2_v2';evidence.mkdir(parents=True,exist_ok=False);entries=[]
    for p in a.raw.rglob('*'):
        if not p.is_file() or p.suffix not in ['.json','.txt','.log','.py']:continue
        target=evidence/p.relative_to(a.raw);target.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix in ['.txt','.log']:
            if p.suffix=='.log':target=target.with_name(target.stem+'_console.txt')
            content=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',p.read_text(encoding='utf-8',errors='replace'))
            target.write_text('\n'.join(s.rstrip() for s in content.splitlines()).rstrip()+'\n',encoding='utf-8',newline='\n')
        else:shutil.copyfile(p,target)
        entries.append({'raw_path':str(p),'raw_sha256':sha(p),'archived':str(target.relative_to(evidence)),'archived_sha256':sha(target)})
    (evidence/'archive_manifest.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2),encoding='utf-8')
    (evidence/'asset_locations.json').write_text(json.dumps(assets,ensure_ascii=False,indent=2),encoding='utf-8')
    table='| 方案 | IDF1 | 标准MOTA | FN | FP | IDSW | 完整GPU FPS两次 |\n|---|---:|---:|---:|---:|---:|---|\n'
    for label in ['B0','D1_A','D1_L2']:
        r=result[label];c=r['CLEAR'];fps=[trials[f'{label}_{i}']['performance']['infer_fps'] for i in [1,2]]
        table+=f"| {label} | {r['Identity']['IDF1']:.5%} | {c['MOTA']:.5%} | {c['CLR_FN']} | {c['CLR_FP']} | {c['IDSW']} | {fps[0]} / {fps[1]} |\n"
    record=f'''# 最终篮球候选官方公开集回归（2026-10-17）

用户说明服务器又已开启，要求检查有何需要运行。本轮核对既有独立留出完成证据和当前任务，发现最终D1_L2尚缺官方2段public完整GPU回归。仅补齐该项；训练0、不重跑内部留出、不调模型/阈值、不切默认、不改乒乓球、不提交平台。沿用planning-with-files的既有流程，计划在本机basketball_optimization_20261016/public_regression_20261017。

服务器同主机指纹已核对，2×RTX4090在开始时0%/1MiB、无计算应用及训练推理任务。/mnt/storage仍f61797c，AGENTS缺失/队友文件删除加密及未提交内容为既有状态；读取Git中AGENTS，不恢复或覆盖。远程main已到eee0bb3，个人分支c8a2f3d；两任务原框架和默认源对比未变，但main尚未合并篮球候选。服务器既有独立工作树/mnt/storage/basketball_linyh_holdout_20261016复用。

固定D1 SHA680dce07a2477dde3bc741a0c2ef77e043aff0ad773f860f3e0f4a92fec95645，R2 SHA dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02，L2配置/所有运行源按昨日已执行协议SHA逐个检查；35原框架源另比。仅实验辅助脚本新增，运行时不引用本实验。输入/mnt/storage/participant/basketball/public_data原2段1场1500帧、1920×1080；它已参与过开发，本轮是回归而非新独立测试。

首次GPU_public_L2_v1在20:45:28启动，检查阶段0.26秒退出1、completed0，原因是辅助检查包含昨日留出视频的临时副本而它们当前不存在，未启动任何推理。原源/状态/日志保留；改为只校验运行文件、原框架和本轮public输入，生成新脚本server_public_regression_v2.py及新输出GPU_public_L2_v2，不覆盖失败。v2 SHA8d98a4793b0560d41017762692047d05de5cae34167901f8c2f8bdddf1b1999c，父PID11387，开始{state['started_at']}，结束{state['finished_at']}，批次和六子进程全部退出0。

原B0、D1_A、D1_L2各两次原run.py完整推理，每次1500帧/2段750帧，共9000次真实帧推理。原环境/两完整性先检查全0；实际TensorRT、GPU解码无CPU回退、L2外观CUDA，格式0错0警告。各方案重复预测SHA完全相同；D1两种方案引擎SHA相同，复用昨日缓存，engine_build_sec=0。准备/总耗时另列，冷启动构建没有混作本轮速度。六组预测完成并封存后解析public GT，TrackEval IoU=.5 CLEAR/Identity，非平台隐藏分。

{table}

完整命令、实际PID/退出码、每视频计时、采样GPU/RSS、输出大小、模型源和输入SHA在analysis/public_L2_v2/runs/GPU_public_L2_v2各process/run_status/protocol/trials。采样资源非精确峰值；两段短public不能替代独立留出或保证隐藏集。原留出61.40%/88.16%及其资格仍以10-16实验为准，未重算/调参。

收尾{post['at']}两题完整性全0、固定源/输入无差异、父进程已退出、GPU应用为空。已取回全部原始预测/日志/失败运行/两个实际源副本并逐文件SHA验证，批量预测保存在本机{a.raw.as_posix()}，小型证据在analysis/public_L2_v2。服务器仅追加本任务运行/结束通知，不清理历史，不关实例；完成后断开SSH并提醒无队友任务可关机。

当前真正待办是提交接入：篮球代码在个人分支和独立运行包，main及原solution.py未接入，直接默认联合自测仍会跑旧篮球。需队长确定乒乓球最终入口，并在隔离交付工程把两题标准入口各自转接最终方案后，跑原run_all.sh新的17段联合自测，再按平台方式一要求提交。未得到最终两题选择前不擅自改默认或把全局SOLUTION设成篮球入口；本轮不把单题回归说成联合完成。现无证据需要新一轮训练。
'''
    (a.experiment/'实验记录.md').write_text(record,encoding='utf-8')
    print(table)
    print(json.dumps({'records':len(entries),'all6_repeat_SHA_verified':True,'all6_frames':9000},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['raw','experiment']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

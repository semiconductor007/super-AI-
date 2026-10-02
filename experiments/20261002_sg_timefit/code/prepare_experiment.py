"""Official checks, frozen input provenance, and label-free trajectory probes."""
import hashlib,json,subprocess,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_sg_timefit'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.trajectory_fit_v3.events import detect_events,smooth_y


def main():
    (EXP/'analysis').mkdir(parents=True,exist_ok=True);(EXP/'logs').mkdir(exist_ok=True)
    assert not (EXP/'runs/cached_sg5').exists(),'GPU ablation output already exists'
    results=[]
    for task in ('pingpang','basketball'):
        base=ROOT/'participant'/task
        for script,args in [('integrity.py',['--verify']),('scripts/check_env.py',[])]:
            p=subprocess.run([sys.executable,str(base/script),*args],cwd=base,text=True,capture_output=True)
            results.append(dict(task=task,script=script,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
            print(task,script,p.returncode,p.stdout,p.stderr,flush=True)
    (EXP/'analysis/preflight.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    (EXP/'analysis'/f'preflight_{stamp}.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    source=EXP/'inputs/算法改进路线与团队协同方案.md'
    config=ROOT/'participant/pingpang/participant/configs/table_contact_v2.json'
    provenance=dict(started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),base_commit='1b1322d0a9f604d5eff430e038e9b2419f1fbc34',input_document_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),base_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),selected_ideas=['one explainable structural change','true frame intervals in smoothing','preserve raw output coordinates/frame alignment','same per-angle scoring and full-run timing','intermediate trajectory diagnostics'],not_adopted=['public SG window/degree grid','restart weaker official model as mainline','unconditional fid-1 on already aligned BlurBall','new global changes.md/status.md','3D without synchronized/calibrated videos','joint first introduction of Kalman/RANSAC/SG'])
    (EXP/'analysis/input_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    cfg=json.loads(config.read_text());weights=[]
    for key in ('ball','table','pose'):
        row=cfg[key];p=ROOT/'participant/pingpang/participant'/row['path'];digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==row['sha256']
        weights.append(dict(name=key,path=str(p.relative_to(ROOT)),sha256=digest,bytes=p.stat().st_size))
    (EXP/'analysis/frozen_weights.json').write_text(json.dumps(weights,indent=2))
    t=np.arange(15,dtype=float);quadratic=np.column_stack([t,10+t,.4*t*t+2*t+30,np.ones((len(t),3))])
    q,rows=smooth_y(quadratic);assert np.allclose(q[:,2],quadratic[:,2],atol=1e-10)
    irregular=quadratic[[0,1,2,4,5,6,7,8,10,11,12,13,14]];q,_=smooth_y(irregular);assert np.allclose(q[:,2],irregular[:,2],atol=1e-10)
    bounce=np.column_stack([t,30+2*t,80-3*np.abs(t-6),np.ones(len(t))])
    raw,_=detect_events(bounce,post_mode='none');sg,_=detect_events(bounce,post_mode='sg5');assert [e['frame_id'] for e in sg]==[6]
    for e in sg:assert e['x']==bounce[e['frame_id'],1] and e['y']==bounce[e['frame_id'],2]
    weak=bounce.copy();weak[:,2]=80-1.3*np.abs(t-6)
    wr,_=detect_events(weak,post_mode='none');ws,_=detect_events(weak,post_mode='sg5')
    test=dict(quadratic_preserved=True,irregular_times_preserved=True,strong_bounce_raw=len(raw),strong_bounce_sg=len(sg),original_xy_and_fid_preserved=True,weak_bounce_raw=len(wr),weak_bounce_sg=len(ws),risk='SG can reduce impulse magnitude at a true collision; no threshold compensation.')
    (EXP/'analysis/synthetic_cases.json').write_text(json.dumps(test,indent=2));print('SYNTHETIC',json.dumps(test),flush=True)
    (EXP/'实验记录.md').write_text('# 真实帧间隔下的轨迹平滑与局部拟合\n\n状态：进行中。固定当前v2球、球台和姿态权重，先评估5帧二阶SG；公开集只作开发验证，不扫参数；实际帧号和原输出坐标保留。文档摘取与输入哈希见analysis/input_provenance.json，合成风险见synthetic_cases.json。未切换默认或正式提交。\n',encoding='utf-8')
    status=ROOT/'STATUS.md';s=status.read_text();a=s.index('- 当前任务：');b=s.index('\n',a);s=s[:a]+'- 当前任务：experiments/20261002_sg_timefit/ 进行固定SG轨迹平滑对照；球/台/姿态模型沿用当前81.27分候选，不更换默认。'+s[b:];status.write_text(s)
    assert all(r['exit_code']==0 for r in results),'Official preflight failed; GPU inference must not start'


if __name__=='__main__':main()

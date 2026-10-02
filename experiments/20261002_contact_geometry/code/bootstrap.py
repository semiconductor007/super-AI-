"""Package already selected models without touching original framework or models."""
import hashlib
import json
import shutil
from datetime import datetime,timezone,timedelta
from pathlib import Path

ROOT=Path('/mnt/storage')
INNER=ROOT/'participant/pingpang/participant'
EXP=ROOT/'experiments/20261002_contact_geometry'
COPIES=[
    (ROOT/'experiments/blurball_training_20260929/evaluation/best_trained/checkpoint_5124f9442498.pth',
     INNER/'weights/table_contact/ball_epoch8.pth','5124f94424987454f2f4b4db9c541542c35bc93c774379e7073de76844752c20'),
    (ROOT/'experiments/20261002_table_roi/weights/table_best.pth',
     INNER/'weights/table_contact/table_epoch4.pth','484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f')]

for source,dest,digest in COPIES:
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
    else:shutil.copy2(source,dest)
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest

declaration=dict(started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
 hypothesis='The contact sample shared by both velocity fits can create a false impulse from localization noise.',
 candidate='Reject existing impulse candidates lacking 3-point independent pre/post support excluding the contact sample.',
 thresholds='Reuse original impulse>=2.5 and turn>=8; no threshold grid search.',
 insufficient_support='Keep baseline decision, require two original observations per side.',
 detector_training=False,table_training=False,detector_checkpoints_unchanged=True,
 public_gt_use='Residual diagnosis and development evaluation, not independent held-out test.',
 selection='One preregistered structural ablation; retain baseline if no public development gain.',
 runtime_entry='participant.table_contact_v2.solution:Solution',
 runtime_external_experiment_dependency=False,
 weight_packaging=[dict(source=str(a),destination=str(b),sha256=c) for a,b,c in COPIES])
(EXP/'experiment_plan.json').write_text(json.dumps(declaration,ensure_ascii=False,indent=2))
(EXP/'实验记录.md').write_text('# 触台前后独立轨迹支持与参赛代码区集成\n\n状态：进行中。\n\n计划与模型来源见 experiment_plan.json；固定球检测epoch8及球台epoch4，新增独立三点前后轨迹校验，保留低支持回退。只做一次预声明结构对照，不扫公开集参数。运行模块和权重已收进参赛者代码区；记录与输出仍在本实验目录。尚未切换原默认入口、未正式提交。\n',encoding='utf-8')
status=ROOT/'STATUS.md';s=status.read_text();a=s.index('- 当前任务：');b=s.index('\n',a)
s=s[:a]+'- 当前任务：experiments/20261002_contact_geometry/ 正在诊断剩余误报并测试触台前后独立轨迹支持；新候选运行代码、权重与配置位于各任务内层participant/，不依赖实验目录。'+s[b:]
status.write_text(s)
print(json.dumps(declaration,ensure_ascii=False,indent=2))

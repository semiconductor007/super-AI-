"""Save separate audit findings and a read-only local evidence page."""
import hashlib
import html
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]

NOTES={
    (1,573):('visible_unlabelled_table_bounce','2746→2750→2754，球下降到桌面后上升；全画面有回球动作。'),
    (1,1509):('visible_unlabelled_table_bounce','7235→7239→7243→7247，球在右侧桌面附近出现下降后上升，随后接球。'),
    (1,1694):('visible_unlabelled_table_bounce','8127→8131→8135→8139→8143，可见桌面附近下降后上升。'),
    (1,3095):('uncertain_not_used_as_counterexample','远侧桌边视角，序列不足以可靠裁定触台；不用于证明。'),
    (4,2209):('uncertain_not_used_as_counterexample','球在桌面投影内继续下降，未清楚看到反弹；不用于证明。'),
    (4,3145):('visible_unlabelled_table_bounce','15092→15096→15100，桌面附近下落后上升。回合状态不用于推断事件帧。'),
    (4,4259):('visible_unlabelled_table_bounce','20439→20443→20447，球在桌面出现清楚的下降后上升。'),
    (4,6224):('practice_or_preparation_not_used_as_counterexample','球员手边颠球/准备发球，是否属于比赛计分目标未裁定；不用于证明。'),
}


def save_new(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        stream.write((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))


def main():
    audit=json.loads((EXP/'runs/audit_v1/coverage_and_samples.json').read_text(encoding='utf-8'))
    samples=[];cards=[]
    for sample in audit['samples']:
        test=sample['test_id'];frame=sample['prediction']['frame_id']
        decision,note=NOTES[(test,frame)]
        sample=dict(sample,agent_visual_decision=decision,agent_visual_note=note)
        samples.append(sample)
        sequence=Path(sample['sequence']).relative_to(EXP.relative_to(ROOT)).as_posix()
        context=Path(sample['context']).relative_to(EXP.relative_to(ROOT)).as_posix()
        label='看到未标注的实际桌面反弹' if decision=='visible_unlabelled_table_bounce' else '不作为证明样例'
        cards.append(f'<section><h2>test{test} · {frame/25:.2f}秒 · {label}</h2><p>{html.escape(note)}</p><p>原生中心帧{sample["native_center_frame"]}；这段没有作者事件标签。只作覆盖审计，不是新触台GT。</p><img src="{sequence}" alt="原生连续帧"><details><summary>查看全画面</summary><img src="{context}" alt="原生上下文"></details></section>')
    save_new(EXP/'analysis/visual_findings.json',dict(reviewer='Codex agent visual inspection',generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        samples=samples,visible_counterexamples=5,uncertain_or_out_of_scope=3,
        not_new_training_GT=True,not_an_exact_pixel_frame_adjudication=True,not_a_random_precision_estimate=True))
    save_new(EXP/'analysis/evaluation_validity.json',dict(
        whole_video_false_positive_precision_f1_valid=False,
        original_gate_decisions_valid=False,
        reason='Native source labels omit visually confirmed table bounces; absence of supplied label is not a verified negative.',
        known_label_subset_recall_still_descriptive=True,
        complete_inference_speed_and_weight_provenance_unaffected=True,
        public_scoring_unaffected_by_this_external_coverage_issue=True,
        corrected_external_f1=None,default_changed=False,server_used=False,
        do_not_repair_by_dropping_far_unmatched_predictions=True,
        evidence='runs/audit_v1/coverage_and_samples.json and analysis/visual_findings.json'))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>外部标签覆盖审计</title>
<style>body{font:17px/1.65 system-ui,sans-serif;max-width:1320px;margin:32px auto;padding:0 20px;color:#182235;background:#f6f7fa}h1{font-size:28px}.alert{background:#fff2df;border-left:5px solid #b25b00;padding:16px}section{background:white;margin:24px 0;padding:20px;border-radius:10px}h2{font-size:21px}img{max-width:100%;height:auto}summary{cursor:pointer}</style>
<h1>外部视频低F1：标签覆盖问题的证据</h1>
<div class="alert"><b>旧外部全视频F1和方案排名不能用于选型。</b><br>有实际触台没有作者标签，旧评分会把它们算作误报。原结果保留；这里没有计算“修正后的高分”。</div>
<p>已核对120→25FPS帧号与坐标复制。作者数据围绕事件标注，不能把未知时段当作负例。<a href="https://lab.osai.ai/">作者原说明</a></p>
<p>固定抽查test1/test4最长标签空白里的8个预测：5例可见桌面反弹，3例不作为证明。不是随机抽样，不能估计全部预测的正确率。全部图取自本机原生120FPS视频，未添加预测轨迹。</p>
'''+''.join(cards)+'</html>\n'
    destination=EXP/'审计查看.html'
    with destination.open('xb') as stream:stream.write(page.encode('utf-8'))
    paths=list((EXP/'runs/audit_v1').glob('*'))+[EXP/'analysis/visual_findings.json',EXP/'analysis/evaluation_validity.json',destination]
    save_new(EXP/'analysis/evidence_receipt.json',dict(files={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths if p.is_file()},
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_images_excluded_from_git=True))
    print(json.dumps(dict(visible_counterexamples=5,uncertain_or_out_of_scope=3,whole_video_f1_valid=False,corrected_f1=None)))


if __name__=='__main__':main()

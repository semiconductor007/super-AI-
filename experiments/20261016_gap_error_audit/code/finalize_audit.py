"""Seal the agent's visual review and machine-derived audit, not training labels."""
import json
import hashlib
import math
from collections import Counter
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    if p.exists():raise FileExistsError(p)
    p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

# Categories are visual hypotheses from seven neighboring frames, not independent event GT.
VISUAL={
'FP_v000019_041':('hit_neighborhood','possible','近侧球员挥拍，41附近球点被头肩遮挡；接触瞬间未看清。'),
'FP_v000028_028':('object_false_point','strong','检测圆落在右侧台角白色结构；连续画面结构仍在，不是可见运动球。'),
'FP_v000028_043':('hit_neighborhood','possible','远侧回击后球经过近侧头部投影，43附近遮挡；不能把43硬标成击球时刻。'),
'FP_v000037_055':('occluded_unknown','unknown','球进入近侧头部遮挡，随后挥拍；055附近是否存在可辨识接触未知。'),
'FP_v000038_004':('hit_neighborhood','strong_context','近侧球员挥拍，球进入手臂/躯干邻域后遮挡；只支持击球邻域，不声称接触恰在004。'),
'FP_v000038_053':('flight_or_net','possible','直接z输出，但可见球继续越过台面；窗口未见相应台面接触，不能将z谷底当视觉真值。'),
'FP_v000038_167':('flight_or_net','strong','球在台外背景投影处连续飞行，167附近没有可见球拍接触或桌面落点。'),
'FP_v000038_184':('object_false_point','strong','检测圆连续贴住远侧白色台线交点，随后又跳到网线。'),
'FP_v000047_050':('hit_neighborhood','possible','双打近侧球员在网边接球，球被身体遮挡；050不是可确认的接触精确帧。'),
'FP_v000047_081':('object_false_point','strong','80/81检测圆落在远侧球员抬起的白鞋上，随后落到台边结构。鞋本身会动，不能称为静止球。'),
'FP_v000057_006':('hit_neighborhood','strong_context','发球抛球下降到挥拍/手部邻域，010才是官方有效触台；006属于发球击球邻域。'),
'FP_v000057_067':('hit_neighborhood','possible','064有效触台之后球驶向台外球拍，067/068附近接近回击；不能简单把067移回064。'),
'FP_v000057_097':('hit_neighborhood','possible','远侧球员准备并完成回击，097在击球前后邻域；球与空手/拍之间的精确关系不确定。'),
'FP_v000057_119':('flight_or_net','possible','球沿台外/网柱邻域飞行，119与白色结构重叠；保留为飞行/结构混淆待定，不计明确物体误检。'),
'FP_v000066_024':('occluded_unknown','unknown','球经过近侧头肩遮挡，后续挥拍；024无法可靠区分被遮挡球与结构。'),
'FP_v000066_089':('flight_or_net','possible','回球至网附近并改变运动，可能与网相关；不把未看清的网接触标成确定事实。'),
'FP_v000085_027':('flight_or_net','strong','球连续从近侧越网飞向远侧，027直接z伪谷底不对应可见台面接触。'),
'FP_v000085_103':('object_false_point','strong','检测在近侧台边/中线交点上停留，随后跳至远侧网线/台线。'),
'FP_v000085_138':('object_false_point','strong','检测贴近侧固定台边/中线交点；相机平移下像素会移动。'),
'FP_v000085_154':('object_false_point','strong','检测在网线和台面中线结构之间跳转；154不是可见球的连续轨迹。'),
'FP_v000085_165':('object_false_point','strong','检测由近台边跳到网线/远台线交会结构。'),
'FP_v000085_182':('object_false_point','strong','近台边与网线结构反复切换；182检测圆落网线交会处。'),
'FP_v000085_192':('object_false_point','strong','检测从网线沿台面中线向近台边切换，192落在固定线条上。'),
'FP_v000094_039':('hit_neighborhood','strong_context','近侧发球挥拍邻域，043为之后的有效台面接触；不是同一落点的坐标偏差。'),
'FP_v000094_092':('hit_neighborhood','strong_context','087有效触台后，092球在近侧挥拍邻域，随后回球。'),
'FP_v000095_188':('flight_or_net','strong','球从右向左到网处后留在右半侧附近，属于网附近异常，不是手腕邻域。'),
'FP_v000117_102':('object_false_point','strong','99–101球在高处，102检测突然跳到台面中心网线固定结构，104回到高处球。'),
}
MISSES={
'FN_v000001_058':('fusion_guard','B0/2D已有58；距z事件66不足10帧；joint因±1无合格z谷底拒绝。'),
'FN_v000001_087':('support_gap','E03候选88可匹配GT，但前向支持缺口超限，release明确support_gap。'),
'FN_v000019_077':('guard_before_fusion','E03候选76可匹配GT，被ten_frame_guard_preserved挡住；z77高度通过但平面范围不通过。'),
'FN_v000028_035':('missing_support','33/34缺点，35前向支持间隔0.28秒；GT附近无E03/z候选。'),
'FN_v000037_045':('z_temporal_guard','z44高度/平面通过，可匹配45，但距已选z35仅9帧，被z内部10帧门挡住；E0344/45低于12。'),
'FN_v000057_010':('guard_before_fusion','E03 10已有且连续性通过，ten_frame_guard_preserved；自动桌面未知。'),
'FN_v000057_064':('guard_before_fusion','E03 64已有且连续性通过，ten_frame_guard_preserved；自动桌面未知。'),
'FN_v000066_002':('missing_support','0–2无球点，3虽满足±1/50px但缺少触台前支持；遮挡与片头边界。'),
'FN_v000066_083':('missing_support','83缺点，82/84有合格观测，但没有相应选出的局部E03/z候选；自动桌面未知。'),
'FN_v000094_043':('missing_support','40–42缺点，43前向间隔0.16秒不满足当前支持要求；自动桌面未知。'),
'FN_v000094_087':('guard_before_fusion','E03 87已有且连续性通过，ten_frame_guard_preserved；自动桌面未知。'),
'FN_v000106_007':('missing_support','5–7缺点，8观测可匹配GT但缺前向支持；原始画面近侧球员遮挡。'),
'FN_v000106_158':('missing_support','158缺点，159可匹配但前后点稀疏且E03变化分低于12；无合格z候选。'),
'FN_v000117_111':('guard_before_fusion','E03 110可匹配GT，ten_frame_guard_preserved；z111谷底高度0.06187m大于0.05m。'),
}

def main():
    cases=read(EXP/'analysis/cases.json');controls=read(EXP/'analysis/controls.json');traces=read(EXP/'analysis/miss_traces_v002.json')
    assert set(VISUAL)=={c['id'] for c in cases if c['kind']=='FP'}
    assert set(MISSES)=={c['id'] for c in cases if c['kind']=='FN'}
    identities={k.replace('\\','/'):v for k,v in read(EXP/'analysis/inputs.json').items()}
    for path,h in identities.items():assert sha(ROOT/path)==h,path
    old=read(ROOT/'experiments/20261007_candidate_rank/protocol.json')
    verified=0
    for path,h in old['input_hashes'].items():
        if path.endswith('_events.json'):
            assert sha(ROOT/path)==h,path;verified+=1
    assert verified==15
    assert old['input_hashes']['participant/pingpang/public_data/manifest.json']==identities['experiments/20261016_gap_speed/versions/v002/participant/pingpang/public_data/manifest.json']
    rows=[]
    for c in cases:
        r={k:c[k] for k in ['id','kind','angle','event','origins']}
        if c['kind']=='FP':r.update(zip(['category','visual_confidence','observation'],VISUAL[c['id']]))
        else:r.update(category=MISSES[c['id']][0],visual_confidence='not_relabelled',observation=MISSES[c['id']][1])
        r['sheet']='runs/review_v001/sheets/'+c['id']+'.jpg';rows.append(r)
    all_raw=sum(any(x['distance_to_gt'] is not None and x['distance_to_gt']<=50 for x in t['raw_near']) for t in traces)
    matching_e03=sum(any(math.hypot(x['x']-t['event']['x'],x['y']-t['event']['y'])<=50 for x in t['near_stages']['e03_candidates']) for t in traces)
    # Check nearest final predictions rather than assume every FP/FN pair is a timing error.
    pred=[json.loads(x) for x in (ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A/predictions.jsonl').read_text().splitlines()]
    time_near=sum(any(p['video_id']==t['event']['video_id'] and abs(p['frame_id']-t['event']['frame_id'])<=1 for p in pred) for t in traces)
    pose=read(EXP/'analysis/historical_pose_v002.json')
    summary=dict(created_at=datetime.now().astimezone().isoformat(),scope='Public development audit. Visual hypotheses are not new GT/training labels. No new scores or algorithm accepted.',
        baseline_commit='64377702966dbdae5b75f281b2c11298c02de3c5',runtime_execution_commit='b99b0aa41ba6b8470f4fbe290d3017a0fea6e185',
        false_positive_categories=dict(Counter(r['category'] for r in rows if r['kind']=='FP')),
        missed_event_categories=dict(Counter(r['category'] for r in rows if r['kind']=='FN')),
        raw_point_within_existing_scoring_tolerance=all_raw,e03_candidate_within_existing_scoring_tolerance=matching_e03,
        missed_gt_with_final_prediction_within_one_frame=time_near,historical_pose=pose['summary'],old_pose_files_verified=verified,
        visual_control_scope=dict(central_frame_atlases=78,seven_frame_controls=['TP_v000047_063','TP_v000037_035','TP_v000001_046','TP_v000038_077','TP_v000066_050','TP_v000085_128']),
        object_false_point_distribution=dict(Counter(r['event']['video_id'] for r in rows if r['category']=='object_false_point')),
        next_priority='Bounded local image-evidence prototype against persistent background structures; wrist model deferred; no current production edits.',
        gpu_runs=0,model_forwards=0,training_runs=0,server_connections=0)
    assert all_raw==14 and matching_e03==7 and time_near==0
    save(EXP/'analysis/reviewed_events.json',rows);save(EXP/'analysis/audit_summary.json',summary)
    md=['# 逐事件审查台账','', '这是公开开发集的视觉审查与代码追踪，不是新增训练标签。击球邻域不等于接触瞬间已确认。','', '| 事件 | 分类 | 证据强度 | 观察与拦截原因 |','| --- | --- | --- | --- |']
    for r in rows:md.append(f"| {r['id']} | {r['category']} | {r['visual_confidence']} | {r['observation']} |")
    (EXP/'逐事件审查.md').write_bytes(('\n'.join(md)+'\n').encode())
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

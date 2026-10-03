"""Save agent visual proposals and a separate local review page; never touch team drafts."""
import hashlib
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
PACK=ROOT/'团队标注_20261003/A_标注包'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

# Interval decisions made by the agent after visually reviewing all 196 frames.
# Supplied ball boxes assisted locating the ball, but did not supply event truth.
PROPOSALS=[
 ('racket',32,42,'context_inferred','serve_hidden','近处选手抛球后挥拍，随后球向对面飞出；接触点被其身体遮挡。'),
 ('bounce',32,42,'context_inferred','serve_hidden','发球过程的本方触台推断；不能直接目击该次桌面接触，与发球击球共用遮挡区间。'),
 ('bounce',50,51,'image_and_motion_supported',None,'远端桌面附近的球由下降转上升；50、51帧夹住触台附近。'),
 ('racket',52,55,'image_and_motion_supported',None,'远处选手球拍附近，球离开桌面后向近处飞回；拖影使接触只能限定在小区间。'),
 ('bounce',62,73,'context_inferred','near_return_hidden','球向近处下降后被近处球员遮住，之后回到远端；正常接球过程支持触台，但未目击。'),
 ('racket',62,73,'context_inferred','near_return_hidden','近处选手挥拍后球向远端飞回；拍球接触被身体挡住，与触台不能分别定位。'),
 ('bounce',83,84,'image_and_motion_supported',None,'远侧台面附近下降转上升，前后球位置可见。'),
 ('racket',90,92,'image_and_motion_supported',None,'远处选手回击，球在球拍邻域改变水平方向，逐帧动作与轨迹相符。'),
 ('bounce',103,112,'context_inferred','near_bounce_hidden','球下降至近侧台面后被身体遮住，112帧再出现时已经在反弹后的运动阶段；具体触台时刻不明。'),
 ('racket',116,118,'image_and_motion_supported',None,'近处选手回击，球在拍球邻域由向右下降转为向左上升；接触有拖影。'),
 ('bounce',124,129,'context_inferred','far_bounce_partial','球回到远侧台面，124～128帧球位置部分被遮挡／难辨，129帧后向上；时间范围保守保留，待复核。'),
 ('racket',131,134,'image_and_motion_supported',None,'远处选手挥拍，球从向左飞行转向右；球拍邻域有遮挡和缺帧观测，保留多帧区间。'),
 ('bounce',144,145,'image_and_motion_supported',None,'近侧台面附近球由下降转上升，前后两帧支持触台。'),
 ('racket',147,150,'context_inferred','near_racket_partial','近处选手迎球回击，147帧仍在来球轨迹，149帧已向远处返回；接触点部分遮挡，148帧没有原球框。'),
 ('bounce',156,157,'image_and_motion_supported',None,'远侧台面附近球下降后上升，球和台面邻域可见。'),
 ('racket',160,162,'image_and_motion_supported',None,'远处选手击球，球在球拍邻域改变向左右运动方向。'),
 ('bounce',170,171,'image_and_motion_supported',None,'近侧桌面附近下降转上升，球可见。'),
 ('racket',174,175,'image_and_motion_supported',None,'近处选手回击，球在拍面附近由向右飞行转为快速向左飞行。'),
 ('bounce',182,183,'image_and_motion_supported',None,'球在远端左侧台面附近下降后弹起，未因邻桌人员出现而改用其它球。'),
 ('racket',187,188,'image_and_motion_supported',None,'远处选手回击，球从向左运动转向右飞出。'),
]

def main():
    output=EXP/'agent_proposals.json'
    if output.exists():raise FileExistsError('Trial result already exists; preserve it')
    payload=json.loads((PACK/'data.js').read_text(encoding='utf-8').split(' = ',1)[1].strip().rstrip(';'))
    clip=next(c for c in payload['clips'] if c['clip_id']=='04__04_004')
    assert len(clip['frames'])==196
    video=PACK/clip['video'];assert sha(video)==clip['video_sha256']
    protected=[PACK/'data.js',PACK/'seed.js',PACK/'team_workflow.js',PACK/'开始标注.html']
    before={p.name:sha(p) for p in protected}
    events=[]
    for i,(kind,start,end,evidence,group,note) in enumerate(PROPOSALS,1):
        assert 0<=start<=end<len(clip['frames'])
        events.append(dict(event_id=f'E{i:02d}',event_type=kind,start_frame_id=start,end_frame_id=end,
          timestamp_start=clip['frames'][start]['timestamp'],timestamp_end=clip['frames'][end]['timestamp'],
          evidence_level=evidence,occlusion_group=group,exact_frame_id=None,x=None,y=None,
          position_status='unknown' if kind=='bounce' else 'not_required',review_status='agent_proposal',
          training_approved=False,reason=note))
    result=dict(schema_version=2,kind='agent_interval_proposals',created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
      annotator='Codex agent visual trial',source_package_id=payload['package_id'],inventory_sha256=payload['inventory_sha256'],
      clip_id=clip['clip_id'],video_sha256=clip['video_sha256'],annotation_sha256=clip['annotation_sha256'],
      decoded_frames=196,source_match_id=None,event_split='UNASSIGNED',
      review_method='All 196 original frame crops visually reviewed; full-scene sampled overview plus supplied ball boxes assisted location',
      ball_boxes_are_not_contact_ground_truth=True,independent_human_review=False,human_drafts_modified=False,
      events=events,negative_certified_intervals=[],
      context_order_assumptions=[dict(group='serve_hidden',expected_order=['racket','bounce'],basis='Normal serve sequence inferred; exact contacts not observed'),
        dict(group='near_return_hidden',expected_order=['bounce','racket'],basis='Normal return sequence inferred; exact contacts not observed')],
      end_of_clip='195帧还在飞行；不推断片段之外的下一次触台。',ready_for_training=False,
      remaining_gates=['Human verification of event type/count and intervals','Source split freeze','Explicit interval/occlusion supervision implementation; no midpoint-to-frame conversion'],
      compatibility='Not schema-v1 team JSON. Do not import into the five original packages; importing a trial must never replace five completed human drafts.')
    dump(output,result)
    page_data=dict(result=result,frames=clip['frames'],media_prefix='../../团队标注_20261003/A_标注包/',video=clip['video'])
    (EXP/'review_data.js').write_text('window.TRIAL_DATA = '+json.dumps(page_data,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8',newline='\n')
    assert before=={p.name:sha(p) for p in protected}
    receipt=dict(clip_id=clip['clip_id'],decoded_frames=196,bounce_proposals=sum(e['event_type']=='bounce' for e in events),
      racket_proposals=sum(e['event_type']=='racket' for e in events),context_inferred=sum(e['evidence_level']=='context_inferred' for e in events),
      image_and_motion_supported=sum(e['evidence_level']=='image_and_motion_supported' for e in events),
      agent_trial_sha256=sha(output),protected_package_files=before,protected_unchanged=True,source_video_hash_matches=True,
      human_five_clip_export_received=False,server_used=False,model_training_runs=0)
    dump(EXP/'analysis/verification.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

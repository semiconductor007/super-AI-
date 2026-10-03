"""Build the read-only viewer and provenance/consistency ledgers."""
import hashlib
import json
from pathlib import Path
from review_store import ROOT, EXP, DATA, OUTPUT, write_json

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    labels=json.loads(OUTPUT.read_text(encoding='utf-8'))
    original=ROOT/'experiments/20261003_A_agent_annotation/A_agent_labels.json'
    assert sha(original)=='0324d274c42192bb97796daea91af8106ac3472717c01be836b556358f8880ce'
    pack=ROOT/'团队标注_20261003/A_标注包'
    protected={'data.js':'cf9b76ae49750927707ed7e2df75b9e741923e95ea82c552b456e94de4f34824',
        'seed.js':'2fcd46ffa836724e7c1e3c3376eb08ef149484c330f6d76bc931902905deab90',
        'team_workflow.js':'1c4e1a00212ecab1f901b14f3032e680e0eb9777d23b564e257253da25c49358',
        '开始标注.html':'0b59e9a4204a6d0d47b1af9bac1ad06510eba35f439eccc343fa2dd99f67c4fa'}
    evidence=[]
    for name,expected in protected.items():
        actual=sha(pack/name);assert actual==expected,name
        evidence.append(dict(path=str((pack/name).relative_to(ROOT)),sha256=actual,unchanged=True))
    human_path=ROOT/'experiments/20261003_event_pilot/labels/event-labels-20261003-1790961929461.json'
    human=json.loads(human_path.read_text(encoding='utf-8'))['clips'][0]
    agent=next(c for c in labels['clips'] if c['clip_id']==human['clip_id'])
    comparisons=[]
    for e in human['events']:
        frame=e['frame_id'];same=[a for a in agent['events'] if a['event_type']==e['event_type']]
        nearest=min(same,key=lambda a:max(a['start_frame_id']-frame,frame-a['end_frame_id'],0))
        distance=max(nearest['start_frame_id']-frame,frame-nearest['end_frame_id'],0)
        u=any(a['start_frame_id']<=frame<=a['end_frame_id'] for a in agent['uncertain_intervals'])
        comparisons.append(dict(human_type=e['event_type'],human_frame=frame,nearest_agent_event=nearest['event_id'],
            agent_range=[nearest['start_frame_id'],nearest['end_frame_id']],distance_frames=distance,human_frame_in_unknown=u))
    write_json(EXP/'analysis/human_first_clip_comparison.json',dict(clip_id=human['clip_id'],human_path=str(human_path.relative_to(ROOT)),
        human_sha256=sha(human_path),human_events=len(human['events']),agent_events=len(agent['events']),rows=comparisons,
        within_interval=sum(r['distance_frames']==0 for r in comparisons),within_one_frame=sum(r['distance_frames']<=1 for r in comparisons),
        caveat='One existing user annotation only, no adjudication. Not an official score or evidence agent is more accurate. Nearest-event consistency can reuse events.'))
    write_json(EXP/'analysis/protected_files.json',dict(original_label_path=str(original.relative_to(ROOT)),original_label_sha256=sha(original),
        protected_package_files=evidence,human_export_sha256=sha(human_path),new_label_sha256=sha(OUTPUT)))
    previous=ROOT/'experiments/20261003_A_agent_annotation/标注查看.html'
    page=previous.read_text(encoding='utf-8')
    page=page.replace('A份 agent 初标','A份完整复核').replace('A 份剩余 25 段 · agent 区间初标','A 份 31 段 · 完整复核版')
    page=page.replace('这是弱标签，尚未逐条人工认证。区间表示一次接触可能发生的范围，不是每一帧都发生接触。黄色范围不参与训练；没有标记的画面也没有自动算作背景。前 6 段未改动。',
        '31 段已完整复看，共 270 条接触候选。这仍是 agent 弱标签，未独立人工认证。区间表示一次接触可能发生的范围。黄色是不确定，绿色是复看后的背景；点击事件可逐帧查看。此页只读，原人工草稿保留。')
    page=page.replace('.unknown{border-left:5px solid #c58c16}', '.unknown{border-left:5px solid #c58c16}.background{border-left:5px solid #238348}')
    page=page.replace('A_agent_labels.json','A_reviewed_labels.json')
    page=page.replace('没有改动原视频、人工草稿或第 6 段。','未改动原视频和人工草稿；第 6 段的 agent 复核另存在新版中。')
    page=page.replace('事件与不确定范围','事件、背景与不确定范围')
    page=page.replace("...row.uncertain_intervals.map(e=>({...e,event_type:'unknown'}))", "...row.uncertain_intervals.map(e=>({...e,event_type:'unknown'})),...row.verified_background_intervals.map(e=>({...e,event_type:'background',reason:'完整复看后的背景区间；不是接触事件。'}))")
    page=page.replace("e.event_type==='racket'?'击球':'不确定'", "e.event_type==='racket'?'击球':e.event_type==='background'?'背景':'不确定'")
    page=page.replace('x.schema_version!==3||x.clips.length!==25','x.schema_version!==4||x.clips.length!==31')
    page=page.replace('schema 3 汇总','schema 4 汇总').replace('25/25 段完成 · 230 条事件 · 位置未标','31/31 段复看完成 · 270 条事件 · 位置未标')
    # Embed labels so a local-file view works without a fetch/CORS exception.
    start="fetch('A_reviewed_labels.json').then"
    index=page.index(start);end=page.index('\n</script>',index)
    page=page[:index]+'init('+json.dumps(labels,ensure_ascii=False).replace('</','<\\/')+');'+page[end:]
    (EXP/'标注查看.html').write_text(page,encoding='utf-8',newline='\n')
    print('Viewer, protection evidence, first-clip comparison saved')

if __name__=='__main__':main()

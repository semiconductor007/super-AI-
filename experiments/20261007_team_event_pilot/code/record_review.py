"""Save only decisions actually inspected. No conversion of others' drafts."""
import json,hashlib
from pathlib import Path
from prepare import ROOT,EXP,dump,intervals,sha
def main():
    source=EXP/'labels/normalized_v2.json';document=json.loads(source.read_text(encoding='utf-8'))
    cases={
        '00__00_004':dict(events=[(2,19,21),(1,23,24),(1,31,33),(2,33,34),(1,45,47),(2,52,54)],
            unknown=[(55,67)],note='完整0-76帧及19-42放大。补发球方23-24触台和近端33-34击球候选；旧57触台处球延续向前缘外下降，无法可靠证实，55-67整体保留未知。31-33触台与33-34击球共享边界，不人为移动成精确GT。'),
        '14__14_004':dict(events=[(2,27,29),(1,30,32),(1,39,41),(2,45,47),(1,51,53),(2,54,56),(1,62,64),(2,66,68)],
            unknown=[(74,82)],note='完整0-82帧，再放大48-60帧。52附近球贴远端台面后上升到持拍手，54-56附近随挥拍改变方向；另存51-53触台、54-56击球候选，撤销原先48-58未知区间。不是精确接触GT。末端远端追球接触不可定位。'),
        '23__23_006':dict(events=[(2,13,15),(1,16,18),(1,23,25),(2,31,33),(1,41,43),(2,49,51),(1,54,56),(2,64,67),(1,85,87)],
            unknown=[(90,98)],note='完整0-107帧。旧57远端触台可能偏晚，连续轨迹和画面支持54-56候选；远端击球保留64-67较宽范围。末段扑救90-98人体遮挡，不能仅靠挥拍推定成功接触。'),
        '09__09_003':dict(events=[(2,24,26),(1,27,29),(1,38,40),(2,48,50),(1,58,60),(2,60,63),(1,69,71),(2,75,78)],
            unknown=[(96,107)],note='完整0-113帧，另放大22-41、54-65、90-107。补24-26发球击球候选；59附近是触台，随后球到持拍手并返回，原61触台另存60-63击球候选。末尾高球落至远端，是否上桌及是否有回合外接触不能确定，96-107保留未知。与58-60触台共享60边界，不伪造精确帧。'),
    }
    reviewed=[]
    for cid,decision in cases.items():
        row=next(r for r in document['clips'] if r['clip_id']==cid);n=row['frames'];t=row['timestamps_seconds']
        events=[dict(kind=k,a=a,b=b,position=None,timestamp_start=t[a],timestamp_end=t[b]) for k,a,b in decision['events']]
        unknown=decision['unknown'];pos={i for e in events for i in range(e['a'],e['b']+1)};u={i for a,b in unknown for i in range(a,b+1)}
        assert not pos&u and all(0<=i<n for i in pos|u)
        background=intervals(set(range(n))-pos-u)
        reviewed.append(dict(clip_id=cid,assignment=row['assignment'],frames=n,video_sha256=row['video_sha256'],
            inspected_ranges=[[0,n-1]],events=events,unknown_intervals=unknown,background_intervals=background,
            original_events=row['events'],note=decision['note'],reviewer='current agent, full visual pass',
            independent_human_verified=False,quality='agent_reviewed_candidate; not exact-frame adjudication'))
    dump(EXP/'labels/reviewed_subset.json',dict(source_label_sha256=sha(source),clips=reviewed,completed_clips=len(reviewed),
        scope='Four full clips plus targeted E 16__16_004 overlap; no claim all 123 B-E reviewed'))
    queue=[]
    for row in document['clips']:
        if row['assignment']=='A':continue
        flags=[]
        if not row['original_completion']:flags.append('draft_no_background_supervision')
        if row['assignment']=='D':flags.append('ai_tagged_not_independent_human_review')
        for i,a in enumerate(row['events']):
            for b in row['events'][i+1:]:
                if a['kind']==b['kind'] and abs(row['timestamps_seconds'][a['a']]-row['timestamps_seconds'][b['a']])<.12:
                    flags.append(f'close_same_type_{a["kind"]}_{a["a"]}_{b["a"]}')
        if row['positive_overlap_pairs']:flags.append('shared_interval_boundary_requires_joint_loss')
        queue.append(dict(clip_id=row['clip_id'],assignment=row['assignment'],frames=row['frames'],
            full_agent_review_complete=row['clip_id'] in cases,flags=flags))
    dump(EXP/'analysis/review_queue.json',dict(completed_full_clips=len(reviewed),pending_full_clips=len(queue)-len(reviewed),clips=queue,
        flag_policy='Triage only. Consecutive or close events can be physically real; flags are not automatic deletions.'))
    config_path=EXP/'config.json';cfg=json.loads(config_path.read_text(encoding='utf-8'))
    cfg.update(training_allowed=False,training_block_reason='Full-video sample found missed contacts and ambiguous classes. Additional agent review and frozen reviewed holdout required.',
        reviewed_subset_sha256=sha(EXP/'labels/reviewed_subset.json'),implementation_status='Extraction prepared only; TCN training not implemented/started in this phase')
    dump(config_path,cfg)
    inputs=json.loads((EXP/'analysis/intake.json').read_text(encoding='utf-8'))['source_files']
    for item in inputs:assert sha(ROOT/item['path'])==item['sha256'],'Original submission modified'
    dump(EXP/'analysis/phase_status.json',dict(status='local_intake_and_partial_visual_review',
        raw_sources_unchanged=True,imported_clips=154,full_review_B_to_E=len(reviewed),pending_full_review=len(queue)-len(reviewed),
        training_runs=0,gpu_runs=0,server_used=False,training_allowed=False,
        shared_boundary_review=dict(clip_id='16__16_004',inspected_ranges=[[48,71]],conclusion='Rapid racket then bounce is plausible; preserve raw labels, no exact timestamp adjudication',
            warning='Original ball boxes are navigation only, not contact GT')))
    print(f'{len(reviewed)} full visual reviews and one targeted overlap saved; source hashes unchanged; training gate closed')
if __name__=='__main__':main()

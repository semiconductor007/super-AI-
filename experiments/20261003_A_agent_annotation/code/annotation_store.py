"""Store explicit agent visual decisions, never label by trajectory rules alone."""
import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from prepare_review import DATA, PACK, ROOT

EXP = Path(__file__).resolve().parents[1]
OUTPUT = EXP / 'A_agent_labels.json'
TYPE = {'B': 'bounce', 'R': 'racket'}


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def write_clip(clip_id, events, uncertain=(), flights=(), note=''):
    c = next(c for c in DATA['clips'][6:] if c['clip_id'] == clip_id)
    if OUTPUT.exists(): result = json.loads(OUTPUT.read_text(encoding='utf-8'))
    else:
        result = dict(schema_version=3, kind='agent_visual_interval_annotations', annotator='Codex agent',
                      source_package_id=DATA['package_id'], inventory_sha256=DATA['inventory_sha256'],
                      protected_clip_ids=[c['clip_id'] for c in DATA['clips'][:6]],
                      requested_clip_ids=[c['clip_id'] for c in DATA['clips'][6:]],
                      label_quality='agent_weak_labels_not_independent_ground_truth',
                      human_drafts_modified=False, event_split='UNASSIGNED', clips=[])
    if any(x['clip_id'] == clip_id for x in result['clips']): raise ValueError('Preserve already labelled clip')
    assert sha(PACK/c['video']) == c['video_sha256']
    def interval(a, b):
        assert 0 <= a <= b < len(c['frames'])
        return dict(start_frame_id=a, end_frame_id=b, timestamp_start=c['frames'][a]['timestamp'], timestamp_end=c['frames'][b]['timestamp'])
    entries=[]
    for i,(kind,a,b,reason) in enumerate(events,1):
        entries.append(dict(event_id=f'E{i:03d}', event_type=TYPE[kind], **interval(a,b),
                            evidence_level='image_and_motion_supported', exact_frame_id=None,
                            x=None,y=None,position_status='unknown' if kind=='B' else 'not_required',
                            label_source='agent_visual_weak_label', independent_human_verified=False,
                            training_approved=False, reason=reason))
    unknown=[dict(**interval(a,b),reason=reason,supervision='ignore') for a,b,reason in uncertain]
    negatives=[dict(**interval(a,b),reason=reason,label_source='agent_visual_flight_observation') for a,b,reason in flights]
    # Negatives never overlap event or uncertainty regions.
    for f in negatives:
        for e in entries+unknown: assert f['end_frame_id']<e['start_frame_id'] or f['start_frame_id']>e['end_frame_id']
    row=dict(clip_id=clip_id,source_group=c['group'],source_match_id=c['source_match_id'],
             video_sha256=c['video_sha256'],annotation_sha256=c['annotation_sha256'],
             decoded_frames=len(c['frames']),fps_rational=c['fps_rational'],
             visual_review_complete=True,review_method='All original frames inspected in contact sheets; extra enlarged frames for ambiguous contacts; supplied ball boxes locate ball only',
             events=entries,uncertain_intervals=unknown,flight_negative_intervals=negatives,
             note=note,completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    result['clips'].append(row)
    order={c['clip_id']:i for i,c in enumerate(DATA['clips'])}
    result['clips'].sort(key=lambda x:order[x['clip_id']])
    result['completed_clips']=len(result['clips']); result['batch_complete']=len(result['clips'])==len(result['requested_clip_ids'])
    result['updated_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    OUTPUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(clip_id, 'events',len(entries),'uncertain',len(unknown),'completed',result['completed_clips'])

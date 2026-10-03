"""Versioned visual labels, with explicit full-frame coverage; no original edits."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PACK = ROOT / '团队标注_20261003/A_标注包'
DATA = json.loads((PACK / 'data.js').read_text(encoding='utf-8').split(' = ', 1)[1].strip().rstrip(';'))
OUTPUT = EXP / 'A_reviewed_labels.json'

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')

def intervals(ids):
    result = []
    for i in sorted(ids):
        if result and result[-1][1] == i - 1: result[-1][1] = i
        else: result.append([i, i])
    return result

def save(clip_id, events, unknown, *, inspected_ranges, note):
    """events: (B/R,a,b,reason); unknown: (a,b,reason). Require actual visual inspection."""
    c = next(c for c in DATA['clips'] if c['clip_id'] == clip_id)
    n = len(c['frames']); seen = {i for a, b in inspected_ranges for i in range(a, b + 1)}
    assert seen == set(range(n)), 'Cannot certify complete coverage from a partial review'
    assert digest(PACK / c['video']) == c['video_sha256']
    if OUTPUT.exists(): result = json.loads(OUTPUT.read_text(encoding='utf-8'))
    else:
        result = dict(schema_version=4, kind='agent_full_video_visual_review',
            label_quality='agent_review_not_independent_human_ground_truth',
            source_package_id=DATA['package_id'], requested_clip_ids=[x['clip_id'] for x in DATA['clips']],
            original_annotations_modified=False, clips=[])
    assert clip_id not in {x['clip_id'] for x in result['clips']}, 'Preserve already saved version'
    occupied = set(); entries = []; uncertain = []
    def interval(a, b):
        assert 0 <= a <= b < n
        ids = set(range(a, b + 1)); assert not occupied & ids, 'Overlapping label ranges'
        occupied.update(ids)
        return dict(start_frame_id=a, end_frame_id=b,
            timestamp_start=c['frames'][a]['timestamp'], timestamp_end=c['frames'][b]['timestamp'])
    for index, (kind, a, b, reason) in enumerate(sorted(events, key=lambda e:e[1]), 1):
        assert kind in ('B', 'R')
        entries.append(dict(event_id=f'E{index:03}', event_type={'B':'bounce','R':'racket'}[kind],
            **interval(a, b), timing_quality='narrow_interval' if b-a <= 1 else 'coarse_interval',
            exact_frame_id=None, x=None, y=None, independent_human_verified=False,
            evidence='visual_sequence', reason=reason))
    for a, b, reason in sorted(unknown): uncertain.append(dict(**interval(a, b), reason=reason))
    # Complement is background only AFTER all frames have actually been inspected.
    background = [dict(**dict(start_frame_id=a,end_frame_id=b),
        timestamp_start=c['frames'][a]['timestamp'], timestamp_end=c['frames'][b]['timestamp'])
        for a,b in intervals(set(range(n))-occupied)]
    row = dict(clip_id=clip_id, source_group=c['group'], source_match_id=c['source_match_id'],
        video_sha256=c['video_sha256'], decoded_frames=n, inspected_ranges=inspected_ranges,
        events=entries, uncertain_intervals=uncertain, verified_background_intervals=background,
        note=note, reviewer='current agent, full visual pass; not independent human',
        completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    result['clips'].append(row); order = {c['clip_id']:i for i,c in enumerate(DATA['clips'])}
    result['clips'].sort(key=lambda x:order[x['clip_id']]); result['completed_clips']=len(result['clips'])
    result['batch_complete']=len(result['clips'])==len(DATA['clips'])
    write_json(OUTPUT,result)
    print(clip_id, len(entries), 'events;', len(occupied)-sum(e['end_frame_id']-e['start_frame_id']+1 for e in entries), 'unknown frames;', result['completed_clips'], '/', len(DATA['clips']), flush=True)

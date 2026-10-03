"""Explicit visual-review decisions. No automatic labeling from trajectory turns."""
import json
from pathlib import Path
from review_store import ROOT, DATA, OUTPUT, save

PRIOR = json.loads((ROOT/'experiments/20261003_A_agent_annotation/A_agent_labels.json').read_text(encoding='utf-8'))

def prior_case(clip_id, ranges, note, *, replacements=None, remove=(), unknown=None, extra=()):
    """Called only for clips actually inspected; retain prior proposals after visual review."""
    row=next(c for c in PRIOR['clips'] if c['clip_id']==clip_id)
    events=[]
    for e in row['events']:
        if e['event_id'] in remove:continue
        a,b=(replacements or {}).get(e['event_id'],(e['start_frame_id'],e['end_frame_id']))
        events.append(('B' if e['event_type']=='bounce' else 'R',a,b,e['reason']))
    events.extend(extra)
    uncertain=unknown if unknown is not None else [(u['start_frame_id'],u['end_frame_id'],u['reason']) for u in row['uncertain_intervals']]
    save(clip_id,events,uncertain,inspected_ranges=ranges,note=note+' Prior proposals were used as navigation and rechecked; not a blind independent annotation.')

def existing(clip_id):
    return OUTPUT.exists() and clip_id in {c['clip_id'] for c in json.loads(OUTPUT.read_text(encoding='utf-8'))['clips']}

def main():
    # Each case below corresponds to an actual full contact-sheet visual pass.
    if not existing('20__20_003'):
        prior_case('20__20_003',[(0,285)],'完整0-285帧逐帧接触图查看；147附近放大图此前已核对，0.16秒跨类别抑制不能用于此片段。末段网台混淆仍记未知。')

if __name__=='__main__':main()

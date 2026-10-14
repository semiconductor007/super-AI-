"""Describe context sensitivity of frozen outputs; never treats predicted z as truth."""
from pathlib import Path
import json, statistics, hashlib

B = Path(__file__).resolve().parents[1]
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

p = read(B / 'protocols/context.json')
records = []; cases = []
fixed_cases = [('v000085', 113), ('v000085', 52)]
for vid, inp in p['inputs'].items():
    old = read(inp['extended']['path'])
    if old['source'] == 'same_old_cached_prediction': old = read(inp['old_window']['path'])
    new = read(B / 'runs/videos' / (vid + '.json'))
    lookup = {w['center']: w for w in old['windows']}
    for w in new['windows']:
        if w['status'] != 'inferred': continue
        ow = lookup[w['center']]; k = ow['frames'].index(w['center'])
        before = ow['z_bottom_m'][k]; after = w['z_bottom_m'][2]
        item = {'video_id': vid, 'center': w['center'], 'original_n': len(ow['frames']),
                'baseline_center_z_m': before, 'nearest5_center_z_m': after,
                'absolute_center_z_shift_m': abs(after - before),
                'baseline_center_valley': ow['center_is_valley'], 'nearest5_center_valley': w['center_is_valley']}
        records.append(item)
        if (vid, w['center']) in fixed_cases:
            cases.append({**item, 'baseline_frames': ow['frames'], 'baseline_z_m': ow['z_bottom_m'],
                          'nearest5_frames': w['frames'], 'nearest5_z_m': w['z_bottom_m'],
                          'case_source': 'preexisting previous-round image diagnostic; not newly selected by score'})
shifts = sorted(r['absolute_center_z_shift_m'] for r in records)
summary = {'status': 'complete', 'number_of_paired_supported_centers': len(records),
           'median_absolute_center_z_shift_cm': statistics.median(shifts) * 100,
           'maximum_absolute_center_z_shift_cm': max(shifts) * 100,
           'changed_valley_flags': sum(r['baseline_center_valley'] != r['nearest5_center_valley'] for r in records),
           'same_five_input_checks': read(B / 'runs/receipt.json')['same_five_input_invariance_checks'],
           'fixed_preexisting_cases': cases, 'records': records,
           'protocol_sha256': sha(B / 'protocols/context.json'),
           'interpretation': 'Paired change in model predictions, not physical height error or accuracy; overlapping windows are correlated.'}
out = B / 'analysis/context_sensitivity.json'; out.parent.mkdir(parents=True, exist_ok=True)
with out.open('x') as f: json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({k:v for k,v in summary.items() if k not in ['records','same_five_input_checks','fixed_preexisting_cases']}, ensure_ascii=False, indent=2))

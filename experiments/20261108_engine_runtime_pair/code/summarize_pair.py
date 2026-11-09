"""Summarize the single completed pair without GT or additional model execution."""
import json
import math
from pathlib import Path
import statistics

EXP = Path(__file__).resolve().parents[1]
COLLECTION = EXP / 'runs/server_release_acceptance_v001/collection_20261109T085342334364Z'
ROOT = COLLECTION / 'extracted/runs/pair_v001'

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def predictions(p):
    rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    out = {(r['video_id'], r['frame_id']): r for r in rows}
    assert len(out) == len(rows)
    return out

receipt = read(ROOT / 'batch_receipt.json')
assert receipt['completed'] and receipt['model_runs_started'] == 2
replay = read(ROOT / 'same_tensor/result.json')
assert replay['status'] == 'completed' and replay['forward_count'] == 16
arms = {a: predictions(ROOT / 'runs' / a / 'predictions.jsonl') for a in ('OLD', 'NEW')}
common = sorted(arms['OLD'].keys() & arms['NEW'].keys())
# Official records use x/y at the top level.
dist = [math.hypot(arms['OLD'][k]['x'] - arms['NEW'][k]['x'],
                   arms['OLD'][k]['y'] - arms['NEW'][k]['y']) for k in common]
probes = []
overhead = dict(OLD=0.0, NEW=0.0)
for row in replay['windows']:
    vid = row['video_id']
    a, b = [read(ROOT / 'runs' / arm / 'diagnostics/engine_input_probe_v001' / (vid + '.json'))
            for arm in ('OLD', 'NEW')]
    for arm, meta in zip(('OLD', 'NEW'), (a, b)):
        overhead[arm] += meta['probe_overhead_seconds']
    probes.append(dict(video_id=vid, rgb_equal=a['rgb'] == b['rgb'],
        input_equal=a['model_calls'][0]['model_input']['sha256'] == b['model_calls'][0]['model_input']['sha256'],
        runtime_threads_equal=a['runtime_after_parent_prepare'] == b['runtime_after_parent_prepare'],
        old_repeat_equal=row['outputs']['old']['repeat_difference']['byte_equal'],
        new_repeat_equal=row['outputs']['new']['repeat_difference']['byte_equal'],
        old_replay_matches_capture=row['outputs']['old']['captured_old_difference']['byte_equal'],
        new_replay_matches_capture=row['outputs']['new']['sha256'][0] == b['model_calls'][0]['model_output']['sha256'],
        old_new_difference=row['old_new_difference']))
identities = [read(ROOT / 'runs' / arm / 'runtime_identity.json') for arm in ('OLD', 'NEW')]
summary = dict(schema='engine_pair_summary.v1', status='completed_attribution_partial',
    evidence=str(ROOT.relative_to(EXP)).replace('\\', '/'),
    started_at=receipt['started_at'], finished_at=receipt['finished_at'],
    runs=receipt['runs'], comparisons=receipt['comparisons'],
    event_identity=dict(common=len(common), old_only=[list(k) for k in sorted(arms['OLD'].keys()-arms['NEW'].keys())],
                        new_only=[list(k) for k in sorted(arms['NEW'].keys()-arms['OLD'].keys())]),
    xy_distance_pixels=dict(median=statistics.median(dist), maximum=max(dist), count=len(dist)),
    probes=probes, measured_probe_overhead_seconds=overhead,
    same_environment=identities[0]['environment'] == identities[1]['environment'],
    same_ffmpeg_identity={k:v for k,v in identities[0]['ffmpeg'].items() if k != 'ldd'} ==
                         {k:v for k,v in identities[1]['ffmpeg'].items() if k != 'ldd'},
    ffmpeg_comparison_note='Compare file hashes, key library hashes, version and buildconf; ldd process load addresses are not file identity.',
    same_module_identity=identities[0]['modules'] == identities[1]['modules'],
    same_cpu_affinity=identities[0]['affinity'] == identities[1]['affinity'],
    selected_future_engine='NEW: current reference reproduced; no external labels used',
    additional_runs_planned=0, training_runs=0, scoring_runs=0,
    interpretation='Both engines repeat on four identical captured tensors; engine numerical differences exist, but OLD did not recover the historical event set or speed. Stop retrospective search.')
(EXP / 'analysis/pair_summary_v001.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ('runs','probes')}, ensure_ascii=False, indent=2))

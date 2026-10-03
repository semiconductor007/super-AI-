"""Read-only replay of frozen experiment; no fitting, extraction or label edits."""
import hashlib
import json
import runpy
import sys
import tempfile
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / 'experiments/20261003_A_agent_annotation'
sys.path.insert(0, str(OLD / 'code'))
from local_pilot import examples, forward, decode, weak_eval
from prepare_review import DATA

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    protocol = json.loads((OLD / 'analysis/local_protocol.json').read_text(encoding='utf-8'))
    labels = json.loads((OLD / 'A_agent_labels.json').read_text(encoding='utf-8'))
    rows = examples(protocol)
    sources = [OLD / 'A_agent_labels.json', OLD / 'analysis/local_protocol.json',
               OLD / 'code/local_pilot.py', OLD / 'code/recalibrate.py']
    coverage = {}
    nms_conflicts = []
    for r in rows:
        p = r['p']; occupied = set(p['negative_frames'])
        for e in p['events']:
            occupied.update(range(e['a'], e['b'] + 1))
        c = coverage.setdefault(p['split'], dict(frames=0, scored_frames=0, events=0, clips=0))
        c['frames'] += len(r['t']); c['scored_frames'] += len(occupied)
        c['events'] += len(p['events']); c['clips'] += 1
        # Maximum number of distinct positive intervals that ANY output satisfying
        # the existing cross-class 160 ms suppression could cover. DP by frame.
        nodes = [(i, j) for j, e in enumerate(p['events']) for i in range(e['a'], e['b'] + 1)]
        nodes.sort()
        best = []
        for index, (i, event) in enumerate(nodes):
            best.append(1 + max([best[k] for k, (prev, prior_event) in enumerate(nodes[:index])
                                if prior_event != event and r['t'][i] - r['t'][prev] >= .16 - 1e-8] or [0]))
        upper = max(best, default=0)
        if upper < len(p['events']):
            nms_conflicts.append(dict(clip_id=p['clip_id'], positives=len(p['events']),
                                     maximum_recall_count_under_current_nms=upper))
    for c in coverage.values():
        c['scored_fraction'] = c['scored_frames'] / c['frames']
    replay = []
    for seed in protocol['config']['seed']:
        checkpoint = OLD / f'runs/local_oracle_v1/{seed}_labelled.npz'
        metric_path = OLD / f'runs/local_oracle_calibration_v2/{seed}_labelled_metrics.json'
        sources.extend([checkpoint, metric_path])
        saved = json.loads(metric_path.read_text(encoding='utf-8'))
        a = np.load(checkpoint); w = [a['w' + str(i)] for i in range(4)]
        prepared = [dict(r, x=(r['x'] - a['mean']) / a['std']) for r in rows]
        res = dict(seed=seed, threshold=saved['threshold'], splits={})
        for split in coverage:
            subset = [r for r in prepared if r['p']['split'] == split]
            metrics = weak_eval(subset, w, saved['threshold'])
            for key in ('tp', 'fp', 'fn', 'f1'):
                assert abs(metrics[key] - saved[split][key]) < 1e-12
            predictions = ignored = flight_predictions = 0
            for r in subset:
                p = r['p']; occupied = set(p['negative_frames'])
                for e in p['events']: occupied.update(range(e['a'], e['b'] + 1))
                _, lp = forward(r['x'], w); pred = decode(lp, r['t'], saved['threshold'])
                predictions += len(pred)
                ignored += sum(i not in occupied for i, k in pred)
                flight_predictions += sum(i in p['negative_frames'] for i, k in pred)
            res['splits'][split] = dict(predictions=predictions, ignored_predictions=ignored,
                predictions_on_explicit_flight=flight_predictions, metrics=metrics)
        res['public_saved'] = {key: {k: v for k, v in saved['public'][key].items()
                                    if k != 'per_video'} for key in ('candidate', 'frozen_A0')}
        replay.append(res)
    zero_input = []
    by_clip = {c['clip_id']: c for c in DATA['clips']}
    for r in rows:
        if not any(f.get('ball_center') for f in by_clip[r['p']['clip_id']]['frames']):
            zero_input.append(dict(clip_id=r['p']['clip_id'], frames=len(r['t']),
                                   accepted_events=r['p']['events']))
    draft = ROOT / 'experiments/20261003_detector_event_alignment'
    launcher = draft / 'code/launch_extract.py'
    # Reproduce the valid scheduling order: parent writes PID, worker starts.
    # All writes below are sandboxed in a fresh temporary folder, no extraction.
    with tempfile.TemporaryDirectory(prefix='event-audit-launcher-') as tmp:
        base = Path(tmp); (base / 'code').mkdir(); (base / 'logs').mkdir()
        copied = base / 'code/launch_extract.py'; copied.write_bytes(launcher.read_bytes())
        (base / 'logs/extract.pid').write_text('12345\n')
        old_argv = sys.argv[:]; sys.argv = [str(copied), '--worker']
        try:
            runpy.run_path(str(copied), run_name='__main__')
            worker = dict(unexpected_success=True)
        except RuntimeError as exc:
            worker = dict(error=str(exc), exit_record_exists=(base / 'logs/extract.rc').exists(),
                          scope='deterministic parent-before-worker schedule, no server launch')
        finally: sys.argv = old_argv
    sources.append(launcher)
    out = dict(scope='local audit, frozen checkpoints only; zero new training and GPU runs',
        label_counts=dict(clips=len(labels['clips']), raw_events=sum(len(c['events']) for c in labels['clips']),
            accepted_events=sum(len(r['p']['events']) for r in rows),
            accepted_width_frames=dict(Counter(e['b'] - e['a'] + 1 for r in rows for e in r['p']['events']))),
        coverage=coverage, frozen_replay=replay, nms_conflicts=nms_conflicts,
        clips_without_any_ball_input=zero_input,
        draft=dict(config_present=(draft / 'config.json').exists(), launcher_reproduction=worker),
        sources=[dict(path=str(p.relative_to(ROOT)).replace('\\', '/'), sha256=sha(p)) for p in sources])
    target = EXP / 'analysis/audit_evidence.json'; target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(coverage=coverage, nms_conflicts=nms_conflicts, zero_input=zero_input,
                         worker=worker, result=str(target)), ensure_ascii=False))

if __name__ == '__main__': main()

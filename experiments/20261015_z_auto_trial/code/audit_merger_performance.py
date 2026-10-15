"""Read-only recheck of frozen full-run evidence; no model or server access."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from frozen_scorer import evaluate


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    a = ap.parse_args()
    e = a.workspace / 'experiments/20261015_z_auto_trial'
    version = e / 'versions/v003'
    run = e / 'runs/full_v002'
    source = read(version / 'source_manifest.json')['sources']
    for rel, expected in source.items():
        assert digest(version / rel) == expected, rel
    official = read(version / 'official_sources.json')['small_files']
    external_official_data = []
    for row in official:
        path = version / row['path']
        if not path.exists():
            assert '/public_data/' in row['path'], row['path']
            path = a.workspace / row['path']
            external_official_data.append(row['path'])
        assert digest(path) == row['sha256'], row['path']
    receipt = read(run / 'received_identity.json')['files']
    for rel, expected in receipt.items():
        assert digest(e / rel) == expected, rel
    data = a.workspace / 'participant/pingpang/public_data'
    arms = ['Current2D', 'AutoZ', 'Fusion']
    statuses = {arm: read(run / arm / 'run_status.json') for arm in arms}
    scores = {}
    for arm in arms:
        actual = evaluate(data / 'manifest.json', data / 'gt_public.jsonl',
                          run / arm / 'predictions.jsonl', run / arm / 'run_status.json')
        saved = read(run / arm / 'score.json')
        assert actual['scores'] == saved['scores']
        assert actual['aggregate_event_metrics'] == saved['aggregate_event_metrics']
        scores[arm] = actual['scores']
    by = {arm: {v['video_id']: v for v in status['videos']} for arm, status in statuses.items()}
    rows = []
    for f in sorted((run / 'Fusion/diagnostics').glob('*_events.json')):
        d = read(f)
        vid = f.stem.removesuffix('_events')
        z = d['automatic_z']
        control = read(run / 'Current2D/diagnostics' / f.name)
        pure = read(run / 'AutoZ/diagnostics' / f.name)
        assert d['raw_detections'] == control['raw_detections'] == pure['raw_detections']
        eligible = {r['observed_frame_id'] for r in d['raw_detections']
                    if not r['center_is_padding'] and r['detection'] is not None
                    and r['detection']['conf'] >= .75}
        required = eligible | {z['reference_frame']}
        unused = [r['frame_id'] for r in z['registration'] if r['frame_id'] not in required]
        used = {i for w in z['windows'] if w['status'] == 'inferred' for i in w['frames']}
        assert not used.intersection(unused)
        rows.append(dict(video_id=vid, table_forwards=len(z['reference_review']),
                         registration_frames=len(z['registration']),
                         unused_registration_frames=unused,
                         z_windows=z.get('inferred_windows', 0),
                         z_batches=math.ceil(z.get('inferred_windows', 0) / 16),
                         diagnostic_bytes=f.stat().st_size,
                         solution_delta_sec=round(by['Fusion'][vid]['solution_sec']-
                                                  by['Current2D'][vid]['solution_sec'], 2)))
    totals = {arm: dict(timing=status['timing'],
                       decode_sec=round(sum(v['decode_sec'] for v in status['videos']), 2),
                       solution_sec=round(sum(v['solution_sec'] for v in status['videos']), 2))
              for arm, status in statuses.items()}
    delta = scores['Fusion']['accuracy_out_of_75'] - scores['Current2D']['accuracy_out_of_75']
    tie_fps = 1 + (24 - delta) * 49 / 24
    result = dict(scope='Audit of existing public-development runs, no new inference',
                  source_files_verified=len(source), official_files_verified=len(official),
                  external_official_data_verified=external_official_data,
                  received_files_verified=len(receipt), raw_detector_streams_exact_videos=len(rows),
                  scores=scores, timing=totals, videos=rows,
                  table_forwards=sum(r['table_forwards'] for r in rows),
                  registration_frames=sum(r['registration_frames'] for r in rows),
                  unnecessary_registration_frames=sum(len(r['unused_registration_frames']) for r in rows),
                  z_windows=sum(r['z_windows'] for r in rows), z_batches=sum(r['z_batches'] for r in rows),
                  diagnostic_bytes=sum(r['diagnostic_bytes'] for r in rows),
                  break_even_fps_conditional_on_unchanged_accuracy=tie_fps,
                  break_even_infer_seconds=2109 / tie_fps,
                  source_manifest_sha256=digest(version / 'source_manifest.json'),
                  limitations=['No per-stage GPU profile; counts are not measured speedups',
                               'One completed run per final arm; order and thread policies differ',
                               'AutoZ also executes the complete 2D shadow path',
                               'Public development data, not hidden generalization evidence'])
    output = e / 'analysis/merger_performance_audit.json'
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['videos', 'scores']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

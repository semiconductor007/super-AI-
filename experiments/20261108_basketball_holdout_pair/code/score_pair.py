"""Score sealed full-video predictions using the unchanged historical adapter."""
import argparse
import pathlib
import subprocess
import sys
from collections import Counter

EXPERIMENTS = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / '20261108_basketball_tracklet_refine/code'))
from common import metrics, read, recorded_run, save, sha
from evaluate import score

TRACK_EVAL = '12c8791b303e0a0b50f753af204249e622d0281a'


def deltas(base, new):
    return {key: new[key] - base[key] for key in ('IDF1', 'MOTA', 'FN', 'FP', 'IDSW')}


def box_counts(rows):
    return Counter((r['video_id'], r['frame_id'], tuple(r['bbox'])) for r in rows)


def run(a):
    protocol = read(a.run / 'protocol.json')
    sealed = read(a.run / 'sealed_before_GT.json')
    assert not sealed['GT_read'] and read(a.run / 'process.json')['exit_code'] == 0
    original = read(a.original_protocol)
    manifest = a.input / 'manifest.json'
    assert sha(manifest) == original['original_holdout_manifest_sha256']
    videos = read(manifest)['videos']
    assert protocol['videos'] == [v['video_id'] for v in videos]
    paths = {label: pathlib.Path(record['path']) for label, record in sealed['predictions'].items()}
    assert set(paths) == {'D1_L2', 'C01'}
    assert all(sha(path) == sealed['predictions'][label]['sha256'] for label, path in paths.items())
    assert subprocess.check_output(['git', '-C', str(a.trackeval), 'rev-parse', 'HEAD'], text=True).strip() == TRACK_EVAL
    assert not subprocess.check_output(['git', '-C', str(a.trackeval), 'status', '--porcelain', '--untracked-files=no'])
    scorer_files = {p.relative_to(a.trackeval).as_posix(): sha(p) for p in (a.trackeval / 'trackeval').rglob('*.py')}
    assert all(original['runtime_hashes']['experiments/20261016_basketball_identity_audit/vendor/TrackEval/' + p] == digest
               for p, digest in scorer_files.items())
    adapter = pathlib.Path(metrics.__file__)
    assert sha(adapter) == original['runtime_hashes']['experiments/20261016_basketball_identity_audit/code/standard_metrics.py']
    gt = a.input / 'gt.jsonl'
    assert sha(gt) == protocol['scoring']['GT_expected_sha256'] == original['original_gt_sha256']
    clear_type, identity_type = metrics.setup(a.trackeval)
    config = {'THRESHOLD': 0.5, 'PRINT_CONFIG': False}
    clear, identity = clear_type(config), identity_type(config)
    metrics.check_adapter(clear, identity)
    truth = metrics.group(metrics.rows(gt))
    assert sum(len(rows) for frames in truth.values() for rows in frames.values()) == 50223
    rows = {label: metrics.rows(path) for label, path in paths.items()}
    historical_seal = read(a.historical / 'predictions_sealed_before_GT.json')
    historical_path = a.historical / 'D1_L2_1/predictions.jsonl'
    historical_sha = sha(historical_path)
    assert historical_sha == historical_seal['trials']['D1_L2_1']['prediction_sha256']
    rows['D1_L2_historical_RTX4090'] = metrics.rows(historical_path)
    results = {label: score(truth, predictions, videos, clear, identity) for label, predictions in rows.items()}
    old = read(a.historical / 'comparison.json')['D1_L2']
    for video, stats in results['D1_L2_historical_RTX4090']['videos'].items():
        archived = old['videos'][video]
        assert stats == {'IDF1': archived['Identity']['IDF1'], 'MOTA': archived['CLEAR']['MOTA'],
                         'FN': archived['CLEAR']['CLR_FN'], 'FP': archived['CLEAR']['CLR_FP'],
                         'IDSW': archived['CLEAR']['IDSW'], 'IDTP': archived['Identity']['IDTP'],
                         'CLR_TP': archived['CLEAR']['CLR_TP']}
    base, new = results['D1_L2'], results['C01']
    base_boxes = box_counts(rows['D1_L2'])
    new_boxes = box_counts(rows['C01'])
    removed = base_boxes - new_boxes
    added = new_boxes - base_boxes
    assert not removed, 'Unexpected change to original boxes; inspect before attributing any effect to GAP3'
    empty_frames = {(v['video_id'], f) for v in videos for f in range(v['n_frames'])
                    if not truth[v['video_id']][f]}
    assert len(empty_frames) == 333
    empty_boxes = {label: sum((r['video_id'], r['frame_id']) in empty_frames for r in predictions)
                   for label, predictions in rows.items()}
    save(a.output / 'results.json', {'results': results, 'C01_minus_D1_L2': {
         'aggregate': deltas(base['aggregate'], new['aggregate']),
         'games': {game: deltas(stats, new['games'][game]) for game, stats in base['games'].items()},
         'videos': {vid: deltas(stats, new['videos'][vid]) for vid, stats in base['videos'].items()}},
         'same_backend_pair': True, 'all_historical_D1_L2_video_scores_exact': True,
         'empty_GT_frames': len(empty_frames), 'predictions_in_empty_GT_frames': empty_boxes,
         'preserved_baseline_boxes': sum(base_boxes.values()), 'added_boxes': sum(added.values()),
         'added_boxes_in_empty_GT_frames': sum(n for key, n in added.items() if key[:2] in empty_frames),
         'input_manifest_sha256': sha(manifest), 'GT_sha256': sha(gt), 'sealed_prediction_hashes': sealed['predictions'],
         'historical_prediction_sha256': historical_sha, 'historical_prediction_path': str(historical_path),
         'TrackEval_commit': TRACK_EVAL, 'standard_adapter_sha256': sha(adapter), 'threshold': 0.5})
    print('baseline', base['aggregate'], '\ncandidate', new['aggregate'],
          '\ndelta', deltas(base['aggregate'], new['aggregate']), '\nempty-GT', empty_boxes, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['input', 'run', 'trackeval', 'original-protocol', 'historical', 'output']:
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    recorded_run(args.output, lambda: run(args))

"""Freeze every predicted stream before opening GT. Dev accepts one fixed candidate."""
import argparse
from collections import defaultdict
from itertools import product
import pathlib
import sys
import time

import numpy as np

from common import check_manifest, metrics, read, recorded_run, save, sha


def score(truth, rows, videos, clear, identity):
    pred = metrics.group(rows)
    cr, ir = {}, {}
    games = defaultdict(list)
    for video in videos:
        vid = video['video_id']
        data = metrics.data_for(truth[vid], pred[vid], video['n_frames'])
        cr[vid], ir[vid] = clear.eval_sequence(data), identity.eval_sequence(data)
        games[video['game']].append(vid)

    def summary(ids):
        c = clear.combine_sequences({vid: cr[vid] for vid in ids})
        i = identity.combine_sequences({vid: ir[vid] for vid in ids})
        return {'IDF1': i['IDF1'], 'MOTA': c['MOTA'], 'FN': c['CLR_FN'], 'FP': c['CLR_FP'],
                'IDSW': c['IDSW'], 'IDTP': i['IDTP'], 'CLR_TP': c['CLR_TP']}

    return {'aggregate': summary(list(cr)), 'games': {game: summary(ids) for game, ids in games.items()},
            'videos': {vid: summary([vid]) for vid in cr}}


def shortlist(results, options, design):
    baseline = results['D1_L2']
    base = baseline['aggregate']
    rules = design['calibration_admission']
    verdicts = {}
    for name, spec in options.items():
        if name == 'D1_L2':
            continue
        candidate = results[name]
        agg = candidate['aggregate']
        di = 100*(agg['IDF1']-base['IDF1'])
        dm = 100*(agg['MOTA']-base['MOTA'])
        game_i = {g: 100*(v['IDF1']-baseline['games'][g]['IDF1']) for g,v in candidate['games'].items()}
        game_m = {g: 100*(v['MOTA']-baseline['games'][g]['MOTA']) for g,v in candidate['games'].items()}
        ds = int(agg['IDSW']-base['IDSW'])
        safety = (min(game_i.values()) >= -rules['max_single_game_IDF1_drop_pp']
                  and min(game_m.values()) >= -rules['max_single_game_MOTA_drop_pp']
                  and ds <= rules['split_max_IDSW_increase_pct'] / 100 * base['IDSW'])
        if spec.get('split'):
            passed = (safety and di >= rules['split_min_IDF1_gain_pp']
                      and sum(x > 0 for x in game_i.values()) >= rules['split_min_games_improving'])
        else:
            passed = safety and dm >= rules['fill_min_MOTA_gain_pp'] and di >= 0 and agg['FN'] < base['FN']
        verdicts[name] = {'passes': bool(passed), 'IDF1_gain_pp': di, 'MOTA_gain_pp': dm,
                          'IDSW_delta': ds, 'IDF1_per_game_delta_pp': game_i, 'MOTA_per_game_delta_pp': game_m,
                          'standard_diagnostic_weighted_gain_pp': .6*di+.4*dm}
    names = [name for name, result in verdicts.items() if result['passes']]
    chosen = max(names, key=lambda name: verdicts[name]['standard_diagnostic_weighted_gain_pp'], default=None)
    return chosen, verdicts


def main(a):
    sys.path.insert(0, str(a.task.resolve()))
    from core.types import Track, VideoMeta
    from participant.bb_tracklet_refine_v1.refinement import refine_ids, fill_short_gaps
    from validate import validate_predictions

    manifest = check_manifest(a.input, a.split)
    videos = manifest['videos']
    link = read(a.task/'participant/configs/bb_tracklet_link_v1.json')
    original = metrics.rows(a.original)
    reference = metrics.rows(a.reference)
    grouped = defaultdict(list)
    base_group = defaultdict(list)
    for r in original:
        grouped[r['video_id']].append(Track(r['frame_id'], r['track_id'], tuple(r['bbox'])))
    for r in reference:
        base_group[r['video_id']].append(Track(r['frame_id'], r['track_id'], tuple(r['bbox'])))

    options = {'D1_L2': {}}
    if a.split == 'cal':
        assert a.frozen is None and a.timeline is not None
        design = read(a.design)
        options['GAP3'] = {'gap': design['gap']}
        for n, (coherence, cross) in enumerate(product(design['split_grid']['min_split_coherence'],
                                                        design['split_grid']['max_split_cross_cosine'])):
            options[f'S{n+1:02}'] = {'split': dict(design['fixed_split'], min_split_coherence=coherence,
                                                 max_split_cross_cosine=cross)}
    else:
        assert a.frozen is not None
        lock = read(a.frozen)
        assert lock['calibration_only'] and lock['chosen']
        options[lock['chosen']] = lock['parameters']
        design = None

    if any(spec.get('split') for spec in options.values()):
        assert a.timeline is not None
        assert read(a.timeline/'process.json')['exit_code'] == 0
        cached = read(a.timeline/'protocol.json')
        assert cached['split'] == a.split and not cached['GT_opened']
        assert cached['hashes'][str(a.original)] == sha(a.original)
        assert cached['hashes'][str(a.input/'manifest.json')] == sha(a.input/'manifest.json')
        proof = read(a.timeline/'verification.json')
        assert all(sha(a.timeline/p) == h for p,h in proof['files'].items())
        timeline = read(a.timeline/'tracklets.json')
    else:
        timeline = None
    sources = [a.original, a.reference, a.input/'manifest.json', pathlib.Path(__file__),
               a.design if design else a.frozen, a.task/'participant/configs/bb_tracklet_link_v1.json',
               a.task/'participant/bb_tracklet_refine_v1/refinement.py',
               a.task/'participant/bb_tracklet_link_v1/linker.py']
    protocol = {'split': a.split, 'candidate_options': options, 'new_weights': False,
                'GT_used_to_predict': False, 'holdout_read': False, 'detector_reused_from_prior_full_inference': True,
                'hashes': {str(p): sha(p) for p in sources}}
    save(a.output/'protocol.json', protocol)
    predictions, debug = {k: [] for k in options}, {k: [] for k in options}
    for index, v in enumerate(videos):
        vid = v['video_id']
        raw, base = grouped[vid], base_group[vid]
        if timeline is not None:
            data = np.load(a.timeline/f'features_{index}.npy', allow_pickle=False)
            assert refine_ids(timeline[vid], data, raw, link)[0] == base, (vid, 'L2 changed')
        for name, spec in options.items():
            start = time.perf_counter()
            after, cuts, links = base, [], []
            if 'split' in spec:
                after, cuts, links = refine_ids(timeline[vid], data, raw, link, spec['split'])
            added = []
            if 'gap' in spec:
                after, added = fill_short_gaps(raw, after, spec['gap'])
            assert len(after) == len(raw)+len(added)
            predictions[name].extend({'video_id': vid, **r.to_dict()} for r in after)
            debug[name].append({'video_id': vid, 'cuts': cuts, 'added_boxes': len(added), 'links': len(links),
                                'postprocessing_cpu_sec': time.perf_counter()-start})
    sealed = {}
    for name, rows in predictions.items():
        path = a.output/f'{name}_predictions.jsonl'
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            import json
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        fmt = validate_predictions(path, [VideoMeta.from_entry(v) for v in videos])
        assert fmt['n_errors'] == fmt['n_warnings'] == 0, fmt
        sealed[name] = {'sha256': sha(path), 'validation': fmt}
    save(a.output/'sealed_before_GT.json', sealed)
    save(a.output/'postprocessing.json', debug)
    gt_path = a.input/'gt.jsonl'
    truth = metrics.group(metrics.rows(gt_path))
    CLEAR, Identity = metrics.setup(a.trackeval)
    clear, identity = CLEAR({'THRESHOLD': .5, 'PRINT_CONFIG': False}), Identity({'THRESHOLD': .5, 'PRINT_CONFIG': False})
    metrics.check_adapter(clear, identity)
    results = {}
    for name, rows in predictions.items():
        result = score(truth, rows, videos, clear, identity)
        results[name] = result
        print(name, result['aggregate'], flush=True)
    save(a.output/'results.json', {'standard_TrackEval_not_platform': True, 'GT_sha256': sha(gt_path),
                                  'variants': results})
    if design is not None:
        chosen, verdicts = shortlist(results, options, design)
        save(a.output/'decision.json', {'calibration_only': True, 'chosen': chosen,
                                      'parameters': options.get(chosen), 'verdicts': verdicts})
        print('Frozen choice:', chosen, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['task', 'input', 'original', 'reference', 'trackeval', 'output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    p.add_argument('--timeline', type=pathlib.Path)
    p.add_argument('--frozen', type=pathlib.Path)
    p.add_argument('--design', type=pathlib.Path, default=pathlib.Path(__file__).with_name('design.json'))
    p.add_argument('--split', choices=['cal', 'dev'], required=True)
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))

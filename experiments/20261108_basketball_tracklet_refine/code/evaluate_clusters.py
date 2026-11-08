"""Calibrate an additional appearance stage on saved train-side L2 crops only."""
import argparse
from collections import defaultdict
from itertools import product
import json
import pathlib
import sys
import time

import numpy as np

from common import check_manifest, metrics, read, recorded_run, save, sha
from evaluate import score


def main(a):
    sys.path.insert(0, str(a.task.resolve()))
    from core.types import Track, VideoMeta
    from participant.bb_tracklet_link_v1.linker import link_tracklets
    from participant.bb_cluster_link_v1.linker import consolidate
    from participant.bb_tracklet_refine_v1.refinement import fill_short_gaps
    from validate import validate_predictions
    manifest = check_manifest(a.input, a.split)
    videos = manifest['videos']
    check = read(a.features/'verification.json')
    assert read(a.features/'process.json')['exit_code'] == 0 and not check['GT_opened']
    assert check['decoded_frames'] == sum(v['n_frames'] for v in videos)
    assert all(sha(a.features/p) == h for p,h in check['files'].items())
    capture = read(a.features/'protocol.json')
    assert capture['hashes'][str(a.original)] == sha(a.original)
    assert capture['hashes'][str(a.input/'manifest.json')] == sha(a.input/'manifest.json')
    link_cfg = read(a.task/'participant/configs/bb_tracklet_link_v1.json')
    gap_cfg = read(a.task/'participant/configs/bb_tracklet_refine_v1.json')
    design = read(a.design)
    if a.split == 'cal':
        assert a.frozen is None
        options = {f'C{i+1:02}': {'min_chain_cosine': sim, 'min_chain_margin': margin,
                                  'min_cross_member_cosine': design['min_cross_member_cosine']}
                   for i,(sim,margin) in enumerate(product(design['min_chain_cosine'], design['min_chain_margin']))}
    else:
        decision = read(a.frozen)
        assert decision['calibration_only'] and decision['chosen']
        options = {decision['chosen']: decision['parameters']}
    proto = {'split': a.split, 'options': options, 'GT_used_to_predict': False, 'holdout_read': False,
             'no_extra_model_inference_in_postprocessing': True,
             'hashes': {str(p): sha(p) for p in [a.original,a.reference,a.input/'manifest.json',a.design,
                        a.features/'verification.json',pathlib.Path(__file__),
                        a.task/'participant/bb_cluster_link_v1/linker.py']}}
    save(a.output/'protocol.json', proto)
    tracklets = defaultdict(list)
    for t in read(a.features/'tracklets.json'):
        tracklets[t['video_id']].append(t)
    x = np.load(a.features/'features.npz', allow_pickle=False)['features']
    raw = defaultdict(list)
    base = defaultdict(list)
    for dest, path in [(raw,a.original),(base,a.reference)]:
        for r in metrics.rows(path):
            dest[r['video_id']].append(Track(r['frame_id'], r['track_id'], tuple(r['bbox'])))
    predicted, audit = {k: [] for k in ['GAP3', *options]}, {k: [] for k in options}
    for v in videos:
        vid = v['video_id']
        rows = raw[vid]
        tracks = tracklets[vid]
        parent,_ = link_tracklets(tracks, x, link_cfg)

        def finish(parents):
            ids = {r['track_id']: tracks[parents[i]]['track_id'] for i,r in enumerate(tracks)}
            linked = [Track(t.frame_id, ids[t.track_id], t.bbox) for t in rows]
            return fill_short_gaps(rows, linked, gap_cfg)

        assert finish(parent)[0] == base[vid], (vid, 'GAP3 not reproduced')
        predicted['GAP3'].extend({'video_id': vid, **r.to_dict()} for r in base[vid])
        for key,cfg in options.items():
            t = time.perf_counter()
            parents,_,edges = consolidate(tracks, x, link_cfg, cfg)
            final, added = finish(parents)
            audit[key].append({'video_id': vid, 'new_links': edges, 'added_boxes': len(added),
                               'cpu_postprocess_sec': time.perf_counter()-t})
            predicted[key].extend({'video_id': vid, **r.to_dict()} for r in final)
    sealed = {}
    for key,rows in predicted.items():
        path = a.output/f'{key}_predictions.jsonl'
        with path.open('x', encoding='utf-8', newline='\n') as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        valid = validate_predictions(path, [VideoMeta.from_entry(v) for v in videos])
        assert valid['n_errors'] == valid['n_warnings'] == 0, valid
        sealed[key] = {'prediction_sha256': sha(path), 'format': valid}
    save(a.output/'sealed_before_GT.json', sealed)
    save(a.output/'links.json', audit)
    truth = metrics.group(metrics.rows(a.input/'gt.jsonl'))
    CLEAR, Identity = metrics.setup(a.trackeval)
    clear, identity = CLEAR({'THRESHOLD': .5, 'PRINT_CONFIG': False}), Identity({'THRESHOLD': .5, 'PRINT_CONFIG': False})
    results = {name: score(truth, rows, videos, clear, identity) for name,rows in predicted.items()}
    save(a.output/'results.json', {'standard_TrackEval_not_platform': True, 'GT_sha256': sha(a.input/'gt.jsonl'),
                                  'variants': results})
    for key,r in results.items():
        print(key, r['aggregate'], flush=True)
    if a.split == 'cal':
        rules, baseline = design['rules'], results['GAP3']
        verdicts = {}
        for key in options:
            r = results[key]
            di,dm = [100*(r['aggregate'][metric]-baseline['aggregate'][metric]) for metric in ['IDF1','MOTA']]
            ds = int(r['aggregate']['IDSW']-baseline['aggregate']['IDSW'])
            gains = {g: 100*(v['IDF1']-baseline['games'][g]['IDF1']) for g,v in r['games'].items()}
            ok = (di >= rules['min_IDF1_gain_pp'] and dm >= -rules['max_MOTA_loss_pp']
                  and ds <= baseline['aggregate']['IDSW']*rules['max_IDSW_increase_pct']/100
                  and min(gains.values()) >= -rules['max_game_IDF1_loss_pp']
                  and sum(v > 0 for v in gains.values()) >= rules['min_games_improved'])
            verdicts[key] = {'passes': bool(ok), 'IDF1_gain_pp': di, 'MOTA_gain_pp': dm, 'IDSW_delta': ds,
                             'IDF1_game_gains_pp': gains, 'weighted_gain': .6*di+.4*dm}
        chosen = max([k for k,v in verdicts.items() if v['passes']],
                     key=lambda k: verdicts[k]['weighted_gain'], default=None)
        save(a.output/'decision.json', {'calibration_only': True, 'chosen': chosen, 'parameters': options.get(chosen),
                                      'verdicts': verdicts})
        print('Frozen chain stage choice:', chosen, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['task', 'input', 'original', 'reference', 'features', 'trackeval', 'output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    p.add_argument('--split', choices=['cal','dev'], required=True)
    p.add_argument('--frozen', type=pathlib.Path)
    p.add_argument('--design', type=pathlib.Path, default=pathlib.Path(__file__).with_name('cluster_design.json'))
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))

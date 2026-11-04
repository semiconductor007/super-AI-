"""One ten-fold CPU MLP experiment; reuses the frozen dataset and event scorer."""
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261103_robust_table_and_heads'
sys.path.insert(0, str(OLD / 'code'))
from build_head_dataset import load, save, sha, require
import train_2d_heads as previous
import evaluate_head_oof as evaluation
import numpy as np


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FEATURE_CODE = EXP / 'versions/v001/participant/pingpang/participant/trajectory_mlp_v001.py'
features = import_file('trajectory_mlp_features', FEATURE_CODE)


def feature_checks():
    # Independent linear side motion survives a corrupted center and uses real dt.
    x = np.zeros((1, 15, 23), dtype=np.float64)
    for j, t in [(4, -.12), (5, -.07), (6, -.03), (8, .03), (9, .08), (10, .12)]:
        x[0, j, [0, 1, 7]] = 1
        x[0, j, 3] = t
        x[0, j, 5:7] = [0.5 + 2*t, 0.5 - t]
    summary = np.zeros((1, 27), dtype=np.float64)
    z = features.augment(x, summary)[:, 27:]
    assert z.shape == (1, 17) and np.allclose(z[0, [3, 4, 10, 11]], [2, -1, 2, -1])
    assert z[0, 5] == z[0, 12] == 1 and np.allclose(z[0, [6, 13, 15, 16]], 0)
    x[0, 7, 5:7] = [100, -100]
    assert np.array_equal(z, features.augment(x, summary)[:, 27:])
    x[0, 4, 1] = 0  # Two points: velocity known, residual absent.
    two = features.augment(x, summary)[0, 27:]
    assert two[0] == 1 and two[5] == 0 and two[6] == 0
    x[0, 5, 1] = 0
    assert features.augment(x, summary)[0, 27] == 0
    x[0, 5, 1], x[0, 5, 3] = 1, -.12  # 90ms gap: reject this side.
    assert features.augment(x, summary)[0, 27] == 0
    return {'irregular_pts_linear_slopes': True, 'center_excluded': True,
            'two_point_residual_missing': True, 'insufficient_or_gapped_support_missing': True}


def fit(x, y, protocol, directory):
    import torch
    from participant.candidate_heads_2d_v001.models import ThreeClassMLP
    statistics = features.fit_statistics(x)
    tx = torch.from_numpy(features.transform(x, statistics))
    ty = torch.from_numpy(y.astype(np.int64))
    seed = protocol['training']['seed']
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = ThreeClassMLP(44).cpu().float().train()
    cfg = protocol['optimizer']
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], betas=tuple(cfg['betas']),
                                 eps=cfg['epsilon'], weight_decay=cfg['weight_decay'])
    started, steps = time.perf_counter(), 0
    with (directory / 'epochs.jsonl').open('x', encoding='utf-8') as stream:
        for epoch in range(1, protocol['training']['epochs'] + 1):
            order, total = torch.randperm(len(y), generator=rng), 0.0
            for start in range(0, len(y), protocol['training']['batch_size']):
                require(time.perf_counter()-started < 120, 'Unexpected fit over 120 seconds')
                indices = order[start:start+protocol['training']['batch_size']]
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(tx[indices]), ty[indices])
                require(bool(torch.isfinite(loss)), 'Nonfinite loss')
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
                steps += 1
            stream.write(json.dumps({'epoch': epoch, 'training_online_ce': total / len(y),
                                     'optimizer_steps': steps}) + '\n')
            stream.flush()
    model.eval()
    with torch.inference_mode():
        accuracy = float((model(tx).argmax(1) == ty).float().mean())
    return model, statistics, {'training_rows': len(y), 'class_counts': np.bincount(y, minlength=3).tolist(),
        'epochs': epoch, 'optimizer_steps': steps, 'training_accuracy': accuracy,
        'fit_seconds': time.perf_counter()-started, 'parameters': sum(p.numel() for p in model.parameters())}


def main():
    out = EXP / 'runs/lofo_v001'
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = {'started_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
              'argv': sys.argv, 'completed': False, 'exit_code': None, 'fits_completed': 0}
    (out / 'pid.txt').write_text(str(os.getpid()), encoding='ascii')
    def checkpoint_status():
        (out / 'run_status.json').write_text(json.dumps(status, indent=2)+'\n', encoding='utf-8')
    checkpoint_status()
    try:
        import torch
        require(torch.__version__ == '2.1.2+cpu', 'Use existing fixed CPU environment')
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        protocol = load(EXP / 'protocol.json')
        checks = feature_checks()
        dataset = ROOT / protocol['dataset']
        require(sha(dataset / 'manifest.json') == protocol['dataset_manifest_sha256'], 'Dataset identity changed')
        xs, y, index, folds = previous.inputs(dataset)
        allowed = set(load(ROOT / 'experiments/20261102_research_foundation/data/development_videos.json')['video_ids'])
        require({r['video_id'] for r in index} <= allowed and len(allowed) == 121, 'Unexpected source pool')
        feature_start = time.perf_counter()
        x = features.augment(xs['tcn'], xs['mlp'])
        feature_seconds = time.perf_counter()-feature_start
        require(x.shape == (921, 44) and np.array_equal(x[:, :27], xs['mlp']), 'Base feature change')
        np.savez_compressed(out / 'features.npz', features=x)
        scores = np.full((len(y), 3), np.nan, dtype=np.float32)
        seen = np.zeros(len(y), dtype=int)
        fits = []
        for fold in folds:
            directory = out / 'folds' / f"{fold['fold_id']:02d}"
            directory.mkdir(parents=True)
            tr, ho = np.asarray(fold['train_rows']['mlp']), np.asarray(fold['held_out_rows'])
            require(not set(tr) & set(ho), 'Train/holdout overlap')
            require(all(index[i]['camera_family'] != fold['held_out_family'] for i in tr), 'Source overlap')
            model, norm, diagnostic = fit(x[tr], y[tr], protocol, directory)
            normalized = features.transform(x[ho], norm)
            with torch.inference_mode():
                scores[ho] = model(torch.from_numpy(normalized)).softmax(-1).numpy()
            seen[ho] += 1
            torch.save({'state_dict': model.state_dict(), 'input_dim': 44, 'epoch': 80,
                        'seed': 20261103, 'held_out_family': fold['held_out_family']}, directory / 'model.pt')
            save(directory / 'normalization.json', norm)
            np.savez_compressed(directory / 'heldout_scores.npz', row_indices=ho, probabilities=scores[ho])
            diagnostic.update(held_out_family=fold['held_out_family'], train_rows=tr.tolist(), held_out_rows=ho.tolist(),
                              model_sha256=sha(directory / 'model.pt'), normalization_sha256=sha(directory / 'normalization.json'))
            save(directory / 'fit_result.json', diagnostic)
            fits.append(diagnostic)
            status['fits_completed'] += 1
            checkpoint_status()
            print(f"fold {fold['fold_id']+1}/10 completed: {diagnostic['fit_seconds']:.2f}s", flush=True)
        require(np.all(seen == 1) and np.isfinite(scores).all(), 'Incomplete OOF prediction')
        old_report = load(OLD / 'runs/head_evaluation_v001/report.json')
        oof_path = OLD / 'runs/head_training_v002/oof_predictions.jsonl'
        require(sha(oof_path) == old_report['source_seal']['oof_sha256'], 'Old TCN scores changed')
        old_oof = {r['candidate_id']: r for r in evaluation.allowed_rows(oof_path, allowed)}
        oof = {}
        with (out / 'oof_predictions.jsonl').open('x', encoding='utf-8') as stream:
            for i, row in enumerate(index):
                previous_score = old_oof[row['candidate_id']]
                p = scores[i].tolist()
                mlp_delete = p[1] > p[0] and p[1] > p[2]
                item = {'candidate_id': row['candidate_id'], 'video_id': row['video_id'],
                        'native_frame': row['native_frame'], 'held_out_family': row['camera_family'],
                        'tcn_probabilities': previous_score['tcn_probabilities'], 'mlp_probabilities': p,
                        'tcn_delete': previous_score['tcn_delete'], 'mlp_delete': mlp_delete,
                        'joint_delete': mlp_delete and previous_score['tcn_delete']}
                evaluation.decisions(item)
                oof[row['candidate_id']] = item
                stream.write(json.dumps(item) + '\n')
        old_policy = load(OLD / 'data/event_evaluation_protocol_v001.json')
        timeline_path = ROOT / 'experiments/20261103_annotation_reuse/runs/reuse_prepare_v001/timeline.json'
        evaluator_path = ROOT / 'experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py'
        require(sha(timeline_path) == old_policy['timeline_sha256'] and sha(evaluator_path) == old_policy['evaluator_sha256'], 'Evaluation inputs changed')
        evaluator = import_file('frozen_timeline_evaluator', evaluator_path)
        timeline = load(timeline_path)
        require(set(evaluator.validate_timeline(timeline)) == allowed, 'Timeline source pool changed')
        parent = load(OLD / 'runs/head_evaluation_v001/parent/strict.json')['event_outcomes']
        parent = [{k: p[k] for k in ('clip_id', 'native_frame_id', 'pts_seconds', 'x', 'y')} for p in parent]
        expected_parent = {r['candidate_id'] for r in index if r['p1_parent_member']}
        identity = lambda p: f"{p['clip_id']}:{p['native_frame_id']}"
        require(len(parent) == 799 and {identity(p) for p in parent} == expected_parent, 'Parent event set changed')
        comparison = {name: old_report['comparison'][old] for name, old in [('parent', 'parent'), ('old_mlp', 'mlp'), ('old_joint', 'joint')]}
        results = {}
        for arm, decision in [('trajectory_mlp', 'mlp_delete'), ('trajectory_joint', 'joint_delete')]:
            kept = [p for p in parent if not oof[identity(p)][decision]]
            with (out / f'{arm}_predictions.jsonl').open('x', encoding='utf-8') as stream:
                for p in kept:
                    stream.write(json.dumps(p) + '\n')
            comparison[arm], results[arm] = {}, {}
            for mode, tolerance in [('strict', 0.), ('tolerance40ms', .040)]:
                score = evaluator.evaluate(timeline, kept, tolerance)
                save(out / arm / f'{mode}.json', score)
                comparison[arm][mode] = evaluation.compact(score)
                results[arm][mode] = score
        old_score = load(OLD / 'runs/head_evaluation_v001/joint/strict.json')
        new_score = results['trajectory_joint']['strict']
        old_events = {identity(p): p for p in old_score['event_outcomes']}
        new_events = {identity(p): p for p in new_score['event_outcomes']}
        changed = [{'change': change, 'candidate_id': cid, 'event': source[cid]}
                   for change, ids, source in [('restored', new_events.keys()-old_events.keys(), new_events),
                                               ('removed', old_events.keys()-new_events.keys(), old_events)] for cid in sorted(ids)]
        save(out / 'changed_events.json', changed)
        a, b = comparison['old_joint']['strict'], comparison['trajectory_joint']['strict']
        ga = {g['camera_family']: g for g in a['families']}
        gb = {g['camera_family']: g for g in b['families']}
        gains = [g for g in ga if gb[g]['f1'] > ga[g]['f1']]
        losses = [g for g in ga if gb[g]['f1'] < ga[g]['f1']]
        gates = {'micro_f1_improves': b['metrics']['f1'] > a['metrics']['f1'],
                 'macro_f1_not_lower': b['family_macro_f1'] >= a['family_macro_f1'],
                 'tp_not_lower': b['metrics']['tp'] >= a['metrics']['tp'],
                 'at_least_two_gaining_families': len(gains) >= 2}
        report = {'completed': True, 'comparison': comparison, 'screening': gates,
                  'advance': all(gates.values()), 'gaining_families': gains, 'losing_families': losses,
                  'changed_counts': dict(Counter(f"{p['change']}:{p['event']['assessment']}" for p in changed)),
                  'classification': previous.classification(y, scores, [r['camera_family'] for r in index], 3),
                  'feature_checks': checks, 'feature_build_seconds': feature_seconds,
                  'both_sides_fit_count': int(x[:, 41].sum()),
                  'model_fits': 10, 'epochs_per_fit': 80, 'tcn_fits': 0, 'final_full121_fit': False,
                  'model_parameters': fits[0]['parameters'],
                  'fit_summaries': [{k: v for k, v in f.items() if k not in ('train_rows', 'held_out_rows')} for f in fits],
                  'input_hashes': {'dataset_manifest': sha(dataset/'manifest.json'), 'protocol': sha(EXP/'protocol.json'),
                                   'old_oof': sha(oof_path), 'timeline': sha(timeline_path), 'evaluator': sha(evaluator_path)},
                  'output_oof_sha256': sha(out/'oof_predictions.jsonl'),
                  'source_hashes': {'driver': sha(Path(__file__)), 'trajectory_features': sha(FEATURE_CODE)},
                  'wall_seconds': time.perf_counter()-started, 'adopted': False,
                  'claim': protocol['claim'], 'protected33_payloads': False, 'public15_scored': False,
                  'runtime_speed_measured': False}
        save(out / 'report.json', report)
        save(EXP / 'analysis/comparison.json', report)
        status.update(completed=True, exit_code=0, report_sha256=sha(out/'report.json'))
        print(json.dumps({'strict': {a: s['strict']['metrics'] for a, s in comparison.items()},
                          'changes': report['changed_counts'], 'screening': gates}), flush=True)
    except Exception:
        status.update(error=traceback.format_exc(), exit_code=1)
        print(status['error'], file=sys.stderr, flush=True)
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        checkpoint_status()
    return status['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())

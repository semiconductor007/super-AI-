"""One fixed source-held-out experiment for interval-constrained event sets."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import contextlib
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / 'experiments/20261105_coverage_aware_events'
DATA = PARENT / 'runs/dataset_v001'
STRUCTURED = EXP / 'versions/v001/participant/pingpang/participant/event_set_v001/structured.py'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


ref = module('event_set_reused_dense_training', PARENT / 'code/train_dense_context.py')
read, save, sha = ref.read, ref.save, ref.sha


def constraints(index, supervision, allowed):
    grouped, bags = defaultdict(list), defaultdict(list)
    for row in index:
        grouped[row['video_id']].append(row['row_index'])
    for bag in supervision['bags']:
        bags[bag['video_id']].append(bag)
    background = set(supervision['background_indices'])
    result = {}
    for vid in sorted(allowed):
        rows = sorted(grouped[vid], key=lambda i: index[i]['native_pts_seconds'])
        local = {r: i for i, r in enumerate(rows)}
        pts = np.array([index[r]['native_pts_seconds'] for r in rows])
        assert np.all(np.diff(pts) > 0)
        labels = np.full(len(rows), -1, dtype=np.int64)
        for r in rows:
            if r in background:
                labels[local[r]] = -2
        positives = sorted((b for b in bags[vid] if b['class_id'] == 0),
                           key=lambda b: min(local[r] for r in b['indices']))
        for b in bags[vid]:
            if b['class_id'] == 1:
                for r in b['indices']:
                    assert labels[local[r]] == -1
                    labels[local[r]] = -2
        last = -float('inf')
        feasible_example = []
        for k, b in enumerate(positives):
            members = sorted(local[r] for r in b['indices'])
            assert all(labels[i] == -1 for i in members)
            if k:
                assert max(local[r] for r in positives[k-1]['indices']) < min(members)
            labels[members] = k
            possible = [i for i in members if pts[i] >= last + .08 - 1e-9]
            if not possible:
                raise ValueError(f'No feasible 80ms GT set: {vid}, {b["event_id"]}')
            selected = possible[0]
            last = pts[selected]
            feasible_example.append(rows[selected])
        next_indices = np.searchsorted(pts, pts + .08 - 1e-9, side='left')
        assert np.all(next_indices > np.arange(len(rows)))
        result[vid] = dict(rows=rows, labels=labels.tolist(), next_indices=next_indices.tolist(),
                          required_count=len(positives), event_ids=[b['event_id'] for b in positives],
                          feasible_example_rows=feasible_example,
                          camera_family=index[rows[0]]['camera_family'] if rows else None)
    return result


def load():
    manifest, index, windows, supervision, folds, allowed = ref.load_dataset(DATA)
    videos = constraints(index, supervision, allowed)
    return manifest, index, windows, supervision, folds, allowed, videos


def prepare():
    manifest, index, windows, supervision, folds, allowed, videos = load()
    protocol = read(EXP / 'protocol_v001.json')
    assert protocol['training']['fits'] == 10
    structured = module('event_set_structured_prepare', STRUCTURED)
    for vid, v in videos.items():
        value, _ = structured.partition(np.zeros(len(v['rows'])), np.array(v['next_indices'], dtype=np.int64),
                                         np.array(v['labels'], dtype=np.int64), v['required_count'])
        assert np.isfinite(value), vid
    sources = [Path(__file__), STRUCTURED, EXP / 'protocol_v001.json', DATA / 'manifest.json',
               PARENT / 'code/train_dense_context.py', ref.ALLOWED, ref.TIMELINE, ref.SCORER,
               EXP / 'analysis/structured_checks_v001.json']
    sources += sorted((ref.RUNTIME / 'participant/dense_context_v001').glob('*.py'))
    sources += sorted((ref.RUNTIME / 'participant/event_decision_v001').glob('*.py'))
    for name in ('index.jsonl', 'windows.json', 'supervision.json', 'folds.json', 'features.npz'):
        sources.append(DATA / name)
    plan = dict(protocol=protocol, candidates=len(index), videos=len(videos),
                positive_bags=sum(v['required_count'] for v in videos.values()),
                racket_bags=sum(b['class_id'] == 1 for b in supervision['bags']),
                known_negative_rows=sum(sum(x == -2 for x in v['labels']) for v in videos.values()),
                unknown_rows=sum(sum(x == -1 for x in v['labels']) for v in videos.values()),
                feasible_videos=len(videos), empty_candidate_videos=[v for v,x in videos.items() if not x['rows']],
                source_sha256={ref.relative(p): sha(p) for p in sources})
    save(EXP / 'runs/preparation_v001/constraints.json', videos)
    save(EXP / 'analysis/training_plan_v001.json', plan)
    print(json.dumps({k:v for k,v in plan.items() if k not in ('protocol', 'source_sha256')}), flush=True)


def fit(sequence, summary, index, windows, supervision, fold, videos, out, cfg, structured, runtime):
    import torch
    model_class, normalization, trajectory_features, _, _ = runtime
    out.mkdir(parents=True)
    _, _, legal = ref.membership(supervision, fold)
    norm = dict(sequence=normalization.fit_statistics(sequence[legal], 'tcn'),
                summary=trajectory_features.fit_statistics(summary[legal]))
    x = torch.from_numpy(normalization.transform(sequence, norm['sequence'], 'tcn'))
    z = torch.from_numpy(trajectory_features.transform(summary, norm['summary']))
    save(out / 'normalization.json', norm)
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    model = model_class().cpu().train()
    assert sum(p.numel() for p in model.parameters()) == 31651
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    train_ids = sorted(v for v in fold['train_video_ids'] if videos[v]['rows'])
    steps = 0
    tick = time.perf_counter()
    with (out / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, cfg['epochs'] + 1):
            started = time.perf_counter()
            order = rng.permutation(len(train_ids))
            total_loss, total_videos = 0., 0
            for start in range(0, len(order), cfg['video_batch_size']):
                batch_ids = [train_ids[i] for i in order[start:start+cfg['video_batch_size']]]
                rows = [r for vid in batch_ids for r in videos[vid]['rows']]
                local = {r: i for i, r in enumerate(rows)}
                members = [[local[j] for j in windows[r]['member_rows']] for r in rows]
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[rows], z[rows], members, list(range(len(rows))))
                unary = logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=1)
                losses, offset = [], 0
                for vid in batch_ids:
                    v = videos[vid]
                    n = len(v['rows'])
                    loss = structured.set_nll(unary[offset:offset+n], np.array(v['next_indices']),
                                              np.array(v['labels']), v['required_count'])
                    losses.append(loss / (1 + v['required_count']))
                    offset += n
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite set loss')
                loss.backward()
                optimizer.step()
                steps += 1
                total_loss += float(loss.detach()) * len(batch_ids)
                total_videos += len(batch_ids)
            log.write(json.dumps(dict(epoch=epoch, mean_event_normalized_video_nll=total_loss/total_videos,
                                      seconds=time.perf_counter()-started, optimizer_steps=steps))+'\n')
            log.flush()
            if epoch % 20 == 0:
                print(f'event-set fold {fold["fold_id"]} epoch {epoch}/{cfg["epochs"]}; '
                      f'{time.perf_counter()-tick:.1f}s', flush=True)
    fit_seconds = time.perf_counter()-tick
    model.eval()
    held = np.asarray(fold['held_out_rows'], dtype=np.int64)
    local = {int(r): i for i, r in enumerate(held)}
    with torch.inference_mode():
        embeddings = torch.cat([model.encode(x[held[s:s+512]], z[held[s:s+512]]) for s in range(0, len(held), 512)])
        logits = model.candidate_logits(embeddings, [[local[j] for j in windows[int(r)]['member_rows']] for r in held],
                                        [local[int(r)] for r in held])
        unary = (logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=1)).numpy()
    torch.save(dict(model_state_dict=model.state_dict(), epoch=cfg['epochs'], seed=cfg['seed'],
                    architecture='DenseContextModel', objective='interval_constrained_event_set',
                    held_out_family=fold['held_out_family']), out / 'model.pt')
    np.save(out / 'held_rows.npy', held)
    np.save(out / 'held_unary.npy', unary)
    receipt = dict(fold_id=fold['fold_id'], held_out_family=fold['held_out_family'],
                   training_videos=len(train_ids), positive_bags=sum(videos[v]['required_count'] for v in train_ids),
                   normalization_rows=len(legal), normalization_membership_sha256=ref.member_sha(legal),
                   epochs=cfg['epochs'], seed=cfg['seed'], optimizer_steps=steps, fit_seconds=fit_seconds,
                   parameters=sum(p.numel() for p in model.parameters()), model_sha256=sha(out/'model.pt'))
    save(out / 'fit_result.json', receipt)
    return held, unary, receipt


def evaluate(out, index, videos, unary, structured):
    scorer = module('event_set_frozen_scorer', ref.SCORER)
    timeline = read(ref.TIMELINE)
    predictions = []
    for vid, v in videos.items():
        rows = v['rows']
        chosen = structured.map_decode(unary[rows], np.array(v['next_indices'], dtype=np.int64))
        for j in chosen:
            r = index[rows[j]]
            predictions.append(dict(clip_id=vid, native_frame_id=r['native_frame'], frame_id=r['native_frame'],
                                    pts_seconds=r['native_pts_seconds'], x=r['center_observation']['x'],
                                    y=r['center_observation']['y'], score=float(unary[rows[j]]),
                                    candidate_id=r['candidate_id'], selected_model='event_set'))
    save(out / 'predictions.json', predictions)
    results = {}
    for label, tolerance in (('strict', 0.), ('tolerance40ms', .04)):
        result = scorer.evaluate(timeline, predictions, tolerance)
        assert result['eligible_positive_events'] == 680
        save(out / (label+'.json'), result)
        results[label] = dict(summary=ref.compact(result), comparisons={})
        for arm in ('dense_context', 'window_dense_union'):
            control = read(PARENT / 'runs/lofo_v001/evaluation' / arm / (label+'.json'))
            results[label]['comparisons'][arm] = ref.compare(result, control)
    return results


def execute(out):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read(EXP / 'analysis/training_plan_v001.json')
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    save(out / 'source_seal.json', plan['source_sha256'])
    save(out / 'effective_configuration.json', plan['protocol'])
    _, index, windows, supervision, folds, allowed, videos = load()
    with np.load(DATA / 'features.npz', allow_pickle=False) as archive:
        sequence, summary = archive['sequence'], archive['summary']
    structured = module('event_set_structured_train', STRUCTURED)
    runtime = ref.runtime_modules()
    unary = np.full(len(index), np.nan, dtype=np.float32)
    seen = np.zeros(len(index), dtype=np.int32)
    receipts = []
    for fold in folds:
        held, values, receipt = fit(sequence, summary, index, windows, supervision, fold, videos,
                                   out / 'folds' / f'{fold["fold_id"]:02d}', plan['protocol']['training'], structured, runtime)
        unary[held], seen[held] = values, seen[held]+1
        receipts.append(receipt)
        status = read(out / 'run_status.json')
        status['fits_completed'] = len(receipts)
        save(out / 'run_status.json', status)
        print(f'event-set fold {fold["fold_id"]} complete: {receipt["fit_seconds"]:.1f}s', flush=True)
    assert np.all(seen == 1) and np.isfinite(unary).all()
    np.save(out / 'oof_unary.npy', unary)
    result = dict(fits=receipts, training_fits=len(receipts), evaluation=evaluate(out/'evaluation', index, videos, unary, structured),
                  protocol_sha256=sha(EXP/'protocol_v001.json'), evaluator_sha256=sha(ref.SCORER),
                  timeline_sha256=sha(ref.TIMELINE), full_video_inference_fps=None,
                  independent_generalization=False, public15_used=False, protected33_used=False)
    save(out / 'report.json', result)
    save(EXP / 'analysis/result_v001.json', result)
    print(json.dumps(result['evaluation']['strict']['summary']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run-name', default='lofo_v001')
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return 0
    out = EXP / 'runs' / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=None, fits_completed=0)
    save(out / 'run_status.json', status)
    (out/'pid.txt').write_text(str(os.getpid())+'\n', encoding='ascii')
    tick, code = time.perf_counter(), 1
    with (out/'console.log').open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(ref.Tee(sys.stdout, log)), contextlib.redirect_stderr(ref.Tee(sys.stderr, log)):
            try:
                execute(out)
                code = 0
            except BaseException:
                traceback.print_exc()
            finally:
                status = read(out/'run_status.json')
                status.update(completed=code == 0, exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat(),
                              elapsed_seconds=time.perf_counter()-tick)
                save(out/'run_status.json', status)
                (out/'exit_code.txt').write_text(str(code)+'\n', encoding='ascii')
    return code


if __name__ == '__main__':
    raise SystemExit(main())

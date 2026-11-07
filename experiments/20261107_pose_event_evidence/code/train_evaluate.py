"""Fixed two-arm source-held-out pose evidence experiment on existing caches."""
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
DATA = EXP / 'runs/dataset_v001'
PACKAGE = EXP / 'versions/v001/participant/pingpang/participant/pose_event_v001'
PARENT = ROOT / 'experiments/20261105_coverage_aware_events'
CONTROL = PARENT / 'runs/lofo_v001/evaluation/window_dense_union'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


ref = module('pose_reused_training_helpers', PARENT / 'code/train_dense_context.py')
read, save, sha = ref.read, ref.save, ref.sha


def load_data():
    inventory = read(EXP / 'analysis/dataset_inventory_v001.json')
    for name, digest in inventory['output_sha256'].items():
        assert sha(DATA / name) == digest, name
    index = ref.lines(DATA / 'index.jsonl')
    persons = ref.lines(DATA / 'persons.jsonl')
    folds = read(DATA / 'folds.json')['folds']
    with np.load(DATA / 'summary44.npz', allow_pickle=False) as f:
        summary = f['summary']
    assert len(index) == len(persons) == len(summary) == 921
    assert Counter(r['label'] for r in index) == {-1:125, 0:467, 1:176, 2:153}
    features = module('pose_research_features', PACKAGE / 'features.py')
    raw, weights = [], []
    for row, people in zip(index, persons):
        assert row['row_index'] == people['row_index'] and row['candidate_id'] == people['candidate_id']
        x, w = features.person_features(row, people['persons'])
        raw.append(x)
        weights.append(w)
    x, w = features.pad_persons(raw, weights)
    seen = np.zeros(921, dtype=int)
    for fold in folds:
        train, held = fold['train_rows'], fold['held_out_rows']
        assert set(train).isdisjoint(held)
        assert all(index[i]['label'] >= 0 and index[i]['source_family'] != fold['held_out_family'] for i in train)
        assert all(index[i]['source_family'] == fold['held_out_family'] for i in held)
        seen[held] += 1
    assert np.all(seen == 1)
    return index, summary, x, w, folds


def training_weights(index, rows):
    by_source = defaultdict(lambda: defaultdict(list))
    for i in rows:
        by_source[index[i]['source_family']][index[i]['group_id']].append(i)
    result = {}
    for groups in by_source.values():
        for members in groups.values():
            for i in members:
                result[i] = 1 / (len(by_source)*len(groups)*len(members))
    weights = np.asarray([result[i] for i in rows], dtype=np.float32)
    assert abs(float(weights.sum())-1) < 1e-6
    return weights


def prepare():
    index, summary, people, reliability, folds = load_data()
    model = module('pose_research_model_prepare', PACKAGE / 'model.py')
    assert sum(p.numel() for p in model.PoseEventModel().parameters()) == 2123
    assert read(EXP / 'analysis/model_checks_v001.json')['passed']
    for fold in folds:
        training_weights(index, fold['train_rows'])
    paths = [Path(__file__), EXP/'code/build_dataset.py', EXP/'protocol_v001.json',
             EXP/'analysis/dataset_inventory_v001.json', EXP/'analysis/model_checks_v001.json',
             PACKAGE/'features.py', PACKAGE/'model.py', ref.ALLOWED, ref.SCORER, ref.TIMELINE,
             PARENT/'code/train_dense_context.py', CONTROL/'predictions.json', CONTROL/'strict.json',
             CONTROL/'tolerance40ms.json']
    paths += sorted(DATA.glob('*'))
    paths += sorted((ref.RUNTIME/'participant/event_decision_v001').glob('*.py'))
    plan = dict(protocol=read(EXP/'protocol_v001.json'), rows=len(index), people_valid=int(np.count_nonzero(reliability)),
                valid_pose_frames=int(np.count_nonzero(reliability.sum(1)>0)),
                person_feature_shape=list(people.shape), summary_shape=list(summary.shape),
                source_sha256={ref.relative(p):sha(p) for p in paths if p.is_file()})
    save(EXP/'analysis/training_plan_v001.json', plan)
    print(json.dumps({k:v for k,v in plan.items() if k not in ('protocol','source_sha256')}), flush=True)


def fit(arm, fold, index, summary, people, reliability, out, cfg, trajectory_features, model_class):
    import torch
    out.mkdir(parents=True)
    train, held = np.array(fold['train_rows']), np.array(fold['held_out_rows'])
    norm = trajectory_features.fit_statistics(summary[train])
    z = torch.from_numpy(trajectory_features.transform(summary, norm))
    x, w = torch.from_numpy(people), torch.from_numpy(reliability)
    labels = torch.tensor([r['label'] for r in index], dtype=torch.long)
    weights = torch.from_numpy(training_weights(index, train))
    save(out/'normalization.json', norm)
    save(out/'training_membership.json', dict(rows=train.tolist(), weights=weights.tolist(),
                                              held_out_family=fold['held_out_family']))
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    model = model_class(use_pose=arm == 'trajectory_pose').cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    steps = 0
    started = time.perf_counter()
    with (out/'epochs.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, cfg['epochs']+1):
            tick = time.perf_counter()
            order = rng.permutation(len(train))
            total = 0.
            for s in range(0, len(train), cfg['batch_size']):
                local = order[s:s+cfg['batch_size']]
                rows = train[local]
                optimizer.zero_grad(set_to_none=True)
                logits = model(z[rows], x[rows], w[rows])
                ce = torch.nn.functional.cross_entropy(logits, labels[rows], reduction='none')
                weighted = (ce*weights[local]).sum()
                loss = weighted*len(train)/len(rows)
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                total += float(weighted.detach())
                steps += 1
            log.write(json.dumps(dict(epoch=epoch, online_weighted_ce=total, seconds=time.perf_counter()-tick,
                                      optimizer_steps=steps))+'\n')
            log.flush()
    fit_seconds = time.perf_counter()-started
    model.eval()
    with torch.inference_mode():
        probabilities = torch.cat([torch.softmax(model(z[held[s:s+128]], x[held[s:s+128]], w[held[s:s+128]]), -1)
                                   for s in range(0, len(held), 128)]).numpy()
    torch.save(dict(model_state_dict=model.state_dict(), use_pose=model.use_pose,
                    epoch=cfg['epochs'], seed=cfg['seed'], held_out_family=fold['held_out_family']), out/'model.pt')
    np.save(out/'held_rows.npy', held)
    np.save(out/'held_probabilities.npy', probabilities)
    receipt = dict(arm=arm, fold_id=fold['fold_id'], held_out_family=fold['held_out_family'],
                   train_rows=len(train), held_out_rows=len(held), epochs=cfg['epochs'], seed=cfg['seed'],
                   parameters=sum(p.numel() for p in model.parameters()), optimizer_steps=steps,
                   fit_seconds=fit_seconds, model_sha256=sha(out/'model.pt'), normalization_sha256=sha(out/'normalization.json'))
    save(out/'fit_result.json', receipt)
    print(f'{arm} fold {fold["fold_id"]} complete: {fit_seconds:.2f}s', flush=True)
    return held, probabilities, receipt


def evaluate(out, index, reliability, arms, model_module):
    scorer = module('pose_frozen_timeline_scorer', ref.SCORER)
    timeline = read(ref.TIMELINE)
    parent = read(CONTROL/'predictions.json')
    assert {c['clip_id'] for c in timeline['clips']} == set(read(ref.ALLOWED)['video_ids'])
    row_by_key = {(r['video_id'],r['native_frame_id']):i for i,r in enumerate(index)}
    covered = [p for p in parent if (p['clip_id'],p['native_frame_id']) in row_by_key]
    assert len(parent) == 763 and len(covered) == 500
    baseline = {label:read(CONTROL/(label+'.json')) for label in ('strict','tolerance40ms')}
    original_outcome = {(p['clip_id'],p['native_frame_id']):p['assessment'] for p in baseline['strict']['event_outcomes']}
    details = {}
    legal = np.array([i for i,r in enumerate(index) if r['label'] >= 0])
    truth = np.array([index[i]['label'] for i in legal])
    has_pose = reliability.sum(1)>0
    for arm, probabilities in arms.items():
        rejected = model_module.rejection_mask(probabilities, has_pose)
        predictions, deleted = [], []
        for p in parent:
            key = (p['clip_id'],p['native_frame_id'])
            i = row_by_key.get(key)
            if i is not None and rejected[i]:
                deleted.append(dict(video_id=key[0], frame_id=key[1], pose_row=i,
                                    parent_assessment=original_outcome[key], probabilities=probabilities[i].tolist(),
                                    source_family=index[i]['source_family']))
            else:
                predictions.append(p)
        save(out/arm/'predictions.json', predictions)
        save(out/arm/'deleted_outputs.json', deleted)
        confusion = np.zeros((3,3), dtype=int)
        for y, pred in zip(truth, probabilities[legal].argmax(1)):
            confusion[y,pred] += 1
        result = dict(confusion_true_rows_predicted_columns=confusion.tolist(),
                      deleted_outputs=len(deleted), deleted_parent_assessments=dict(Counter(p['parent_assessment'] for p in deleted)),
                      unchanged_uncovered_outputs=263, strict=None, tolerance40ms=None)
        for label,tolerance in (('strict',0.),('tolerance40ms',.04)):
            evaluated = scorer.evaluate(timeline, predictions, tolerance)
            assert evaluated['eligible_positive_events'] == 680
            save(out/arm/(label+'.json'), evaluated)
            result[label] = dict(summary=ref.compact(evaluated), change=ref.compare(evaluated,baseline[label]))
        details[arm] = result
    return details


def execute(out):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read(EXP/'analysis/training_plan_v001.json')
    for path,digest in plan['source_sha256'].items():
        assert sha(ROOT/path) == digest, path
    save(out/'source_seal.json', plan['source_sha256'])
    save(out/'effective_configuration.json', plan['protocol'])
    index,summary,people,reliability,folds = load_data()
    model_module = module('pose_research_model_train', PACKAGE/'model.py')
    trajectory_features = ref.runtime_modules()[2]
    arms, receipts = {}, []
    for arm in plan['protocol']['model']['arms']:
        probabilities = np.full((len(index),3),np.nan,dtype=np.float32)
        seen = np.zeros(len(index),dtype=int)
        for fold in folds:
            held,pred,receipt = fit(arm,fold,index,summary,people,reliability,out/'fits'/arm/f'{fold["fold_id"]:02d}',
                                    plan['protocol']['training'],trajectory_features,model_module.PoseEventModel)
            probabilities[held] = pred
            seen[held] += 1
            receipts.append(receipt)
            status = read(out/'run_status.json'); status['fits_completed'] = len(receipts); save(out/'run_status.json',status)
        assert np.all(seen == 1) and np.isfinite(probabilities).all()
        np.save(out/f'{arm}_oof_probabilities.npy',probabilities)
        arms[arm] = probabilities
    results = evaluate(out/'evaluation',index,reliability,arms,model_module)
    report = dict(fits=receipts, training_fits=len(receipts), arms=results,
                  protocol_sha256=sha(EXP/'protocol_v001.json'), evaluator_sha256=sha(ref.SCORER), timeline_sha256=sha(ref.TIMELINE),
                  new_scoring_runs=4, reused_control_scoring_runs=0,
                  scope='Source-held-out same-frame cached subset; uncovered parent outputs unchanged',
                  independent_generalization=False, full_video_fps=None, public15_used=False, protected33_used=False)
    save(out/'report.json',report); save(EXP/'analysis/result_v001.json',report)
    print(json.dumps({a:r['strict']['summary']['metrics'] for a,r in results.items()}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run-name',default='lofo_v001')
    args = parser.parse_args()
    if args.prepare:
        prepare(); return 0
    out = EXP/'runs'/args.run_name; out.mkdir(parents=True,exist_ok=False)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,
                  completed=False,exit_code=None,fits_completed=0)
    save(out/'run_status.json',status); (out/'pid.txt').write_text(str(os.getpid())+'\n',encoding='ascii')
    tick,code = time.perf_counter(),1
    with (out/'console.log').open('x',encoding='utf-8') as log:
        with contextlib.redirect_stdout(ref.Tee(sys.stdout,log)), contextlib.redirect_stderr(ref.Tee(sys.stderr,log)):
            try:
                execute(out); code=0
            except BaseException:
                traceback.print_exc()
            finally:
                status=read(out/'run_status.json')
                status.update(completed=code==0,exit_code=code,ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-tick)
                save(out/'run_status.json',status); (out/'exit_code.txt').write_text(str(code)+'\n',encoding='ascii')
    return code


if __name__ == '__main__':
    raise SystemExit(main())

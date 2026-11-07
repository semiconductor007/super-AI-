"""Validate returned fixed table fits, then score four frozen post-gate arms.

Only cached COCO and held-out-source anchor predictions enter the prior.
The full121 fit is checked as a deployment asset and never supplies predictions.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
import traceback

import evaluate_potential as h

EXP, ROOT = h.EXP, h.ROOT
PROTOCOL = EXP/'training_protocol_v001.json'
BUNDLE = EXP/'runs/packet_v001/bundle'
TRAINER = EXP/'code/train_table_source.py'
trainer = h.module_from_path('table_prediction_training_provenance', TRAINER)
read, lines, save, sha, require = h.read, h.lines, h.save, h.sha, h.require


def validate_returned(run_root, evidence, inputs):
    """Verify provenance and exact sample membership without model/image loading."""
    def tracked(path, expected=None):
        path = Path(path)
        digest = sha(path)
        require(expected is None or digest == expected, 'File SHA mismatch: '+str(path))
        inputs[h.path_key(path)] = digest
        return path

    def referenced(folder, ref):
        return tracked(trainer.inside(folder, ref['path']), ref['sha256'])

    plan_path = tracked(BUNDLE/'training_plan.json')
    plan = read(plan_path)
    require(plan['schema'] == 'table_source_training.v1', 'Wrong training plan schema')
    for key, value in trainer.FIXED.items():
        require(plan[key] == value, 'Frozen training setting changed: '+key)
    require(plan['initialization']['sha256'] == trainer.COCO_SHA, 'Initialization is not clean COCO')
    referenced(BUNDLE, plan['initialization'])
    data = read(referenced(BUNDLE, plan['data_manifest']))
    allowed = set(read(tracked(h.WHITELIST))['video_ids'])
    require(len(plan['expected_video_ids']) == len(allowed) == 121 and
            set(plan['expected_video_ids']) == allowed == set(evidence), 'Development121 membership mismatch')
    training, anchors = data['training_rows'], data['anchor_rows']
    require(len(training) == 484 and len(anchors) == 363, 'Training/anchor counts changed')
    for rows, count in ((training, 4), (anchors, 3)):
        counts = Counter(r['video_id'] for r in rows)
        require(set(counts) == allowed and set(counts.values()) == {count}, 'Sample membership mismatch')
    sample_index = {(v['video_id'], s['target_relative_seconds']): s
                    for v in evidence.values() for s in v['samples']}
    require(len(sample_index) == 363, 'Expected three fixed table samples per video')
    for row in anchors:
        sample = sample_index[(row['video_id'], row['target_relative_seconds'])]
        require(row['frame_id'] == sample['frame_id'] and row['pts_seconds'] == sample['pts_seconds'],
                'Packet anchor differs from fixed native sample')
        require(row['boxes_original'] == sample['valid_boxes'], 'Packet table diagnostic GT differs')
        require(all(row[k] == evidence[row['video_id']][k] for k in ('width', 'height')),
                'Packet anchor dimensions differ')
    families = {r['video_id']: r['camera_family'] for r in anchors}
    folds = plan['folds']
    require(len(folds) == 10 and len({f['fold_id'] for f in folds}) == 10, 'Expected ten unique source folds')
    held = [v for f in folds for v in f['validation_video_ids']]
    require(len(held) == 121 and set(held) == allowed, 'Held-out source membership differs')
    for fold in folds:
        val = set(fold['validation_video_ids'])
        require(val == {v for v in allowed if families[v] == fold['held_out_family']} and
                set(fold['train_video_ids']) == allowed-val, 'Fold does not hold out the entire source')
    batch = read(tracked(run_root/'batch_receipt.json'))
    require(batch['state'] == 'complete' and batch['exit_code'] == 0 and batch['execute'], 'Training batch incomplete')
    require(batch['completed_fits'] == batch['model_training_runs'] == 11 and
            batch['completed_epochs'] == 132 and batch['optimizer_updates'] == 7284,
            'Expected 11 fits, 132 epochs and 7284 optimizer updates')
    require(batch['model_predictions'] == 726 and batch['full_fit_evaluation'] is False and
            batch['anchor_iou_used_for_selection'] is False, 'Unexpected prediction or selection scope')
    provenance = dict(plan_sha256=inputs[h.path_key(plan_path)],
        data_manifest_sha256=plan['data_manifest']['sha256'], initialization_sha256=trainer.COCO_SHA,
        script_sha256=sha(TRAINER))
    tracked(TRAINER)
    require(all(batch['inputs'][k] == v for k, v in provenance.items()), 'Batch training provenance mismatch')
    settings = dict(**trainer.FIXED, optimizer='AdamW', image_size=320, num_classes=91,
        table_label=67, trainable_backbone_layers=6, frozen_batchnorm_statistics=True,
        batchnorm_affine_trainable=True, augmentation=None, scheduler=None, amp=False, data_loader_workers=0)
    require(batch['training_settings'] == settings, 'Actual batch training settings differ')
    batch_fits = {f['fit_id']: f for f in batch['fits']}
    require(len(batch_fits) == 11, 'Duplicate or missing fit receipts')

    def prediction_file(folder, receipt, expected):
        rows = lines(referenced(folder, receipt))
        require(len(rows) == len(expected) == receipt['rows'], 'Anchor prediction row count mismatch')
        index = {(r['video_id'], r['target_relative_seconds']): r for r in rows}
        require(len(index) == len(rows), 'Duplicate predicted anchor')
        for anchor in expected:
            row = index[(anchor['video_id'], anchor['target_relative_seconds'])]
            require(all(row[k] == anchor[k] for k in ('video_id', 'camera_family', 'frame_id',
                        'pts_seconds', 'target_relative_seconds', 'width', 'height')), 'Anchor prediction identity differs')
            require(row['image_sha256'] == trainer.image_ref(anchor)['sha256'], 'Anchor image SHA differs')
            require(row['diagnostic_only'] is True and row['gt_boxes_count'] == len(anchor['boxes_original']),
                    'Anchor diagnostic scope differs')
            require(math.isfinite(row['score']) and 0 <= row['score'] <= 1, 'Invalid prediction score')
            if row['box'] is None:
                require(row['box_320'] is None and row['score'] == 0., 'Missing box must have zero score')
            else:
                require(len(row['box']) == len(row['box_320']) == 4 and
                        all(math.isfinite(v) for v in row['box']+row['box_320']), 'Invalid predicted box')
                expected_box = [row['box_320'][k]*(row['width'] if k % 2 == 0 else row['height'])/320
                                for k in range(4)]
                require(all(abs(a-b) < 1e-9 for a, b in zip(row['box'], expected_box)), 'Inverse320 transform differs')
            iou = row['gt_best_iou']
            require((iou is None and not anchor['boxes_original']) or
                    (bool(anchor['boxes_original']) and iou is not None and math.isfinite(iou) and 0 <= iou <= 1),
                    'Invalid final-anchor IoU diagnostic')
        require(receipt['diagnostic_only'] is True and receipt['used_for_selection'] is False,
                'Predictions were used for selection')
        return rows

    coco_receipt = read(tracked(run_root/'baseline_coco/receipt.json'))
    require(coco_receipt == batch['baseline_coco'] and coco_receipt['initialization_sha256'] == trainer.COCO_SHA
            and coco_receipt['optimizer_updates'] == 0, 'COCO control provenance differs')
    predictions = dict(COCO=prediction_file(run_root/'baseline_coco', coco_receipt, anchors), LOFO=[])
    total_updates = 0
    fit_specs = [(f['fold_id'], f['held_out_family'], set(f['train_video_ids']),
                  set(f['validation_video_ids']), run_root/'folds'/f['fold_id']) for f in folds]
    require(plan['full_fit_id'] == 'full121', 'Unexpected full-fit identifier')
    fit_specs.append(('full121', None, allowed, set(), run_root/'full121'))
    for fit_id, family, train_ids, val_ids, folder in fit_specs:
        receipt = read(tracked(folder/'receipt.json'))
        require(receipt == batch_fits[fit_id] and receipt['state'] == 'complete', 'Fit receipt differs from batch')
        require(receipt['seed'] == receipt['seed_per_fit'] == 20261002 and
                receipt['complete_epochs'] == receipt['epochs_per_fit'] == receipt['final_epoch'] == 12 and
                receipt['fixed_final_epoch'] is True and receipt['anchor_rows_added_to_training'] is False,
                'Fit seed/epoch/selection changed')
        require(all(receipt[k] == v for k, v in provenance.items()), 'Fit input provenance changed')
        membership = read(tracked(folder/'membership.json', receipt['membership_sha256']))
        rows = [r for r in training if r['video_id'] in train_ids]
        val_rows = [r for r in anchors if r['video_id'] in val_ids]
        def members(items):
            return [dict(video_id=r['video_id'], frame_id=r['frame_id'],
                         image_sha256=trainer.image_ref(r)['sha256']) for r in items]
        require(membership == dict(fit_id=fit_id, held_out_family=family,
            train_video_ids=sorted(train_ids), validation_video_ids=sorted(val_ids),
            training_rows=members(rows), anchor_prediction_rows=members(val_rows)), 'Fit membership differs')
        updates_per_epoch = math.ceil(len(rows)/8)
        require(receipt['training_images'] == len(rows) and receipt['training_videos'] == len(train_ids)
                and receipt['anchor_predictions_planned'] == len(val_rows)
                and receipt['optimizer_updates'] == 12*updates_per_epoch, 'Fit counts differ')
        epochs = lines(tracked(folder/'epochs.jsonl', receipt['epochs_sha256']))
        require(len(epochs) == 12 and all(r['epoch'] == i and r['batches'] == updates_per_epoch
                and r['samples'] == len(rows) and r['optimizer_updates'] == i*updates_per_epoch
                and math.isfinite(r['loss']) for i, r in enumerate(epochs, 1)), 'Epoch log differs')
        model_path = referenced(folder, receipt['model'])
        require(model_path.stat().st_size == receipt['model']['bytes'], 'Model file size differs')
        total_updates += receipt['optimizer_updates']
        if val_rows:
            predictions['LOFO'].extend(prediction_file(folder, receipt['anchor_predictions'], val_rows))
        else:
            require(receipt['anchor_predictions'] is None and not (folder/'anchor_predictions.jsonl').exists(),
                    'Full121 must have no in-sample anchor predictions')
    require(total_updates == 7284 and len(predictions['LOFO']) == 363, 'Returned batch totals differ')
    return predictions, dict(fits=11, complete_epochs=132, optimizer_updates=total_updates,
        held_out_fits=10, full121_fit_evaluated=False, provenance=provenance, environment=batch['environment'])


def build_priors(rows, evidence, videos, config):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['video_id']].append(row)
    priors = {}
    for vid, video in videos.items():
        anchors = sorted(grouped[vid], key=lambda r: r['target_relative_seconds'])
        require([r['target_relative_seconds'] for r in anchors] == [0., .48, .96], 'Prediction anchor set differs')
        table = evidence[vid]
        pts = video['pts_seconds']
        require(table['pts_seconds'] == pts and all(table[k] == video[k] for k in
                ('width', 'height', 'frame_count')), 'Native table/video metadata differs')
        positive_dt = [b-a for a, b in zip(pts, pts[1:]) if b > a]
        duration = pts[-1]-pts[0]+median(positive_dt) if len(pts) >= 2 and positive_dt else 0.
        require(abs(duration-table['duration_seconds']) < 1e-10, 'Native duration differs')
        observations = [dict(box=[] if r['box'] is None else r['box'], score=r['score'],
                             frame_id=r['frame_id'], pts_seconds=r['pts_seconds']) for r in anchors]
        priors[vid] = h.prior_api.build_prior(observations, video['width'], video['height'],
            len(pts)/duration if duration > 0. else 0., len(pts), config)
    return priors


def box_diagnostic(rows):
    def summary(items):
        values = [r['gt_best_iou'] for r in items if r['gt_best_iou'] is not None]
        return dict(anchors=len(items), gt_annotated_anchors=len(values),
            missing_predictions=sum(r['box'] is None for r in items),
            mean_final_anchor_best_iou=sum(values)/len(values) if values else None)
    families = sorted({r['camera_family'] for r in rows})
    return dict(overall=summary(rows), per_source={family: summary([r for r in rows
        if r['camera_family'] == family]) for family in families},
        diagnostic_only=True, used_for_adoption=False, used_for_epoch_threshold_seed_selection=False)


def removed_assessments(baseline, rows):
    retained = {(row['video_id'], *event_id) for row in rows for event_id in h.identity(row['events'])}
    removed = [event for event in baseline['event_outcomes']
               if (event['clip_id'], *h.identity([event])[0]) not in retained]
    return dict(counts=dict(Counter(e['assessment'] for e in removed)), events=removed,
                interpretation='Assessment of physically deleted baseline predictions; GT matching differences reported separately')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=EXP/'runs/table_prediction_evaluation_v001')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=1, scoring_runs=0, training_fits=0, image_model_forwards=0,
                  ssh_connections=0, protected33_used=False, public15_used=False, phase='validating_returned_batch')
    save(args.output/'run_status.json', status)

    def log(value):
        message = h.json.dumps(value, ensure_ascii=False, allow_nan=False)
        print(message, flush=True)
        with (args.output/'console.log').open('a', encoding='utf-8') as stream:
            stream.write(message+'\n')

    try:
        inputs = {}
        evidence_path = EXP/'runs/table_evidence_v001/table_evidence.json'
        evidence = {r['video_id']: r for r in read(evidence_path)['videos']}
        table_rows, training_receipt = validate_returned(args.run_root.resolve(), evidence, inputs)
        videos_path = h.RESERVOIR/'runtime/videos.json'
        videos = {r['clip_id']: r for r in read(videos_path)['clips']}
        require(set(videos) == set(evidence) and len(videos) == 121, 'Runtime scope differs')
        config = h.prior_api.Config()
        priors = {model: build_priors(rows, evidence, videos, config) for model, rows in table_rows.items()}
        baseline_paths = dict(MASKED=h.GAP, CHANNEL=h.ADAPT/'runs/evaluation_v001/paired_enriched')
        baselines = {chain: read(path/'predictions_by_video.json') for chain, path in baseline_paths.items()}
        for chain, rows in baselines.items():
            require(len(rows) == 121 and {r['video_id'] for r in rows} == set(videos), 'Baseline scope differs')
        arms, receipts = {}, {}
        for table_model in ('COCO', 'LOFO'):
            for chain, rows in baselines.items():
                arm = table_model+'/'+chain
                arms[arm], receipts[arm] = [], []
                for row in sorted(rows, key=lambda r: r['video_id']):
                    vid = row['video_id']
                    selected, receipt = h.prior_api.select(row['events'], priors[table_model][vid], config)
                    require(all(event in row['events'] for event in selected), 'Post-gate must only retain unchanged events')
                    arms[arm].append(dict(video_id=vid, events=selected))
                    receipts[arm].append(dict(video_id=vid, **receipt))
                save(args.output/arm/'predictions_by_video.json', arms[arm])
                save(args.output/arm/'prior_receipts.json', receipts[arm])
                with (args.output/arm/'predictions.jsonl').open('w', encoding='utf-8') as stream:
                    for row in arms[arm]:
                        for event in row['events']:
                            stream.write(h.json.dumps(dict(event, video_id=row['video_id']), allow_nan=False)+'\n')
        input_paths = [evidence_path, videos_path, h.RESERVOIR/'training/timeline.json',
                       EXP/'runs/table_evidence_v001/input_manifest.json']
        input_paths += [path/name for path in baseline_paths.values() for name in ('predictions_by_video.json', 'strict.json')]
        inputs.update({h.path_key(p): sha(p) for p in input_paths})
        seal = dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
            prediction_sha256={arm: sha(args.output/arm/'predictions_by_video.json') for arm in arms},
            input_sha256=inputs, source_sha256={h.path_key(p): sha(p) for p in
                (Path(__file__).resolve(), Path(h.__file__).resolve(), h.HELPERS, h.PRIOR, TRAINER, h.SCORER)},
            protocol_sha256=sha(PROTOCOL), potential_protocol_sha256=sha(EXP/'protocol_v001.json'),
            prior_config=config.__dict__, training_receipt=training_receipt,
            event_timeline_parsed_before_prediction_seal=False, scoring_runs_planned=4,
            full121_predictions_used=False)
        save(args.output/'prediction_seal.json', seal)
        status['phase'] = 'predictions_sealed_before_scoring'
        save(args.output/'run_status.json', status)
        log(dict(phase=status['phase'], training_validation=training_receipt))

        scorer = h.module_from_path('table_prediction_fixed_temporal_evaluator', h.SCORER)
        timeline = read(h.RESERVOIR/'training/timeline.json')
        require(set(scorer.validate_timeline(timeline)) == set(videos), 'Timeline outside development121')
        baseline_scores = {chain: read(path/'strict.json') for chain, path in baseline_paths.items()}
        for chain, score in baseline_scores.items():
            require(score['eligible_positive_events'] == 680 and score['tolerance_seconds'] == 0., 'Baseline conditions changed')
            scored = defaultdict(list)
            for event in score['event_outcomes']:
                scored[event['clip_id']].append(event)
            for row in baselines[chain]:
                require(h.identity(scored[row['video_id']]) == h.identity(row['events']), 'Baseline score/output mismatch')
        details, changes = {}, {}
        for arm, rows in arms.items():
            require(sha(args.output/arm/'predictions_by_video.json') == seal['prediction_sha256'][arm], 'Sealed prediction changed')
            predictions = [dict(**{k: v for k, v in event.items() if k not in ('clip_id', 'native_frame_id')},
                                clip_id=row['video_id'], native_frame_id=event['frame_id'])
                           for row in rows for event in row['events']]
            result = scorer.evaluate(timeline, predictions, 0.)
            status['scoring_runs'] += 1
            require(result['eligible_positive_events'] == 680, 'Eligible event count changed')
            save(args.output/arm/'strict.json', result)
            details[arm] = result
            baseline = baseline_scores[arm.split('/')[1]]
            change = h.difference(baseline, result)
            change.update(h.fp_changes(baseline, result), per_source=h.source_changes(baseline, result),
                          removed_baseline_predictions=removed_assessments(baseline, rows))
            change['baseline_tp_retention'] = 1-change['lost']/baseline['metrics_on_evaluable_regions']['tp']
            change['improved_source_groups'] = sum(r['delta']['f1'] > 1e-12 for r in change['per_source'])
            changes[arm] = change
            save(args.output/'run_status.json', status)
            log(dict(scored_arm=arm, metrics=result['metrics_on_evaluable_regions']))
        require(status['scoring_runs'] == 4, 'Expected exactly four new strict scores')
        report = dict(schema='table_predicted_box_post_gate.v1',
            baseline={chain: h.compact(score) for chain, score in baseline_scores.items()},
            results={arm: h.compact(score) for arm, score in details.items()}, versus_baseline=changes,
            lofo_versus_coco={chain: dict(h.difference(details['COCO/'+chain], details['LOFO/'+chain]),
                per_source=h.source_changes(details['COCO/'+chain], details['LOFO/'+chain])) for chain in baselines},
            prior_scope={model: dict(usable_videos=sum(p['usable'] for p in values.values()),
                reasons=dict(Counter(p['reason'] for p in values.values()))) for model, values in priors.items()},
            final_anchor_iou_diagnostic={model: box_diagnostic(rows) for model, rows in table_rows.items()},
            training_receipt=training_receipt, scoring_runs=4, baseline_scoring_runs=0,
            protected33_used=False, public15_used=False, full121_predictions_used=False,
            new_training_fits=0, new_image_model_forwards=0, ssh_connections=0,
            scope='Repeatedly used development121 source-held-out temporal comparison; no independent, hidden, precise XY or full FPS claim',
            adoption_basis='Complete-chain event results and per-source changes; final-anchor IoU is diagnostic only; runtime FPS not measured',
            cached_evaluation_seconds=time.perf_counter()-started,
            protocol_sha256=seal['protocol_sha256'], evaluator_sha256=sha(h.SCORER),
            prediction_seal_sha256=sha(args.output/'prediction_seal.json'))
        save(args.output/'report.json', report)
        save(EXP/'analysis/table_prediction_result_v001.json', report)
        status.update(completed=True, exit_code=0, phase='completed')
        log(dict(completed=True, scoring_runs=4))
    except Exception:
        status.update(phase='failed', error=traceback.format_exc(), exit_code=1)
        log(dict(error=status['error']))
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(args.output/'run_status.json', status)
        (args.output/'exit_code.txt').write_text(str(status['exit_code'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

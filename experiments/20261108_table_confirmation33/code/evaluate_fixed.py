"""Frozen CPU table post-gate comparison on the existing MASKED_GAP 33 outputs.

Only the fixed full121 detector is inferred. All filtered predictions are sealed
before event labels or baseline assessment files are parsed. No fitting occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = EXP / 'protocol_v001.json'
PROTOCOL_SHA = '2a75f77121e7c2a602908e027e59a8e239bf783939c5027ea0b08152c6462925'
WEIGHT_SHA = 'c117043ca77172536b144d87697687d609a0bbc871ba1d8621140f5ec8cc9a01'


def now():
    return datetime.now(timezone.utc).isoformat()


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def native_event(row, clips):
    cid, frame = row['video_id'], row['frame_id']
    require(cid in clips, 'Prediction outside fixed33')
    clip = clips[cid]
    require(type(frame) is int and 0 <= frame < clip['frame_count'], 'Invalid native prediction frame')
    for key, bound in (('x', clip['width']), ('y', clip['height'])):
        require(type(row[key]) in (int, float) and math.isfinite(row[key]) and 0 <= row[key] < bound,
                'Invalid prediction coordinate')
    return dict(clip_id=cid, native_frame_id=frame, pts_seconds=clip['pts_seconds'][frame], x=row['x'], y=row['y'])


def extract_anchors(path, clip, protocol, cv2, torch):
    """Sequential native-frame decode; the previously verified PTS index selects frames."""
    pts = clip['pts_seconds']
    frames = []
    for target in protocol['samples_relative_seconds']:
        errors = [abs(p - pts[0] - target) for p in pts]
        best = min(errors)
        frames.append(next(i for i, error in enumerate(errors)
                           if error <= best + protocol['nearest_pts_tie_tolerance']))
    selected = {}
    capture = cv2.VideoCapture(str(path))
    require(capture.isOpened(), 'Could not open native media: ' + str(path))
    try:
        for frame in range(max(frames) + 1):
            ok, bgr = capture.read()
            require(ok and bgr is not None, 'Native media ended before fixed anchor')
            require(bgr.shape == (clip['height'], clip['width'], 3), 'Decoded frame dimensions differ')
            if frame in frames:
                small = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                selected[frame] = (torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255,
                                   hashlib.sha256(rgb.tobytes()).hexdigest())
    finally:
        capture.release()
    rows = [dict(video_id=clip['video_id'], frame_id=frame, pts_seconds=pts[frame],
                 target_relative_seconds=target, width=clip['width'], height=clip['height'],
                 rgb320_pixel_sha256=selected[frame][1])
            for target, frame in zip(protocol['samples_relative_seconds'], frames)]
    return [selected[frame][0] for frame in frames], rows, max(frames) + 1


def group_metrics(result, clip_groups, scorer):
    grouped = defaultdict(list)
    for row in result['per_clip']:
        grouped[clip_groups[row['clip_id']]].append(row)
    return {key: dict(video_count=len(rows),
                     **scorer.metric(*(sum(row[k] for row in rows) for k in ('tp', 'fp', 'fn'))))
            for key, rows in sorted(grouped.items())}


def compare_groups(before, after):
    require(before.keys() == after.keys(), 'Source groups differ between paired scores')
    return [dict(group=key, before=before[key], after=after[key],
                 delta={k: after[key][k] - before[key][k] for k in ('tp', 'fp', 'fn', 'f1')
                        if before[key][k] is not None and after[key][k] is not None})
            for key in before]


def run(output, state, log):
    import cv2
    import torch
    import torchvision

    require(sha(PROTOCOL) == PROTOCOL_SHA, 'Frozen protocol SHA changed')
    protocol = read(PROTOCOL)
    require(protocol['schema'] == 'table_confirmation33_fixed.v1', 'Unexpected protocol')
    require(protocol['device'] == 'cpu' and protocol['torch_threads'] == 4 and
            protocol['cv2_threads'] == 1 and protocol['batch_size'] == 3 and
            protocol['image_size'] == 320 and protocol['table_label'] == 67 and
            protocol['rgb'] is True and protocol['interpolation'] == 'cv2.INTER_LINEAR' and
            protocol['samples_relative_seconds'] == [0., .48, .96] and
            protocol['nearest_pts_tie_tolerance'] == 1e-12, 'Frozen inference settings differ')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    paths = {}
    inputs = dict(protocol=dict(path=str(PROTOCOL), sha256=PROTOCOL_SHA),
                  script=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)), fixed_files={}, media=[])
    for key, ref in protocol['fixed_files'].items():
        path = ROOT / ref['path']
        require(sha(path) == ref['sha256'], 'Frozen input SHA mismatch: ' + key)
        paths[key] = path
        inputs['fixed_files'][key] = ref
    require(protocol['fixed_files']['table_weight']['sha256'] == WEIGHT_SHA, 'Wrong full121 model')
    manifest = read(paths['data_manifest'])
    clips = {c['video_id']: c for c in manifest['clips']}
    allowed = set(read(paths['protected_list'])['video_ids'])
    require(len(clips) == len(manifest['clips']) == 33 and set(clips) == allowed == set(manifest['video_ids']),
            'Expected exactly the fixed33 input membership')
    membership = read(paths['table_membership'])
    train_ids = membership['train_video_ids']
    require(membership['fit_id'] == 'full121' and len(train_ids) == len(set(train_ids)) == 121 and
            not set(train_ids).intersection(allowed), 'Table training membership overlaps fixed33')
    require({r['video_id'] for r in membership['training_rows']} == set(train_ids),
            'Recorded training rows differ from full121 membership')
    fit = read(paths['table_fit_receipt'])
    require(fit['fit_id'] == 'full121' and fit['state'] == 'complete' and fit['final_epoch'] == 12 and
            fit['model']['sha256'] == WEIGHT_SHA and
            fit['membership_sha256'] == protocol['fixed_files']['table_membership']['sha256'],
            'Full121 fit receipt differs')
    media_root = ROOT / protocol['input_directory']
    for clip in clips.values():
        pts = clip['pts_seconds']
        require(len(pts) == clip['frame_count'] and pts and all(math.isfinite(p) for p in pts) and
                all(b > a for a, b in zip(pts, pts[1:])), 'Invalid native PTS index')
        media = (media_root / clip['path']).resolve()
        require(media.is_relative_to(media_root.resolve()), 'Media path outside fixed input')
        require(media.stat().st_size == clip['bytes'] and sha(media) == clip['media_sha256'],
                'Native media SHA/size mismatch: ' + clip['video_id'])
        inputs['media'].append(dict(video_id=clip['video_id'], path=str(media), sha256=clip['media_sha256']))
    require(sum(c['frame_count'] for c in clips.values()) == manifest['expected_frame_count'], 'Frame total differs')
    baseline = [json.loads(line) for line in paths['baseline_predictions'].read_text(encoding='utf-8').splitlines()
                if line.strip()]
    baseline_native = [native_event(row, clips) for row in baseline]
    require(baseline_native == read(paths['baseline_native']), 'Baseline native frame/PTS/XY mapping differs')
    require(len(baseline) == 120, 'Expected the original 120 MASKED_GAP outputs')
    save(output / 'inputs.json', inputs)
    save(output / 'environment.json', dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
        opencv=cv2.__version__, device='cpu', torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(), cv2_threads=cv2.getNumThreads(), batch_size=3))
    prior_api = module('confirmation33_frozen_table_prior', paths['prior'])
    config = prior_api.Config()
    require(config.__dict__ == protocol['prior_config'], 'Prior defaults differ from frozen protocol')
    trainer = module('confirmation33_frozen_table_constructor', paths['trainer'])
    started_model = time.perf_counter()
    model = trainer.make_model(paths['table_weight']).to('cpu').eval()
    model_prepare_seconds = time.perf_counter() - started_model
    grouped = defaultdict(list)
    for index, row in enumerate(baseline):
        grouped[row['video_id']].append((index, row))
    kept_indices, per_video, artifact_hashes = set(), [], {}
    timing = dict(model_prepare_seconds=model_prepare_seconds, decode_resize_seconds=0.,
                  table_forward_seconds=0., prior_post_gate_seconds=0.)
    log('Fixed inputs verified; starting CPU table inference on 99 native-PTS anchors.')
    with torch.inference_mode():
        for position, (vid, clip) in enumerate(clips.items(), 1):
            tick = time.perf_counter()
            images, anchors, decoded = extract_anchors(media_root / clip['path'], clip, protocol, cv2, torch)
            timing['decode_resize_seconds'] += time.perf_counter() - tick
            tick = time.perf_counter()
            predictions = model(images)
            timing['table_forward_seconds'] += time.perf_counter() - tick
            require(len(predictions) == 3, 'Expected one batch of three table predictions')
            state['image_samples'] += 3
            state['image_forward_batches'] += 1
            for anchor, pred in zip(anchors, predictions):
                mask = pred['labels'] == 67
                boxes, scores = pred['boxes'][mask], pred['scores'][mask]
                box320, box, score = None, None, 0.
                if len(boxes):
                    best = int(scores.argmax())
                    box320, score = boxes[best].tolist(), float(scores[best])
                    require(all(math.isfinite(v) for v in box320) and math.isfinite(score) and 0 <= score <= 1,
                            'Invalid detector output')
                    box = [value * (clip['width'] if k % 2 == 0 else clip['height']) / 320
                           for k, value in enumerate(box320)]
                anchor.update(box_320=box320, box=box, score=score)
            tick = time.perf_counter()
            pts = clip['pts_seconds']
            intervals = [b - a for a, b in zip(pts, pts[1:]) if b > a]
            duration = pts[-1] - pts[0] + median(intervals) if intervals else 0.
            fps_adapter = len(pts) / duration if duration > 0 else 0.
            observations = [dict(box=[] if row['box'] is None else row['box'], score=row['score'],
                                 frame_id=row['frame_id'], pts_seconds=row['pts_seconds']) for row in anchors]
            prior = prior_api.build_prior(observations, clip['width'], clip['height'], fps_adapter, len(pts), config)
            original = [row for _, row in grouped[vid]]
            selected, receipt = prior_api.select(original, prior, config)
            retained = [row for row, decision in zip(original, receipt['decisions']) if decision['kept']]
            require(selected == retained, 'Post-gate modified retained event fields')
            require(len(receipt['decisions']) == len(original), 'Post-gate decision count differs')
            for (index, _), decision in zip(grouped[vid], receipt['decisions']):
                if decision['kept']:
                    kept_indices.add(index)
            if not prior['usable']:
                require(selected == original, 'Neutral prior changed output')
            timing['prior_post_gate_seconds'] += time.perf_counter() - tick
            detail = dict(video_id=vid, source_group=clip['source_group'], camera_family=clip['camera_family'],
                duration_seconds=duration, fps_adapter=fps_adapter, frames_decoded=decoded, anchors=anchors,
                prior=prior, post_gate=receipt, baseline_indices=[i for i, _ in grouped[vid]])
            relative = 'videos/' + vid + '.json'
            save(output / relative, detail)
            artifact_hashes[relative] = sha(output / relative)
            per_video.append(dict(video_id=vid, usable=prior['usable'], reason=prior['reason'],
                baseline_outputs=len(original), kept_outputs=len(selected), removed_outputs=len(original) - len(selected),
                duration_seconds=duration, frames_decoded=decoded))
            state['videos_completed'] = position
            save(output / 'run_status.json', state)
            log(f'{position}/33 {vid}: {len(original)} -> {len(selected)}, prior={prior["reason"]}')
    filtered = [row for index, row in enumerate(baseline) if index in kept_indices]
    native = [row for index, row in enumerate(baseline_native) if index in kept_indices]
    removed_indices = [index for index in range(len(baseline)) if index not in kept_indices]
    with (output / 'predictions.jsonl').open('x', encoding='utf-8') as stream:
        for row in filtered:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    save(output / 'native_events.json', native)
    save(output / 'prediction_delta.json', dict(baseline_count=len(baseline), retained_indices=sorted(kept_indices),
        removed_indices=removed_indices, removed_rows=[baseline[i] for i in removed_indices], added_rows=[],
        retained_fields_changed=False))
    for name in ('predictions.jsonl', 'native_events.json', 'prediction_delta.json', 'inputs.json'):
        artifact_hashes[name] = sha(output / name)
    seal = dict(sealed_utc=now(), protocol_sha256=PROTOCOL_SHA, script_sha256=sha(__file__),
        files=artifact_hashes, baseline_predictions_sha256=protocol['fixed_files']['baseline_predictions']['sha256'],
        table_weight_sha256=WEIGHT_SHA, videos=33, image_samples=state['image_samples'],
        timeline_parsed=False, baseline_assessments_parsed=False, scoring_calls_started=0,
        training_runs=0, parameter_changes=0)
    save(output / 'prediction_seal.json', seal)
    state.update(phase='predictions_sealed_before_scoring', prediction_seal_sha256=sha(output / 'prediction_seal.json'))
    save(output / 'run_status.json', state)
    log('All filtered outputs sealed. Loading fixed event timeline and existing baseline scores.')

    # Only this point opens event labels/assessments. Hashing sealed files above
    # verifies provenance without parsing their event contents.
    require(sha(paths['timeline']) == protocol['fixed_files']['timeline']['sha256'], 'Timeline changed before scoring')
    timeline = read(paths['timeline'])
    scorer = module('confirmation33_frozen_timeline_scorer', paths['scorer'])
    timeline_clips = scorer.validate_timeline(timeline)
    require(set(timeline_clips) == set(clips), 'Scoring membership differs')
    for vid, clip in clips.items():
        require(timeline_clips[vid]['pts_seconds'] == clip['pts_seconds'] and
                timeline_clips[vid]['frame_count'] == clip['frame_count'], 'Scoring native axis differs')
    groups = {vid: clip['source_group'] for vid, clip in clips.items()}
    families = {vid: clip['camera_family'] for vid, clip in clips.items()}
    require(len(set(groups.values())) == 5 and len(set(families.values())) == 3, 'Fixed source groups differ')
    report = dict(schema='table_confirmation33_fixed_result.v1', protocol_sha256=PROTOCOL_SHA,
        prediction_seal_sha256=state['prediction_seal_sha256'], inputs_sha256=sha(output / 'inputs.json'),
        baseline_outputs=len(baseline), filtered_outputs=len(filtered), physically_deleted_outputs=len(removed_indices),
        added_outputs=0, retained_fields_changed=False, scores={}, per_video=per_video,
        table_coverage=dict(videos=33, usable=sum(r['usable'] for r in per_video),
            neutral=sum(not r['usable'] for r in per_video),
            reasons=dict(Counter(r['reason'] for r in per_video))),
        timing=timing, timing_scope='CPU table anchors and cached event post-gate only; not full pipeline FPS',
        training_runs=0, optimizer_updates=0, parameter_changes=0, image_samples=state['image_samples'],
        independent_blind_test=False, competition_score=None, xy_score=None,
        interpretation=protocol['interpretation'])
    for label, tolerance in (('strict', 0.), ('tolerance40ms', .040)):
        old = read(paths['baseline_' + label])
        require(old['tolerance_seconds'] == tolerance and old['total_predictions'] == len(baseline),
                'Baseline score scope differs')
        outcomes = old['event_outcomes']
        require(len(outcomes) == len(baseline_native), 'Baseline outcome count differs')
        for index, (outcome, row) in enumerate(zip(outcomes, baseline_native)):
            require(all(outcome[k] == v for k, v in row.items()) and
                    outcome['prediction_id'] == f'p{index:06d}', 'Baseline score does not assess original outputs')
        require(sha(output / 'native_events.json') == seal['files']['native_events.json'], 'Sealed candidate changed')
        result = scorer.evaluate(timeline, native, tolerance)
        state['scoring_runs'] += 1
        save(output / (label + '.json'), result)
        require(result['eligible_positive_events'] == old['eligible_positive_events'] == 125 and
                result['coverage'] == old['coverage'], 'Evaluation coverage changed')
        old_hits = {r['event_id'] for r in old['matching']['pairs']}
        new_hits = {r['event_id'] for r in result['matching']['pairs']}
        require(result['metrics_on_evaluable_regions']['tp'] <= old['metrics_on_evaluable_regions']['tp'],
                'Deletion-only output unexpectedly increased maximum matching cardinality')
        deleted = [dict(baseline_index=i, original_prediction=baseline[i],
                        baseline_assessment=outcomes[i]['assessment'], native_event=baseline_native[i])
                   for i in removed_indices]
        report['scores'][label] = dict(before=old['metrics_on_evaluable_regions'],
            after=result['metrics_on_evaluable_regions'],
            delta={k: result['metrics_on_evaluable_regions'][k] - old['metrics_on_evaluable_regions'][k]
                   for k in ('tp', 'fp', 'fn', 'f1')},
            original_hit_events=len(old_hits), retained_original_hit_events=len(old_hits & new_hits),
            lost_original_hit_events=len(old_hits - new_hits), lost_original_hit_event_ids=sorted(old_hits - new_hits),
            newly_matched_event_ids=sorted(new_hits - old_hits),
            hit_identity_note='Matched GT event-ID set differences; ambiguous maximum-match assignments can change identities.',
            physically_deleted_original_assessments=dict(Counter(row['baseline_assessment'] for row in deleted)),
            physically_deleted=deleted,
            camera_families=compare_groups(group_metrics(old, families, scorer), group_metrics(result, families, scorer)),
            source_groups=compare_groups(group_metrics(old, groups, scorer), group_metrics(result, groups, scorer)),
            before_unknown_excluded=old['unknown_excluded_predictions'],
            after_unknown_excluded=result['unknown_excluded_predictions'],
            before_partial_positive_excluded=old['partial_positive_excluded_predictions'],
            after_partial_positive_excluded=result['partial_positive_excluded_predictions'])
        log(json.dumps(dict(evaluation=label, before=report['scores'][label]['before'],
                            after=report['scores'][label]['after']), ensure_ascii=False))
    require(state['scoring_runs'] == 2 and state['image_samples'] == 99 and state['image_forward_batches'] == 33,
            'Frozen inference/scoring counts differ')
    for relative, digest in seal['files'].items():
        require(sha(output / relative) == digest, 'Sealed artifact changed: ' + relative)
    require(sha(PROTOCOL) == PROTOCOL_SHA and sha(__file__) == inputs['script']['sha256'], 'Protocol/source changed during run')
    report['scoring_runs'] = state['scoring_runs']
    save(output / 'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP / 'runs/evaluation_v001')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(started_utc=now(), command=[sys.executable, *sys.argv], completed=False, exit_code=1,
                 phase='checking_fixed_inputs', videos_completed=0, image_samples=0, image_forward_batches=0,
                 scoring_runs=0, training_runs=0, optimizer_updates=0, network_calls=0, device='cpu')
    save(output / 'run_status.json', state)
    started = time.perf_counter()
    with (output / 'console.log').open('x', encoding='utf-8') as console:
        def log(value):
            line = now() + ' ' + str(value)
            print(line, flush=True)
            console.write(line + '\n')
            console.flush()
        try:
            run(output, state, log)
            state.update(completed=True, exit_code=0, phase='complete')
        except BaseException:
            state['error'] = traceback.format_exc()
            log(state['error'])
            raise
        finally:
            state.update(ended_utc=now(), elapsed_seconds=time.perf_counter() - started)
            save(output / 'run_status.json', state)
            (output / 'exit_code.txt').write_text(str(state['exit_code']) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

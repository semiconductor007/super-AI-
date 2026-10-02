#!/usr/bin/env python3
"""Post-hoc error analysis; reads frozen outputs/GT, never trains or changes thresholds.

CPU-only video decoding. Visibility is the detector's claim, not per-frame truth.
Score-file matches define TP/FP/FN; nearest-event comparisons are diagnostics only.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import av
import cv2
from PIL import Image, ImageDraw, ImageFont


def read_lines(path):
    return {i: json.loads(line) for i, line in enumerate(path.read_text().splitlines(), 1)
            if line.strip()}


def distance(a, b):
    return math.hypot(a['x'] - b['x'], a['y'] - b['y'])


def visible(row):
    return bool(row.get('visible')) and all(
        row.get(k) is not None and math.isfinite(row[k]) for k in ('x', 'y'))


def track_support(gt, track, radius):
    nearby = [r for f, r in track.items() if abs(f - gt['frame_id']) <= radius]
    detections = [r for r in nearby if visible(r)]
    distances = [(distance(r, gt), r['frame_id']) for r in detections]
    best = min(distances) if distances else None
    return {'window_radius_frames': radius, 'available_rows': len(nearby),
            'visible_rows': len(detections),
            'detector_visibility_rate': len(detections) / len(nearby) if nearby else None,
            'min_distance_to_gt_contact_px': best[0] if best else None,
            'closest_detection_frame_id': best[1] if best else None}


def compare_event(reference, other_events):
    """Choose diagnostic neighbor by absolute time, then distance; no new matching."""
    if not other_events:
        return None
    other = min(other_events, key=lambda p: (abs(p['frame_id'] - reference['frame_id']),
                                            distance(p, reference), p['_line']))
    return {'event_line': other['_line'], 'frame_id': other['frame_id'],
            'signed_frame_offset_other_minus_reference': other['frame_id'] - reference['frame_id'],
            'position_error_px': distance(other, reference)}


def offset_evidence(reference, other_events):
    if not other_events:
        return 'no_other_events'
    exact = [p for p in other_events if abs(p['frame_id'] - reference['frame_id']) <= 1]
    if any(distance(p, reference) <= 50 for p in exact):
        return 'within_both_tolerances_but_not_this_match_or_duplicate'
    if exact:
        return 'event_within_time_tolerance_but_outside_spatial_tolerance'
    if any(1 < abs(p['frame_id'] - reference['frame_id']) <= 5
           and distance(p, reference) <= 50 for p in other_events):
        return 'spatially_close_event_2_to_5_frames_away'
    return 'no_single_near_miss_explains_error'


def attribution(support):
    if not support['available_rows']:
        return 'unresolved_missing_track_records'
    if not support['visible_rows']:
        return 'no_detector_observation_within_1_frame'
    if support['min_distance_to_gt_contact_px'] > 50:
        return 'visible_detections_but_none_within_50px_of_contact'
    return 'near_contact_ball_observation_exists_but_event_unmatched'


def get_font(size):
    for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_contact_sheets(manifest, root, tracks, gt_by_video, pred_by_video, selected, out):
    """Each angle: first TP/FP/FN rows x anchor-1/anchor/anchor+1 columns."""
    cv2.setNumThreads(1)
    wanted = defaultdict(set)
    for item in selected:
        if item['example'] is not None:
            e = item['example']
            wanted[e['video_id']].update(range(max(0, e['anchor_frame'] - 1),
                                              min(manifest[e['video_id']]['n_frames'], e['anchor_frame'] + 2)))
    images = {}
    for vid, ids in wanted.items():
        with av.open(str(root / manifest[vid]['path'])) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            for fid, frame in enumerate(container.decode(stream)):
                if fid in ids:
                    images[(vid, fid)] = frame.to_ndarray(format='rgb24')
                if fid >= max(ids):
                    break
    font, small = get_font(21), get_font(17)
    tile_w, tile_h, head_h, row_h = 640, 360, 105, 420
    results = []
    for angle in ('0度', '45度', '90度'):
        canvas = Image.new('RGB', (tile_w * 3, head_h + row_h * 3 + 40), '#111827')
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 10), f"{out.name} | angle {angle.replace('度', ' deg')} | first TP / FP / FN", font=font, fill='white')
        draw.text((15, 42), 'GREEN +: valid GT contact on its frame   RED circle: predicted event on its frame', font=small, fill='white')
        draw.text((15, 69), 'YELLOW: visible detector position + preceding 5-frame track. Full frames; no cropping.', font=small, fill='white')
        for row, kind in enumerate(('TP', 'FP', 'FN')):
            choice = next(i for i in selected if i['angle'] == angle and i['kind'] == kind)
            example = choice['example']
            top = head_h + row * row_h
            if example is None:
                draw.text((15, top + 80), f'{kind}: no example in this angle', font=font, fill='#cbd5e1')
                continue
            vid, anchor = example['video_id'], example['anchor_frame']
            draw.text((15, top + 5), f'{kind} | {vid} | anchor={anchor} | {example["description"]}', font=small, fill='white')
            for col, delta in enumerate((-1, 0, 1)):
                fid, left, image_top = anchor + delta, col * tile_w, top + 50
                draw.text((left + 12, top + 28), f'frame {fid} (anchor {delta:+d})', font=small, fill='#d1d5db')
                raw = images.get((vid, fid))
                if raw is None:
                    draw.text((left + 12, image_top + 90), 'Outside video boundary', font=font, fill='#94a3b8')
                    continue
                tile = Image.fromarray(cv2.resize(raw, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
                layer = ImageDraw.Draw(tile)
                sx, sy = tile_w / raw.shape[1], tile_h / raw.shape[0]
                def xy(event):
                    return event['x'] * sx, event['y'] * sy
                previous = None
                for f in range(max(0, fid - 5), fid + 1):
                    item = tracks[vid].get(f)
                    if item is None or not visible(item):
                        previous = None
                        continue
                    point = xy(item)
                    if previous is not None:
                        layer.line((previous, point), fill='#ffd700', width=2)
                    px, py = point
                    layer.ellipse((px - 2, py - 2, px + 2, py + 2), fill='#ffd700')
                    if f == fid:
                        layer.rectangle((px - 5, py - 5, px + 5, py + 5), outline='#ffd700', width=2)
                    previous = point
                for event in pred_by_video[vid]:
                    if event['frame_id'] == fid:
                        x, y = xy(event)
                        layer.ellipse((x - 10, y - 10, x + 10, y + 10), outline='#ff4040', width=3)
                        layer.text((x + 11, y + 3), f'P {fid}', font=small, fill='#ff4040', stroke_width=1, stroke_fill='black')
                for event in gt_by_video[vid]:
                    if event['valid'] and event['frame_id'] == fid:
                        x, y = xy(event)
                        layer.line((x - 10, y, x + 10, y), fill='#3dff6f', width=3)
                        layer.line((x, y - 10, x, y + 10), fill='#3dff6f', width=3)
                        layer.text((x + 12, y - 20), f'GT {fid}', font=small, fill='#3dff6f', stroke_width=1, stroke_fill='black')
                canvas.paste(tile, (left, image_top))
        draw.text((15, canvas.height - 30), 'Selection: lowest video_id, anchor frame, source line. GT is used only for post-hoc analysis.', font=small, fill='#d1d5db')
        dest = out / ('examples_angle_' + angle.replace('度', '') + '.png')
        canvas.save(dest)
        results.append(str(dest))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('/participant/pingpang/public_data'))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    out = args.output_dir or run.parent / 'artifacts' / 'analysis' / run.name
    score = json.loads((run / 'score.json').read_text())  # fail if run incomplete
    status = json.loads((run / 'run_status.json').read_text())
    if status.get('status') != 'ok' or not score['performance']['complete_run_verified']:
        raise RuntimeError('Refusing incomplete run')
    manifest = {v['video_id']: v for v in json.loads((args.data_root / 'manifest.json').read_text())['videos']}
    gt_lines = read_lines(args.data_root / 'gt_public.jsonl')
    pred_lines = read_lines(run / 'predictions.jsonl')
    gt_by_video, pred_by_video = defaultdict(list), defaultdict(list)
    for line, item in gt_lines.items():
        item['_line'] = line
        gt_by_video[item['video_id']].append(item)
    for line, item in pred_lines.items():
        item['_line'] = line
        pred_by_video[item['video_id']].append(item)
    rows, errors, true_positives, tracks = [], [], [], {}
    for metrics in score['per_video']:
        vid = metrics['video_id']
        values = list(read_lines(run / 'diagnostics' / (vid + '_track.jsonl')).values())
        track = {r['frame_id']: r for r in values}
        if len(track) != len(values) or set(track) != set(range(manifest[vid]['n_frames'])):
            raise RuntimeError('Track frame IDs are missing or duplicated: ' + vid)
        tracks[vid] = track
        fn_support = []
        for line in metrics['fn_gt_lines']:
            gt = gt_lines[line]
            support = track_support(gt, track, 1)
            fn_support.append(support)
            errors.append({'kind': 'FN', 'video_id': vid, 'angle': metrics['angle'],
                           'anchor_frame': gt['frame_id'], 'source_line': line, 'gt': gt,
                           'at_contact_track': track_support(gt, track, 0),
                           'nearby_track_1': support, 'nearby_track_2': track_support(gt, track, 2),
                           'evidence_category': attribution(support),
                           'nearest_prediction': compare_event(gt, pred_by_video[vid]),
                           'event_offset_evidence': offset_evidence(gt, pred_by_video[vid])})
        for line in metrics['fp_prediction_lines']:
            pred = pred_lines[line]
            valid_gt = [g for g in gt_by_video[vid] if g['valid']]
            errors.append({'kind': 'FP', 'video_id': vid, 'angle': metrics['angle'],
                           'anchor_frame': pred['frame_id'], 'source_line': line, 'prediction': pred,
                           'nearest_valid_gt': compare_event(pred, valid_gt),
                           'event_offset_evidence': offset_evidence(pred, valid_gt),
                           'cause': 'Unresolved: event-only GT cannot verify whether the detector followed the ball at this frame.'})
        for match in metrics['matches']:
            gt, pred = gt_lines[match['gt_line']], pred_lines[match['prediction_line']]
            true_positives.append({'kind': 'TP', 'video_id': vid, 'angle': metrics['angle'],
                                   'anchor_frame': gt['frame_id'], 'source_line': match['gt_line'],
                                   'gt': gt, 'prediction': pred,
                                   'signed_frame_offset': pred['frame_id'] - gt['frame_id'],
                                   'position_error_px': distance(gt, pred)})
        visible_count = sum(visible(t) for t in values)
        numerator = sum(s['visible_rows'] for s in fn_support)
        denominator = sum(s['available_rows'] for s in fn_support)
        rows.append({'video_id': vid, 'angle': metrics['angle'], 'frames': len(track),
                     'detector_visible_frames': visible_count,
                     'detector_visibility_rate': visible_count / len(track),
                     'tp': metrics['tp'], 'fp': metrics['fp'], 'fn': metrics['fn'],
                     'fn_nearby_detector_visible_rows': numerator,
                     'fn_nearby_track_rows': denominator,
                     'fn_nearby_detector_visibility_rate': numerator / denominator if denominator else None})
    selected = []
    for angle in ('0度', '45度', '90度'):
        for kind in ('TP', 'FP', 'FN'):
            pool = [p for p in true_positives + errors if p['angle'] == angle and p['kind'] == kind]
            example = min(pool, key=lambda p: (p['video_id'], p['anchor_frame'], p['source_line'])) if pool else None
            if example is not None:
                example = dict(example)
                if kind == 'TP':
                    example['description'] = f'pred-GT={example["signed_frame_offset"]:+d}f, xy={example["position_error_px"]:.1f}px'
                elif kind == 'FN':
                    example['description'] = example['evidence_category'].replace('_', ' ')
                else:
                    example['description'] = example['event_offset_evidence'].replace('_', ' ')
            selected.append({'angle': angle, 'kind': kind, 'example': example})
    out.mkdir(parents=True, exist_ok=True)
    paths = draw_contact_sheets(manifest, args.data_root, tracks, gt_by_video, pred_by_video, selected, out)
    fn_rows = [e for e in errors if e['kind'] == 'FN']
    tp_errors = [e['position_error_px'] for e in true_positives]
    fn_window_rows = sum(r['fn_nearby_track_rows'] for r in rows)
    angle_rows = []
    for angle in ('0度', '45度', '90度'):
        subset = [r for r in rows if r['angle'] == angle]
        total_frames = sum(r['frames'] for r in subset)
        near_rows = sum(r['fn_nearby_track_rows'] for r in subset)
        angle_rows.append({'angle': angle,
                           'detector_visibility_rate': sum(r['detector_visible_frames'] for r in subset) / total_frames,
                           'fn_nearby_detector_visibility_rate': sum(r['fn_nearby_detector_visible_rows'] for r in subset) / near_rows if near_rows else None,
                           'fn_evidence_counts': dict(Counter(e['evidence_category'] for e in fn_rows if e['angle'] == angle))})
    report = {
        'purpose': 'Post-hoc validation diagnostics only; no training or threshold selection.',
        'run_dir': str(run), 'score_sha256': hashlib.sha256((run / 'score.json').read_bytes()).hexdigest(),
        'interpretation_limits': [
            'Detector visibility is not verified ball visibility; no per-frame ball GT is available here.',
            'A detection within ±1 frame and 50px of a contact supports event-stage investigation but does not prove the track was correct.',
            'Nearby detection support does not imply visibility on the exact contact frame; a missing contact-frame observation can still prevent a local-turn heuristic from firing.',
            'No nearby detection suggests missing tracking support; it does not prove whether occlusion, thresholding, or localization caused it.',
            'Nearest-event temporal/spatial comparisons are not causal attribution and do not change the score matching.',
            'The ±2..5-frame category is a descriptive window, not a new acceptance threshold.',
            'False positives remain causally unresolved without inspecting frames or per-frame ball/event-type labels.',
        ],
        'summary': {
            'detector_visibility_rate': sum(r['detector_visible_frames'] for r in rows) / sum(r['frames'] for r in rows),
            'fn_nearby_detector_visibility_rate': sum(r['fn_nearby_detector_visible_rows'] for r in rows) / fn_window_rows if fn_window_rows else None,
            'fn_exact_contact_frame_visible_count': sum(bool(e['at_contact_track']['visible_rows']) for e in fn_rows),
            'fn_exact_contact_frame_within_50px_count': sum(e['at_contact_track']['min_distance_to_gt_contact_px'] is not None and e['at_contact_track']['min_distance_to_gt_contact_px'] <= 50 for e in fn_rows),
            'fn_evidence_counts': dict(Counter(e['evidence_category'] for e in fn_rows)),
            'fn_event_offset_counts': dict(Counter(e['event_offset_evidence'] for e in fn_rows)),
            'fp_event_offset_counts': dict(Counter(e['event_offset_evidence'] for e in errors if e['kind'] == 'FP')),
            'tp_signed_frame_offset_counts': dict(Counter(e['signed_frame_offset'] for e in true_positives)),
            'tp_position_error_mean_px': sum(tp_errors) / len(tp_errors) if tp_errors else None,
            'tp_position_error_max_px': max(tp_errors) if tp_errors else None,
        },
        'per_video': rows, 'per_angle': angle_rows, 'errors': errors, 'true_positives': true_positives,
        'selection_rule': 'For each angle and TP/FP/FN, sort by video_id, anchor frame, source line; take the first. TP/FN anchor=GT frame; FP anchor=prediction frame.',
        'selected_examples': selected, 'contact_sheets': paths,
    }
    (out / 'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    with (out / 'per_video_tracking.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    limitations = '\n'.join('- ' + s for s in report['interpretation_limits'])
    (out / 'README.md').write_text('# Post-hoc error analysis\n\nRun: `' + str(run) + '`\n\n'
        'No model calls, training, threshold changes, video modifications, or GPU decoding. '
        'All TP/FP/FN identities come from the frozen score.json.\n\n'
        + report['selection_rule'] + '\n\nEach contact sheet shows TP/FP/FN rows and anchor−1/anchor/anchor+1 columns. '
        'Markers appear only at their labeled event frame. Yellow trails use only preceding detector observations.\n\n'
        + limitations + '\n\nSummary:\n```json\n' + json.dumps(report['summary'], indent=2) + '\n```\n')
    print(json.dumps({'output_dir': str(out), 'summary': report['summary']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

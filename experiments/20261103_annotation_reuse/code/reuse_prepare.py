"""Map existing full-video completion claims to provisional development coverage.

This program never opens prediction files. It preserves original closed event
intervals and the original native frame/PTS axis. Source uncertainty wins over
coverage; overlapping event intervals are closed to unknown to a fixed point.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FOUND = ROOT / 'experiments/20261102_research_foundation'
EXPECTED_EVALUATOR = '051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3'
EXPECTED_PATHS = {
    'labels': '04_训练集事件标注_154段.json',
    'development': 'experiments/20261102_research_foundation/data/development_videos.json',
    'protected_ids': 'experiments/20261102_research_foundation/data/protected_videos.json',
    'native_index': 'experiments/20261102_research_foundation/cache/native121/native_index.json',
    'inventory_tool': 'experiments/20261102_research_foundation/code/data_inventory.py',
    'evaluator': 'experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py',
}
EPS = 1e-6
LIMITS = [
    'Coverage is supported by original full-video completion declarations and limited prior spot checks, not an independent expert guarantee of no missed events.',
    'This is provisional development temporal evaluation, not an official score or independent generalization evidence.',
    'All uncertainty and overlapping event intervals remain unknown; no narrowed interval is invented as new ground truth.',
    'The previous 682-event known-subset recall remains a separate historical definition and is not merged with this timeline.',
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluator_module():
    path = ROOT / EXPECTED_PATHS['evaluator']
    require(sha(path) == EXPECTED_EVALUATOR, 'Frozen evaluator identity changed')
    return import_file(path, 'reuse_frozen_evaluator')


def verify_protocol_sources(protocol):
    sources = protocol['source_inputs']
    paths = {}
    for key, expected_path in EXPECTED_PATHS.items():
        require(key in sources, 'Required protocol source missing: ' + key)
        require((ROOT / sources[key]['path']).resolve() == (ROOT / expected_path).resolve(),
                'Unexpected source path: ' + key)
    for key, item in sources.items():
        path = (ROOT / item['path']).resolve()
        require(path.is_relative_to(ROOT.resolve()), 'Source path escapes workspace')
        require(sha(path) == item['sha256'], 'Source hash changed: ' + key)
        paths[key] = path
    require(sources['evaluator']['sha256'] == EXPECTED_EVALUATOR, 'Wrong evaluator in protocol')
    return paths


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def valid_interval(value, count):
    return (isinstance(value, list) and len(value) == 2 and all(integer(x) for x in value)
            and 0 <= value[0] <= value[1] < count)


def interval_frames(value):
    return set(range(value[0], value[1] + 1))


def completion_claim(row):
    count = row['num_frames']
    provenance = row.get('annotation_provenance', {})
    common = (row.get('annotation_status') == 'completed_with_review_candidates')
    full = [0, count - 1]
    explicit = (provenance.get('complete_video_pass_done') is True
                and provenance.get('training_video_reviewed_frame_interval') == full)
    alternate = ('complete_video_pass_done' not in provenance
                 and provenance.get('reviewed_video_span') == full)
    conflicting_span = any(key in provenance and provenance[key] != full
                           for key in ('training_video_reviewed_frame_interval', 'reviewed_video_span'))
    valid = common and not conflicting_span and (explicit or alternate)
    return {'accepted': valid,
            'mapping': ('explicit_complete_video_pass' if explicit else 'reviewed_video_span') if valid else 'unusable_completion_claim',
            'source_annotation_status': row.get('annotation_status'),
            'declared_full_frame_interval': full if valid else None,
            'source_fields': {key: provenance[key] for key in (
                'complete_video_pass_done', 'training_video_reviewed_frame_interval', 'reviewed_video_span',
                'review_method', 'annotator', 'human_expert_validated', 'final_training_ready') if key in provenance}}


def verify_source_axis(row, source):
    vid, count, pts = source['clip_id'], source['frame_count'], source['pts_seconds']
    require(row['video_id'] == vid, 'Source video ID mismatch')
    require(row['source_sha256'] == source['media_sha256'], 'Source media SHA mismatch: ' + vid)
    require(integer(count) and count > 0 and row['num_frames'] == count, 'Source frame count mismatch: ' + vid)
    require(row.get('frame_index_base') == 0 and row.get('frame_order') == 'decoded_presentation_order',
            'Source frame convention changed: ' + vid)
    require(len(pts) == count and all(finite(t) for t in pts)
            and all(a < b for a, b in zip(pts, pts[1:])), 'Invalid native PTS: ' + vid)
    for source_key, row_key in (('width', 'frame_width'), ('height', 'frame_height')):
        require(source[source_key] == row[row_key], 'Source dimensions mismatch: ' + vid)
    axis = row['time_axis']
    require(axis.get('timestamps_source') == 'original_decoded_pts', 'Non-native source time axis: ' + vid)
    for key, expected in (('first_frame_pts_seconds', pts[0]), ('last_frame_pts_seconds', pts[-1])):
        require(finite(axis.get(key)) and abs(axis[key] - expected) <= EPS, 'Source time-axis endpoint mismatch: ' + vid)
    for list_name in ('events', 'other_contacts_and_uncertainties'):
        for event in row.get(list_name, []):
            bounds = event.get('frame_interval')
            if not valid_interval(bounds, count):
                # The converter closes the entire video when a contact cannot be localized.
                continue
            lo, hi = bounds
            base = float(Fraction(event.get('time_base', axis['time_base'])))
            for key, multiplier, offset in (
                ('pts_interval', base, 0), ('timestamp_interval_seconds', 1, 0),
                ('relative_timestamp_interval_seconds', 1, pts[0])):
                values = event.get(key)
                require(isinstance(values, list) and len(values) == 2 and all(finite(x) for x in values),
                        'Missing source timestamp evidence: ' + vid + '/' + str(event.get('event_id')))
                require(abs(values[0] * multiplier + offset - pts[lo]) <= EPS
                        and abs(values[1] * multiplier + offset - pts[hi]) <= EPS,
                        'Source event/native PTS mismatch: ' + vid + '/' + str(event.get('event_id')))


def source_event_reasons(event):
    reasons = []
    if event.get('event_existence_confidence') != 'high':
        reasons.append('existence_confidence_not_high')
    if event.get('needs_event_review') is not False:
        reasons.append('needs_event_review_or_flag_missing')
    phase = event.get('phase')
    if phase is None or not isinstance(phase, str) or not phase.strip():
        reasons.append('phase_missing_or_none')
    elif phase == 'post_rally':
        reasons.append('post_rally')
    # Literal phase='unknown' means phase was not separately classified. It does
    # not override an explicitly high confidence in the existence of a contact.
    return reasons


def build_clip(row, source):
    verify_source_axis(row, source)
    vid, count, pts = source['clip_id'], source['frame_count'], source['pts_seconds']
    claim = completion_claim(row)
    unknown = set() if claim['accepted'] else set(range(count))
    candidates, proposals, dispositions, unknown_sources = [], [], [], []
    if not claim['accepted']:
        unknown_sources.append({'reason': 'unusable_completion_claim', 'frame_interval': [0, count - 1]})
    original_ids = [event.get('event_id') for event in row['events']]
    require(all(isinstance(x, str) and x for x in original_ids) and len(original_ids) == len(set(original_ids)),
            'Missing or duplicate source event ID: ' + vid)
    for list_name in ('events', 'other_contacts_and_uncertainties'):
        for index, event in enumerate(row.get(list_name, [])):
            source_id = event.get('event_id', str(index))
            tag = 'E' if list_name == 'events' else 'U'
            eid = f'REUSE_{vid}_{tag}{index:04d}_{source_id}'
            bounds = event.get('frame_interval')
            unmapped = not valid_interval(bounds, count)
            reasons = source_event_reasons(event) if list_name == 'events' else ['other_contact_or_uncertainty']
            kind = {'landing': 'table_contact', 'racket_hit': 'racket_hit'}.get(event.get('event_type'))
            if list_name == 'events' and kind is None:
                reasons.append('unsupported_source_event_kind')
                unmapped = True
            if unmapped:
                bounds = [0, count - 1]
                reasons.append('unmapped_contact_whole_video_unknown')
            else:
                bounds = list(bounds)
            lo, hi = bounds
            converted = {'event_id': eid, 'kind': kind or 'unknown_contact', 'frame_interval': bounds,
                         'pts_interval_seconds': [pts[lo], pts[hi]], 'authority': 'agent_visual',
                         'source_event_id': source_id, 'source_list': list_name, 'source_list_index': index,
                         'source_frame_interval': event.get('frame_interval'),
                         'evidence': event.get('evidence', event.get('reason', 'Original source record')),
                         'exclusion_reasons': list(reasons)}
            disposition = {'event_id': eid, 'source_event_id': source_id, 'source_list': list_name,
                           'source_frame_interval': event.get('frame_interval'), 'effective_frame_interval': bounds,
                           'kind': converted['kind'], 'source_confidence': event.get('event_existence_confidence'),
                           'source_phase': event.get('phase'), 'source_needs_event_review': event.get('needs_event_review'),
                           'exclusion_reasons': list(reasons)}
            dispositions.append(disposition)
            if reasons:
                unknown.update(interval_frames(bounds))
                proposals.append(converted)
                unknown_sources.append({'event_id': eid, 'reasons': reasons, 'frame_interval': bounds})
            else:
                candidates.append(converted)
    closure_rounds = 0
    while True:
        overlapping = [event for event in candidates if interval_frames(event['frame_interval']) & unknown]
        if not overlapping:
            break
        closure_rounds += 1
        for event in overlapping:
            candidates.remove(event)
            event['exclusion_reasons'].append('entire_event_overlaps_unknown')
            unknown.update(interval_frames(event['frame_interval']))
            proposals.append(event)
    accepted_ids = {event['event_id'] for event in candidates}
    proposal_by_id = {event['event_id']: event for event in proposals}
    for item in dispositions:
        item['state'] = 'evaluable' if item['event_id'] in accepted_ids else 'unknown'
        if item['state'] == 'unknown':
            item['exclusion_reasons'] = proposal_by_id[item['event_id']]['exclusion_reasons']
    partition = []
    for frame in range(count):
        state = 'unknown' if frame in unknown else 'evaluable'
        if partition and partition[-1]['state'] == state:
            partition[-1]['frame_interval'][1] = frame
        else:
            partition.append({'frame_interval': [frame, frame], 'state': state})
    gaps = [{'pts_interval_seconds': [gap['before_pts_seconds'], gap['after_pts_seconds']],
             'reason': 'Frozen native acquisition-gap metadata; original observed endpoints remain real observations'}
            for gap in source.get('source_pts_gaps', [])]
    clip = {'clip_id': vid, 'media_sha256': source['media_sha256'], 'frame_count': count,
            'pts_seconds': pts, 'camera_family': source['camera_family'], 'partition': partition,
            'events': candidates, 'partial_positive_diagnostics': proposals, 'unknown_time_gaps': gaps,
            'coverage_authority': 'original_agent_visual_full_video_completion_claim',
            'completion_claim': claim}
    audit = {'video_id': vid, 'completion_claim': claim, 'frame_count': count,
             'evaluable_frames': count - len(unknown), 'unknown_frames': len(unknown),
             'source_events': len(row['events']), 'other_contact_records': len(row.get('other_contacts_and_uncertainties', [])),
             'accepted_by_kind': dict(Counter(event['kind'] for event in candidates)),
             'unresolved_proposals': len(proposals), 'closure_rounds': closure_rounds,
             'unknown_sources': unknown_sources, 'event_dispositions': dispositions}
    return clip, audit


def prepare(protocol_path, run_path):
    protocol_path, run_path = Path(protocol_path).resolve(), Path(run_path).resolve()
    require(run_path.is_relative_to((HERE / 'runs').resolve()) and run_path.name.startswith('reuse_'), 'Invalid prepare run destination')
    require(not run_path.exists(), 'Never overwrite a previous prepare run')
    protocol = load(protocol_path)
    paths = verify_protocol_sources(protocol)
    inventory = import_file(paths['inventory_tool'], 'reuse_authorized_inventory')
    allowed_rows, protected_rows = load(paths['development'])['video_ids'], load(paths['protected_ids'])['video_ids']
    allowed, protected = set(allowed_rows), set(protected_rows)
    require(len(allowed_rows) == len(allowed) == 121 and len(protected_rows) == len(protected) == 33
            and not allowed & protected, 'Invalid 121/33 authorization partition')
    native_rows = load(paths['native_index'])['clips']
    native = {row['clip_id']: row for row in native_rows}
    require(len(native_rows) == len(native) == 121 and set(native) == allowed, 'Native index scope differs from development IDs')
    rows = inventory.allowed_records(paths['labels'], allowed, protected, allowed | protected)
    clips, audits, media_hashes = [], [], {}
    for vid in sorted(allowed):
        source = native[vid]
        require(source.get('source_video_id') == vid, 'Native source ID mismatch')
        media = (paths['native_index'].parent / source['path']).resolve()
        require(media.is_relative_to(paths['native_index'].parent.resolve()), 'Native media path escapes authorized directory')
        require(sha(media) == source['media_sha256'], 'Native media bytes changed: ' + vid)
        media_hashes[str(media.relative_to(ROOT)).replace('\\', '/')] = source['media_sha256']
        clip, audit = build_clip(rows[vid], source)
        clips.append(clip)
        audits.append(audit)
    claim_counts = dict(Counter(audit['completion_claim']['mapping'] for audit in audits))
    require(claim_counts == {'explicit_complete_video_pass': 95, 'reviewed_video_span': 26},
            'Source completion declaration counts differ from reviewed 95+26 evidence')
    timeline = {'schema': 'temporal_development_timeline.v1',
                'scope': 'Original 121 allowed development videos; provisional coverage based on original completion claims',
                'coverage_authority': 'original_agent_visual_full_video_completion_claim',
                'labels_reannotated': False, 'prediction_outputs_seen_during_prepare': False,
                'source_label_sha256': protocol['source_inputs']['labels']['sha256'],
                'protocol_sha256': sha(protocol_path), 'limitations': LIMITS, 'clips': clips}
    evaluator = evaluator_module()
    validated = evaluator.validate_timeline(timeline)
    coverage = evaluator.coverage(validated)
    summary = {'videos': len(clips), 'completion_claim_counts': claim_counts,
               'coverage': coverage['total'], 'accepted_by_kind': dict(Counter(event['kind'] for clip in clips for event in clip['events'])),
               'unresolved_proposals': sum(len(clip['partial_positive_diagnostics']) for clip in clips),
               'whole_video_unknown': [audit['video_id'] for audit in audits if audit['unknown_frames'] == audit['frame_count']],
               'source_exclusion_reason_counts': dict(Counter(reason for audit in audits for event in audit['event_dispositions'] for reason in event['exclusion_reasons'])),
               'protected_records_parsed': 0, 'predictions_read': False, 'limits': LIMITS}
    save(run_path / 'timeline.json', timeline)
    save(run_path / 'coverage.json', coverage)
    save(run_path / 'source_disposition.json', {'summary': summary, 'clips': audits})
    artifacts = {path.name: sha(path) for path in sorted(run_path.glob('*.json'))}
    seal = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'prepared_and_sealed_before_prediction_read',
            'protocol_path': str(protocol_path.relative_to(HERE)).replace('\\', '/'), 'protocol_sha256': sha(protocol_path),
            'prepare_code_sha256': sha(Path(__file__)), 'evaluator_sha256': EXPECTED_EVALUATOR,
            'source_inputs': protocol['source_inputs'], 'media_sha256': media_hashes, 'output_sha256': artifacts,
            'summary': summary, 'prediction_outputs_read': False}
    save(run_path / 'seal.json', seal)
    save(run_path / 'run_status.json', {'exit_code': 0, 'completed': True, 'predictions_read': False,
                                       'seal_sha256': sha(run_path / 'seal.json')})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, default=HERE / 'analysis/protocol_v001.json')
    parser.add_argument('--run', type=Path, default=HERE / 'runs/reuse_prepare_v001')
    args = parser.parse_args()
    prepare(args.protocol, args.run)

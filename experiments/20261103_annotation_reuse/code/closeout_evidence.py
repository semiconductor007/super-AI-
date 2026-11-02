"""Verify saved evidence without rescoring or opening protected record payloads."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
REVIEW = ROOT / 'experiments/20261102_coverage19_review'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    checked = {}

    def check(path, expected):
        actual = sha(path)
        if actual != expected:
            raise ValueError('Evidence changed: ' + str(path))
        checked[path.relative_to(ROOT).as_posix()] = actual

    prepare_run = HERE / 'runs/reuse_prepare_v001'
    score_run = HERE / 'runs/reuse_evaluation_v001'
    seal, report = load(prepare_run / 'seal.json'), load(score_run / 'report.json')
    for spec in seal['source_inputs'].values():
        check(ROOT / spec['path'], spec['sha256'])
    for name, expected in seal['output_sha256'].items():
        check(prepare_run / name, expected)
    for name, expected in report['output_sha256'].items():
        check(score_run / name, expected)
    for name, expected in seal['media_sha256'].items():
        check(ROOT / name, expected)
    check(prepare_run / 'seal.json', report['prepare_seal_sha256'])
    check(HERE / 'analysis/protocol_v001.json', report['protocol_sha256'])
    check(HERE / 'code/reuse_prepare.py', seal['prepare_code_sha256'])
    check(HERE / 'code/reuse_score.py', report['script_sha256'])
    check(score_run / 'report.json', load(score_run / 'run_status.json')['report_sha256'])
    checks = load(HERE / 'runs/reuse_checks_v001/receipt.json')
    assert checks['passed'] and checks['tests_run'] == 14
    check(HERE / 'code/reuse_checks.py', checks['test_code_sha256'])
    assert report['runtime_adopted'] is False and report['training'] == report['ssh'] == 0
    native = load(ROOT / seal['source_inputs']['native_index']['path'])
    clips = {c['clip_id']: c for c in native['clips']}
    annotation_files = sorted((REVIEW / 'annotation').rglob('*.json'))
    annotations = [load(path) for path in annotation_files]
    assert len(annotations) == 18 and len({a['video_id'] for a in annotations}) == 18
    assert all(a['video_id'] in clips and a['video_id'] != '22_001' for a in annotations)
    certified = {}
    for annotation in annotations:
        assert annotation['media_sha256'] == clips[annotation['video_id']]['media_sha256']
        assert annotation['frame_count'] == clips[annotation['video_id']]['frame_count']
        frames = set()
        for interval in annotation['evaluable_intervals']:
            first, last = interval['frame_interval']
            frames.update(range(first, last + 1))
        certified[annotation['video_id']] = len(frames)
    high = sum(event['kind'] == 'table_contact' and event['confidence'] == 'high'
               for annotation in annotations for event in annotation['events'])
    assert sum(certified.values()) == 343 and high == 13
    assert sum(a['frame_count'] for a in annotations) == 3922
    partial = load(REVIEW / 'runs/b_partial_status.json')
    assert partial['scoring_performed'] is False
    pending = next(video for video in partial['videos'] if video['video_id'] == '22_001')
    assert pending['overview_viewed_frame_intervals'] == [[0, 431]]
    assert pending['overview_not_viewed_frame_intervals'] == [[432, 701]]
    assert pending['evaluable_frame_count'] == pending['certified_event_count'] == 0
    media_receipts = sorted((REVIEW / 'runs/media_v001').glob('*/receipt.json'))
    assert len(media_receipts) == 19
    for path in annotation_files:
        checked[path.relative_to(ROOT).as_posix()] = sha(path)
    review_files = [path for path in REVIEW.rglob('*') if path.is_file() and path.suffix in ('.json', '.py', '.md')]
    review_manifest = [{'path': path.relative_to(REVIEW).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)}
                       for path in sorted(review_files)]
    closure = {'created_utc': datetime.now(timezone.utc).isoformat(),
               'status': 'closed_partial_visual_review_replaced_by_original_annotation_reuse',
               'annotation_files': 18, 'complete_overview_source_frames': 3922,
               'partial_video': '22_001', 'partial_overview_frames': 432,
               'total_viewed_overview_frames': 4354, 'planned_source_frames': 4624,
               'certified_frames': certified, 'certified_frames_total': 343,
               'high_table_contacts': high, 'scoring_executed': False,
               'detail_distinct_frames_reported_by_reviewers': {'a': 302, 'b': 120, 'c': 210},
               'annotation_payloads_shared': False, 'local_evidence': review_manifest,
               'limits': ['18 saved limited visual reviews do not certify 18 whole videos.',
                          '22_001 is incomplete and has no annotation JSON.',
                          'No new media viewing or scoring during closeout; counts are from saved receipts.',
                          'Source images are local-only; media receipts bind each image by SHA256.']}
    save(REVIEW / 'analysis/closure_v001.json', closure)
    summary = {key: report[key] for key in (
        'created_utc', 'mode', 'prepare_seal_sha256', 'protocol_sha256', 'timeline_sha256',
        'script_sha256', 'evaluator_sha256', 'input_hashes', 'videos', 'source_frames', 'coverage',
        'strict_adoption_guard', 'status', 'source_declared_coverage', 'independently_certified_complete',
        'expert_ground_truth', 'official_score', 'independent_generalization', 'prior_682_recall_unchanged_and_separate',
        'source_eligible_table_contacts', 'algorithm_or_parameters_changed', 'new_model_inference', 'training',
        'ssh', 'runtime_adopted', 'wall_seconds', 'limits')}
    summary['report_sha256'] = sha(score_run / 'report.json')
    summary['comparison'] = {mode: {key: value for key, value in comparison.items()
                                   if key not in ('parent_per_clip', 'candidate_per_clip', 'new_event_ids', 'lost_event_ids')}
                             for mode, comparison in report['comparison'].items()}
    save(HERE / 'analysis/reuse_summary_v001.json', summary)
    local_evidence = [{'path': path.relative_to(HERE).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)}
                      for path in sorted(HERE.rglob('*')) if path.is_file() and path.suffix in ('.json', '.py', '.log', '.md')]
    final = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
             'verified_frozen_files': len(checked), 'verified_frozen_sha256': checked,
             'local_evidence': local_evidence, 'source_records_parsed': 0, 'new_scoring_calls': 0,
             'protected_content_used': False, 'server_contacted': False,
             'review_closure_sha256': sha(REVIEW / 'analysis/closure_v001.json')}
    save(HERE / 'analysis/closeout_evidence_v001.json', final)
    print(json.dumps({'passed': True, 'verified_frozen_files': len(checked),
                      'review_annotations': len(annotations), 'review_certified_frames': sum(certified.values()),
                      'review_high_table_contacts': high}, ensure_ascii=False))


if __name__ == '__main__':
    main()

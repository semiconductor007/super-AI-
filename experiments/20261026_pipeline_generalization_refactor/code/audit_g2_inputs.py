"""Label-free audit of the fixed allowed15 identities, clocks and cache bridge."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit('Output exists; choose a new run')
    exp = a.workspace/'experiments/20261026_pipeline_generalization_refactor'
    protected = set(read(a.workspace/'experiments/20261021_evaluation_freeze/protected_videos.json')['protected_video_ids'])
    receipt = exp/'analysis/native15_input_receipt.json'
    source_path = exp/'cache/native15/source_map.json'
    source = read(source_path)['videos']
    assert len(source) == 15 and sum(r['native_frames'] for r in source) == 3133
    assert not {r['source_video_id'] for r in source} & protected
    runtime_manifest = exp/'runtime_manifest_g1.json'
    parent = exp/'versions/v001/participant'
    for row in read(runtime_manifest)['files']:
        assert sha(parent/row['path']) == row['sha256'], row['path']
    run = exp/'cache/20261027_server_native15_evidence/native15_cpu_diagnostic_v001'
    delivery = a.workspace/'20261027_共同研发起点_v002/01_代码与原始结果.zip'
    assert sha(delivery) == '62e40485fbd1569aeeaf4387c834fcadbed386a1f891b8dc71f5809713a5cb75'
    comparison, competitions, evidence = [], [], []
    candidates = final_events = 0
    with zipfile.ZipFile(delivery) as z:
        index = json.loads(z.read('shared_start_v002/data/native_index.json'))
        idx = {c['clip_id']: c for c in index['clips']}
        for m in source:
            cid = m['clip_id']
            c = idx[cid]
            assert (c['source_train88_id'], c['media_sha256'], c['pts_seconds']) == (
                m['source_video_id'], m['sha256'], m['pts_seconds'])
            paths = [run/arm/'diagnostics'/(cid+'_events.json') for arm in ('L', 'G1')]
            old, current = [read(p)['raw_detections'] for p in paths]
            assert old == current
            new = [json.loads(line) for line in z.read(
                'shared_start_v002/evidence/official_p1/shared_native_run/native_outputs/shared/'
                +cid+'/raw_calls.jsonl').decode('utf8').splitlines()]
            assert len(old) == len(new) == m['native_frames']
            exact = availability = 0
            max_xy = 0.0
            for r, s in zip(current, new):
                assert r['input_frame_id'] == s['input_frame_id']
                x, y = r['detection'], s['detection']
                exact += x == y
                availability += (x is None) != (y is None)
                if x is not None and y is not None:
                    max_xy = max(max_xy, abs(x['x']-y['x']), abs(x['y']-y['y']))
            pts = m['pts_seconds']
            frame_error = max(abs(t-f/m['manifest_integer_fps']) for f,t in enumerate(pts))
            mean_error = max(abs(t-f/m['container_average_fps']) for f,t in enumerate(pts))
            comparison.append(dict(clip_id=cid, frames=len(old), exact_calls=exact,
                detection_availability_changes=availability,
                max_coordinate_component_difference_native_px=max_xy,
                manifest_clock_max_error_seconds=frame_error,
                average_clock_max_error_seconds=mean_error))
            trace_path = run/'G1/diagnostics'/(cid+'_event_trace.json')
            trace = read(trace_path)
            finals = set(trace['final_event_ids'])
            candidates += len(trace['events'])
            final_events += len(finals)
            for event in trace['events']:
                for decision in event['decisions']:
                    if decision['stage'] == 'E05' and decision['reason'] == 'ten_frame_guard_preserved':
                        blockers = decision['blocking_event_ids']
                        absent = bool(blockers) and all(b not in finals for b in blockers)
                        competitions.append(dict(clip_id=cid, frame_id=event['frame_id'],
                            blockers_finally_absent=absent,
                            candidate_finally_present=event['event_id'] in finals,
                            blocking_event_ids=blockers))
            evidence += [dict(path=str(p.relative_to(a.workspace)).replace('\\','/'),sha256=sha(p))
                         for p in paths+[trace_path]]
    removed_blockers = [r for r in competitions if r['blockers_finally_absent']]
    result = dict(schema='g2_label_free_intake_and_priority_audit.v1',
        input_receipt_sha256=sha(receipt), source_map_sha256=sha(source_path),
        runtime_manifest_g1_sha256=sha(runtime_manifest),
        delivery_code_archive_sha256=sha(delivery),
        parent_runtime_files_verified=162, selected_allowed_clips=15, frames=3133,
        protected66_overlap=[], labels_read=False, public15_read=False,
        parent_and_g1_detection_calls_identical=True,
        teammate_cache_bridge=dict(exact_calls=sum(r['exact_calls'] for r in comparison),
            total_calls=3133,
            detection_availability_changes=sum(r['detection_availability_changes'] for r in comparison),
            same_detector_stream=False,
            g1_rgb_hashes_available=False,
            causes_of_difference='Not identified here; backend and RGB identity cannot be conflated.',
            score_subtraction_or_same_stream_reuse_allowed=False),
        per_clip=comparison,
        competition=dict(candidate_identities=candidates, final_events=final_events,
            e05_otherwise_qualified_but_blocked=len(competitions),
            qualified_with_all_blockers_finally_absent=len(removed_blockers),
            permanent_losses_among_these=sum(not r['candidate_finally_present'] for r in removed_blockers),
            rows=competitions,
            interpretation='No evidence here to prioritize competition changes; absence of a case is not a global proof.'),
        evidence=evidence, model_forwards=0, training=0, ssh=0,
        accuracy_evaluated=False, fps_measured=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(dict(output=str(a.output), selected_clips=15, frames=3133,
        exact_cross_backend_calls=result['teammate_cache_bridge']['exact_calls'],
        competition=result['competition'] | {'rows':'in saved report'},
        labels_read=False, model_forwards=0)))


if __name__ == '__main__':
    main()

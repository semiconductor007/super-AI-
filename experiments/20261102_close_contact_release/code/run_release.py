"""Execute the single frozen cached counterfactual; labels loaded only after output."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
WORKSPACE = HERE.parents[1]
OLD = HERE.parent / '20261102_p1_time_selection'
FOUNDATION = HERE.parent / '20261102_research_foundation'
RUN = HERE / 'runs/release_v001'
ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def memory():
    """Windows process RSS/peak working set, not GPU or full inference memory."""
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    info = Counters()
    info.cb = ctypes.sizeof(info)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not get(current(), ctypes.byref(info), info.cb):
        raise OSError('Cannot measure process working set')
    return {'rss_bytes': info.WorkingSetSize, 'process_peak_working_set_bytes': info.PeakWorkingSetSize}


def rows(path, allowed, skip_null=False):
    result = defaultdict(list)
    for line in path.read_bytes().splitlines():
        match = ID.search(line)
        if match is None:
            if skip_null and b'"video_id":null' in line:
                continue
            raise ValueError('Missing video identity')
        vid = match.group(1).decode('ascii')
        if vid not in allowed:
            raise ValueError('Disallowed identity before JSON parsing')
        record = json.loads(line)
        assert record['video_id'] == vid
        result[vid].append(record)
    return result


def main():
    global RUN
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='release_v001')
    parser.add_argument('--report-name', default='release_result_v001.json')
    options = parser.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_.-]+', v) and v not in ('.', '..')
               for v in (options.run_name, options.report_name)):
        raise ValueError('Use plain unique run/report names')
    RUN = HERE / 'runs' / options.run_name
    report = HERE / 'analysis' / options.report_name
    if report.exists():
        raise FileExistsError('Preserve the existing result report')
    RUN.mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    try:
        protocol_path = HERE / 'analysis/protocol_v003.json'
        protocol = load(protocol_path)
        paths = {name: WORKSPACE / row['path'] for name, row in protocol['sources'].items()}
        # The unified record accumulates results; its frozen pre-run snapshot
        # remains a valid exact-byte source for later clean reproductions.
        if sha(paths['pre_run_record']) != protocol['sources']['pre_run_record']['sha256']:
            paths['pre_run_record'] = HERE / 'runs/release_v001/record_before_run.md'
        for name, path in paths.items():
            if sha(path) != protocol['sources'][name]['sha256']:
                raise ValueError(f'Frozen input changed: {name}')
        # Preserve the evolving record exactly as frozen before results existed.
        (RUN / 'record_before_run.md').write_bytes(paths['pre_run_record'].read_bytes())
        save(RUN / 'start_receipt.json', {'started_utc': start, 'protocol_sha256': sha(protocol_path),
            'runner_sha256': sha(Path(__file__)), 'rule_sha256': sha(paths['rule_code']),
            'labels_parsed_before_selection': 0, 'memory_before_imports': memory()})
        allowed = set(load(paths['development'])['video_ids'])
        protected = set(load(paths['protected_ids'])['video_ids'])
        assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
        metadata = {r['video_id']: r for r in load(paths['manifest'])['videos']}
        native = {r['clip_id']: r for r in load(paths['native_index'])['clips']}
        details = load(paths['first_candidates'])
        assert set(metadata) == set(native) == set(details) == allowed
        for asset in load(paths['runtime_manifest'])['files']:
            assert sha(FOUNDATION / 'versions/v001/participant' / asset['path']) == asset['sha256']
        raw = rows(paths['raw_ball'], allowed, skip_null=True)
        parent_rows = rows(paths['parent_predictions'], allowed)
        actual = {vid: [{k: r[k] for k in ('frame_id', 'x', 'y')} for r in parent_rows[vid]]
                  for vid in sorted(allowed)}
        assert set(raw) == allowed and sum(map(len, raw.values())) == 19778
        assert sum(map(len, actual.values())) == 799
        sys.path.insert(0, str(OLD / 'code'))
        from selection_audit_v001 import AuditP1, Detector, VideoMeta, RunContext, evaluator
        from release_rule import select
        outputs, diagnostics, times = {}, {}, {'replay_seconds': 0.0, 'selection_seconds': 0.0}
        frame_count, candidate_count = 0, 0
        for vid in sorted(allowed):
            meta = VideoMeta.from_entry(metadata[vid])
            pts = native[vid]['pts_seconds']
            assert len(pts) == len(raw[vid]) == meta.n_frames
            sol = AuditP1()
            sol.det = Detector(raw[vid])
            sol.context = RunContext(str(FOUNDATION / 'cache/native121'), str(RUN), 'cache_only')
            t0 = time.perf_counter()
            sol.reset(meta)
            replay = []
            for row, timestamp in zip(raw[vid], pts):
                replay.extend(v.to_dict() for v in sol.process_frame(None, {
                    'video_id': vid, 'frame_id': row['input_frame_id'], 'pts': timestamp,
                    'width': meta.width, 'height': meta.height}))
            replay.extend(v.to_dict() for v in sol.finish_video(meta))
            times['replay_seconds'] += time.perf_counter() - t0
            assert replay == actual[vid], (vid, 'parent exact replay')
            assert sol.det.pos == len(pts)
            candidates = sorted(sol.qualifying_candidates.values(), key=lambda r: r['candidate_input_frame'])
            assert candidates == details[vid], (vid, 'first qualification records differ')
            t0 = time.perf_counter()
            outputs[vid], diagnostics[vid] = select(candidates, [r['detection'] for r in raw[vid]], pts, replay)
            times['selection_seconds'] += time.perf_counter() - t0
            frame_count += len(pts)
            candidate_count += len(candidates)
        assert frame_count == 19778 and candidate_count == 921
        pred_path = RUN / 'predictions.jsonl'
        with pred_path.open('x', encoding='utf-8', newline='\n') as f:
            for vid in sorted(outputs):
                for r in outputs[vid]:
                    f.write(json.dumps({'video_id': vid, **r}, allow_nan=False) + '\n')
        save(RUN / 'release_diagnostics.json', diagnostics)
        save(RUN / 'selection_receipt.json', {'finished_selection_utc': datetime.now(timezone.utc).isoformat(),
            'prediction_sha256': sha(pred_path), 'parent_events_exact': 799, 'first_candidates_exact': 921,
            'frames': 19778, 'videos': 121, 'labels_parsed_before_selection': 0,
            'added_outputs': sum(map(len, outputs.values())) - 799,
            'decision_counts': dict(Counter(r['decision'] for values in diagnostics.values() for r in values)),
            'timing': times, 'memory_after_selection': memory()})
        # Only now enter the existing label gate; protected label contents are never parsed.
        t0 = time.perf_counter()
        args = SimpleNamespace(labels=paths['labels'], input_manifest=paths['manifest'], native_index=paths['native_index'])
        allowed2, protected2, _, families, catalogs, signatures = evaluator.load_sources(args)
        assert set(allowed2) == allowed and set(protected2) == protected
        frames = {'P1_parent': {v: [r['frame_id'] for r in actual[v]] for v in sorted(allowed)},
                  'conditional_release': {v: [r['frame_id'] for r in outputs[v]] for v in sorted(allowed)}}
        evaluation = evaluator.evaluate(frames, catalogs, families)
        fps_groups = {v: 'fps_' + str(round(1 / statistics.median(b-a for a, b in zip(
            native[v]['pts_seconds'], native[v]['pts_seconds'][1:])), 3)) for v in allowed}
        by_fps = evaluator.evaluate(frames, catalogs, fps_groups)
        changed, gains = [], []
        for vid in sorted(allowed):
            a, b = frames['P1_parent'][vid], frames['conditional_release'][vid]
            for frame in sorted(set(b) - set(a)):
                category = next(iter(evaluator.classify_predictions(catalogs[vid], [frame])))
                changed.append({'video_id': vid, 'family': families[vid], 'fps_group': fps_groups[vid],
                                'frame_id': frame, 'category': category})
            events = [e for e in catalogs[vid]['usable'] if e['kind'] == 'landing']
            old = evaluator.maximum_matching(events, a)
            new = evaluator.maximum_matching(events, b)
            assert new['covered'] >= old['covered']
            for event in events:
                eid = event['event_id']
                if eid not in old['individually_supported_ids'] and eid in new['individually_supported_ids']:
                    gains.append({'video_id': vid, 'family': families[vid], 'event_id': eid,
                        'interval': event['native_interval'], 'new_support_frames': sorted(set(event['frames']) & set(b)),
                        'mandatory_in_every_new_maximum_matching': evaluator.maximum_matching(
                            [e for e in events if e['event_id'] != eid], b)['covered'] < new['covered']})
        times['known_event_evaluation_seconds'] = time.perf_counter() - t0
        save(RUN / 'known_coverage.json', evaluation)
        save(RUN / 'known_coverage_by_fps.json', by_fps)
        save(RUN / 'added_outputs_and_known_gains.json', {'added_outputs': changed, 'new_interval_support': gains})
        result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': sha(protocol_path),
            'runner_sha256': sha(Path(__file__)), 'rule_sha256': sha(paths['rule_code']),
            'mode': 'one_frozen_cached_counterfactual_not_runtime', 'videos': 121, 'frames': frame_count,
            'parent_exact': 799, 'first_candidates_exact': candidate_count,
            'prediction_count': sum(map(len, outputs.values())), 'added_count': len(changed), 'removed_count': 0,
            'added_categories': dict(Counter(r['category'] for r in changed)),
            'totals': {k: v['totals'] for k, v in evaluation['arms'].items()},
            'source_group_changes': evaluation['source_group_changes'],
            'native_fps_group_changes': by_fps['source_group_changes'],
            'new_interval_support': len(gains), 'new_support_mandatory_in_all_maximum_matchings':
                sum(r['mandatory_in_every_new_maximum_matching'] for r in gains),
            'timing': {**times, 'total_wall_seconds': time.perf_counter()-wall_start}, 'memory_at_end': memory(),
            'real_model_calls': 0, 'training': 0, 'ssh': 0, 'protected_label_records_parsed': 0,
            'input_signatures': signatures, 'outputs': {p.name: sha(p) for p in sorted(RUN.iterdir()) if p.is_file()},
            'decision': 'pending_fixed_continuous_scope_review_no_adoption',
            'limits': ['No full121 precision/F1, no independent validation or official hidden score.',
                       'CPU cached timings are not complete inference FPS or deployment cost.',
                       'Sign gate is a hypothesis, not a touch classifier; online latency remains unresolved.']}
        save(report, result)
        save(RUN / 'run_status.json', {'started_utc': start, 'ended_utc': datetime.now(timezone.utc).isoformat(),
            'exit_code': 0, 'completed': True, 'report_sha256': sha(report)})
        print(json.dumps({k: result[k] for k in ('prediction_count', 'added_count', 'added_categories',
                         'new_interval_support', 'totals', 'source_group_changes', 'timing')}, ensure_ascii=False))
    except BaseException:
        (RUN / 'failure_traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        save(RUN / 'run_status.json', {'started_utc': start, 'ended_utc': datetime.now(timezone.utc).isoformat(),
                                     'exit_code': 1, 'completed': False})
        raise


if __name__ == '__main__':
    main()

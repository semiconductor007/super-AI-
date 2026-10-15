"""Summarize saved timings only; no inference, tuning or runtime edits."""
import collections
import hashlib
import io
import json
import zipfile
from pathlib import Path

W = Path(__file__).resolve().parents[3]
E = W / 'experiments/20261015_e05_z_gap_audit'
P = W / 'experiments/20261015_e05_z_gap_intake/received/20261015_e05_z_gap_final'
archive = P / 'evidence/研究与完整证据.zip'
out = E / 'analysis/speed_evidence.json'
if out.exists():
    raise FileExistsError(out)
result = {'scope': 'Saved Gap_A/B evidence; component times overlap, not additive savings',
          'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'arms': {}}
with zipfile.ZipFile(archive) as outer:
    member = next(n for n in outer.namelist() if n.endswith('完整运行全部证据.zip'))
    with zipfile.ZipFile(io.BytesIO(outer.read(member))) as inner:
        for arm in ('Gap_A', 'Gap_B'):
            timings, reasons = collections.Counter(), collections.Counter()
            tail, reference_count = [], 0
            for name in inner.namelist():
                if not name.startswith(f'runs/{arm}/diagnostics/'):
                    continue
                if name.endswith('_performance.json'):
                    d = json.loads(inner.read(name))
                    for k, v in d.items():
                        if k.endswith('_sec') and isinstance(v, (int, float)):
                            timings[k] += v
                    s = d.get('streaming', {})
                    if s.get('worker_threads_joined'):
                        tail.append(s['registration_lifetime_sec'] - s['last_complete_after_reference_sec'])
                elif name.endswith('_events.json'):
                    d = json.loads(inner.read(name))
                    for row in d['automatic_z']['reference_review']:
                        reference_count += 1
                        reasons[row['geometry'].get('reason', 'usable')] += 1
            status = json.loads((P / 'runs' / arm / 'run_status.json').read_text(encoding='utf-8'))
            early_rejects = sum(reasons[k] for k in (
                'four_confident_in_image_corners_unavailable', 'degenerate_or_crossed_corners'))
            result['arms'][arm] = {
                'reported_timing': status['timing'], 'reported_performance': status['performance'],
                'including_prepare_fps': 2109 / status['timing']['total_sec'],
                'seconds_to_save_for_50fps_from_rounded_status': status['timing']['infer_sec'] - 2109/50,
                'sum_component_seconds_NOT_additive': dict(timings),
                'last_worker_to_finish_intervals_seconds_NOT_pure_idle': tail,
                'reference_requests': reference_count, 'reference_reasons': dict(reasons),
                'four_corner_early_rejections': early_rejects,
                'potential_unused_point_fits': 9 * early_rejects,
            }
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))

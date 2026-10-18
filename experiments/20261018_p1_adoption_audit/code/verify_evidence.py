"""Read-only audit of frozen local evidence; no model imports or inference."""
import ast
import hashlib
import json
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    intake = ROOT / 'experiments/20261018_p1_runtime_intake'
    numeric = ROOT / 'experiments/20261018_p1_numeric_acceptance'
    manifest = read(intake / 'analysis/runtime_manifest.json')['files']
    snapshot = intake / 'versions/v001'
    assert {p.relative_to(snapshot).as_posix() for p in snapshot.rglob('*') if p.is_file()} == set(manifest)
    for name, digest in manifest.items():
        payload = (snapshot / name).read_bytes()
        assert sha(payload) == digest, name
        if name.endswith('.py'):
            compile(payload, name, 'exec')
    src = snapshot / 'participant/pingpang/participant'
    original = src / 'z_auto_v001/vendor/uplifting_source/uplifting/model.py'
    adapter = src / 'contact_position_v001/position.py'
    cls = next(n for n in ast.parse(original.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'MultiStageModel')
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    fast = next(n for n in ast.parse(adapter.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'position_forward')
    # Strip docstrings; the adapter's local import precedes the original prefix.
    old = forward.body[1:]
    new = fast.body[2:-1]
    assert [ast.dump(n) for n in old[:len(new)]] == [ast.dump(n) for n in new]
    assert ast.unparse(new[-1]) == 'pos, pos_token = self.firststage(ball_pos, table_pos, mask, times)'
    assert ast.unparse(old[-1]) == 'return (rot, pos)'
    tail = ast.Module(body=old[len(new):], type_ignores=[])
    assert not any(isinstance(n, ast.Name) and n.id == 'pos' and isinstance(n.ctx, ast.Store) for n in ast.walk(tail))
    protected = 0
    for task in ('pingpang', 'basketball'):
        taskroot = snapshot / 'participant' / task
        for name, rec in read(taskroot / '.integrity.json')['protected'].items():
            digest = rec if isinstance(rec, str) else rec['sha256']
            assert sha((taskroot / name.replace('\\', '/')).read_bytes()) == digest
            protected += 1
    delivered = ROOT / '20261018_乒乓球完整交付包/02_提速实验与运行证据'
    archive = delivered / '服务器全部原始证据.tar.gz'
    archive_sha = sha(archive.read_bytes())
    assert archive_sha == '05304f36832b03eb25a487c42c1e29502cb440f16254db478554d3deea885983'
    received = read(intake / 'analysis/received_runs.json')
    assert received['full_intermediate_strict_gate_passed'] is False
    prediction_hashes = {}
    with tarfile.open(archive) as tar:
        def payload(name):
            return tar.extractfile(name).read()
        # Enumerate the eight predeclared valid runs, not the separately
        # archived invalid P2 attempt. Preserve that attempt in the archive.
        for run in received['runs']:
            name = f"runs/{run['stage']}/{run['arm']}/predictions.jsonl"
            prediction_hashes[name] = sha(payload(name))
        assert len(prediction_hashes) == 8
        assert set(prediction_hashes.values()) == {'76f4dce21e465d28473902c5f9f0b0630dddcbaa67974bd79df613f0ba863b29'}
        checks = {}
        for name, summary in received['verification'].items():
            raw = json.loads(payload(name))
            assert raw['status'] == 'passed' and raw['paired_batches'] == 70 and raw['actual_windows'] == 1050
            assert raw['tolerance_used'] is False
            assert raw.get('device', raw.get('comparison_device')) == 'cuda:1'
            for key, value in summary.items():
                if key in raw:
                    assert raw[key] == value, (name, key)
            checks[name] = {k: v for k, v in raw.items() if k != 'rows'}
        # Independent, read-only P3 feasibility check on one frozen baseline arm.
        event_names = [n for n in tar.getnames() if n.startswith('runs/P1/control_A/diagnostics/') and n.endswith('_events.json')]
        assert len(event_names) == 15
        pretty_bytes = compact_bytes = 0
        for name in event_names:
            obj = json.loads(payload(name))
            pretty = json.dumps(obj, indent=2) + '\n'
            compact = json.dumps(obj, separators=(',', ':')) + '\n'
            # Re-encoding the parsed compact output must restore the identical
            # original encoding, including numeric spellings and key order.
            assert json.dumps(json.loads(compact), indent=2) + '\n' == pretty
            pretty_bytes += len(pretty.encode('utf-8'))
            compact_bytes += len(compact.encode('utf-8'))
    probe_archive = numeric / 'delivery/table_repeat_v001_evidence.tar.gz'
    probe_sha = sha(probe_archive.read_bytes())
    assert probe_sha == '0cc715ddb49a931df73e260a1b22940c67a3610b3f1dba7e54640ae056202bf1'
    probe_verified = read(numeric / 'analysis/local_evidence_verification.json')
    assert probe_verified['status'] == 'passed' and probe_verified['heat_arrays_recomputed'] == 6
    assert sha((numeric / 'runs/table_repeat_v001/result.json').read_bytes()) == '0ef6a3507dc558d0dfb9bdc1f9934f8e511e2224f5a5b9e7457ecdd8e296c8b2'
    p1 = [r for r in received['runs'] if r['stage'] == 'P1']
    assert len(p1) == 4 and all(r['exit_code'] == 0 for r in p1)
    report = dict(status='passed', checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  runtime_files=len(manifest), official_protected_files=protected,
                  frozen_prefix_ast_exact=True, original_tail_no_pos_reassignment=True,
                  archive_sha256=archive_sha, prediction_sha256=prediction_hashes,
                  historical_fixed_input_checks=checks,
                  p1_runs=p1, original_full_intermediate_gate='FAILED_UNCHANGED',
                  probe_archive_sha256=probe_sha, new_model_forwards=0, ssh_connections=0,
                  p3_offline_format=dict(videos=15, pretty_bytes=pretty_bytes, compact_bytes=compact_bytes,
                                         exact_roundtrip=True, runtime_implemented=False, fps_measured=False))
    dest = OUT / 'analysis/evidence_review.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print(json.dumps({k: report[k] for k in ('status', 'runtime_files', 'official_protected_files', 'original_full_intermediate_gate', 'p3_offline_format')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Receive only the unchanged P1 implementation and verify its original evidence.

Standard library only. No network, model execution or server connection.
The output experiment directory must not exist. Original deliveries stay intact.
"""
import argparse
import ast
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil
import tarfile
import zipfile
from zoneinfo import ZoneInfo


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def receive(project, delivery, output):
    if output.exists():
        raise FileExistsError(output)
    parent = project / 'experiments/20261018_event_selector_integration'
    baseline_records = read_json(parent / 'analysis/build_receipt.json')['files']
    baseline = {name: rec['sha256'] for name, rec in baseline_records.items()}
    outer_manifest = read_json(delivery / '交付清单.json')['files']
    expected = {n.replace('\\', '/') for n in outer_manifest} | {'交付清单.json'}
    actual = {p.relative_to(delivery).as_posix() for p in delivery.rglob('*') if p.is_file()}
    assert actual == expected, (sorted(expected - actual), sorted(actual - expected))
    for name, rec in outer_manifest.items():
        data = (delivery / Path(name.replace('\\', '/'))).read_bytes()
        assert len(data) == rec['bytes'] and digest(data) == rec['sha256'], name

    source_dir = delivery / '02_提速实验与运行证据'
    source_zip = source_dir / '运行源码_显式入口.zip'
    new_prefix = 'participant/pingpang/participant/contact_position_v001/'
    additions = {}
    with zipfile.ZipFile(source_zip) as archive:
        assert archive.testzip() is None
        inherited = 0
        excluded = []
        for name in archive.namelist():
            if name.endswith('/'):
                continue
            data = archive.read(name)
            if name in baseline:
                assert digest(data) == baseline[name], name
                inherited += 1
            elif name.startswith(new_prefix):
                assert name.rsplit('/', 1)[-1] in {'__init__.py', 'position.py', 'solution.py'}
                additions[name] = data
            else:
                excluded.append(name)
        assert inherited == 135 and len(additions) == 3 and len(excluded) == 5

    # The optimized forward must be the same AST prefix as the actual model,
    # ending exactly at firststage. No operator/mask simplification is accepted.
    model_path = next(n for n in baseline if n.endswith('/uplifting/model.py'))
    original_source = (parent / 'versions/v001' / model_path).read_bytes()
    original_ast = ast.parse(original_source)
    cls = next(n for n in original_ast.body if isinstance(n, ast.ClassDef) and n.name == 'MultiStageModel')
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    prefix = []
    for node in forward.body[1:]:  # Ignore the original docstring.
        prefix.append(node)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'firststage':
            break
    adapted = ast.parse(additions[new_prefix + 'position.py'])
    adapted_forward = next(n for n in adapted.body if isinstance(n, ast.FunctionDef) and n.name == 'position_forward')
    assert [ast.dump(n) for n in prefix] == [ast.dump(n) for n in adapted_forward.body[2:-1]]

    evidence_path = source_dir / '服务器全部原始证据.tar.gz'
    runs = []
    verification = {}
    with tarfile.open(evidence_path) as archive:
        manifest = json.load(archive.extractfile('evidence_manifest.json'))['files']
        assert len(manifest) == 458
        for name, rec in manifest.items():
            data = archive.extractfile(name).read()
            assert len(data) == rec['bytes'] and digest(data) == rec['sha256'], name
        for stage in ['P1', 'P2_clean']:
            for arm in ['control_A', 'optimized_A', 'optimized_B', 'control_B']:
                root = f'runs/{stage}/{arm}/'
                status = json.load(archive.extractfile(root + 'run_status.json'))
                score = json.load(archive.extractfile(root + 'score.json'))
                console = json.load(archive.extractfile(root + 'console.receipt.json'))
                assert console['exit_code'] == 0 and status['status'] == 'ok'
                assert status['totals']['ok'] == 15 and status['totals']['frames'] == 2109
                assert status['totals']['failed'] == status['totals']['skipped'] == status['totals']['cpu_fallback'] == 0
                runs.append(dict(stage=stage, arm=arm, performance=status['performance'],
                                 timing=status['timing'], scores=score['scores'],
                                 counts=score['aggregate_event_metrics'],
                                 prediction_sha256=digest(archive.extractfile(root + 'predictions.jsonl').read()),
                                 adapter=status['solution_info'].get('contact_position_adapter'),
                                 exit_code=console['exit_code']))
        assert len({r['prediction_sha256'] for r in runs}) == 1
        for name in ['verification/position_cuda.json', 'verification/downstream_cuda_v002.json']:
            verification[name] = json.load(archive.extractfile(name))
            assert verification[name]['status'] == 'passed'
            if 'rows' in verification[name]:
                rows = verification[name].pop('rows')
                verification[name]['per_video_rows_retained_in_original_evidence_archive'] = len(rows)
        strict_comparisons = []
        for stage in ['P1', 'P2_clean']:
            for arm in ['optimized_A', 'optimized_B', 'control_B']:
                name = f'runs/{stage}/{arm}/exact_comparison.json'
                result = json.load(archive.extractfile(name))
                strict_comparisons.append(dict(path=name, status=result['status'],
                                               difference_count=result['difference_count'],
                                               schema_or_run_error_count=result['schema_or_run_error_count']))

    # Verify every parent file before creating the new independent snapshot.
    for name, sha in baseline.items():
        assert digest((parent / 'versions/v001' / name).read_bytes()) == sha, name
    for name in sorted(baseline):
        dest = output / 'versions/v001' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent / 'versions/v001' / name, dest)
    for name, data in additions.items():
        dest = output / 'versions/v001' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    all_files = dict(baseline, **{name: digest(data) for name, data in additions.items()})
    assert len(all_files) == 144
    for name, sha in all_files.items():
        assert digest((output / 'versions/v001' / name).read_bytes()) == sha
    for name in all_files:
        if name.endswith('.py'):
            compile((output / 'versions/v001' / name).read_bytes(), name, 'exec')

    assets = read_json(parent / 'EXTERNAL_ASSETS.json')
    for asset in assets['assets']:
        asset['source_candidates'].insert(0, 'experiments/20261018_event_selector_integration/' + asset['target'])
    write_json(output / 'EXTERNAL_ASSETS.json', assets)
    write_json(output / 'analysis/runtime_manifest.json', dict(files=all_files,
        parent_files_unchanged=141, added_files=3, explicit_entry='participant.contact_position_v001.solution:Solution',
        default_entry_changed=False, p2_included=False))
    write_json(output / 'analysis/received_runs.json', dict(runs=runs, strict_comparisons=strict_comparisons,
        verification=verification, full_intermediate_strict_gate_passed=False,
        source='Teammate archived server evidence; no new model execution during intake'))
    write_json(output / 'analysis/intake_receipt.json', dict(
        received_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        parent_commit='ef148397bb4aa445f49b1ff1269a0bf7a0c3529a',
        delivery_path=str(delivery), delivery_manifest_sha256=digest((delivery / '交付清单.json').read_bytes()),
        outer_files_verified=len(outer_manifest), inherited_zip_files_verified=inherited,
        source_zip_sha256=digest(source_zip.read_bytes()),
        source_archive=str(source_zip), evidence_archive=str(evidence_path),
        evidence_sha256=digest(evidence_path.read_bytes()), server_payload_files_verified=458,
        runtime_files=144, all_parent_files_unchanged=True, position_prefix_ast_identical=True,
        added_files={n: digest(b) for n,b in additions.items()}, excluded_p2_files=excluded,
        new_training=0, new_inference=0, server_connections=0,
        disposition='Independent experimental P1 candidate, not deployed or accepted as full-chain strict-equivalent',
        windows_verifier_issue='Original delivery verifier compares Windows backslashes to POSIX manifest names; normalize paths only in this receiver. Original unchanged.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--delivery', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    receive(args.project.resolve(), args.delivery.resolve(), args.output.resolve())
    print(json.dumps(dict(status='passed', runtime_files=144, output=str(args.output)), ensure_ascii=False))

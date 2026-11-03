"""Parse all bounded remote templates locally; fake SFTP only, no network."""
from pathlib import Path
import argparse
import ast
import hashlib
import io
import json
import round_server_transport as transport


def check(output):
    output.mkdir(parents=True, exist_ok=False)
    data = b'bounded upload test'
    archive = output / 'synthetic.zip'
    archive.write_bytes(data)
    cfg = {'server_base': '/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/reference_v001',
           'archive_local_path': archive.relative_to(transport.ROOT).as_posix(), 'archive_bytes': len(data),
           'archive_sha256': hashlib.sha256(data).hexdigest(),
           'verify_command': ['python', '-B', 'code/verify.py', '--check'],
           'execute_command': ['python', '-u', '-B', 'code/batch.py', '--execute'],
           'timeout_seconds': 1200, 'status_paths': ['runs/comparison_v001/batch_status.json']}

    class Captured(Exception):
        pass

    class Buffer(io.BytesIO):
        def set_pipelined(self, value):
            assert value is True

    class SFTP:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get_channel(self): return self
        def settimeout(self, value): assert value == 120
        def open(self, path, mode):
            if path.startswith('/mnt/storage/') and path.endswith(('AGENTS.md','STATUS.md')):
                raise FileNotFoundError(path)
            return Buffer()

    class Client:
        def open_sftp(self): return SFTP()

    checks = []
    def capture(client, name, action, code, timeout=180):
        parsed = ast.parse(code, filename=action)
        checks.append(action)
        for node in ast.walk(parsed):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('#!/usr/bin/env bash'):
                body = node.value.split("<<'TIMING_PY'\n", 1)[1].split('\nTIMING_PY', 1)[0]
                ast.parse(body, filename='launcher_timing')
                (output / 'launch_syntax.sh').write_text(node.value, encoding='utf-8', newline='\n')
        if action == 'upload_prepare':
            assert "UPLOAD_IDENTITY.json" in code
            return {'offset': 0, 'prefix_sha256': hashlib.sha256(b'').hexdigest()}
        raise Captured

    previous = transport.remote, transport.preflight
    try:
        transport.remote = capture
        try:
            transport.preflight(Client(), 'reference', cfg)
        except Captured:
            pass
        transport.preflight = lambda *args: {'ready': True}
        for action in ('deploy', 'launch', 'poll', 'collect'):
            try:
                getattr(transport, action)(Client(), 'reference', cfg)
            except Captured:
                pass
    finally:
        transport.remote, transport.preflight = previous
    assert checks == ['preflight', 'upload_prepare', 'deploy_verify', 'launch', 'poll', 'collect_freeze']
    receipt = {'parsed_remote_templates': checks, 'ssh_connections': 0, 'gpu_runs': 0,
               'fake_sftp_bytes': len(data), 'nested_launcher_python_parsed': True,
               'transport_sha256': transport.sha(Path(transport.__file__)),
               'checker_sha256': transport.sha(Path(__file__))}
    transport.save(output / 'receipt.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    check(parser.parse_args().output.resolve())

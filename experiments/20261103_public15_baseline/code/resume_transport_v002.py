"""Resume only this batch's verified partial upload, using pipelined SFTP.

The sealed ZIP and its original deploy verifier remain unchanged. No GPU work
is started until the operator selects launch after verified deployment.
"""
import ast
import getpass
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import server_transport as original


def resume(client):
    info = original.payload()
    original_row = next(r for r in info['files'] if r['path'] == 'code/server_transport.py')
    if original.sha(Path(original.__file__)) != original_row['sha256']:
        raise ValueError('Original sealed transport/verifier changed')
    code = """from pathlib import Path
import hashlib,json,stat
b=Path(BASE);p=b/'payload.zip.partial'
assert p.is_file() and not p.is_symlink() and stat.S_ISREG(p.stat().st_mode)
assert not (b/'payload.zip').exists() and not (b/'PAYLOAD_MANIFEST.json').exists() and not (b/'runs').exists()
h=hashlib.sha256()
with p.open('rb') as f:
 for block in iter(lambda:f.read(4194304),b''):h.update(block)
print(json.dumps(dict(bytes=p.stat().st_size,sha256=h.hexdigest())))
""".replace('Path(BASE)', 'Path(' + repr(original.BASE) + ')')
    before = json.loads(original.python_remote(client, code, 'resume_prefix').strip().splitlines()[-1])
    offset = before['bytes']
    if not 0 < offset < info['archive_bytes']:
        raise ValueError('Unexpected partial size; preserve it')
    h = hashlib.sha256()
    with original.ARCHIVE.open('rb') as stream:
        remaining = offset
        while remaining:
            block = stream.read(min(4194304, remaining))
            if not block:
                raise ValueError('Local archive truncated')
            h.update(block)
            remaining -= len(block)
    if h.hexdigest() != before['sha256']:
        raise ValueError('Partial upload is not an exact prefix of sealed ZIP')
    started = time.perf_counter()
    done = offset
    with client.open_sftp() as sftp, original.ARCHIVE.open('rb') as source:
        path = original.BASE + '/payload.zip.partial'
        if sftp.stat(path).st_size != offset:
            raise ValueError('Partial changed since prefix verification')
        with sftp.open(path, 'r+b') as target:
            target.set_pipelined(True)
            target.seek(offset)
            source.seek(offset)
            next_progress = (int(offset / info['archive_bytes'] * 10) + 1) * 10
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                target.write(block)
                done += len(block)
                progress = int(done / info['archive_bytes'] * 100)
                if progress >= next_progress:
                    print(json.dumps({'upload_percent': progress, 'queued_bytes': done}), flush=True)
                    next_progress += 10
            target.flush()
        if sftp.stat(path).st_size != info['archive_bytes']:
            raise ValueError('Pipelined upload close/size check failed')
    # Reuse the byte-frozen original deployment's SHA/CRC/path/inventory verifier.
    tree = ast.parse(inspect.getsource(original.deploy))
    templates = [node.value.value for node in ast.walk(tree)
                 if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                 and isinstance(node.value.value, str)
                 and any(isinstance(t, ast.Name) and t.id == 'code' for t in node.targets)]
    if len(templates) != 1:
        raise ValueError('Original deploy verifier structure changed')
    verify = templates[0].replace('Path(BASE)', 'Path(' + repr(original.BASE) + ')')
    verify = verify.replace('EXPECTED_SHA', repr(info['archive_sha256']))
    result = json.loads(original.python_remote(client, verify, 'resume_deploy_verify').strip().splitlines()[-1])
    original.save('deployment_receipt.json', result)
    original.save('resume_transport_receipt.json', {
        'partial_prefix': before, 'local_prefix_equal': True,
        'resumed_bytes': info['archive_bytes'] - offset,
        'pipelined': True, 'elapsed_seconds': time.perf_counter() - started,
        'archive_sha256': info['archive_sha256'], 'payload_modified': False,
        'adapter_sha256': original.sha(Path(__file__)), 'deployment': result,
    })
    print(json.dumps(result), flush=True)


def main():
    sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko
    password = getpass.getpass('SSH password (not logged): ')
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect('183.222.230.12', port=58340, username='root', password=password,
                       look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        resume(client)
        print('READY: launch poll collect record close quit', flush=True)
        for line in sys.stdin:
            action = line.strip()
            if action == 'quit':
                break
            if action not in ('launch', 'poll', 'collect', 'record', 'close'):
                print('Unsupported action', flush=True)
                continue
            try:
                getattr(original, action)(client)
            except Exception as error:
                print(json.dumps({'action': action, 'error': f'{type(error).__name__}: {error}'}), flush=True)
            if action == 'close':
                break
            print('READY', flush=True)
    finally:
        password = None
        client.close()


if __name__ == '__main__':
    main()

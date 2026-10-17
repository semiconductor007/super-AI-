"""Copy existing development evidence via read-only SSH stdout, no remote writes."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'experiments/20261017_angle45_audit'
OUT = EXP / 'cache/n2_independent_server_intake_v001'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    request = json.loads((EXP / 'runs/n2_independent_input_audit_v001/development_diagnostics_request.json').read_text(encoding='utf-8'))
    segments = [Path(f['path']).name.removesuffix('_events.json') for f in request['files']]
    # Request names are frozen segment identifiers, never interpolated shell commands.
    remote = '''import pathlib,json,hashlib,tarfile,io,sys
e=pathlib.Path('/mnt/storage/experiments/20261016_event_verifier')
segments=SEGMENTS
videos={s.split('__s')[0] for s in segments}
receipt={'source_files':{},'scope':'development only; no confirmation performance','remote_writes':0}
payload={}
for s in segments:
 p=e/'runs/pilot_v001_features/diagnostics'/(s+'_events.json')
 b=p.read_bytes();payload['diagnostics/'+p.name]=b
 receipt['source_files'][str(p)]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
for rel,key,select in [('prepared/dataset.json','videos',videos),('runs/pilot_v001_features/index.json','segments',set(segments))]:
 p=e/rel;b=p.read_bytes();d=json.loads(b)
 receipt['source_files'][str(p)]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
 rows=[r for r in d[key] if r['video_id' if key=='videos' else 'segment_id'] in select]
 payload['development_'+p.name]=json.dumps({key:rows,'source_sha256':hashlib.sha256(b).hexdigest(),'scope':'development-only subset'},ensure_ascii=False).encode()
payload['source_receipt.json']=json.dumps(receipt,ensure_ascii=False,indent=2).encode()
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for name,b in payload.items():
  info=tarfile.TarInfo(name);info.size=len(b);t.addfile(info,io.BytesIO(b))
'''.replace('SEGMENTS', repr(segments))
    cmd = ['ssh', '-i', str(Path.home() / '.ssh/pingpang_p1_ed25519'),
           '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
           '-o', 'StrictHostKeyChecking=yes', '-p', '58340', 'root@183.222.230.12', 'python3 -B -']
    result = subprocess.run(cmd, input=remote.encode('utf-8'), capture_output=True, timeout=60)
    (OUT / 'ssh_stderr.txt').write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError('Read-only transfer failed, exit ' + str(result.returncode))
    archive = OUT / 'development_evidence.tar.gz'
    archive.write_bytes(result.stdout)
    expected = {'diagnostics/' + Path(f['path']).name: f for f in request['files']}
    checked = []
    with tarfile.open(fileobj=io.BytesIO(result.stdout)) as t:
        for member in t:
            if not member.isfile() or Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                raise ValueError('Unexpected archive member')
            b = t.extractfile(member).read()
            if member.name in expected:
                f = expected[member.name]
                if len(b) != f['bytes'] or hashlib.sha256(b).hexdigest() != f['sha256']:
                    raise ValueError('Frozen diagnostic mismatch: ' + member.name)
                checked.append(member.name)
            elif member.name not in ('development_dataset.json', 'development_index.json', 'source_receipt.json'):
                raise ValueError('Unexpected input')
            target = OUT / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b)
    assert set(checked) == set(expected)
    sources = json.loads((OUT / 'source_receipt.json').read_text(encoding='utf-8'))['source_files']
    assert sources['/mnt/storage/experiments/20261016_event_verifier/prepared/dataset.json']['sha256'] == '0d81675403e807ff2777e7bd88433748ea43ce44310fee573d97a72ab9ea0b33'
    assert sources['/mnt/storage/experiments/20261016_event_verifier/runs/pilot_v001_features/index.json']['sha256'] == '936ba6cd41315e3f8848422a9e151df71f11e900598b833a14a50f9cfd339d6b'
    ds = json.loads((OUT / 'development_dataset.json').read_text(encoding='utf-8'))['videos']
    ix = json.loads((OUT / 'development_index.json').read_text(encoding='utf-8'))['segments']
    assert len(ds) == 33 and len(ix) == 49
    clocks = {}
    total = 0
    for name in checked:
        d = json.loads((OUT / name).read_text(encoding='utf-8'))
        clock = d['timestamp_source'];clocks[clock] = clocks.get(clock, 0) + 1
        total += len(d['z_gap_v001']['final_output'])
    receipt = dict(status='downloaded_hash_verified_clock_incompatible',
                   finished_utc=datetime.now(timezone.utc).isoformat(),
                   diagnostics_verified=len(checked), development_videos=len(ds),
                   clock_counts=clocks, parent_outputs=total,
                   archive_bytes=archive.stat().st_size,
                   archive_sha256=hashlib.sha256(result.stdout).hexdigest(),
                   ssh_exit_code=result.returncode, remote_file_writes=0,
                   gpu_forwards=0, training=0, confirmation_performance_read=False,
                   frozen_guard_changed=False, effective_independent_guard_tests=0,
                   next_step='Report clock incompatibility; no silent timestamp adaptation')
    (OUT / 'validation_receipt.json').write_bytes((json.dumps(receipt, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()

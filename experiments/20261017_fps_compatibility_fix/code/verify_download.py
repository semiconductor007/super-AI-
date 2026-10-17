"""Verify sealed server evidence before extracting into the local experiment."""
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

EXP = Path(__file__).resolve().parents[1]


def main():
    archive = EXP / 'delivery/fps_compat_acceptance_v001.tar.gz'
    receipt = json.loads((EXP / 'delivery/server_evidence_receipt.json').read_text())
    assert archive.stat().st_size == receipt['bytes']
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == receipt['members'] and len({m.name for m in members}) == len(members)
        payload = {}
        for m in members:
            name = PurePosixPath(m.name)
            assert m.isfile() and not name.is_absolute() and '..' not in name.parts and '\\' not in m.name
            payload[m.name] = tar.extractfile(m).read()
    manifest_name = 'delivery/server_evidence_manifest.json'
    identities = json.loads(payload[manifest_name])['files']
    assert set(payload) == set(identities) | {manifest_name}
    for name, identity in identities.items():
        data = payload[name]
        assert len(data) == identity['bytes'] and hashlib.sha256(data).hexdigest() == identity['sha256'], name
    for name, data in payload.items():
        path = EXP / name
        if path.exists():
            assert path.read_bytes() == data, name
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
    assert json.loads((EXP / 'runs/finalization_v001/run_status.json').read_text())['status'] == 'ok'
    print(dict(archive_sha256=receipt['sha256'], verified_files=len(identities), local_extract='ok'))


if __name__ == '__main__':
    main()

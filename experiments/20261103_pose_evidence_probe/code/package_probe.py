"""Build/read back one explicit local payload. Does not connect to a server."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    # Explicit allowlist; no labels, old mixed artifacts, media, credentials or bulk results.
    names = [
        'code/pose_probe.py', 'code/check_payload.py', 'code/launch_probe.sh',
        'code/server_runbook.txt', 'data/inputs_v001.json',
        'analysis/pose_protocol_v001.json', 'analysis/input_receipt_v001.json',
        'analysis/model_acquisition_v001.json', 'analysis/environment_execution_v001.json',
        'weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth',
    ]
    rows = [{'path': p, 'bytes': (ROOT / p).stat().st_size, 'sha256': sha(ROOT / p)} for p in names]
    manifest = {'diagnostic_only': True, 'server_execution_performed': False,
                'contains_labels': False, 'contains_protected_video_content': False,
                'candidate_count': 921, 'native_media_external': True, 'files': rows}
    target = ROOT / 'cache/pose_payload_v001.zip'
    receipt = ROOT / 'analysis/payload_receipt_v001.json'
    if target.exists() or receipt.exists():
        raise FileExistsError('Refusing to overwrite existing package/receipt')
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in names:
            z.write(ROOT / p, p)
        z.writestr('PAYLOAD_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError('Archive CRC failure')
        if len(z.namelist()) != len(rows) + 1 or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError('Archive identity failure')
        for row in rows:
            data = z.read(row['path'])
            if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError('Archive member SHA failure: ' + row['path'])
    result = dict(manifest, archive=target.relative_to(ROOT).as_posix(),
                  archive_sha256=sha(target), archive_bytes=target.stat().st_size,
                  crc_verified=True, all_member_sha256_verified=True,
                  package_script_sha256=sha(Path(__file__)))
    with receipt.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

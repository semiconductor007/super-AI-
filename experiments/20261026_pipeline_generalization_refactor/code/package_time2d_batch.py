"""Package sealed G1/G2 runtime and allowed15; exclude labels and credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', type=Path, required=True)
    a = p.parse_args()
    exp = a.experiment.resolve()
    seal = read(exp/'analysis/g2_implementation_seal.json')
    assert sha(exp/'runtime_manifest_g2.json') == seal['runtime_manifest_sha256']
    runtime = exp/'versions/v002/participant'
    rows = read(exp/'runtime_manifest_g2.json')['files']
    files = []
    for row in rows:
        source = runtime/row['path']
        assert sha(source) == row['sha256']
        files.append(source)
    receipt = read(exp/'analysis/native15_input_receipt.json')
    inputs = exp/'cache/native15'
    assert sha(inputs/'manifest.json') == receipt['manifest_sha256']
    assert sha(inputs/'source_map.json') == receipt['source_map_sha256']
    for row in receipt['files']:
        source = inputs/row['path']
        assert sha(source) == row['sha256']
        files.append(source)
    files += [inputs/'manifest.json',inputs/'source_map.json']
    files += [exp/r for r in ['runtime_manifest_g1.json','runtime_manifest_g2.json',
        'analysis/g2_implementation_seal.json','analysis/g2_protocol_v001.json',
        'analysis/g2_real_batch_protocol_v001.json','analysis/native15_input_receipt.json',
        'versions/v002/parent_manifest.json','code/server_time2d_batch.py']]
    names = [p.relative_to(exp).as_posix() for p in files]
    assert len(names) == len(set(names))
    assert not any('g2_evaluation' in name or '.codex' in name for name in names)
    target = exp/'cache/g2_time2d_native15_packet_v001.tar.gz'
    verification = exp/'analysis/g2_server_packet_receipt_v001.json'
    if target.exists() or verification.exists():
        raise SystemExit('Packet or receipt exists; refuse overwrite')
    inventory = [dict(path=name,bytes=source.stat().st_size,sha256=sha(source))
                 for source,name in zip(files,names)]
    manifest = (json.dumps(dict(files=inventory),ensure_ascii=False,indent=2)+'\n').encode('utf8')
    with tarfile.open(target,'x:gz',compresslevel=1) as archive:
        for source,name in zip(files,names):
            archive.add(source,arcname=name,recursive=False)
        info = tarfile.TarInfo('packet_manifest.json')
        info.size = len(manifest)
        archive.addfile(info,io.BytesIO(manifest))
    with tarfile.open(target,'r:gz') as archive:
        assert len(archive.getmembers()) == len(inventory)+1
        for row in inventory:
            source = archive.extractfile(row['path'])
            assert source is not None
            h = hashlib.sha256()
            for block in iter(lambda: source.read(1024*1024),b''):
                h.update(block)
            assert h.hexdigest() == row['sha256']
        assert archive.extractfile('packet_manifest.json').read() == manifest
    report = dict(schema='g2_time2d_server_packet.v1',path=target.relative_to(exp).as_posix(),
        bytes=target.stat().st_size,sha256=sha(target),members=len(inventory)+1,
        packet_inventory_sha256=hashlib.sha256(manifest).hexdigest(),
        all_payload_sha_verified=True,runtime_assets=167,clips=15,frames=3133,
        arms=['G1','G2'],decoder='official CPU; model inference still uses GPU',
        evaluation_labels_in_packet=False,public15=False,protected66=False,credentials=False,
        extraction_policy='New isolated directory only; no shared /participant or historical output overwrite',
        real_batch_executed=False)
    with verification.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Build a bounded, hash-associated server payload; no Git data/weight additions."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',type=Path,required=True)
    a=p.parse_args()
    exp=a.experiment.resolve()
    seal=json.loads((exp/'analysis/g1_implementation_seal.json').read_text())
    assert sha(exp/'runtime_manifest_g1.json')==seal['runtime_manifest_sha256']
    files=[exp/'versions/v001/participant'/r['path'] for r in
           json.loads((exp/'runtime_manifest_g1.json').read_text())['files']]
    files += sorted((exp/'versions/v001/parent_sources').rglob('*.py'))
    files += [exp/p for p in ['versions/v001/parent_manifest.json','runtime_manifest_g1.json',
        'analysis/g1_implementation_seal.json','analysis/native15_input_receipt.json',
        'code/server_native15_batch.py','code/evaluate_g1_native.py']]
    files += sorted((exp/'cache/native15').rglob('*.mp4'))
    files += [exp/'cache/native15'/p for p in ('manifest.json','source_map.json')]
    files += [p for p in sorted((exp/'cache/team_evaluation').iterdir()) if p.is_file()]
    assert len({p.relative_to(exp).as_posix() for p in files})==len(files)
    target=exp/'cache/g1_native15_server_packet.tar.gz'
    if target.exists():
        raise SystemExit('Packet already exists; refuse overwrite. Remove only after recording its old hash if intentionally rebuilding.')
    with tarfile.open(target,'x:gz',compresslevel=1) as archive:
        for path in files:
            archive.add(path,arcname=path.relative_to(exp).as_posix(),recursive=False)
    receipt=dict(schema='g1_server_packet.v1',path='cache/'+target.name,bytes=target.stat().st_size,
        sha256=sha(target),files=len(files),runtime_manifest_sha256=seal['runtime_manifest_sha256'],
        video_ids='preselected allowed15 only; see native15_input_receipt.json',
        protected66=False,public15=False,credentials=False,
        extraction_policy='Create a new isolated deployment directory; never overwrite shared /participant or existing runs')
    (exp/'analysis/server_packet_receipt.json').write_bytes(
        (json.dumps(receipt,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
    print(json.dumps(receipt))


if __name__=='__main__':
    main()

"""Materialize immutable official code from its archive; large assets referenced.

Run before adding the version-specific inner-participant module. The archive
is also required after cloning because ignored binary assets are not in Git.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ARCHIVE_SHA='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
WEIGHT_SHA='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--version',type=Path,required=True)
    args=ap.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest()==ARCHIVE_SHA
    args.version.mkdir(parents=True,exist_ok=True)
    sources=[]
    with zipfile.ZipFile(args.archive) as z:
        for member in z.infolist():
            rel=PurePosixPath(member.filename)
            if member.is_dir():continue
            assert rel.parts[0]=='participant' and not rel.is_absolute() and '..' not in rel.parts
            payload=z.read(member)
            digest=hashlib.sha256(payload).hexdigest()
            external=rel.suffix.lower() in ('.mp4','.onnx','.engine','.pt','.pth')
            sources.append(dict(archive_member=member.filename,sha256=digest,bytes=len(payload),
                materialized=not external))
            if external:continue
            target=args.version.joinpath(*rel.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.read_bytes()==payload, str(target)
            else:target.write_bytes(payload)
    # A verified shared external weight is linked where the original Solution
    # expects it. No shared source file or shared cache is modified.
    weight=args.archive.parent/'participant/pingpang/participant/weights/ball.onnx'
    if weight.exists():
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==WEIGHT_SHA
        target=args.version/'participant/pingpang/participant/weights/ball.onnx'
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(weight.resolve())
    receipt=args.version/'official_sources.json'
    payload=dict(archive_sha256=ARCHIVE_SHA,sources=sources,
        assets='Videos and binary weights are external. Shared ONNX linked only when verified.')
    if receipt.exists():
        # Preserve an already frozen receipt byte-for-byte across platforms.
        assert json.loads(receipt.read_text(encoding='utf8'))==payload
    else:
        with receipt.open('w',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(original_code_files=sum(r['materialized'] for r in sources),external_assets=sum(not r['materialized'] for r in sources))))


if __name__=='__main__':main()

"""Small source bundle plus exact existing-server asset hydration references."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(v,indent=2)+'\n').encode())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--revision',choices=('v001','v002'),default='v001');args=parser.parse_args()
    build=json.loads((EXP/'analysis/build_receipt.json').read_text(encoding='utf8'))
    assets=[];files=[]
    for rel,row in build['files'].items():
        p=EXP/'versions/v001'/rel;assert sha(p)==row['sha256']
        if p.suffix in ('.onnx','.pt','.pth') or p.name=='runtime_dependencies.zip':
            if 'contact_pair_v001' in p.parts:
                candidates=['experiments/20261016_event_verifier/runs/pilot_v001_pilot/temporal_best.pth']
            else:
                candidates=['experiments/20261016_event_verifier/versions/v001/'+rel,
                            'experiments/20261016_gap_speed/versions/v002/'+rel,rel]
            assets.append(dict(target='versions/v001/'+rel,**row,source_candidates=candidates))
        else:files.append(p)
    dump(EXP/'EXTERNAL_ASSETS.json',dict(assets=assets,no_network_downloads=True))
    files.extend((EXP/'code').glob('*.py'))
    files.extend([EXP/'analysis/build_receipt.json',EXP/'EXTERNAL_ASSETS.json',EXP/'实验记录.md'])
    files=sorted(set(files));archive=EXP/('delivery/contact_pair_v001_sources_'+args.revision+'.tar.gz')
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():raise FileExistsError(archive)
    with tarfile.open(archive,'w:gz') as tar:
        for p in files:tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    dump(EXP/('analysis/source_bundle_receipt_'+args.revision+'.json'),dict(bytes=archive.stat().st_size,sha256=sha(archive),
         files={p.relative_to(EXP).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files},
         external_assets=len(assets),candidate_parent_default_unchanged=True))
    print(json.dumps(dict(bytes=archive.stat().st_size,sha256=sha(archive),files=len(files),assets=len(assets))))


if __name__=='__main__':main()

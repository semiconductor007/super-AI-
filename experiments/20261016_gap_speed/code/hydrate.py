"""Restore omitted public GT/dependency ZIP by fixed hashes; link existing weights."""
import hashlib
import json
import zipfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hydrate(w,e,version):
    v=e/'versions'/version;lock=json.loads((v/'source_manifest.json').read_text())
    for rel,h in lock['sources'].items():
        target=v/rel
        if target.exists():assert sha(target)==h,rel;continue
        if rel.endswith('/public_data/gt_public.jsonl'):
            archive=w/'participant.zip'
            assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
            with zipfile.ZipFile(archive) as z:data=z.read(rel)
        elif rel.endswith('/z_auto_v001/runtime_dependencies.zip'):
            archive=w/'experiments/20261015_e05_z_gap_final.zip'
            assert sha(archive)=='b6fc30c9bf6d0648b462e16e97736df29b366277f1cc31b4abe86e865f50b194'
            with zipfile.ZipFile(archive) as z:
                names=[n for n in z.namelist() if n.endswith('/versions/v001/'+rel) or n=='versions/v001/'+rel]
                assert len(names)==1,names;data=z.read(names[0])
        else:raise FileNotFoundError(target)
        assert hashlib.sha256(data).hexdigest()==h,rel
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    assets=json.loads((e/'EXTERNAL_ASSETS.json').read_text())['assets']
    for item in assets:
        rel=Path(item['target']).relative_to('versions/v001');target=v/rel
        source=Path(item['existing_server_source']);assert sha(source)==item['sha256']
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source.resolve())
        assert sha(target)==item['sha256']

"""Copy the immutable parent; hard-link large unchanged assets on this volume."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/20261021_threeclass_candidate/versions/v001/participant'
DEST = EXP/'versions/v001/participant'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, data): p.write_bytes((json.dumps(data, ensure_ascii=False, indent=2)+'\n').encode('utf8'))

manifest = []
for src in sorted(SOURCE.rglob('*')):
    if not src.is_file(): continue
    rel = src.relative_to(SOURCE)
    dst = DEST/rel
    digest = sha(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        if src.suffix.lower() in {'.pt','.pth','.onnx','.npz','.zip'}:
            try: os.link(src, dst)
            except OSError: shutil.copyfile(src, dst)
        else:
            shutil.copyfile(src, dst)
    assert sha(dst) == digest, f'Changed parent file: {rel}'
    manifest.append(dict(path=rel.as_posix(), sha256=digest, bytes=src.stat().st_size))
assert len(manifest) == 153, len(manifest)
save(EXP/'versions/v001/parent_manifest.json', manifest)
path = DEST/'pingpang/participant/static_revisit_v001/filter.py'
spec = importlib.util.spec_from_file_location('revisit_filter', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
protocol = dict(parent_source_commit='3a3718672ebf187c388af533b6a7dc74fc10b1b6',
                parent_entry='participant.ds_unified_v001.solution:ThreeClassSolution',
                candidate_entry='participant.static_revisit_v001.solution:Solution',
                parent_files=manifest, config=module.CONFIG,
                filter_sha256=sha(path),
                protected_ids='experiments/20261021_evaluation_freeze/protected_videos.json',
                selection='One frozen prototype; no parameter sweep',
                permission='Original 88 training videos and public development only')
lock = EXP/'protocol.json'
if lock.exists():
    assert json.loads(lock.read_text(encoding='utf8')) == protocol, 'Frozen protocol changed'
else:
    save(lock, protocol)
print(json.dumps(dict(parent_files=len(manifest), parent_unchanged=True,
                      prototype_files=3, filter_sha256=protocol['filter_sha256'])))

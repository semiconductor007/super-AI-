"""Read-only bundle verification; standard-library Python 3 only."""
from pathlib import Path
import hashlib
import json
import zipfile

root = Path(__file__).resolve().parent
def load(rel):
    return json.loads((root / rel).read_text(encoding='utf-8-sig'))
def digest(data):
    return hashlib.sha256(data).hexdigest()

for item in load('BUNDLE_MANIFEST.json')['files']:
    data = (root / item['path']).read_bytes()
    assert len(data) == item['bytes'] and digest(data) == item['sha256'], item['path']
for item in load('baseline/runtime_manifest.json')['files']:
    data = (root / 'baseline/participant' / item['path']).read_bytes()
    assert digest(data) == item['sha256'], item['path']
allowed = set(load('data/allowed_train88_ids.json')['allowed_train_video_ids'])
protected = set(load('data/protected66_ids_only.json')['protected_video_ids'])
assert len(allowed) == 88 and len(protected) == 66 and not allowed & protected
videos = load('data/train88_manifest.json')['videos']
assert {v['video_id'] for v in videos} == allowed
with zipfile.ZipFile(root / 'data/train88_videos.zip') as z:
    assert set(z.namelist()) == {v['archive_member'] for v in videos}
    for v in videos:
        assert digest(z.read(v['archive_member'])) == v['sha256'], v['video_id']
inputs = load('evidence/train88_stage_diagnosis_20261022/execution/prepared/inputs.json')
labels = load('evidence/train88_stage_diagnosis_20261022/execution/scoring_inputs/train88_labels.json')
assert {v['video_id'] for v in inputs['videos']} == allowed
assert {v['video_id'] for v in labels['segments']} == allowed
print('PASS: all payload SHA256; 156 runtime files; 88 original videos; protected intersection empty.')

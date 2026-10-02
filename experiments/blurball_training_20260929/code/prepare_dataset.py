import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import time
import zipfile

archive = Path('/mnt/storage/datasets/pp_train_data.zip')
output = archive.parent
experiment = Path('/mnt/storage/experiments/blurball_training_20260929')
expected = 'c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17'
start = time.time()
digest = hashlib.sha256()
with archive.open('rb') as handle:
    for block in iter(lambda: handle.read(8*1024*1024), b''):
        digest.update(block)
actual = digest.hexdigest()
assert actual == expected, ('TRAIN_ZIP_HASH_MISMATCH', actual)
print('TRAIN_ZIP_SHA256_VERIFIED', actual, flush=True)
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        p = PurePosixPath(info.filename)
        assert not p.is_absolute() and '..' not in p.parts
        assert not stat.S_ISLNK(info.external_attr >> 16)
    bad = z.testzip()
    assert bad is None, ('ZIP_CRC_FAILED', bad)
    z.extractall(output)
    receipt = dict(zip_path=str(archive), zip_sha256=actual,
                   compressed_bytes=archive.stat().st_size,
                   uncompressed_bytes=sum(i.file_size for i in z.infolist()),
                   n_entries=len(z.infolist()),
                   video_files=sum(i.filename.endswith('.mp4') for i in z.infolist()),
                   annotation_files=sum(i.filename.endswith('.json') for i in z.infolist()),
                   dataset_root=str(output/'pp_train_data'),
                   elapsed_seconds=time.time()-start)
(experiment/'dataset_receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt, indent=2), flush=True)

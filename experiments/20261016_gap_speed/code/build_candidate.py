"""Create complete private snapshots after verifying the received source lock."""
import hashlib
import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

W = Path(__file__).resolve().parents[3]
E = Path(__file__).resolve().parents[1]
P = W / 'experiments/20261015_e05_z_gap_intake/received/20261015_e05_z_gap_final'
OLD = W / 'experiments/20261015_z_auto_trial/versions/v006/participant/pingpang/participant/z_auto_v001'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(text, old, new):
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)

lock = json.loads((P/'versions/v001/source_manifest.json').read_text(encoding='utf-8'))
source = P/'versions/v001'
for name, digest in lock['sources'].items():
    assert sha(source/name) == digest, name
for name in ('baseline', 'v001'):
    target = E/'versions'/name
    assert not target.exists(), target
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'weights'))
    # Historical package lock is provenance, not the new candidate's lock.
    (target/'source_manifest.json').rename(target/'received_source_manifest.json')

R = E/'versions/v001/participant/pingpang/participant/z_auto_v001'
shutil.copyfile(OLD/'models.py', R/'models.py')
shutil.copyfile(OLD/'reference_decode.py', R/'reference_decode.py')
text = (R/'streaming.py').read_text(encoding='utf-8')
old = '''            xy, visible, peak = self.table.infer(references[f])
            qc = quality(xy, visible, self.meta.width, self.meta.height)
            row = dict(frame_id=f, keypoints_xy=xy.tolist(),
                       visibility=visible.astype(int).tolist(), raw_peak=peak.tolist(), geometry=qc)'''
new = '''            if hasattr(self.table, 'infer_reference'):
                row = dict(frame_id=f, **self.table.infer_reference(references[f]))
                qc = row['geometry']
            else:
                xy, visible, peak = self.table.infer(references[f])
                qc = quality(xy, visible, self.meta.width, self.meta.height)
                row = dict(frame_id=f, keypoints_xy=xy.tolist(),
                           visibility=visible.astype(int).tolist(), raw_peak=peak.tolist(), geometry=qc)'''
text = replace(text, old, new)
text = replace(text, 'try: f, image, future = tasks.get(timeout=.05)', 'try: item = tasks.get(timeout=.05)')
text = replace(text, '''        try:
            if future.set_running_or_notify_cancel():''', '''        try:
            if item is None: return
            f, image, future = item
            if future.set_running_or_notify_cancel():''')
old = '''        for future in self.pending.values(): future.cancel()
        for thread in self.threads: thread.join()'''
new = '''        for future in self.pending.values(): future.cancel()
        # Clear cancelled queued work so bounded wake insertion cannot block.
        # Finite running jobs are still joined inside the official timer.
        while True:
            try: self.tasks.get_nowait(); self.tasks.task_done()
            except queue.Empty: break
        for thread in self.threads:
            if thread.is_alive(): self.tasks.put_nowait(None)
        for thread in self.threads: thread.join()'''
text = replace(text, old, new)
(R/'streaming.py').write_text(text, encoding='utf-8', newline='\n')

files = {}
for name in ('baseline', 'v001'):
    target = E/'versions'/name
    files[name] = {p.relative_to(target).as_posix(): sha(p) for p in sorted(target.rglob('*')) if p.is_file()}
changed = [n for n in files['baseline'] if files['baseline'][n] != files['v001'].get(n)]
added = sorted(set(files['v001'])-set(files['baseline']))
assert changed == sorted(['participant/pingpang/participant/z_auto_v001/models.py',
                          'participant/pingpang/participant/z_auto_v001/streaming.py'])
assert added == ['participant/pingpang/participant/z_auto_v001/reference_decode.py']
receipt = dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
    parent_package_sha256='b6fc30c9bf6d0648b462e16e97736df29b366277f1cc31b4abe86e865f50b194',
    received_lock_sha256=sha(source/'source_manifest.json'),
    changed_runtime_files=changed, added_runtime_files=added, sources=files,
    explicit_entry='participant.z_gap_v001.solution:Solution',
    workers='Same parent maximum 16; no finish-stage retuning',
    protected_154_read=False, gpu_speed_measured=False)
(E/'analysis').mkdir(exist_ok=True)
(E/'analysis/build_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
shutil.copyfile(P/'EXTERNAL_ASSETS.json', E/'EXTERNAL_ASSETS.json')
print(json.dumps({k:v for k,v in receipt.items() if k!='sources'}, ensure_ascii=False, indent=2))

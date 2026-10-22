"""Bounded same-input ABBA table-reference numerical probe; public image only."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'versions/v001/participant/pingpang'))
from participant.z_auto_v001.models import TableModel
from participant.e07_async_reference_v001.streaming import AsyncReferenceSelection

torch.set_num_threads(4)
cv2.setNumThreads(1)
inp = Path('/mnt/storage/participant/pingpang/public_data')
video = next(v for v in json.loads((inp/'manifest.json').read_text())['videos'] if v['video_id'] == 'v000019')
cap = cv2.VideoCapture(str(inp/video['path']))
frame = video['n_frames']//2
for _ in range(frame+1):
    ok, image = cap.read()
    assert ok
cap.release()
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
table = TableModel('cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0')
original_heat = table._heat
heats = []
def heat(image):
    value = original_heat(image)
    heats.append(hashlib.sha256(value.numpy().tobytes()).hexdigest())
    return value
table._heat = heat
rows = []
for arm in ('A1', 'B1', 'B2', 'A2'):
    if arm.startswith('A'):
        row = dict(frame_id=0, **table.infer_reference(rgb))
    else:
        selector = AsyncReferenceSelection(table, SimpleNamespace(n_frames=1))
        try:
            selector.advance({0: rgb}, 0)
            selector.drain({0: rgb}, 0)
            row = selector.review[0]
        finally:
            selector.close()
    rows.append(dict(arm=arm, heat_sha256=heats[-1],
                     row_sha256=hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()))
result = dict(video_id=video['video_id'], frame_id=frame,
              rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
              forwards=4, rows=rows, rows_exact=len({r['row_sha256'] for r in rows}) == 1,
              heats_exact=len(set(heats)) == 1,
              scope='one public frame; no end-to-end FPS or event evidence')
p = ROOT/'analysis/gpu_reference_probe.json'
if p.exists():
    raise FileExistsError(p)
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if not result['rows_exact'] or not result['heats_exact']:
    raise SystemExit(2)

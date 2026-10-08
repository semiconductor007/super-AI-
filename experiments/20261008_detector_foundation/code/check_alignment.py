"""Check real lag/prefill/tail/reset contracts without installing GPU libraries."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('official_stream', ROOT / 'participant/pingpang/participant/official_contact_v1/stream.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Detector:
    def reset(self):
        self.previous = None

    def detect(self, frame, width, height):
        current = int(frame[0, 0, 0])
        result = None if self.previous is None or self.previous == 2 else dict(x=self.previous, y=height - 1, conf=0.9)
        self.previous = current
        return result


stream = module.OfficialStream(Detector())
cases = []
for values in [[], [0], [0, 1], [0, 1, 2, 3, 4], [5, 6, 7]]:
    stream.reset()
    rows = []
    for fid, value in enumerate(values):
        rows.extend(stream.push(np.full((3, 4, 3), value, dtype=np.uint8), fid))
    rows.extend(stream.finish())
    assert [row['frame_id'] for row in rows] == list(range(len(values)))
    for fid, row in enumerate(rows):
        expected = fid < len(values) - 1 and values[fid] != 2
        assert row['visible'] == expected
        if expected:
            assert row['x'] == values[fid] and row['y'] == 2
        else:
            assert row['x'] is None and row['confidence'] == 0
    json.dumps(rows, allow_nan=False)
    cases.append(dict(input=values, passed=True))
try:
    stream.push(np.zeros((3, 4, 3), dtype=np.uint8), len(values))
except ValueError:
    pass
else:
    raise AssertionError('Frames after finish accepted')
print(json.dumps(dict(cases=cases, exact_frame_alignment=True, no_tail_inference=True)))

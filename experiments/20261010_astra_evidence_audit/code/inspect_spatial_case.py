"""Extract the actual 25fps input in the first same-frame spatial mismatch.

Read-only inspection. Crop and scale only; no invented pixels or GT changes.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import av

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
source=ROOT/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4'
mapping=ROOT/'datasets/openttgames/test_1/prepared25_batch_v1/frame_map.json'
target=1526
with av.open(str(source)) as container:
    stream=container.streams.video[0]
    container.seek(int(Fraction(target,25)/stream.time_base),stream=stream)
    for frame in container.decode(stream):
        fid=round(Fraction(frame.pts)*frame.time_base*25)
        if fid==target:
            frame.to_image().crop((1100,580,1400,700)).resize((1200,480)).save(EXP/'analysis/test1_frame1526.png')
            break
    else:
        raise RuntimeError('Requested input frame not decoded')
receipt=dict(source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    frame_map_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
    mapping=json.loads(mapping.read_text())[target],crop=[1100,580,1400,700],display_scale=4,
    observed='Visible ball lies near the predicted input-frame location; precise physical contact coordinate remains uncertain.',
    no_ground_truth_changed=True)
(EXP/'analysis/spatial_case_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')

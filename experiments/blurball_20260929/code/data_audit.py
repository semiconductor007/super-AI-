import json
from collections import Counter
from pathlib import Path
import av
import cv2
import numpy as np

ROOT = Path('/participant/pingpang/public_data')
OUT = Path('/mnt/storage/experiments/blurball_20260929/data_audit')
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads((ROOT/'manifest.json').read_text())
records, tiles, used_angles = [], [], set()
for video in manifest['videos']:
    samples = {0, video['n_frames']//2, video['n_frames']-1}
    capture = video['angle'] not in used_angles
    count = 0
    with av.open(str(ROOT/video['path'])) as container:
        stream = container.streams.video[0]
        fps = str(stream.average_rate)
        for fid, frame in enumerate(container.decode(stream)):
            count += 1
            if capture and fid in samples:
                bgr = frame.to_ndarray(format='bgr24')
                tile = cv2.resize(bgr, (640, 360))
                cv2.putText(tile, f"{video['video_id']} frame={fid}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
                cv2.imwrite(str(OUT/f"{video['video_id']}_{fid}.jpg"), tile)
                tiles.append(tile)
        records.append({'video_id':video['video_id'], 'angle':video['angle'], 'width':stream.width, 'height':stream.height, 'actual_fps':fps, 'decoded_frames':count, 'expected_frames':video['n_frames'], 'passed':count==video['n_frames'] and (stream.width,stream.height)==(1920,1080) and fps=='25'})
    if capture: used_angles.add(video['angle'])
gt = [json.loads(line) for line in (ROOT/'gt_public.jsonl').read_text().splitlines() if line.strip()]
audit = {'videos':records, 'n_videos':len(records), 'n_frames':sum(r['decoded_frames'] for r in records), 'angles':dict(Counter(r['angle'] for r in records)), 'gt_fields':sorted(set().union(*(r.keys() for r in gt))), 'gt_valid_counts':dict(Counter(str(r.get('valid', 'missing')) for r in gt)), 'all_passed':all(r['passed'] for r in records), 'training_archive_present':Path('/mnt/storage/pp_train_data.zip').exists()}
(OUT/'dataset_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
cv2.imwrite(str(OUT/'contact_sheet.jpg'), np.concatenate([np.concatenate(tiles[i:i+3],axis=1) for i in range(0,len(tiles),3)],axis=0))
print(json.dumps({k:v for k,v in audit.items() if k!='videos'},ensure_ascii=False,indent=2))

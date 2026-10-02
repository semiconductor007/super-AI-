"""Read-only event-data inventory, original PTS audit and scene review sheets."""
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import av
import cv2
import numpy as np

ROOT = Path('/mnt/storage')
EXP = ROOT/'experiments/20261003_event_pilot'
DATA = ROOT/'datasets/pp_train_data'
OLD = ROOT/'experiments/blurball_training_20260929'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    out = EXP/'analysis'
    assert not (out/'dataset_inventory.json').exists(), 'Refusing to overwrite completed inventory'
    cv2.setNumThreads(2)
    records, label_types, keys, scenes = [], Counter(), set(), []
    paths = sorted((DATA/'annotations').glob('*/*.json'))
    assert len(paths) == 154
    seen_groups = set()
    for index, path in enumerate(paths):
        ann = json.loads(path.read_text())
        keys.update(ann)
        group = path.parent.name
        video = DATA/ann['video_path']
        assert video.is_file()
        counts = Counter(a['label'] for row in ann['frames'] for a in row.get('annotations', []))
        label_types.update(counts)
        pts, first = [], None
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 2
            fps = str(stream.average_rate)
            size = [stream.width, stream.height]
            for frame in container.decode(stream):
                assert frame.pts is not None, str(video)
                pts.append(float(frame.pts * frame.time_base))
                if first is None and group not in seen_groups:
                    first = frame.to_ndarray(format='bgr24')
        assert len(pts) >= 2 and all(b > a for a, b in zip(pts, pts[1:])), str(video)
        intervals = np.diff(pts)
        annotation_ids = [int(row['frame_id']) for row in ann['frames']]
        assert len(annotation_ids) == len(set(annotation_ids))
        assert all(0 <= i < len(pts) for i in annotation_ids)
        meta_path = OLD/'cache/clips'/f"{group}__{ann['video_id']}"/'metadata.json'
        metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else None
        if metadata:
            assert metadata['num_frames'] == len(pts)
            assert [metadata['width'], metadata['height']] == size
        rec = dict(clip_id=f"{group}__{ann['video_id']}", group=group,
                   video_id=ann['video_id'], video_path=str(video.relative_to(ROOT)),
                   annotation_path=str(path.relative_to(ROOT)), video_sha256=digest(video),
                   annotation_sha256=digest(path), width=size[0], height=size[1],
                   fps_rational=fps, decoded_frames=len(pts), annotation_frames=ann['num_frames'],
                   label_width=ann['frame_width'], label_height=ann['frame_height'],
                   label_types=dict(counts), timestamps_seconds=pts,
                   time_delta_min=float(intervals.min()), time_delta_max=float(intervals.max()),
                   variable_timing=bool(intervals.max()-intervals.min() > 1e-5),
                   detector_selection_split='development' if group in ['03','08','11','15','23'] else 'training',
                   source_match_id=None, source_match_status='UNVERIFIED', event_split='UNASSIGNED')
        records.append(rec)
        if first is not None:
            tile = cv2.resize(first, (384,216))
            tile = cv2.copyMakeBorder(tile, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25,25,25))
            cv2.putText(tile, f"group {group} | {fps}fps | {size[0]}x{size[1]}", (6,19), cv2.FONT_HERSHEY_SIMPLEX, .44, (255,255,255), 1, cv2.LINE_AA)
            scenes.append((group,tile))
            seen_groups.add(group)
        if index % 10 == 0:
            print(f'audited {index+1}/{len(paths)} clips', flush=True)
    assert len({r['video_sha256'] for r in records}) == len(records), 'Exact duplicate training clips'
    public = sorted((ROOT/'participant/pingpang/public_data').rglob('*.mp4'))
    public_hashes = {digest(p):str(p.relative_to(ROOT)) for p in public}
    identical = [dict(training=r['video_path'], public=public_hashes[r['video_sha256']])
                 for r in records if r['video_sha256'] in public_hashes]
    for page in range(0, len(scenes), 10):
        canvas=np.full((244*5,384*2,3),240,dtype=np.uint8)
        for j, (_,tile) in enumerate(scenes[page:page+10]):
            y,x=divmod(j,2); canvas[y*244:(y+1)*244,x*384:(x+1)*384]=tile
        p=out/'scene_review'/f'groups_{page//10+1:02d}.jpg';p.parent.mkdir(parents=True,exist_ok=True)
        assert cv2.imwrite(str(p),canvas)
    summary=dict(audited_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                 videos=len(records), decoded_frames=sum(r['decoded_frames'] for r in records),
                 groups=len(seen_groups), annotation_keys=sorted(keys), label_types=dict(label_types),
                 fps_counts=dict(Counter(r['fps_rational'] for r in records)),
                 variable_timing_videos=sum(r['variable_timing'] for r in records),
                 training_public_exact_duplicates=identical, public_videos_hashed=len(public),
                 event_annotations_present=any(k.lower() in ['bounce','racket','contact','landing'] for k in label_types),
                 split_status='NOT FROZEN: numeric folders and scene similarity do not prove source-match independence',
                 prior_detector_holdout_groups=['03','08','11','15','23'],
                 source_archive_sha256=json.loads((OLD/'dataset_receipt.json').read_text())['zip_sha256'])
    dump(out/'dataset_inventory.json',dict(summary=summary, clips=records))
    dump(out/'data_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

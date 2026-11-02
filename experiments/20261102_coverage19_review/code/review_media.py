"""Prediction/label-blind native-video review sheets. No model or FPS resampling."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FOUND = HERE.parent / '20261102_research_foundation'
sys.path.insert(0, str(HERE.parent / '20261102_close_contact_release/code'))
from visual_extract_close_pairs import av, np, png, caption


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write_sheet(items, vid, folder, page, pts, mode, crop):
    cols, rows, scale, bar = (6, 6, 4, 26) if mode == 'overview' else (2, 3, 1, 26)
    views = []
    for fid, rgb in items:
        if crop is not None:
            x0, y0, x1, y1 = crop
            rgb = rgb[y0:y1, x0:x1]
        rgb = rgb[::scale, ::scale]
        views.append((fid, rgb))
    cw = max(320, max(v.shape[1] for _, v in views))
    ch = max(v.shape[0] for _, v in views) + bar
    canvas = np.zeros((math.ceil(len(views) / cols) * ch, cols * cw, 3), dtype=np.uint8)
    for i, (fid, rgb) in enumerate(views):
        x, y = (i % cols) * cw, (i // cols) * ch
        caption(canvas, f'{vid} F={fid}', x + 4, y + 4)
        canvas[y+bar:y+bar+rgb.shape[0], x:x+rgb.shape[1]] = rgb
    path = folder / f'{mode}_{page:03d}.png'
    png(path, canvas)
    return {'path': path.relative_to(HERE).as_posix(), 'sha256': sha(path),
            'frames': [fid for fid, _ in items], 'source_pts': [pts[fid] for fid, _ in items]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='+', required=True)
    ap.add_argument('--mode', choices=['overview', 'detail'], default='overview')
    ap.add_argument('--start', type=int)
    ap.add_argument('--end', type=int)
    ap.add_argument('--crop', type=int, nargs=4)
    ap.add_argument('--run-name', default='media_v001')
    a = ap.parse_args()
    queue_path = FOUND / 'data/asset_next_coverage_audit_v001.json'
    queue = {r['video_id']: r for r in load(queue_path)['selected']}
    allowed = set(load(FOUND / 'data/development_videos.json')['video_ids'])
    denied = set(load(FOUND / 'data/protected_videos.json')['video_ids'])
    assert set(a.ids) <= set(queue) <= allowed and not set(a.ids) & denied
    index_path = FOUND / 'cache/native121/native_index.json'
    assert sha(index_path) == '68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81'
    index = {r['clip_id']: r for r in load(index_path)['clips']}
    for vid in a.ids:
        c = index[vid]
        media = FOUND / 'cache/native121' / c['path']
        assert sha(media) == c['media_sha256'] == queue[vid]['source_sha256']
        folder = HERE / 'runs' / a.run_name / vid
        folder.mkdir(parents=True, exist_ok=False)
        if a.crop:
            x0,y0,x1,y1 = a.crop
            assert 0 <= x0 < x1 <= c['width'] and 0 <= y0 < y1 <= c['height']
        low = 0 if a.start is None else a.start
        high = c['frame_count'] - 1 if a.end is None else a.end
        assert 0 <= low <= high < c['frame_count']
        pts, batch, sheets = [], [], []
        page_size = 36 if a.mode == 'overview' else 6
        with av.open(str(media)) as container:
            for fid, frame in enumerate(container.decode(video=0)):
                assert (frame.width, frame.height) == (c['width'], c['height'])
                assert frame.pts is not None and frame.time_base is not None
                timestamp = float(frame.pts * frame.time_base)
                assert timestamp == c['pts_seconds'][fid]
                pts.append(timestamp)
                if low <= fid <= high:
                    batch.append((fid, frame.to_ndarray(format='rgb24')))
                    if len(batch) == page_size:
                        sheets.append(write_sheet(batch, vid, folder, len(sheets)+1, pts, a.mode, a.crop))
                        batch = []
            if batch:
                sheets.append(write_sheet(batch, vid, folder, len(sheets)+1, pts, a.mode, a.crop))
        assert pts == c['pts_seconds'] and len(pts) == queue[vid]['native_frames']
        receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'video_id': vid,
            'frame_count': len(pts), 'media_sha256': c['media_sha256'], 'source_pts_exact': True,
            'mode': a.mode, 'crop': a.crop, 'shown_frame_interval': [low, high], 'sheets': sheets,
            'queue_sha256': sha(queue_path), 'code_sha256': sha(Path(__file__)),
            'prediction_or_label_inputs': [], 'argv': sys.argv}
        (folder / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'video_id': vid, 'sheets': len(sheets), 'shown_frames': high-low+1}), flush=True)


if __name__ == '__main__':
    main()

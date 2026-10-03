"""Render local visual inspection sheets; never infer event truth automatically."""
import json
import hashlib
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / '团队标注_20261003/A_标注包'
DATA = json.loads((PACK / 'data.js').read_text(encoding='utf-8').split(' = ', 1)[1].strip().rstrip(';'))


def read_clip(clip_id):
    return next(c for c in DATA['clips'][6:] if c['clip_id'] == clip_id)


def sheet(clip, indices, output, crop=None, cols=6, mark=True):
    width, height = 400, 240
    canvas = Image.new('RGB', (cols * width, ((len(indices) + cols - 1) // cols) * (height + 24)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, fid in enumerate(indices):
        f = clip['frames'][fid]
        src = Image.open(PACK / f['image']).convert('RGB')
        sx, sy = src.width / clip['width'], src.height / clip['height']
        if mark and f.get('ball_center'):
            x, y = f['ball_center']; d = ImageDraw.Draw(src)
            # Ring assists locating supplied ball annotation, not an event label.
            d.ellipse((x * sx - 9, y * sy - 9, x * sx + 9, y * sy + 9), outline='#ff4050', width=2)
        box = tuple(int(v) for v in crop) if crop else (0, 0, src.width, src.height)
        src = src.crop(box)
        src.thumbnail((width, height))
        x, y = (i % cols) * width, (i // cols) * (height + 24)
        canvas.paste(src, (x, y))
        draw.text((x + 4, y + height + 2), f"{fid}  {f['timestamp']:.3f}s", fill='black')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=94)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('out', type=Path)
    parser.add_argument('--clip'); parser.add_argument('--crop', nargs=4, type=int)
    parser.add_argument('--frames', nargs='*', type=int)
    args = parser.parse_args()
    if not args.clip:
        clips = DATA['clips'][6:]
        canvas = Image.new('RGB', (5 * 512, 5 * 312), 'white'); draw = ImageDraw.Draw(canvas)
        for i, c in enumerate(clips):
            im = Image.open(PACK / c['frames'][0]['image']).convert('RGB'); im.thumbnail((512, 288))
            x, y = i % 5 * 512, i // 5 * 312; canvas.paste(im, (x, y))
            draw.text((x + 3, y + 289), f"{c['clip_id']} ({len(c['frames'])} frames)", fill='black')
        args.out.mkdir(parents=True, exist_ok=True); canvas.save(args.out/'overview.jpg', quality=94)
        print(json.dumps([{'clip_id': c['clip_id'], 'frames': len(c['frames'])} for c in clips]))
        return
    c = read_clip(args.clip)
    if args.frames:
        sheet(c, args.frames, args.out / f"{args.clip}_detail.jpg", args.crop, cols=4)
    else:
        for start in range(0, len(c['frames']), 48):
            sheet(c, list(range(start, min(start + 48, len(c['frames'])))), args.out / f"{args.clip}_{start:03d}.jpg", args.crop)
        # Print coordinate changes only as a navigation aid for visual inspection.
        frames = c['frames']; xy = np.array([f['ball_center'] if f.get('ball_center') else [np.nan, np.nan] for f in frames])
        valid = np.isfinite(xy).all(axis=1); candidates = []
        for i in range(1, len(frames)-1):
            if valid[i-1:i+2].all():
                v1, v2 = xy[i] - xy[i-1], xy[i+1] - xy[i]
                if v1[0]*v2[0] < 0 or v1[1]*v2[1] < 0:
                    candidates.append([i, round(float(xy[i,0]),1), round(float(xy[i,1]),1)])
        gaps=[]; start=None
        for i in range(len(frames)+1):
            if i<len(frames) and not valid[i] and start is None: start=i
            if (i==len(frames) or valid[i]) and start is not None: gaps.append([start,i-1]); start=None
        print(json.dumps({'clip_id': args.clip, 'navigation_turns_not_labels': candidates, 'missing_ball_boxes_not_proof_occlusion': gaps}))


if __name__ == '__main__': main()

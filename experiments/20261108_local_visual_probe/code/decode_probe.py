"""Extract only sealed pilot RGB frames; no models or GT read by this process."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import zlib

if sys.version_info[:2] == (3, 13):
    sys.path.append('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/event-pilot-deps')
import av

def png(path, rgb):
    """Lossless RGB PNG using standard-library compression, no rescale."""
    height, width, channels = rgb.shape
    assert channels == 3
    def chunk(kind, payload):
        return struct.pack('>I', len(payload))+kind+payload+struct.pack('>I', zlib.crc32(kind+payload)&0xffffffff)
    rows = b''.join(b'\x00'+rgb[y].tobytes() for y in range(height))
    content = b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))
    content += chunk(b'IDAT',zlib.compress(rows,2))+chunk(b'IEND',b'')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(content)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    plan_path = args.run/'secret/render_plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for row in plan:
        groups[row['clip_id']].append(row)
    receipt = dict(schema='pilot_rgb_decode.v1', plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        python=sys.version, av=av.__version__, source='sequential original-file CPU decode, rgb24; not official GPU RGB',
        model_forwards=0, training=0, ssh=0, protected33_used=False, videos=[], frames=[])
    for vid, samples in sorted(groups.items()):
        media = Path(samples[0]['media']['path'])
        actual_sha = hashlib.sha256(media.read_bytes()).hexdigest()
        assert actual_sha == samples[0]['media']['sha256']
        wanted = defaultdict(list)
        for sample in samples:
            for index, (fid, pts, relative) in enumerate(zip(sample['frame_ids'],sample['pts_seconds'],sample['relative_seconds'])):
                wanted[fid].append((sample, index, pts, relative))
        before = time.perf_counter()
        count = 0
        with av.open(str(media)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'FRAME'
            stream.codec_context.thread_count = 4
            for fid, frame in enumerate(container.decode(stream)):
                count += 1
                if fid in wanted:
                    pts = float(frame.pts*frame.time_base)
                    rgb = frame.to_ndarray(format='rgb24')
                    pixel_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
                    for sample, index, expected, relative in wanted[fid]:
                        assert abs(pts-expected) < 1e-8, (vid,fid,pts,expected)
                        assert rgb.shape[:2] == (sample['height'],sample['width'])
                        target = args.run/'rgb'/sample['review_id']/'frames'/f'{index+1:02d}_{relative:+.3f}s.png'
                        png(target,rgb)
                        receipt['frames'].append(dict(review_id=sample['review_id'],frame_id=fid,
                            actual_pts=frame.pts,time_base=str(frame.time_base),pts_seconds=pts,
                            relative_seconds=relative,path=str(target.relative_to(args.run)),
                            rgb24_sha256=pixel_sha,png_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
                if fid >= max(wanted):
                    break
        assert count > max(wanted)
        receipt['videos'].append(dict(clip_id=vid,media_sha256=actual_sha,decoded_frames=count,
            extracted_frames=len(wanted),wall_seconds=time.perf_counter()-before))
    receipt.update(wall_seconds=time.perf_counter()-started,decoded_frames=sum(v['decoded_frames'] for v in receipt['videos']),
        extracted_frames=len(receipt['frames']),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (args.run/'secret/decode_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(json.dumps({k:receipt[k] for k in ['wall_seconds','decoded_frames','extracted_frames','model_forwards']}))

if __name__ == '__main__':
    main()

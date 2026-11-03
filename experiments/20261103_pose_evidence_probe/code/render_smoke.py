"""Render the ten preselected smoke frames; no labels, selection or inference.

Each PNG contains an unchanged native-pixel RGB panel and a matching overlay.
All model-returned persons, all 17 joints, COCO skeleton links, both wrists and
the original ball observation are drawn without any additional score/v filter.
Only the frozen smoke payloads are parsed from the completed probe output.
"""
from __future__ import annotations

import argparse
import colorsys
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback

import pose_probe as probe


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
MANIFEST_SHA256 = '68caa3269537b5f8e12cdd69fc4b254735b5538054e0b7ef53a142f1997145d4'
PROBE_SHA256 = '3d3a2d029ae10e17ab0966eab1500211a6205b4ddc6a680c859e0aa3797451f7'
CID_PATTERN = re.compile(rb'"candidate_id"\s*:\s*"([^"\\]+)"')
VID_PATTERN = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')
SKELETON = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
            (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
            (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6))


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fixed_smoke_outputs(run_dir, manifest, candidates):
    status_path, output_path = run_dir / 'run_status.json', run_dir / 'pose_outputs.jsonl'
    status = load(status_path)
    probe.require(status.get('state') == 'completed' and status.get('passed') is True, 'Completed probe required')
    probe.require(status.get('manifest_sha256') == MANIFEST_SHA256, 'Probe manifest differs')
    probe.require(status.get('code_sha256') == PROBE_SHA256, 'Probe source differs')
    probe.require(status.get('weights_sha256') == probe.FROZEN_WEIGHT_SHA256, 'Probe weight differs')
    probe.require(status.get('candidate_count') == status.get('claimed_model_calls') == status.get('completed_model_calls') == 921,
                  'Probe must complete exactly 921 unique model calls')
    output_sha = probe.checked_file(output_path, status['output_sha256'])
    smoke_ids, selected, seen = set(manifest['smoke_candidate_ids']), {}, set()
    with output_path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            identities, video_ids = CID_PATTERN.findall(line), VID_PATTERN.findall(line)
            probe.require(len(identities) == len(video_ids) == 1, f'Ambiguous output identity at line {number}')
            cid = identities[0].decode('ascii')
            probe.require(cid in candidates and cid not in seen, 'Unplanned/protected/duplicate output refused before payload parse')
            probe.require(video_ids[0].decode('ascii') == candidates[cid]['video_id'], 'Output video identity mismatch')
            seen.add(cid)
            if cid not in smoke_ids:
                continue
            row, source = json.loads(line), candidates[cid]
            probe.require(row.get('phase') == 'smoke', 'Frozen smoke center is not in smoke phase')
            for key in ('candidate_id', 'video_id', 'camera_family', 'native_frame_id', 'width', 'height', 'rgb_sha256', 'ball'):
                probe.require(row[key] == source[key], f'Smoke output/source mismatch: {key}')
            probe.require(probe.finite(row.get('pts_seconds')) and abs(row['pts_seconds'] - source['pts_seconds']) <= probe.PTS_EPSILON_SECONDS,
                          'Smoke output native PTS differs')
            count = probe.validate_pose_output(row['raw'], row['tensor_shapes'])
            probe.require(row['person_count'] == count, 'Smoke person count differs')
            selected[cid] = row
    probe.require(seen == set(candidates) and set(selected) == smoke_ids, 'Missing full output identities or smoke payloads')
    return selected, dict(pose_outputs_sha256=output_sha, run_status_sha256=probe.sha256(status_path),
                          output_identities_checked=len(seen), pose_payloads_parsed=len(selected))


def native_rgb(av, media, video, candidate):
    """Full sequential decode; hash the original RGB24 bytes before drawing."""
    probe.checked_file(media, video['media_sha256'])
    rgb, pts_value, raw_pts, time_base = None, None, None, None
    count, previous = 0, None
    with av.open(str(media)) as container:
        probe.require(len(container.streams.video) == 1, 'Expected one video stream')
        for frame_id, frame in enumerate(container.decode(video=0)):
            probe.require(frame_id < video['frame_count'] and frame.pts is not None and frame.time_base is not None,
                          'Missing native frame identity/PTS')
            timestamp = float(frame.pts * frame.time_base)
            probe.require(probe.finite(timestamp) and (previous is None or timestamp > previous), 'Invalid/nonincreasing native PTS')
            probe.require(abs(timestamp - video['pts_seconds'][frame_id]) <= probe.PTS_EPSILON_SECONDS, 'Native decode PTS differs')
            probe.require(frame.width == video['width'] and frame.height == video['height'], 'Native dimensions differ')
            previous, count = timestamp, frame_id + 1
            if frame_id == candidate['native_frame_id']:
                pixels = frame.to_ndarray(format='rgb24')
                rgb = pixels.tobytes(order='C')
                probe.require(len(rgb) == video['width'] * video['height'] * 3, 'RGB24 byte count differs')
                probe.require(hashlib.sha256(rgb).hexdigest() == candidate['rgb_sha256'], 'Native RGB hash differs')
                pts_value, raw_pts, time_base = timestamp, int(frame.pts), str(frame.time_base)
    probe.require(count == video['frame_count'] and rgb is not None, 'Native frame count/candidate image incomplete')
    return rgb, dict(native_frame_id=candidate['native_frame_id'], pts_seconds=pts_value,
                     decoder_pts_integer=raw_pts, decoder_time_base=time_base,
                     rgb_sha256=hashlib.sha256(rgb).hexdigest(), media_sha256=video['media_sha256'],
                     decoded_frames=count, full_pts_verified=True, source_media=str(media))


def person_color(index):
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb((index * .61803398875) % 1., .80, 1.))


def choose_font(ImageFont, requested, size):
    options = ([requested] if requested else []) + [Path('C:/Windows/Fonts/arial.ttf'),
               Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
    for path in options:
        if Path(path).is_file():
            return ImageFont.truetype(str(path), size=size), str(Path(path).resolve())
    return ImageFont.load_default(size=size), 'Pillow default'


def label(draw, position, text, font, color, background=True):
    box = draw.textbbox(position, text, font=font)
    if background:
        draw.rectangle((box[0]-2, box[1]-1, box[2]+2, box[3]+1), fill=(8, 12, 18))
    draw.text(position, text, font=font, fill=color, stroke_width=1, stroke_fill=(0, 0, 0))


def render_pair(Image, ImageDraw, ImageFont, rgb, row, order, font_path=None):
    width, height = row['width'], row['height']
    native = Image.frombytes('RGB', (width, height), rgb)
    overlay = native.copy()
    draw = ImageDraw.Draw(overlay)
    font_size = max(13, min(24, round(width / 70)))
    font, chosen_font = choose_font(ImageFont, font_path, font_size)
    small, _ = choose_font(ImageFont, font_path, max(10, font_size-3))
    line_width, radius = max(1, round(width/650)), max(2, round(width/450))
    outside_points, outside_wrists = 0, 0
    raw = row['raw']
    for person in range(row['person_count']):
        color, pid = person_color(person), f'P{person:03d}'
        box, points = raw['boxes'][person], raw['keypoints'][person]
        draw.rectangle(tuple(box), outline=color, width=line_width+1)
        for first, second in SKELETON:
            draw.line((points[first][0], points[first][1], points[second][0], points[second][1]), fill=color, width=line_width)
        for joint, (x, y, unused_v) in enumerate(points):
            outside = not (0 <= x < width and 0 <= y < height)
            outside_points += int(outside)
            if joint in (9, 10):
                outside_wrists += int(outside)
            # Preserve coordinates, including off-image points; no clamp or mask.
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline=(0, 0, 0), width=1)
            draw.text((x+radius+1, y-radius), str(joint), fill=color, font=small, stroke_width=1, stroke_fill=(0, 0, 0))
        for wrist, suffix in ((9, 'LW9'), (10, 'RW10')):
            x, y = points[wrist][:2]
            marker = radius+4
            draw.ellipse((x-marker, y-marker, x+marker, y+marker), outline=(255, 255, 255), width=2)
            draw.line((x-marker, y, x+marker, y), fill=color, width=2)
            draw.line((x, y-marker, x, y+marker), fill=color, width=2)
            label(draw, (x+marker+2, y+4+(person % 3)*(font_size+2)), f'{pid} {suffix}', small, color)
        # Only text placement is bounded, not the physical box or joint points.
        text_x = max(2, min(width-70, box[0]+2))
        text_y = max(1, min(height-font_size-2, box[1]+2))
        label(draw, (text_x, text_y), pid, font, color)
    ball_x, ball_y = row['ball']['x'], row['ball']['y']
    marker = radius+5
    draw.ellipse((ball_x-marker, ball_y-marker, ball_x+marker, ball_y+marker), outline=(255, 0, 255), width=3)
    draw.line((ball_x-marker-4, ball_y, ball_x+marker+4, ball_y), fill=(255, 255, 255), width=2)
    draw.line((ball_x, ball_y-marker-4, ball_x, ball_y+marker+4), fill=(255, 255, 255), width=2)
    label(draw, (ball_x+marker+4, ball_y-marker-2), 'BALL', font, (255, 100, 255))
    panel_gap, margin, header = 12, 16, font_size*5+22
    total_width = 2*width+panel_gap+2*margin
    columns = max(1, min(4, total_width//420))
    rows = max(1, math.ceil(row['person_count']/columns))
    footer = (rows+3)*(font_size+9)+margin
    canvas = Image.new('RGB', (total_width, height+header+footer), (20, 25, 33))
    surface = ImageDraw.Draw(canvas)
    title = f'{order+1:02d}/10  {row["candidate_id"]}  PTS {row["pts_seconds"]:.9f}s  {width}x{height}  persons={row["person_count"]}'
    surface.text((margin, 8), title, fill='white', font=font)
    surface.text((margin, font_size+18), f'{row["camera_family"]} | Fixed smoke selection | Native pixels, no resize', fill=(200, 210, 224), font=font)
    surface.text((margin, 2*font_size+28), 'All returned persons / all 17 joints; no extra score or v filter. LW9 / RW10 are COCO wrists.', fill=(215, 220, 230), font=small)
    surface.text((margin, header-font_size-8), 'ORIGINAL RGB24', fill=(255, 255, 255), font=font)
    surface.text((margin+width+panel_gap, header-font_size-8), 'ALL-PERSON OVERLAY', fill=(255, 255, 255), font=font)
    canvas.paste(native, (margin, header))
    canvas.paste(overlay, (margin+width+panel_gap, header))
    footer_y = header+height+10
    surface.text((margin, footer_y), 'Legend: original output index / raw person score / raw left and right wrist scores (not probabilities)', fill='white', font=small)
    for person in range(row['person_count']):
        column, line = person % columns, person // columns
        text = f'P{person:03d}  s={raw["scores"][person]:.4g}  L9={raw["keypoints_scores"][person][9]:.4g}  R10={raw["keypoints_scores"][person][10]:.4g}'
        surface.text((margin+column*(total_width-2*margin)//columns, footer_y+(line+1)*(font_size+9)), text,
                     fill=person_color(person), font=font)
    surface.text((margin, header+height+footer-font_size-12),
                 f'Outside-image joint points: {outside_points}; wrists: {outside_wrists}. Overlap remains visible; no persons removed. Not GT.',
                 fill=(210, 215, 225), font=small)
    return canvas, dict(person_count=row['person_count'], persons_drawn=row['person_count'],
                        joints_drawn=row['person_count']*17, skeleton_links_drawn=row['person_count']*len(SKELETON),
                        wrists_marked=row['person_count']*2, outside_image_joints=outside_points,
                        outside_image_wrists=outside_wrists, score_filter_applied=False, keypoint_v_filter_applied=False,
                        coordinate_rescaling_applied=False, panel_size=[width, height], font=chosen_font)


def render(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    receipt = dict(schema='fixed_smoke_pose_visualization.v1', status='running',
                   created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                   model_calls=0, labels_read=False, thresholds_selected=False, artifacts=[])
    try:
        probe.require(probe.sha256(Path(probe.__file__)) == PROBE_SHA256, 'Local probe helper differs from frozen source')
        probe.checked_file(args.manifest, MANIFEST_SHA256)
        manifest = load(args.manifest)
        videos, candidates = probe.validate_manifest(manifest)
        selected, source_receipt = fixed_smoke_outputs(args.run_dir.resolve(), manifest, candidates)
        if args.av_root:
            probe.require(args.av_root.is_dir(), 'Existing dependency directory missing; no installation attempted')
            sys.path.insert(0, str(args.av_root.resolve()))
        import av
        import PIL
        from PIL import Image, ImageDraw, ImageFont
        receipt.update(source_receipt, manifest_sha256=MANIFEST_SHA256, probe_sha256=PROBE_SHA256,
                       code_sha256=probe.sha256(__file__), fixed_smoke_candidate_ids=manifest['smoke_candidate_ids'],
                       environment=dict(python=sys.version, av=av.__version__, pillow=PIL.__version__,
                                        av_library_versions=av.library_versions))
        thumbnails = []
        for order, cid in enumerate(manifest['smoke_candidate_ids']):
            candidate, row = candidates[cid], selected[cid]
            video = videos[candidate['video_id']]
            media = probe.native_media_path(args.native_root, candidate['video_id'])
            rgb, identity = native_rgb(av, media, video, candidate)
            canvas, drawing = render_pair(Image, ImageDraw, ImageFont, rgb, row, order, args.font)
            filename = f'{order+1:02d}_{candidate["video_id"]}_f{candidate["native_frame_id"]}.png'
            target = output / filename
            canvas.save(target, format='PNG', compress_level=6)
            thumb = canvas.copy()
            thumb.thumbnail((900, 620), Image.Resampling.LANCZOS)
            thumbnails.append(thumb)
            receipt['artifacts'].append(dict(candidate_id=cid, png=filename, png_sha256=probe.sha256(target),
                                              image_size=list(canvas.size), source_identity=identity, drawing=drawing))
            probe.dump_json(output / 'receipt.json', receipt)
            print(f'Rendered fixed smoke {order+1}/10: {cid}', flush=True)
        overview = Image.new('RGB', (1800, 620*5), (20, 25, 33))
        for index, thumb in enumerate(thumbnails):
            overview.paste(thumb, ((index % 2)*900, (index//2)*620))
        overview.save(output / 'overview.png', format='PNG', compress_level=6)
        receipt.update(status='completed', overview=dict(png='overview.png', png_sha256=probe.sha256(output/'overview.png'),
                       purpose='Reduced contact sheet only; use full native-pixel individual PNGs for review'),
                       elapsed_seconds=time.perf_counter()-started,
                       limits='Diagnostic drawing only. No GT/quality verdict is produced. Raw model v is not interpreted as visibility. All persons remain in original output order; overlapping marks can obscure one another.')
        probe.checked_file(args.manifest, MANIFEST_SHA256)
        probe.checked_file(args.run_dir/'pose_outputs.jsonl', source_receipt['pose_outputs_sha256'])
    except BaseException as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error), elapsed_seconds=time.perf_counter()-started)
        probe.dump_json(output / 'receipt.json', receipt)
        raise
    probe.dump_json(output / 'receipt.json', receipt)
    print(json.dumps(dict(status=receipt['status'], rendered=len(receipt['artifacts']), output=str(output)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=EXP/'data/inputs_v001.json')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, default=ROOT/'experiments/20261102_research_foundation/cache/native121')
    parser.add_argument('--av-root', type=Path)
    parser.add_argument('--font', type=Path)
    parser.add_argument('--output', type=Path, default=EXP/'runs/smoke_render_v001')
    try:
        render(parser.parse_args())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)

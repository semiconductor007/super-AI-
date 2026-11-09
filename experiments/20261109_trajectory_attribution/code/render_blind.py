"""Render anonymized, time-ordered RGB evidence from the frozen crop plan."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError


FONT = 'C:/Windows/Fonts/arial.ttf'
TITLE_FONT = ImageFont.truetype(FONT, 25)
LABEL_FONT = ImageFont.truetype(FONT, 18)
INK = '#152732'
PAPER = '#edf2f5'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def frame_paths(run, sample):
    raw = run / 'rgb' / sample['review_id'] / 'frames'
    return [raw / f'{index:02d}_{relative:+.3f}s.png'
            for index, relative in enumerate(sample['relative_seconds'], 1)]


def load_panels(sample, paths):
    width, height = sample['width'], sample['height']
    if len(paths) != len(sample['frame_ids']) or len(paths) != len(sample['roi']):
        raise ValueError(f'Unequal panel lists for {sample["review_id"]}')
    if not all(a < b for a, b in zip(sample['relative_seconds'], sample['relative_seconds'][1:])):
        raise ValueError(f'Invalid time order for {sample["review_id"]}')
    panels = []
    for index, (path, frame_id, relative, roi) in enumerate(zip(
            paths, sample['frame_ids'], sample['relative_seconds'], sample['roi']), 1):
        left, top, right, bottom = roi['xyxy']
        if roi['frame_id'] != frame_id or not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f'Invalid crop for {sample["review_id"]} panel {index}')
        with Image.open(path) as raw:
            if raw.mode != 'RGB' or raw.size != (width, height):
                raise ValueError(f'Unexpected raw image mode or size in {path.name}')
            local = raw.crop((left, top, right, bottom))
            scene = raw.copy()
            scene.thumbnail((352, 205), Image.Resampling.LANCZOS)
        panels.append((index, relative, scene, local))
    return panels


def sheet(path, review_id, panels, view, cols):
    image_index = 2 if view == 'FULL SCENE' else 3
    cell_width = max(panel[image_index].width for panel in panels)
    cell_height = max(panel[image_index].height for panel in panels)
    cols = min(cols, len(panels))
    rows = (len(panels) + cols - 1) // cols
    gap, head, label = 8, 78, 29
    canvas = Image.new('RGB', (gap + cols * (cell_width + gap),
                              head + rows * (label + cell_height + gap)), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 9), f'{review_id}   |   {view}   |   PANELS {panels[0][0]:02d}-{panels[-1][0]:02d}',
              font=TITLE_FONT, fill=INK)
    detail = 'Read left to right, then down. Time in seconds relative to the review reference.'
    if image_index == 3:
        detail = 'Native pixels. Crop can move between panels. Time is relative to the review reference.'
    draw.text((gap, 44), detail, font=LABEL_FONT, fill=INK)
    for cell, panel in enumerate(panels):
        row, col = divmod(cell, cols)
        left = gap + col * (cell_width + gap)
        top = head + row * (label + cell_height + gap)
        index, relative = panel[:2]
        frame = panel[image_index]
        draw.rectangle((left, top, left + cell_width - 1, top + label + cell_height - 1), fill='white')
        draw.text((left + 7, top + 4), f'P{index:02d}   {relative:+.3f} s', font=LABEL_FONT, fill=INK)
        canvas.paste(frame, (left + (cell_width - frame.width) // 2, top + label + (cell_height - frame.height) // 2))
    canvas.save(path, compress_level=1)


def write_case(run, sample, paths, panels):
    review_id = sample['review_id']
    target = run / 'blind' / review_id
    target.mkdir(exist_ok=True)
    sheet(target / 'scene.png', review_id, panels, 'FULL SCENE', 5)
    index = []
    for start in range(0, len(panels), 12):
        local_name = f'local_{start // 12 + 1:02d}.png'
        page = panels[start:start + 12]
        sheet(target / local_name, review_id, page, 'LOCAL RGB', 3)
        for number, relative, _, _ in page:
            index.append({'panel': f'P{number:02d}', 'relative_seconds': relative,
                          'full_scene': 'scene.png', 'local_sheet': local_name,
                          'native_rgb_png': f'../../{paths[number - 1].relative_to(run).as_posix()}'})
    pending_index = target / 'panels.tmp'
    pending_index.write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    pending_index.replace(target / 'panels.json')


def verify_decoding(run, plan_path, samples, paths_by_id):
    receipt = read_json(run / 'secret' / 'decode_receipt.json')
    if receipt['plan_sha256'] != hashlib.sha256(plan_path.read_bytes()).hexdigest():
        raise ValueError('Decode receipt references a different render plan')
    rows_by_id = defaultdict(list)
    for row in receipt['frames']:
        rows_by_id[row['review_id']].append(row)
    if rows_by_id.keys() != samples.keys():
        raise ValueError('Decode receipt case set differs from render plan')
    total = 0
    for review_id, sample in samples.items():
        rows = sorted(rows_by_id[review_id], key=lambda row: row['frame_id'])
        if [row['frame_id'] for row in rows] != sample['frame_ids']:
            raise ValueError(f'Decode receipt frame sequence differs for {review_id}')
        for path, row in zip(paths_by_id[review_id], rows):
            if path != run / row['path'] or hashlib.sha256(path.read_bytes()).hexdigest() != row['png_sha256']:
                raise ValueError(f'Decode receipt PNG identity mismatch for {review_id}/{path.name}')
            total += 1
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--wait-seconds', type=float, default=120)
    args = parser.parse_args()
    run = args.run.resolve()
    started = time.perf_counter()
    plan_path = run / 'secret' / 'render_plan.json'
    plan = read_json(plan_path)
    samples = {sample['review_id']: sample for sample in plan}
    groups = [read_json(run / 'blind' / f'group{number}.json') for number in range(1, 4)]
    order = [review_id for group in groups for review_id in group]
    if len(set(order)) != len(order) or len(plan) != len(samples) or set(order) != samples.keys():
        raise ValueError('Blind group IDs must partition the frozen render plan')
    paths = {review_id: frame_paths(run, samples[review_id]) for review_id in order}
    done = {review_id for review_id in order if (run / 'blind' / review_id / 'panels.json').exists()}
    announced = set()
    while len(done) < len(order):
        for review_id in order:
            if review_id in done or not all(path.exists() for path in paths[review_id]):
                continue
            try:
                panels = load_panels(samples[review_id], paths[review_id])
            except (OSError, UnidentifiedImageError):
                if (run / 'secret' / 'decode_receipt.json').exists():
                    raise
                continue
            write_case(run, samples[review_id], paths[review_id], panels)
            done.add(review_id)
            print(f'Ready {review_id}: {len(panels)} panels ({len(done)}/{len(order)} cases)', flush=True)
        for group_number, group in enumerate(groups, 1):
            if group_number not in announced and done.issuperset(group):
                announced.add(group_number)
                print(f'Group {group_number} ready', flush=True)
        if len(done) < len(order):
            if time.perf_counter() - started >= args.wait_seconds:
                raise TimeoutError(f'Raw frames not ready for {len(order) - len(done)} cases')
            time.sleep(3)
    receipt_path = run / 'secret' / 'decode_receipt.json'
    while not receipt_path.exists() and time.perf_counter() - started < args.wait_seconds:
        time.sleep(3)
    total = verify_decoding(run, plan_path, samples, paths)
    print(f'Verified {total} native PNGs against the decode receipt in {time.perf_counter() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Replay saved height candidates without inference, videos, or third-party packages."""
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    path = ROOT / 'source/height/run_height.py'
    spec = importlib.util.spec_from_file_location('saved_height_selector', path)
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    data = read(ROOT / 'records/height_candidates.json')
    predictions = {arm: [] for arm in selector.ARMS}
    candidate_count = 0
    for item in data['videos']:
        video = item['data']
        candidate_count += len(video['candidates'])
        for arm, weight in selector.ARMS.items():
            actual = selector.select(video['candidates'], weight)
            if actual != video['arms'][arm]:
                raise RuntimeError(f"Candidate decisions differ: {video['video_id']} / {arm}")
            predictions[arm].extend({'video_id': video['video_id'], **e} for e in actual['events'])
    for arm, actual in predictions.items():
        path = ROOT / 'reproduce/height/predictions' / (arm + '.jsonl')
        expected = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if actual != expected:
            raise RuntimeError(f'Prediction stream differs: {arm}')
    print(f"PASS: {len(data['videos'])} videos, {candidate_count} saved candidates, "
          f"{candidate_count * len(selector.ARMS)} decisions; four prediction streams identical.")
    print('Scope: cached candidate selection only; no original-window, registration, detector, or z inference rerun.')

if __name__ == '__main__':
    main()

"""Compare the release runtime to the already sealed one-clip development replay."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np


EXP = Path(__file__).resolve().parents[1]
EXPERIMENTS = EXP.parent
SHORTLIST = EXPERIMENTS / '20261109_contact_visual_shortlist'
BASE = (EXPERIMENTS / '20261108_final_pair_confirmation33/runs/packet_v001/bundle/versions'
        / 'CHANNEL_TABLE/participant/pingpang')
NATIVE = EXPERIMENTS / '20261102_research_foundation/cache/native121/native_index.json'
VID = '06_004'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def identity(rows):
    return [tuple(row[key] for key in ('candidate_id', 'frame_id', 'pts_seconds', 'x', 'y')) for row in rows]


def main():
    decode_python, deps = sys.argv[1:]
    sys.path.insert(0, str(BASE))
    sys.path.insert(0, str(SHORTLIST / 'code'))
    import participant
    participant.__path__.append(str(EXP / 'versions/v001/participant/pingpang/participant'))
    import torch
    from capture_local import DECODE
    from participant.channel_adaptation_v001.runtime import Runtime as Base
    from participant.channel_adaptation_v001.selector import replace_observations
    from participant.channel_visual_shortlist_v001.runtime import Runtime
    from participant.masked_gap_v001.runtime import Runtime as Gap

    torch.set_num_threads(2)
    capture = read(SHORTLIST / f'runs/capture_local_dev_probe_v002/captures/{VID}.json')
    video, original = capture['video'], capture['observations']
    augmented, _ = replace_observations(video, original, capture['channels'])
    weights = BASE / 'participant/weights'
    assets = [weights / f'channel_adaptation_v001/{head}/{name}' for head in ('dense', 'window')
              for name in ('model.pt', 'normalization.json')]
    frames = []
    runtime = Runtime(Base(*assets), frames, SHORTLIST / 'runs/deploy_fit_v001/deployment/model.pt')
    gap = Gap(weights / 'masked_gap_v001/model.json')
    expected = SHORTLIST / 'runs/decision_dev_probe_v001'
    probe = read(expected / 'prediction_seal.json')
    for arm in ('A', 'B'):
        if arm == 'B':
            cmd = [decode_python, '-B', '-c', DECODE, str(NATIVE), VID, deps]
            width, height = video['width'], video['height']
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
                for _ in video['pts_seconds']:
                    pixels = decoder.stdout.read(width * height * 3)
                    frames.append(np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3))
                if decoder.stdout.read(1) or decoder.wait():
                    raise ValueError('Native development decode did not finish cleanly')
        result = runtime.predict(video, original, augmented, capture['candidates'])
        visual = result['input_receipt']['visual_shortlist']
        events = gap.apply(video, original, result['events'])['events']
        previous = [json.loads(line) for line in (expected / f'{arm}_predictions.jsonl').read_text().splitlines()]
        if identity(events) != identity(previous) or frames or visual['shortlisted'] != (0 if arm == 'A' else probe['shortlist']):
            raise ValueError(f'{arm}: output, shortlist or frame lifecycle mismatch')
        print(json.dumps(dict(arm=arm, events=len(events), **visual)), flush=True)


if __name__ == '__main__':
    main()

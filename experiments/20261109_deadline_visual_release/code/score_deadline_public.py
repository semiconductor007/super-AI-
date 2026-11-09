"""Score completed arms with the existing public frame/XY and speed scorer."""
import argparse
from pathlib import Path
import sys

from deadline_public_packet import ROOT, api
from run_deadline_public import ARMS, PUBLIC_SHA, VISUAL_ENTRY, VISUAL_SHA


sys.path.insert(0, str(ROOT / 'experiments/20261103_public15_baseline/code'))
import evaluate_public15 as public


def score(run, output):
    receipt = api.read(run / 'batch_receipt.json')
    if receipt['engine_sha256'] != api.ENGINE_SHA:
        raise ValueError('Unexpected TensorRT engine')
    manifest = ROOT / 'participant/pingpang/public_data/manifest.json'
    gt = manifest.with_name('gt_public.jsonl')
    public.require_hash(manifest, PUBLIC_SHA, 'Frozen public15 manifest')
    public.require_hash(gt, public.GT_SHA, 'Frozen public15 GT')
    scorer = public.import_scorer()
    videos = public.check_manifest(api.read(manifest))
    output.mkdir(parents=True, exist_ok=False)
    scores = {}
    for record in receipt['arms']:
        name = record['arm']
        if name not in ARMS or name in scores:
            raise ValueError('Unexpected arm receipt')
        if 'files' not in record:
            continue
        folder = run / name
        for member in ('predictions.jsonl', 'run_status.json'):
            api.exact(folder / member, record['files'][member])
        execution = api.read(folder / 'execution.json')
        if execution['engine_sha256'] != api.ENGINE_SHA or execution['input_manifest_sha256'] != PUBLIC_SHA:
            raise ValueError('Arm inputs differ')
        predictions = folder / 'predictions.jsonl'
        status_path = folder / 'run_status.json'
        status = api.read(status_path)
        public.check_status(status, videos, scorer.load_events(predictions, videos))
        result = scorer.evaluate(manifest, gt, predictions, status_path)
        api.save(output / (name + '.json'), result)
        scores[name] = dict(scores=result['scores'], events=result['aggregate_event_metrics'],
                            infer_fps=status['performance']['infer_fps'], timing=status['timing'])
        if name == ARMS[2]:
            if (execution['entrypoint'] != VISUAL_ENTRY
                    or status['solution_info']['channel_visual_shortlist']['model_sha256'] != VISUAL_SHA):
                raise ValueError('Visual entry or weight identity differs')
            rows = [api.read(folder / 'channel_adaptation_v001' / (vid + '.json'))[
                    'original_support']['visual_shortlist'] for vid in videos]
            scores[name]['visual'] = dict(fallback_videos=sum(bool(row['fallback']) for row in rows),
                    shortlisted=sum(row['shortlisted'] for row in rows),
                    candidates=sum(row['candidates'] for row in rows),
                    rgb_seconds=sum(row['rgb_seconds'] for row in rows),
                    head_seconds=sum(row['head_seconds'] for row in rows))
    if not scores:
        raise ValueError('No completed arm to score')
    summary = dict(comparison_complete=receipt['completed'] and list(scores) == list(ARMS),
                   scope='Official public15 local score reproduction; no hidden score', arms=scores)
    api.save(output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = score(args.run_root, args.output)
    for name, value in report['arms'].items():
        print(name, value['scores'], 'inference FPS', value['infer_fps'], flush=True)


if __name__ == '__main__':
    main()

"""One fixed full121 context-head fit; requires prior source-held-out decision."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from fit_temporal import CHANNEL, EXP, TRAINING, batch_loss, encodings, original
from temporal_head import ContextHead, pack_context


def inputs(kind):
    data = original.load_dataset(CHANNEL / 'runs/dataset_v002', 'dense')
    index, windows, supervision = data[2:5]
    fold = dict(fold_id='deployment', held_out_family=None,
        train_video_ids=sorted(original.read(original.ALLOW)['video_ids']), held_out_video_ids=[],
        train_rows=list(range(len(index))), held_out_rows=[],
        train_bag_indices=list(range(len(supervision['bags']))),
        train_background_indices=supervision['background_indices'])
    groups, bg, legal = original.membership('dense', index, windows, supervision, fold)
    base = CHANNEL / 'runs/deployment_v001/dense'
    weight, norm = base / 'model.pt', base / 'normalization.json'
    previous = original.read(base / 'fit_result.json')
    assert previous['training_videos'] == 121 and previous['physical_training_events'] == len(groups)
    assert original.sha(weight) == previous['model_sha256'] and original.sha(norm) == previous['normalization_sha256']
    paths = [weight, norm, base / 'fit_result.json', EXP / 'protocol_v001.json',
             Path(__file__), EXP / 'code/fit_temporal.py', EXP / 'code/temporal_head.py']
    plan = dict(kind=kind, training=TRAINING, data_manifest_sha256=original.sha(data[0] / 'manifest.json'),
        source_sha256={original.relative(p): original.sha(p) for p in paths},
        videos=121, physical_events=len(groups), variants=sum(len(g['variants']) for g in groups),
        training_legal_membership_sha256=original.digest_rows(legal),
        background_by_view={view: len(rows) for view, rows in bg.items()},
        protected33_used=False, public15_used=False, external130_used=False,
        scope='full121 deployment only, no independent evaluation')
    return data, groups, bg, weight, norm, plan


def fit(output, kind, data, groups, backgrounds, weight, norm, plan):
    runtime = original.runtime_modules()
    packed = pack_context(data[3], data[2])
    features = encodings(runtime, weight, norm, data[6], data[7])
    torch.manual_seed(TRAINING['seed'])
    head = ContextHead(kind)
    optimizer = torch.optim.AdamW(head.parameters(), lr=TRAINING['learning_rate'],
                                 weight_decay=TRAINING['weight_decay'])
    rng = np.random.default_rng(TRAINING['seed'])
    batch_size = TRAINING['event_batch_size']
    batches = math.ceil(len(groups)/batch_size)
    with (output / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, TRAINING['epochs']+1):
            order = rng.permutation(len(groups))
            negatives = {view: np.array_split(rng.permutation(backgrounds[view]), batches) for view in original.VIEWS}
            totals = torch.zeros(2)
            for bi, offset in enumerate(range(0, len(groups), batch_size)):
                selected = [groups[i] for i in order[offset:offset+batch_size]]
                bg = {view: negatives[view][bi].tolist() for view in original.VIEWS}
                optimizer.zero_grad(set_to_none=True)
                loss, event, background = batch_loss(head, features, packed, selected, bg, runtime[-1])
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                totals += torch.stack((event*len(selected), background))
            import json
            log.write(json.dumps(dict(epoch=epoch, losses=(totals/torch.tensor((len(groups), batches))).tolist()))+'\n')
            log.flush()
    path = output / 'model.pt'
    torch.save(dict(head=head.state_dict(), kind=kind, base_weight_sha256=original.sha(weight)), path)
    return dict(model_sha256=original.sha(path), training_runs=1, epochs=TRAINING['epochs'],
                parameters=sum(p.numel() for p in head.parameters()), optimizer_steps=TRAINING['epochs']*batches,
                base_weight_sha256=original.sha(weight), normalization_sha256=original.sha(norm),
                physical_training_events=len(groups), plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('pool_control','temporal_attention'), default='temporal_attention')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan', action='store_true')
    action.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data, groups, backgrounds, weight, norm, plan = inputs(args.kind)
    if args.prepare_plan:
        assert not args.output.exists()
        original.save(args.output, plan)
        print(dict(prepared=True, videos=plan['videos'], events=plan['physical_events'], training_runs=0))
        return
    assert args.plan and original.read(args.plan) == plan
    args.output.mkdir(parents=True, exist_ok=False)
    tick = time.perf_counter()
    status = dict(completed=False, started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv)
    try:
        result = fit(args.output, args.kind, data, groups, backgrounds, weight, norm, plan)
        original.save(args.output / 'fit_result.json', result)
        status.update(completed=True, exit_code=0)
    except BaseException:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(seconds=time.perf_counter()-tick, ended_utc=datetime.now(timezone.utc).isoformat())
        original.save(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code'])+'\n', encoding='ascii')


if __name__ == '__main__':
    main()

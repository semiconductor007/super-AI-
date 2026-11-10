"""Source-held-out matched candidate-context training, development121 only."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
CHANNEL = EXP.parent / '20261108_channel_event_adaptation'
sys.path.insert(0, str(CHANNEL / 'code'))
import train_adapted as original
from temporal_head import ContextHead, pack_context

KINDS = ('pool_control', 'temporal_attention')
TRAINING = dict(original.TRAINING, threads=1)


def encodings(runtime, weight, norm_path, sequence, summary):
    models, normalization, trajectory, _ = runtime
    model = models['dense']().eval()
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True)['model_state_dict'])
    norm = original.read(norm_path)
    x = torch.from_numpy(normalization.transform(sequence, norm['sequence'], 'tcn'))
    z = torch.from_numpy(trajectory.transform(summary, norm['summary']))
    with torch.no_grad():
        return torch.cat([model.encode(x[i:i+512], z[i:i+512]) for i in range(0, len(x), 512)])


def batch_loss(head, features, packed, groups, backgrounds, loss_module):
    variants = [(owner, variant) for owner, group in enumerate(groups) for variant in group['variants']]
    centers = sorted({row for _, variant in variants for row in variant['indices']} |
                     {row for rows in backgrounds.values() for row in rows})
    positions = {row: pos for pos, row in enumerate(centers)}
    logits = head(features, packed, torch.tensor(centers, dtype=torch.long))
    mil, other = loss_module.event_loss_terms(logits,
        [[positions[row] for row in variant['indices']] for _, variant in variants],
        [variant['class_id'] for _, variant in variants])
    per_event = original.mean_by_owner(mil + other, [owner for owner, _ in variants], len(groups))
    logp = torch.log_softmax(logits, -1)
    background = original.background_mean(logp,
        [[positions[row] for row in backgrounds[view]] for view in original.VIEWS])
    return .5 * (per_event.mean() + background), per_event.mean().detach(), background.detach()


def fit_fold(output, fold, data, runtime, hashes, probability, packed):
    _, _, index, windows, supervision, _, sequence, summary = data
    fid = fold['fold_id']
    base = CHANNEL / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
    weight, norm = base / 'model.pt', base / 'normalization.json'
    for path in (weight, norm):
        assert original.sha(path) == hashes[original.relative(path)]
    groups, backgrounds, legal = original.membership('dense', index, windows, supervision, fold)
    tick = time.perf_counter()
    features = encodings(runtime, weight, norm, sequence, summary)
    feature_seconds = time.perf_counter() - tick
    heads = {}
    for kind in KINDS:
        torch.manual_seed(TRAINING['seed'])
        heads[kind] = ContextHead(kind)
    optimizers = {kind: torch.optim.AdamW(head.parameters(), lr=TRAINING['learning_rate'],
                      weight_decay=TRAINING['weight_decay']) for kind, head in heads.items()}
    batch_size = TRAINING['event_batch_size']
    batches = math.ceil(len(groups) / batch_size)
    rng = np.random.default_rng(TRAINING['seed'])
    history = []
    for epoch in range(1, TRAINING['epochs'] + 1):
        order = rng.permutation(len(groups))
        negatives = {view: np.array_split(rng.permutation(backgrounds[view]), batches) for view in original.VIEWS}
        totals = {kind: torch.zeros(2) for kind in KINDS}
        for bi, start in enumerate(range(0, len(groups), batch_size)):
            selected = [groups[i] for i in order[start:start+batch_size]]
            bg = {view: negatives[view][bi].tolist() for view in original.VIEWS}
            for kind, head in heads.items():
                optimizers[kind].zero_grad(set_to_none=True)
                loss, event, background = batch_loss(head, features, packed, selected, bg, runtime[-1])
                assert torch.isfinite(loss)
                loss.backward()
                optimizers[kind].step()
                totals[kind] += torch.stack((event * len(selected), background))
        history.append(dict(epoch=epoch, losses={kind: (total / torch.tensor((len(groups), batches))).tolist()
                                                  for kind, total in totals.items()}))
    held = [i for i in fold['held_out_rows'] if index[i]['view'] == 'augmented']
    receipt = dict(fold=fid, source=fold['held_out_family'], physical_training_events=len(groups),
        held_rows=len(held), training_legal_membership_sha256=original.digest_rows(legal),
        optimizer_steps=batches * TRAINING['epochs'], feature_seconds=feature_seconds,
        base_weight_sha256=original.sha(weight), normalization_sha256=original.sha(norm), models={})
    for kind, head in heads.items():
        folder = output / kind / 'folds' / f'{fid:02d}'
        folder.mkdir(parents=True)
        path = folder / 'model.pt'
        torch.save(dict(head=head.state_dict(), kind=kind, base_weight_sha256=receipt['base_weight_sha256']), path)
        with torch.no_grad():
            values = torch.cat([torch.softmax(head(features, packed, torch.tensor(held[i:i+512])), -1)
                                for i in range(0, len(held), 512)]).tolist()
        for row_id, value in zip(held, values):
            row = index[row_id]
            probability[kind][row['video_id']][row['physical_candidate_id']] = value
        receipt['models'][kind] = dict(sha256=original.sha(path), parameters=sum(p.numel() for p in head.parameters()))
    receipt['seconds'] = time.perf_counter() - tick
    original.save(output / f'fold_{fid:02d}.json', dict(receipt, epochs=history))
    print({key: value for key, value in receipt.items() if key != 'models'}, flush=True)
    return receipt


def run(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = EXP / 'protocol_v001.json'
    data = original.load_dataset(CHANNEL / 'runs/dataset_v002', 'dense')
    packed = pack_context(data[3], data[2])
    allowed = sorted(original.read(original.ALLOW)['video_ids'])
    hashes = original.read(CHANNEL / 'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    probabilities = {kind: {vid: {} for vid in allowed} for kind in KINDS}
    source_hashes = {original.relative(path): original.sha(path) for path in
                     (protocol, Path(__file__), EXP / 'code/temporal_head.py')}
    original.save(output / 'frozen_inputs.json', dict(source_sha256=source_hashes,
        data_manifest_sha256=original.sha(data[0] / 'manifest.json'), training=TRAINING,
        candidate_rows=len(data[2]), context_width=packed[0].shape[1], frozen_before_fitting=True))
    runtime = original.runtime_modules()
    receipts = [fit_fold(output, fold, data, runtime, hashes, probabilities, packed) for fold in data[5]]
    rows = data[1]['counts']['candidates_by_view']['augmented']
    for kind in KINDS:
        path = output / kind / 'probabilities_by_video.json'
        assert sum(map(len, probabilities[kind].values())) == rows
        original.save(path, probabilities[kind])
        original.save(path.parent / 'run_status.json', dict(completed=True, training_runs=len(data[5]),
            predictions_sha256=original.sha(path), candidates=rows, configuration=TRAINING,
            protocol_sha256=original.sha(protocol), source_sha256=source_hashes,
            protected33_used=False, public15_used=False, external130_used=False, folds=receipts))
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(completed=False, command=sys.argv, started_utc=datetime.now(timezone.utc).isoformat())
    try:
        status['folds'] = run(args.output)
        status.update(completed=True, exit_code=0)
    except BaseException:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter()-started)
        original.save(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()

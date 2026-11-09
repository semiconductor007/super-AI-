"""Fit matched flat and hierarchical residual heads on frozen source-fold features."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


EXP = Path(__file__).resolve().parents[1]
CHANNEL = EXP.parent / '20261108_channel_event_adaptation'
sys.path.insert(0, str(CHANNEL / 'code'))
import train_adapted as original


KINDS = ('flat', 'hierarchical')
TRAINING = original.TRAINING


def log_probabilities(raw, kind):
    if kind == 'flat':
        return F.log_softmax(raw, dim=-1)
    contact, contact_type = raw.unbind(dim=-1)
    has_contact = F.logsigmoid(contact)
    return torch.stack((has_contact + F.logsigmoid(contact_type),
                        has_contact + F.logsigmoid(-contact_type), F.logsigmoid(-contact)), dim=-1)


def frozen_features(runtime, model_path, norm_path, sequence, summary, windows):
    models, normalization, trajectory, _ = runtime
    model = models['dense']().eval()
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    last_layer = model.head[-1]
    model.head[-1] = nn.Identity()
    norm = original.read(norm_path)
    x = torch.from_numpy(normalization.transform(sequence, norm['sequence'], 'tcn'))
    z = torch.from_numpy(trajectory.transform(summary, norm['summary']))
    with torch.no_grad():
        temporal = torch.cat([model.encode(x[i:i+512], z[i:i+512]) for i in range(0, len(x), 512)])
        features = torch.cat([model.candidate_logits(temporal,
                               [w['member_rows'] for w in windows[i:i+512]],
                               [w['center_row_index'] for w in windows[i:i+512]])
                              for i in range(0, len(windows), 512)])
        flat = last_layer(features)
        contact = torch.logsumexp(flat[:, :2], dim=1) - flat[:, 2]
        hierarchy = torch.stack((contact, flat[:, 0] - flat[:, 1]), dim=1)
        torch.testing.assert_close(log_probabilities(hierarchy, 'hierarchical'), F.log_softmax(flat, -1),
                                   atol=2e-5, rtol=1e-5)
    return features, {'flat': flat, 'hierarchical': hierarchy}


def pack_events(groups):
    variants = [(owner, v) for owner, group in enumerate(groups) for v in group['variants']]
    width = max(len(v['indices']) for _, v in variants)
    rows = np.zeros((len(variants), width), dtype=np.int64)
    valid = np.zeros_like(rows, dtype=bool)
    for j, (_, variant) in enumerate(variants):
        indices = variant['indices']
        rows[j, :len(indices)] = indices
        valid[j, :len(indices)] = True
    return (torch.from_numpy(rows), torch.from_numpy(valid),
            torch.tensor([v['class_id'] for _, v in variants]), [owner for owner, _ in variants])


def batch_loss(head, features, anchor, events, negatives, owner_count, kind):
    rows, valid, target, owners = events
    raw = anchor[rows] + head(features[rows])
    logp = log_probabilities(raw, kind)
    log_target = logp.gather(2, target[:, None, None].expand(-1, rows.shape[1], 1)).squeeze(-1)
    competing = -torch.logaddexp(log_target, logp[:, :, 2]).masked_fill(~valid, 0).sum(1) / valid.sum(1)
    if kind == 'flat':
        positive = -log_target.masked_fill(~valid, -torch.inf).amax(1)
    else:
        log_contact = F.logsigmoid(raw[:, :, 0]).masked_fill(~valid, -torch.inf)
        sign = 1 - 2 * target[:, None]
        log_type = F.logsigmoid(sign * raw[:, :, 1])
        location = log_contact.detach()
        type_loss = torch.logsumexp(location, 1) - torch.logsumexp(location + log_type, 1)
        positive = -log_contact.amax(1) + type_loss
    event = original.mean_by_owner(positive + competing, owners, owner_count).mean()
    background = torch.stack([-log_probabilities(anchor[i] + head(features[i]), kind)[:, 2].mean()
                              for i in negatives]).mean()
    return .5 * (event + background), event.detach(), background.detach()


def fit_fold(output, fold, data, runtime, weight_hashes, probabilities, extra=None):
    _, _, index, windows, supervision, _, sequence, summary = data
    fid = fold['fold_id']
    base = CHANNEL / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
    weight, norm = base / 'model.pt', base / 'normalization.json'
    for path in (weight, norm):
        if original.sha(path) != weight_hashes[original.relative(path)]:
            raise ValueError('Frozen source-fold asset changed: ' + str(path))
    groups, background, legal = original.membership('dense', index, windows, supervision, fold)
    started = time.perf_counter()
    features, anchors = frozen_features(runtime, weight, norm, sequence, summary, windows)
    extra_norm = None
    if extra is not None:
        center = extra[legal].mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = extra[legal].std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1
        extra_norm = dict(center=center.tolist(), scale=scale.tolist())
        features = torch.cat((features, torch.from_numpy((extra - center) / scale)), dim=1)
    feature_seconds = time.perf_counter() - started
    heads = {kind: nn.Linear(features.shape[1], anchors[kind].shape[1]) for kind in KINDS}
    for head in heads.values():
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    optimizers = {kind: torch.optim.AdamW(head.parameters(), lr=TRAINING['learning_rate'],
                  weight_decay=TRAINING['weight_decay']) for kind, head in heads.items()}
    batch_size = TRAINING['event_batch_size']
    batches = math.ceil(len(groups) / batch_size)
    rng = np.random.default_rng(TRAINING['seed'])
    history = []
    for epoch in range(1, TRAINING['epochs'] + 1):
        order = rng.permutation(len(groups))
        negatives = {view: np.array_split(rng.permutation(background[view]), batches) for view in original.VIEWS}
        totals = {kind: torch.zeros(2) for kind in KINDS}
        for i, offset in enumerate(range(0, len(groups), batch_size)):
            selected = [groups[j] for j in order[offset:offset+batch_size]]
            events = pack_events(selected)
            negative = [torch.from_numpy(negatives[view][i]) for view in original.VIEWS]
            for kind in KINDS:
                optimizer = optimizers[kind]
                optimizer.zero_grad(set_to_none=True)
                loss, event, bg = batch_loss(heads[kind], features, anchors[kind], events, negative, len(selected), kind)
                loss.backward()
                optimizer.step()
                totals[kind] += torch.stack((event * len(selected), bg))
        averages = {kind: (value / torch.tensor((len(groups), batches))).tolist() for kind, value in totals.items()}
        if not all(np.isfinite(value).all() for value in averages.values()):
            raise ValueError(f'Non-finite training loss in fold {fid}, epoch {epoch}')
        history.append(dict(epoch=epoch, losses=averages))
    held = [i for i in fold['held_out_rows'] if index[i]['view'] == 'augmented']
    receipt = dict(fold=fid, source=fold['held_out_family'], train_events=len(groups), held_rows=len(held),
                   optimizer_steps=batches * TRAINING['epochs'], feature_seconds=feature_seconds,
                   base_weight_sha256=original.sha(weight), normalization_sha256=original.sha(norm),
                   models={})
    for kind, head in heads.items():
        folder = output / kind / 'folds' / f'{fid:02d}'
        folder.mkdir(parents=True)
        checkpoint = folder / 'model.pt'
        state = dict(residual=head.state_dict(), kind=kind, base_weight_sha256=receipt['base_weight_sha256'])
        if extra_norm is not None:
            state['extra_normalization'] = extra_norm
        torch.save(state, checkpoint)
        with torch.no_grad():
            values = log_probabilities(anchors[kind][held] + head(features[held]), kind).exp().tolist()
        for row_id, value in zip(held, values):
            row = index[row_id]
            by_video = probabilities[kind][row['video_id']]
            key = row['physical_candidate_id']
            if key in by_video:
                raise ValueError('Duplicate held-out physical candidate ' + key)
            by_video[key] = value
        receipt['models'][kind] = original.sha(checkpoint)
    receipt['seconds'] = time.perf_counter() - started
    original.save(output / f'fold_{fid:02d}.json', dict(receipt, epochs=history))
    print(json.dumps(receipt), flush=True)
    return receipt


def run(output, protocol, extra_path=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(TRAINING['seed'])
    data = original.load_dataset(CHANNEL / 'runs/dataset_v002', 'dense')
    extra, extra_sha = None, None
    if extra_path is not None:
        extra = np.load(extra_path, allow_pickle=False)
        seal = original.read(extra_path.parent / 'receipt.json')
        extra_sha = original.sha(extra_path)
        index_path = CHANNEL / 'runs/dataset_v002/dense/index.jsonl'
        if (extra_sha != seal['features_sha256'] or original.sha(index_path) != seal['index_sha256']
                or extra.shape != (len(data[2]), len(seal['feature_names'])) or not np.isfinite(extra).all()):
            raise ValueError('Extra features do not match the frozen dense inventory')
    folds = data[5]
    allowed = sorted(original.read(original.ALLOW)['video_ids'])
    weights = original.read(CHANNEL / 'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    probability = {kind: {vid: {} for vid in allowed} for kind in KINDS}
    runtime = original.runtime_modules()
    receipts = [fit_fold(output, f, data, runtime, weights, probability, extra) for f in folds]
    rows = data[1]['counts']['candidates_by_view']['augmented']
    for kind in KINDS:
        if sum(map(len, probability[kind].values())) != rows:
            raise ValueError('Held-out coverage does not match the frozen candidate inventory')
        path = output / kind / 'probabilities_by_video.json'
        original.save(path, probability[kind])
        original.save(path.parent / 'run_status.json', dict(completed=True, training_runs=len(folds),
             predictions_sha256=original.sha(path), candidates=rows, configuration=TRAINING,
             protocol_sha256=original.sha(protocol), fit_source_sha256=original.sha(Path(__file__)),
             extra_features_sha256=extra_sha,
             protected33_used=False, public15_used=False, external130_used=False, folds=receipts))
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--protocol', type=Path, default=EXP / 'protocol_v001.json')
    parser.add_argument('--extra-features', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(completed=False, command=sys.argv, started_utc=datetime.now(timezone.utc).isoformat())
    try:
        status['folds'] = run(args.output, args.protocol, args.extra_features)
        status.update(completed=True, exit_code=0)
    except BaseException:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - started)
        original.save(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()

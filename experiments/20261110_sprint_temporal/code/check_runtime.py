"""Verify candidate runtime against fitted head tensors without scoring labels."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
CHANNEL = EXP.parent / '20261108_channel_event_adaptation'
BASE = EXP.parent / '20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
sys.path.insert(0, str(CHANNEL / 'code'))
import evaluate_adapted as adapt
import train_adapted as train
from fit_temporal import encodings
from temporal_head import ContextHead, pack_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fold', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(BASE))
    import participant
    participant.__path__.append(str(EXP / 'versions/v001/participant/pingpang/participant'))
    from participant.dense_context_v001.runtime import Runtime as BaseRuntime
    from participant.temporal_context_v001.runtime import Runtime
    data = train.load_dataset(CHANNEL / 'runs/dataset_v002', 'dense')
    runtime = train.runtime_modules()
    index, windows, fold = data[2], data[3], data[5][args.fold]
    base = CHANNEL / f'runs/lofo_parallel_v001/dense/folds/{args.fold:02d}'
    features = encodings(runtime, base / 'model.pt', base / 'normalization.json', data[6], data[7])
    packed = pack_context(windows, index)
    dataset = CHANNEL / 'runs/dataset_v002'
    dense, window = (adapt.load_dataset(dataset / kind) for kind in ('dense', 'window'))
    results = {}
    for kind in ('pool_control', 'temporal_attention'):
        head_path = args.fit_root / kind / f'folds/{args.fold:02d}/model.pt'
        head = ContextHead(kind).eval()
        head.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True)['head'])
        tested = Runtime(BaseRuntime(base / 'model.pt', base / 'normalization.json'), head_path, base / 'model.pt')
        maximum, count, elapsed = 0., 0, 0.
        for vid in fold['held_out_video_ids']:
            inputs, _, _ = adapt.prepare_inputs(dense, window, vid, 'augmented')
            pool, sequence, summary, local_windows, _ = inputs
            global_rows = [i for i in fold['held_out_rows'] if index[i]['video_id'] == vid and index[i]['view'] == 'augmented']
            assert [r['candidate_id'] for r in pool] == [index[i]['physical_candidate_id'] for i in global_rows]
            tick = time.perf_counter()
            actual = tested.probabilities(sequence, summary, local_windows)
            elapsed += time.perf_counter()-tick
            if global_rows:
                with torch.inference_mode():
                    expected = torch.softmax(head(features, packed, torch.tensor(global_rows)), -1).numpy()
                difference = float(np.max(np.abs(actual-expected)))
                np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-5)
                maximum = max(maximum, difference)
            count += len(pool)
        empty = tested.probabilities(np.empty((0,15,23)), np.empty((0,44)), [])
        assert empty.shape == (0,3)
        results[kind] = dict(candidates=count, max_absolute_probability_difference=maximum,
                            cached_candidate_seconds=elapsed, empty_candidate_shape=list(empty.shape))
    train.save(args.output, dict(passed=True, source_held_out_fold=args.fold, results=results,
        scoring=False, public15_used=False, protected33_used=False, external130_used=False,
        training_head_sha256=train.sha(EXP / 'code/temporal_head.py'),
        inference_head_sha256=train.sha(EXP / 'versions/v001/participant/pingpang/participant/temporal_context_v001/head.py')))
    print(results)


if __name__ == '__main__':
    main()

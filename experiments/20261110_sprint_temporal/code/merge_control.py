"""Map the refitted original-shape head into an unchanged DenseContextModel."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from fit_temporal import CHANNEL, EXP, encodings, original
from temporal_head import ContextHead, pack_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trained = torch.load(args.fit_root / 'model.pt', map_location='cpu', weights_only=True)
    assert trained['kind'] == 'pool_control'
    base = CHANNEL / 'runs/deployment_v001/dense'
    original_path = base / 'model.pt'
    assert original.sha(original_path) == trained['base_weight_sha256']
    checkpoint = torch.load(original_path, map_location='cpu', weights_only=True)
    old_state = checkpoint['model_state_dict']
    state = {key: value.clone() for key, value in old_state.items()}
    for key, value in trained['head'].items():
        assert key.startswith('classifier.')
        target = 'head.' + key[len('classifier.'):]
        assert target in state and value.shape == state[target].shape
        state[target] = value
    assert all(torch.equal(value, state[key]) for key, value in old_state.items() if not key.startswith('head.'))
    runtime = original.runtime_modules()
    model = runtime[0]['dense']().eval()
    model.load_state_dict(state, strict=True)
    data = original.load_dataset(CHANNEL / 'runs/dataset_v002', 'dense')
    features = encodings(runtime, original_path, base / 'normalization.json', data[6], data[7])
    head = ContextHead('pool_control').eval()
    head.load_state_dict(trained['head'], strict=True)
    packed = pack_context(data[3], data[2])
    # Cover every candidate, including candidates with only their center.
    max_difference = 0.
    with torch.inference_mode():
        for start in range(0, len(data[2]), 512):
            stop = min(start+512, len(data[2]))
            rows = torch.arange(start, stop)
            expected = head(features, packed, rows)
            actual = model.candidate_logits(features,
                [w['member_rows'] for w in data[3][start:stop]], list(range(start, stop)))
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
            max_difference = max(max_difference, float((actual-expected).abs().max()))
    output = args.fit_root / 'merged_dense'
    output.mkdir(exist_ok=False)
    checkpoint['model_state_dict'] = state
    checkpoint['sprint_context_refit'] = dict(kind='pool_control', epochs=80,
        base_weight_sha256=original.sha(original_path), refitted_head_sha256=original.sha(args.fit_root / 'model.pt'))
    torch.save(checkpoint, output / 'model.pt')
    (output / 'normalization.json').write_bytes((base / 'normalization.json').read_bytes())
    receipt = dict(base_weight_sha256=original.sha(original_path), head_weight_sha256=original.sha(args.fit_root / 'model.pt'),
        model_sha256=original.sha(output / 'model.pt'), normalization_sha256=original.sha(output / 'normalization.json'),
        encoder_tensors_exact=True, architecture_unchanged=True, runtime_unchanged=True,
        maximum_logit_difference=max_difference, candidates_checked=len(data[2]),
        parameters=sum(p.numel() for p in model.parameters()), scoring=False)
    original.save(output / 'receipt.json', receipt)
    print(receipt)


if __name__ == '__main__':
    main()

"""Algebraic checks only; no optimizer, real data fit or model forward."""
import hashlib
import importlib.util
import json
import argparse
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
SOURCE = EXP / 'versions/v001/participant/pingpang/participant/visual_calibration_v001/calibration.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=EXP/'analysis/algebra_check_v001.json')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('visual_scale_check', SOURCE)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    rng = np.random.default_rng(20261110)
    dense, visual = rng.dirichlet([1, 1, 1], 256), rng.dirichlet([.3, .3, .3], 256)
    visual[0] = [1e-25, .1, .9-1e-25]
    neutral = api.calibrate(visual, 0)
    assert np.array_equal(neutral, np.full_like(neutral, 1/3))
    assert np.array_equal(api.calibrate(visual, 1), visual)
    assert np.array_equal(api.fuse(dense, neutral, 0, scale_aware=True), dense)
    old = np.sqrt(np.maximum(dense, 1e-8)*np.maximum(visual, 1e-8))
    old /= old.sum(1, keepdims=True)
    assert np.array_equal(api.fuse(dense, visual, 1, scale_aware=True), old)
    q = api.calibrate(visual, .25)
    geometric = np.sqrt(np.maximum(dense, 1e-8)*np.maximum(q, 1e-8))
    geometric /= geometric.sum(1, keepdims=True)
    assert np.array_equal(api.fuse(dense, q, .25, scale_aware=False), geometric)
    direct = (np.log(np.maximum(dense, 1e-8))+np.log(np.maximum(q, 1e-8)))/1.25
    direct = np.exp(direct-direct.max(1, keepdims=True))
    direct /= direct.sum(1, keepdims=True)
    assert np.allclose(api.fuse(dense, q, .25, scale_aware=True), direct, atol=1e-14, rtol=1e-14)
    assert not np.array_equal(api.fuse(dense, neutral, 0, scale_aware=False), dense)
    assert q[0, 0] < .001
    report = dict(completed=True, real_fits=0, neural_forwards=0, server_connections=0,
        random_candidates=256, checks=['a0_exact_dense_identity', 'a1_exact_historical_fusion',
        'fixed_geometric_identity', 'scale_formula_equivalence', 'old_neutral_nonidentity_demonstrated',
        'tiny_raw_probability_preserved_until_calibration'],
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    main()

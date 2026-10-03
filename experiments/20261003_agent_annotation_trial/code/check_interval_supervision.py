"""Check masking, loss localization and gradients, not annotation accuracy."""
import hashlib
import json
from pathlib import Path
import numpy as np
from interval_supervision import numpy_loss_and_gradient


def main():
    exp = Path(__file__).resolve().parents[1]
    path = exp / 'analysis/interval_supervision.json'
    plan = json.loads(path.read_text(encoding='utf-8'))
    assert len(plan['events']) == 13 and len(plan['excluded_events']) == 7
    rng = np.random.default_rng(20261003)
    z = rng.normal(size=(plan['decoded_frames'], 3))
    initial, grad = numpy_loss_and_gradient(z, plan)
    assert np.all(grad[plan['ignore_frames']] == 0)
    alternate = z.copy(); alternate[plan['ignore_frames']] = rng.normal(0, 20, (len(plan['ignore_frames']), 3))
    assert abs(numpy_loss_and_gradient(alternate, plan)[0] - initial) < 1e-12
    # The probability must prefer one contact, not all interval frames as positives.
    sample = {'decoded_frames': 2, 'events': [{'start_frame_id': 0, 'end_frame_id': 1, 'class_id': 1}]}
    one = np.array([[-8., 8., -8.], [8., -8., -8.]])
    both = np.array([[-8., 8., -8.], [-8., 8., -8.]])
    one_loss = numpy_loss_and_gradient(one, sample)[0]
    assert one_loss < numpy_loss_and_gradient(both, sample)[0]
    assert abs(one_loss - numpy_loss_and_gradient(one[::-1], sample)[0]) < 1e-12
    max_error = 0.
    points = [(e['start_frame_id'], c) for e in plan['events'] for c in range(3)] + [(0, 1), (70, 2)]
    eps = 1e-5
    for t, c in points:
        plus, minus = z.copy(), z.copy(); plus[t, c] += eps; minus[t, c] -= eps
        numeric = (numpy_loss_and_gradient(plus, plan)[0] - numpy_loss_and_gradient(minus, plan)[0]) / (2 * eps)
        max_error = max(max_error, abs(numeric - grad[t, c]))
    assert max_error < 1e-7
    # Optimize logits only to verify the loss can propagate updates. This is NOT model training.
    for _ in range(80):
        loss, g = numpy_loss_and_gradient(z, plan); z -= 2 * g
    final = numpy_loss_and_gradient(z, plan)[0]
    assert final < initial and np.isfinite(final)
    result = {'status': 'CPU_INTERVAL_LOSS_CHECK_PASSED_NOT_MODEL_TRAINING',
              'agent_weak_events': len(plan['events']), 'excluded_inferred_events': len(plan['excluded_events']),
              'supervised_frames': plan['decoded_frames'] - len(plan['ignore_frames']),
              'ignored_frames': len(plan['ignore_frames']), 'ignored_gradient_zero': True,
              'ignored_logits_do_not_change_loss': True, 'one_contact_preferred_over_duplicates': True,
              'interval_endpoints_symmetric': True, 'finite_difference_max_error': max_error,
              'synthetic_logit_initial_loss': initial, 'synthetic_logit_final_loss': final,
              'synthetic_logit_steps': 80, 'head_training_runs': 0, 'torch_backward_verified': False,
              'torch_check_reason': 'Torch not installed locally; no dependency changes or server use',
              'annotation_accuracy_measured': False, 'score_improvement_measured': False,
              'source_split_frozen': False, 'server_used': False,
              'supervision_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    output = exp / 'analysis/interval_loss_check.json'
    if output.exists(): raise FileExistsError('Preserve completed check result')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()

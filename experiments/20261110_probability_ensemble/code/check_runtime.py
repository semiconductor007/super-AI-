"""Small CPU contract check; no video inference, preparation, fitting or scoring."""
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
BASE = ROOT / 'experiments/20261109_final154_refit/runs/channel154_platform_stage_v001/participant/pingpang'
OVERLAY = EXP / 'versions/v001/participant/pingpang/participant'
ADAPT = ROOT / 'experiments/20261108_channel_event_adaptation'
ROBUST = ROOT / 'experiments/20261110_sprint_robust_training'
REPLAY = EXP / 'runs/replay_v002'
OUTPUT = EXP / 'analysis/runtime_check_v001.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run():
    import torch
    torch.set_num_threads(1)
    # Both paths are read-only inputs. Extend only the in-memory package path.
    sys.path.insert(0, str(BASE))
    import participant
    participant.__path__.insert(0, str(OVERLAY))
    source_files = sorted(BASE.rglob('*.py'))
    base_before = {relative(p): sha(p) for p in source_files}
    module = importlib.import_module('participant.dense_ensemble_v001.solution')
    runtime = importlib.import_module('participant.dense_ensemble_v001.runtime')
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events
    require(Path(module.__file__).resolve() == OVERLAY / 'dense_ensemble_v001/solution.py',
            'Candidate Solution did not resolve from the overlay')
    require(Path(runtime.__file__).resolve() == OVERLAY / 'dense_ensemble_v001/runtime.py',
            'Candidate runtime did not resolve from the overlay')
    require(module.Solution.__mro__[1:] == module.ParentSolution.__mro__, 'Parent MRO changed')
    for name in ('reset', 'process_frame', 'finish_video'):
        require(getattr(module.Solution, name) is getattr(module.ParentSolution, name),
                'Inherited lifecycle changed: ' + name)

    spec = importlib.util.spec_from_file_location('ensemble_check_adapt', ADAPT / 'code/evaluate_adapted.py')
    adapt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapt)
    old_d = ADAPT / 'runs/lofo_parallel_v001/dense/folds/00'
    old_w = ADAPT / 'runs/lofo_v001/window/folds/00'
    new_d = ROBUST / 'runs/lofo_resume_v001/dense/folds/00'
    membership = read(new_d / 'membership.json')['fold']
    vid = sorted(membership['held_out_video_ids'])[0]
    require(vid not in membership['train_video_ids'], 'Probe video is not held out')
    require(read(REPLAY / 'run_status.json')['completed'], 'Reference replay did not complete')
    receipts = read(REPLAY / 'candidate_receipts.json')
    receipt = next(r for r in receipts if r.get('video_id') == vid)
    probability_path = REPLAY / 'probabilities' / (vid + '.npz')
    require(sha(probability_path) == receipt['probability_sha256'], 'Reference probability hash changed')
    dataset = ADAPT / 'runs/dataset_v002'
    dense, window = (adapt.load_dataset(dataset / kind) for kind in ('dense', 'window'))
    inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
    pool, sequence, summary, windows, _ = inputs
    chain = Runtime(old_d / 'model.pt', old_d / 'normalization.json',
                    old_w / 'model.pt', old_w / 'normalization.json')
    original_dense, original_window = chain.dense, chain.window
    original_separation = chain.minimum_separation_seconds
    before = chain.predict_prepared(inputs, parent_rows, parent_windows)
    wrapper = runtime.MeanDenseRuntime(original_dense, new_d / 'model.pt', new_d / 'normalization.json')
    require(wrapper.original is original_dense, 'Original dense instance replaced')
    require(wrapper.balanced.minimum_separation_seconds == original_dense.minimum_separation_seconds,
            'Balanced separation differs')
    require(all(p.device.type == 'cpu' for member in (original_dense, wrapper.balanced)
                for p in member.model.parameters()), 'Probe must remain on CPU')
    with np.load(probability_path, allow_pickle=False) as saved:
        expected = saved['average'].copy()
        require(saved['candidate_ids'].tolist() == [r['candidate_id'] for r in pool], 'Candidate order differs')
        require(np.array_equal(before['probabilities'], saved['original']), 'Original probabilities differ')
        require(np.array_equal(wrapper.balanced.probabilities(sequence, summary, windows), saved['source_balanced']),
                'Source-balanced probabilities differ')
    actual = wrapper.probabilities(sequence, summary, windows)
    require(np.array_equal(actual, expected), 'Wrapper probabilities differ from frozen fixed mean')
    chain.dense = wrapper
    after = chain.predict_prepared(inputs, parent_rows, parent_windows)
    require(np.array_equal(after['probabilities'], expected), 'Chain did not use the wrapper')
    require(chain.window is original_window and chain.minimum_separation_seconds == original_separation,
            'Window or chain separation changed')
    require(np.array_equal(before['presence'], after['presence'])
            and np.array_equal(before['location_logits'], after['location_logits'])
            and before['window_events'] == after['window_events'], 'Window branch changed')
    nominations = select_events(pool, expected, minimum_separation_seconds=original_separation)
    require(after['dense_events'] == nominations, 'Dense nominations differ from fixed mean')
    require(after['events'] == combine_events(nominations, before['window_events'],
            minimum_separation_seconds=original_separation), 'Combined event selection differs')
    empty = wrapper.probabilities(sequence[:0], summary[:0], [])
    require(empty.shape == (0, 3) and empty.dtype == np.float64, 'Empty input contract changed')

    # Stub the complete parent prepare: never load detector/table/GPU assets.
    # Redirect only the new member's paths to the already checked 121 fold.
    chain.dense = original_dense
    markers = {name: object() for name in ('gap_runtime', 'table_detector', 'table_config', 'channel_detector')}
    inherited_info = {'channel_adaptation': {'unchanged': True}, 'table_guard': {'unchanged': True}}
    context = SimpleNamespace(info=dict(inherited_info))
    called, supplied_paths = [], []
    expected_weights = OVERLAY / 'weights/dense_ensemble_v001/source_balanced154.pt'
    expected_stats = OVERLAY / 'weights/channel_adaptation_v001/dense/normalization.json'
    mapped_hashes = {expected_weights: sha(new_d / 'model.pt'), expected_stats: sha(old_d / 'normalization.json')}

    def parent_prepare(self, ctx):
        require(ctx is context, 'Prepare changed context')
        called.append(ctx)
        self.event_runtime = chain
        for name, value in markers.items():
            setattr(self, name, value)

    def construct(original, weights, statistics):
        require(original is original_dense, 'Prepare wrapped the wrong dense instance')
        require(weights == expected_weights and statistics == expected_stats, 'Deployment asset path differs')
        supplied_paths.extend((weights, statistics))
        return runtime.MeanDenseRuntime(original, new_d / 'model.pt', old_d / 'normalization.json')

    def mapped_sha(path):
        return mapped_hashes[path]

    instance = module.Solution()
    with patch.object(module.ParentSolution, 'prepare', parent_prepare), \
         patch.object(module, 'MeanDenseRuntime', construct), patch.object(module, 'media_sha256', mapped_sha):
        instance.prepare(context)
    require(len(called) == 1 and instance.event_runtime is chain, 'Parent preparation or runtime ownership differs')
    require(isinstance(chain.dense, runtime.MeanDenseRuntime) and chain.dense.original is original_dense,
            'Prepare did not install the actual wrapper')
    require(chain.window is original_window and all(getattr(instance, k) is v for k, v in markers.items()),
            'Prepare replaced another stage')
    require(all(context.info[k] is v for k, v in inherited_info.items()), 'Parent metadata changed')
    metadata = context.info['dense_probability_ensemble']
    require(metadata == dict(version='v001', base='CHANNEL_TABLE_FINAL154_V001', weights=[0.5, 0.5],
        additional_dense_sha256=mapped_hashes[expected_weights], normalization_sha256=mapped_hashes[expected_stats],
        combination='arithmetic probability mean before unchanged selection', additional_visual_forwards=0,
        shared_candidate_features=True, window_gap_table_unchanged=True), 'Ensemble metadata differs')
    require(base_before == {relative(p): sha(p) for p in source_files}, 'Sealed base Python source changed')
    tracked = [Path(__file__), Path(module.__file__), Path(runtime.__file__),
               old_d / 'model.pt', old_d / 'normalization.json', old_w / 'model.pt',
               old_w / 'normalization.json', new_d / 'model.pt', new_d / 'normalization.json', probability_path]
    return dict(checks=dict(explicit_solution_import=True, exact_parent_mro=True,
        inherited_lifecycle_unchanged=True, same_fold_candidate_order=True,
        original_and_balanced_reference_probabilities_exact=True, fixed_mean_probabilities_exact=True,
        window_presence_location_events_exact=True, dense_and_union_events_exact=True,
        empty_shape_0_3=True, stubbed_prepare_installs_actual_wrapper=True,
        window_gap_table_objects_unchanged=True, parent_metadata_unchanged=True,
        declared_asset_paths_and_metadata=True, sealed_base_python_files_unmodified=True),
        video_id=vid, fold_id=0, candidates=len(pool), probability_max_abs_error=float(np.max(np.abs(actual-expected))),
        candidate_dense_events=len(after['dense_events']), candidate_union_events=len(after['events']),
        mro=[c.__module__ + '.' + c.__qualname__ for c in module.Solution.__mro__],
        sealed_base_python_files=len(source_files), input_sha256={relative(p):sha(p) for p in tracked},
        prepare_check='Parent prepare and deployment-path hashing stubbed; actual wrapper uses held-out 121 fold weights.',
        limitations=['One held-out cached video, not a repeat of full 121 scoring.',
                    '154 weights are not evaluated here; no detector/table preparation, GPU forward or full inference speed check.'])


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    require(not OUTPUT.exists(), 'Refuse to overwrite a prior check receipt')
    started = time.perf_counter()
    result = dict(schema='dense_ensemble_runtime_check.v1', started_utc=datetime.now(timezone.utc).isoformat(),
                  completed=False, training_runs=0, scoring_runs=0, gpu_forwards=0, server_connections=0)
    try:
        result.update(run(), completed=True, exit_code=0)
    except Exception:
        result.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        result.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter()-started)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('completed', 'exit_code', 'seconds')}, ensure_ascii=False))

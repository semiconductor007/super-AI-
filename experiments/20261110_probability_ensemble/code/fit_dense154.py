"""One fixed source-balanced dense fit on the already sealed final154 inputs."""
import argparse
from datetime import datetime, timezone
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
REFIT = ROOT / 'experiments/20261109_final154_refit'
ROBUST = ROOT / 'experiments/20261110_sprint_robust_training'
sys.path.insert(0, str(ROBUST / 'code'))
import train_source_balanced as robust

base = robust.base
spec = importlib.util.spec_from_file_location('sealed_final154_helpers', REFIT / 'code/refit_dense_window.py')
final = importlib.util.module_from_spec(spec)
spec.loader.exec_module(final)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare():
    # Existing activation records the historical 33-to-training transition. The
    # current experiment protocol authorizes this single new member after LOFO.
    final.authorization(base)
    protocol = base.read(EXP / 'protocol_v001.json')
    probe = base.read(EXP / 'analysis/result_v001.json')
    require(protocol['deployment_base'] == 'CHANNEL_TABLE_FINAL154_V001'
            and probe['strict_net_improvement'] is True
            and probe['new_training_runs'] == 0, 'Expected the completed fixed LOFO decision')
    inputs = REFIT / 'runs/inputs_v001'
    manifest = base.read(inputs / 'manifest.json')
    members = manifest['training_videos']
    require(manifest['schema'] == 'paired_channel_final154_inputs.v1'
            and len(members) == len(set(members)) == 154
            and manifest['configuration'] == base.TRAINING
            and manifest['activation_sha256'] == base.sha(REFIT / 'runs/activation_v001.json'),
            'Final154 scope or original recipe differs')
    for name, digest in manifest['source_sha256'].items():
        final.verify(base, dict(path=name, sha256=digest))
    data_dir, record = inputs / 'dense', manifest['fits']['dense']
    require(base.sha(data_dir / 'manifest.json') == record['manifest_sha256'], 'Dense manifest changed')
    for name, digest in record['output_sha256'].items():
        require(base.sha(data_dir / name) == digest, 'Sealed dense input changed: ' + name)
    index = base.lines(data_dir / 'index.jsonl')
    windows, supervision = (base.read(data_dir / name) for name in ('windows.json', 'supervision.json'))
    arrays = np.load(data_dir / 'features.npz', allow_pickle=False)
    sequence, summary = arrays['sequence'], arrays['summary']
    require(sequence.shape == (len(index), 15, 23) and summary.shape == (len(index), 44)
            and {r['video_id'] for r in index} <= set(members), 'Feature shape or membership differs')
    original_plan = final.fit_plan(base, 'dense', dict(index=index, windows=windows), supervision, members)
    require(original_plan == record['fit_plan'], 'Sealed physical supervision or normalization changed')
    fold = final.full_fold(base, 'dense', index, supervision, members)
    require(set(fold['train_video_ids']) == set(members)
            and not fold['held_out_video_ids'] and not fold['held_out_rows'], 'Not a full154 deployment fold')
    groups, background, legal = base.membership('dense', index, windows, supervision, fold)
    require(len(groups) == 1371 and sum(len(g['variants']) for g in groups) == 2722
            and len(legal) == 39277 and base.TRAINING['epochs'] * math.ceil(len(groups) / 64) == 1760,
            'Expected 1371 physical events, 2722 variants, 39277 legal rows and 1760 updates')
    _, _, balance = robust.fold_weights('dense', index, windows, groups, background)
    norm = REFIT / 'runs/dense_v001/normalization.json'
    require(base.sha(norm) == original_plan['normalization']['sha256'], 'Original154 normalization differs')
    norm_members = final.verify(base, original_plan['original_normalization_membership'])
    paths = [Path(__file__), Path(robust.__file__), Path(base.__file__), Path(final.__file__),
             EXP / 'protocol_v001.json', EXP / 'analysis/result_v001.json',
             REFIT / 'runs/activation_v001.json', inputs / 'manifest.json', data_dir / 'manifest.json',
             norm, norm_members] + [data_dir / name for name in record['output_sha256']]
    plan = dict(schema='source_balanced_dense154_plan.v1', prepared_utc=datetime.now(timezone.utc).isoformat(),
        training_videos=members, fold=fold, physical_events=1371, event_variants=2722,
        legal_rows=len(legal), legal_rows_sha256=base.digest_rows(legal), optimizer_steps=1760,
        background_by_view={k: len(v) for k, v in background.items()}, source_balance=balance,
        configuration=base.TRAINING, execution_threads=1, execution_interop_threads=1,
        checkpoint_selection='fixed epoch80 only; no evaluation', planned_fits=1,
        existing_dense154_preserved=True, window_gap_table_refitted=False,
        former33_usage='Already training-in under original154 transition; reused sealed features and supervision only',
        external130_used=False, public15_used=False, model_evaluation_runs=0, scoring_runs=0,
        normalization_fits=0, source_sha256={base.relative(p): base.sha(p) for p in paths},
        input_preparation_source_sha256=manifest['source_sha256'])
    data = (data_dir, record, index, windows, supervision, [fold], sequence, summary)
    return data, fold, norm, norm_members, plan


def execute(output):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(output.is_relative_to(EXP / 'runs') and not output.exists(), 'Use a new directory inside this experiment')
    output.mkdir(parents=True)
    status = dict(schema='source_balanced_dense154_status.v1', started_utc=datetime.now(timezone.utc).isoformat(),
        pid=os.getpid(), command=sys.argv, completed=False, planned_fits=1, completed_fits=0,
        training_videos=154, former33_training_in=True, external130_used=False, public15_used=False,
        model_evaluation_runs=0, scoring_runs=0, server_connections=0)
    base.save(output / 'run_status.json', status)
    (output / 'pid.txt').write_text(str(os.getpid()) + '\n', encoding='ascii')
    started = time.perf_counter()
    try:
        data, fold, norm, norm_members, plan = prepare()
        base.save(output / 'plan.json', plan)
        sources = output / 'executed_sources'
        sources.mkdir()
        for path in (Path(__file__), Path(robust.__file__), Path(base.__file__), Path(final.__file__)):
            (sources / path.name).write_bytes(path.read_bytes())
        status['plan_sha256'] = base.sha(output / 'plan.json')
        status['state'] = 'training'
        base.save(output / 'run_status.json', status)
        base.old_normalization = lambda requested, unused: (norm, norm_members)

        def no_evaluation(model, requested, x, z, windows, unused, directory):
            require(requested == 'dense' and not unused['held_out_rows'], 'No evaluation allowed during deployment fit')
            base.save(directory / 'held_out.npz', dict(evaluation_performed=False, training_videos=154,
                reason='Fixed final deployment fit; former33 training-in; no predictions or scoring'))

        base.predict_held = no_evaluation
        fitdir = output / 'fit'
        print('Starting one source-balanced dense154 fit: 1371 events, 80 epochs, 1760 updates, CPU1', flush=True)
        receipt = robust.fit(data, 'dense', fold, fitdir, base.runtime_modules())
        (fitdir / 'held_out.npz').rename(fitdir / 'no_evaluation.json')
        checkpoint = torch.load(fitdir / 'model.pt', map_location='cpu', weights_only=True)
        require(checkpoint['epoch'] == 80 and checkpoint['objective'] == 'source_balanced', 'Checkpoint recipe differs')
        require(all(torch.isfinite(value).all() for value in checkpoint['model_state_dict'].values()), 'Non-finite checkpoint')
        checkpoint.pop('held_out_family')
        checkpoint.update(training_videos=154, full_final_fit=True,
                          checkpoint_selection='fixed epoch80; no evaluation')
        torch.save(checkpoint, fitdir / 'model.pt')
        receipt['no_evaluation_receipt_sha256'] = receipt.pop('held_out_sha256')
        receipt.update(model_sha256=base.sha(fitdir / 'model.pt'), training_videos=154, training_fits=1,
            full_final_fit=True, former33_training_in=True, model_evaluation_runs=0, scoring_runs=0,
            external130_used=False, public15_used=False, normalization_fits=0,
            plan_sha256=status['plan_sha256'], execution_threads=1)
        require(receipt['epochs'] == 80 and receipt['optimizer_steps'] == 1760
                and receipt['physical_training_events'] == 1371 and receipt['event_variants'] == 2722
                and receipt['normalization_sha256'] == base.sha(norm), 'Completed fit receipt differs')
        epochs = base.lines(fitdir / 'epochs.jsonl')
        require(len(epochs) == 80 and [r['epoch'] for r in epochs] == list(range(1, 81))
                and epochs[-1]['optimizer_steps'] == 1760, 'Incomplete epoch history')
        membership = base.read(fitdir / 'membership.json')
        require(set(membership['fold']['train_video_ids']) == set(plan['training_videos'])
                and len(membership['physical_events']) == 1371, 'Saved training membership differs')
        base.save(fitdir / 'fit_result.json', receipt)
        status.update(completed=True, completed_fits=1, exit_code=0, state='complete',
                      model_path=base.relative(fitdir / 'model.pt'), model_sha256=receipt['model_sha256'])
        shared = dict(receipt, run=base.relative(output), model_path=base.relative(fitdir / 'model.pt'),
            normalization_path=base.relative(fitdir / 'normalization.json'),
            membership_sha256=base.sha(fitdir / 'membership.json'),
            epochs_sha256=base.sha(fitdir / 'epochs.jsonl'), fit_result_sha256=base.sha(fitdir / 'fit_result.json'),
            source_sha256=plan['source_sha256'], training_membership_sha256=base.sha(REFIT / 'runs/inputs_v001/manifest.json'),
            adoption_status='research_member_only_pending_frozen_external_and_public_full_chain_comparison')
        base.save(EXP / 'analysis/dense154_fit_receipt_v001.json', shared)
        print(receipt, flush=True)
    except BaseException:
        status.update(exit_code=1, error=traceback.format_exc(), state='failed')
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        base.save(output / 'run_status.json', status)
        (output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    execute(args.output.resolve())

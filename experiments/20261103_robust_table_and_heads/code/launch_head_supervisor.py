"""Run the unchanged frozen CPU supervisor in a persistent foreground session."""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import train_2d_heads as trainer
from build_head_dataset import PROTOCOL, PROTOCOL_SHA, require, save, sha

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    require(not output.exists(), 'Preserve previous runs')
    trainer.inputs(dataset)
    require(sha(PROTOCOL) == PROTOCOL_SHA, 'Frozen training protocol changed')
    output.mkdir(parents=True)
    save(output / 'plan.json', {'argv': sys.argv, 'dataset': str(dataset),
         'dataset_manifest_sha256': sha(dataset / 'manifest.json'), 'protocol_sha256': PROTOCOL_SHA,
         'model_fits_planned': 20, 'execute': True, 'final_full121_fit': False,
         'timeout_per_fit_seconds': 120, 'timeout_batch_seconds': 1200,
         'launch_mode': 'foreground persistent exec session; unchanged supervisor function'})
    save(output / 'launch_receipt.json', {'started_utc': datetime.now(timezone.utc).isoformat(),
         'pid': os.getpid(), 'argv': sys.argv, 'launcher_sha256': sha(Path(__file__)),
         'trainer_sha256': sha(Path(trainer.__file__)), 'launch_succeeded': True,
         'training_completed': False, 'persistent_log': 'supervisor.log'})
    with (output / 'supervisor.log').open('x', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            code = trainer.supervise(dataset, output)
    (output / 'launcher_exit_code.txt').write_text(str(code)+'\n', encoding='ascii')
    print('Fixed CPU supervisor exited: ' + str(code), flush=True)
    return code

if __name__ == '__main__':
    raise SystemExit(main())

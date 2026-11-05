"""Finish this interrupted batch: reuse folds00-03, restart04, then fit05-09.

The original directory is retained. This is a single-purpose continuation of
the fixed experiment, using the unchanged training/evaluation functions.
"""
import argparse
import contextlib
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SOURCE = EXP / "runs/lofo_v001"
DATASET = EXP / "runs/dataset_v001"
TRAINER = EXP / "code/train_joint_events.py"
spec = importlib.util.spec_from_file_location("unchanged_joint_trainer", TRAINER)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
read, save, sha = trainer.read, trainer.save, trainer.sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/lofo_resume_v001")
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve completed and interrupted runs; use a fresh output")
    previous_status = read(SOURCE / "run_status.json")
    assert previous_status["fits_completed"] == 4 and previous_status["completed"] is False
    seal = read(SOURCE / "source_seal.json")
    for name, digest in seal["sources_sha256"].items():
        assert sha(ROOT / name) == digest, "Frozen source changed: " + name
    assert sha(DATASET / "manifest.json") == seal["dataset_manifest_sha256"]
    assert not (SOURCE / "folds/04/model.pt").exists()
    partial_epochs = [json.loads(line) for line in (SOURCE / "folds/04/epochs.jsonl").read_text().splitlines() if line.strip()]
    assert [e["epoch"] for e in partial_epochs] == list(range(1, len(partial_epochs)+1))
    assert len(partial_epochs) == 36
    args.output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        completed=False, exit_code=1, fits_completed=4, reused_fits=4, new_fits_completed=0)
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid())+"\n", encoding="ascii")
    tick = time.perf_counter()
    with (args.output / "console.log").open("x", encoding="utf-8") as log:
      with contextlib.redirect_stdout(trainer.Tee(sys.stdout,log)), contextlib.redirect_stderr(trainer.Tee(sys.stderr,log)):
        try:
            import numpy as np
            import torch
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            base = trainer.module("resumed_joint_feature_helpers", trainer.OLD / "code/train_event_decisions.py")
            sys.path.insert(0, str(trainer.RUNTIME))
            cfg = trainer.configuration()
            _, sources, index, windows, events, local, joint, folds = trainer.load_dataset(DATASET)
            interruption = dict(original_run=SOURCE.relative_to(ROOT).as_posix(), original_status=previous_status,
                process_observed_absent_before_resume=True, original_actual_process_exit_code=None,
                original_exit_code_field="Initialized placeholder1; no finally/exit_code.txt completion, not a measured Python exit1",
                preserved_complete_folds=[0,1,2,3], interrupted_fold=4, last_durable_completed_epoch=len(partial_epochs),
                logged_completed_optimizer_steps=len(partial_epochs)*math.ceil(len(folds[4]["train_joint_event_indices"])/64),
                interrupted_logged_epoch_seconds=sum(e["epoch_seconds"] for e in partial_epochs),
                in_flight_work_after_last_logged_epoch="Unknown; not included in completed step count",
                restart_reason="No optimizer/checkpoint saved for unfinished fold; restart only fold04 from fixed seed",
                remaining_folds=[4,5,6,7,8,9], model_or_protocol_changes=False,
                original_status_sha256=sha(SOURCE/"run_status.json"),
                original_partial_epoch_log_sha256=sha(SOURCE/"folds/04/epochs.jsonl"))
            save(args.output / "interruption_and_resume.json", interruption)
            save(EXP / "analysis/interruption_resume_v001.json", interruption)
            save(args.output / "training_plan.json", trainer.prepare_plan(DATASET))
            save(args.output / "effective_configuration.json",cfg)
            save(args.output / "source_seal.json",dict(seal,
                resume_source_sha256=sha(Path(__file__)), original_source_seal_sha256=sha(SOURCE/"source_seal.json")))
            with np.load(sources["features"],allow_pickle=False) as archive:
                sequence,summary = archive["sequence"],archive["summary"]
            arrays = dict(local_logits=np.full((8466,3),np.nan,dtype=np.float32),
                location_logits=np.full((8466,2),np.nan,dtype=np.float32),
                presence_logits=np.full((8466,3),np.nan,dtype=np.float32),
                presence_probabilities=np.full((8466,3),np.nan,dtype=np.float32))
            seen_rows,seen_windows = np.zeros(8466,dtype=np.int32),np.zeros(8466,dtype=np.int32)
            receipts, copied_assets = [],{}
            for fold in folds:
                fid = fold["fold_id"]
                out = args.output / "folds" / f"{fid:02d}"
                if fid < 4:
                    original = SOURCE / "folds" / f"{fid:02d}"
                    receipt = read(original / "fit_result.json")
                    assert receipt["epochs"]==80 and receipt["fold_id"]==fid
                    for filename,key in (("model.pt","model_sha256"),("normalization.json","normalization_sha256"),("membership.json","membership_sha256")):
                        assert sha(original/filename)==receipt[key]
                    shutil.copytree(original,out)
                    copied_assets[str(fid)] = {p.name:sha(p) for p in original.iterdir() if p.is_file()}
                    assert copied_assets[str(fid)] == {p.name:sha(p) for p in out.iterdir() if p.is_file()}
                    held = np.asarray(fold["held_out_rows"],dtype=np.int64)
                    held_windows = np.asarray(fold["held_out_window_indices"],dtype=np.int64)
                    values = {name:np.load(out/("held_out_"+name+".npy"),allow_pickle=False) for name in arrays}
                    print(f"fold {fid} reused byte-identical completed assets",flush=True)
                else:
                    held,held_windows,loc_logits,loc,win_logits,probs,receipt = trainer.fit_fold(sequence,summary,windows,events,joint,fold,cfg,out,base)
                    values = dict(local_logits=loc_logits,location_logits=loc,presence_logits=win_logits,presence_probabilities=probs)
                    status["new_fits_completed"] += 1
                    status["fits_completed"] += 1
                    save(args.output/"run_status.json",status)
                    print(f"fold {fid} complete: {receipt['fit_seconds']:.1f}s",flush=True)
                for name,value in values.items():
                    arrays[name][held_windows if name.startswith("presence") else held] = value
                seen_rows[held] += 1
                seen_windows[held_windows] += 1
                receipts.append(receipt)
            assert np.all(seen_rows==1) and np.all(seen_windows==1)
            for name,array in arrays.items():
                assert np.isfinite(array).all()
                np.save(args.output/("oof_"+name+".npy"),array)
            save(args.output/"reused_fold_asset_sha256.json",copied_assets)
            evaluation=trainer.evaluate(args.output/"evaluation",index,windows,arrays["presence_probabilities"],arrays["location_logits"],base)
            report=dict(protocol_sha256=sha(EXP/"protocol.json"),dataset_manifest_sha256=sha(DATASET/"manifest.json"),
                source_seal_sha256=sha(args.output/"source_seal.json"),fits=receipts,evaluation=evaluation,
                training_fits=10,training_completed_fits=10,new_fits_completed=6,reused_completed_fits=4,
                interrupted_fit_attempts=1,total_fit_attempts_started=11,
                uninterrupted_original_run=False,original_actual_process_exit_code=None,
                interrupted_fold_last_durable_epoch=36,interrupted_fold_logged_optimizer_steps=interruption["logged_completed_optimizer_steps"],
                completed_fit_seconds=sum(r["fit_seconds"] for r in receipts),
                new_fit_seconds=sum(r["fit_seconds"] for r in receipts[4:]),
                interrupted_logged_epoch_seconds=interruption["interrupted_logged_epoch_seconds"],
                original_run=SOURCE.relative_to(ROOT).as_posix(),final_full121_fit=False,
                public15_used=False,protected33_used=False,network_calls=0)
            save(args.output/"report.json",report)
            save(EXP/"analysis/comparison_v001.json",report)
            status.update(completed=True,exit_code=0)
            print(json.dumps({a:r["strict"]["metrics"] for a,r in evaluation["arms"].items()}),flush=True)
        except BaseException:
            status["error"]=traceback.format_exc()
            traceback.print_exc()
            raise
        finally:
            status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
            save(args.output/"run_status.json",status)
            (args.output/"exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")


if __name__=="__main__":
    main()

"""One full121 deployment fit using the frozen joint-event training body."""
from collections import Counter, defaultdict
import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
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
DATASET = EXP / "runs/dataset_v001"
TRAINER = EXP / "code/train_joint_events.py"
PROTOCOL = EXP / "deployment_protocol_v001.json"
spec = importlib.util.spec_from_file_location("fixed_joint_training",TRAINER)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
read, save, sha = trainer.read, trainer.save, trainer.sha
membership, batch_losses = trainer.membership, trainer.batch_losses


def fit_deployment(sequence, summary, windows, events, joint, fold, cfg, out, base):
    import numpy as np
    import torch
    from event_joint_v001.model import JointEventModel
    out.mkdir(parents=True, exist_ok=False)
    member = membership(events, windows, joint, fold)
    save(out / "membership.json", member)
    legal = member["normalization_rows"]
    norm = dict(sequence=base.normalization.fit_statistics(sequence[legal], "tcn"),
        summary=base.trajectory_features.fit_statistics(summary[legal]))
    save(out / "normalization.json", norm)
    x = torch.from_numpy(base.normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(base.trajectory_features.transform(summary, norm["summary"]))
    train = cfg["training"]
    torch.manual_seed(train["seed"])
    rng = np.random.default_rng(train["seed"])
    model = JointEventModel().cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"], weight_decay=train["weight_decay"])
    train_events = [events[i] for i in fold["train_joint_event_indices"]]
    local_bg = np.asarray(fold["train_background_indices"], dtype=np.int64)
    window_bg = np.asarray(fold["train_background_windows"], dtype=np.int64)
    batches = math.ceil(len(train_events)/train["event_batch_size"])
    encoded_rows, start = 0, time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, train["epochs"]+1):
            tick = time.perf_counter()
            order = rng.permutation(len(train_events))
            local_background_batches = np.array_split(rng.permutation(local_bg), batches)
            window_background_batches = np.array_split(rng.permutation(window_bg), batches)
            sums, counts = defaultdict(float), Counter()
            for batch, offset in enumerate(range(0,len(train_events),train["event_batch_size"])):
                chosen = [train_events[i] for i in order[offset:offset+train["event_batch_size"]]]
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = batch_losses(model,x,z,chosen,local_background_batches[batch].tolist(),
                    window_background_batches[batch].tolist(),windows,joint)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite joint event loss")
                loss.backward()
                optimizer.step()
                for name, count in (("local_event","local_events"),("local_background","local_background_rows"),
                    ("joint_presence","represented_events"),("joint_location","represented_events"),("joint_background","background_windows")):
                    sums[name] += metrics[name]*metrics[count]
                    counts[name] += metrics[count]
                sums["total"] += metrics["total"]
                encoded_rows += metrics["encoded_rows"]
            result = dict(epoch=epoch,**{k:sums[k]/counts[k] if counts[k] else 0. for k in counts},
                total_loss_batch_mean=sums["total"]/batches,epoch_seconds=time.perf_counter()-tick)
            log.write(json.dumps(result)+"\n")
            log.flush()
            if epoch%20 == 0:
                print(f"fold {fold['fold_id']} epoch {epoch}/{train['epochs']}, elapsed {time.perf_counter()-start:.1f}s",flush=True)
    fit_seconds = time.perf_counter()-start
    model.eval()
    torch.save(dict(model_state_dict=model.state_dict(), seed=train["seed"], epoch=epoch,
        architecture="JointEventModel", classes=["table_contact","racket_hit","background"],
        location_classes=["table_contact","racket_hit"], full_development_fit=True, training_videos=121,
        checkpoint_selection="Fixed final80; no evaluation"),out/"model.pt")
    receipt = dict(epochs=epoch,training_local_events=len(train_events),training_window_events=member["training_window_events"],
        training_positive_windows=len(member["training_positive_window_indices"]),
        local_background_rows=len(local_bg),background_windows=len(window_bg),normalization_rows=len(legal),
        normalization_membership_sha256=member["normalization_membership_sha256"],
        optimizer_steps=epoch*batches,encoded_training_rows_across_batches=encoded_rows,fit_seconds=fit_seconds,
        model_sha256=sha(out/"model.pt"),normalization_sha256=sha(out/"normalization.json"),
        membership_sha256=sha(out/"membership.json"),parameters=sum(p.numel() for p in model.parameters()),
        training_fits=1,model_evaluation_runs=0,scoring_runs=0,full_development_fit=True)
    save(out/"fit_result.json",receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=EXP/"runs/deployment_fit_v001")
    parser.add_argument("--weights",type=Path,default=EXP/"weights/event_joint_v001")
    parser.add_argument("--execute",action="store_true",required=True)
    args=parser.parse_args()
    if args.output.exists() or args.weights.exists():
        raise ValueError("Preserve existing runs and weights")
    frozen=read(PROTOCOL)
    assert sha(TRAINER)==frozen["trainer_sha256"]
    assert sha(EXP/"protocol.json")==frozen["research_protocol_sha256"]
    assert sha(DATASET/"manifest.json")==frozen["dataset_manifest_sha256"]
    assert sha(trainer.RUNTIME/"event_joint_v001/model.py")==frozen["model_sha256"]
    args.output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,
        task="joint_full121_deployment",completed=False,exit_code=1,fits_completed=0)
    save(args.output/"run_status.json",status)
    (args.output/"pid.txt").write_text(str(os.getpid())+"\n",encoding="ascii")
    tick=time.perf_counter()
    with (args.output/"console.log").open("x",encoding="utf-8") as log:
      with contextlib.redirect_stdout(trainer.Tee(sys.stdout,log)),contextlib.redirect_stderr(trainer.Tee(sys.stderr,log)):
        try:
            import numpy as np
            import torch
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            cfg=trainer.configuration()
            for field in ("epochs","seed","event_batch_size","optimizer","learning_rate","weight_decay","threads","interop_threads"):
                assert frozen["training"][field]==cfg["training"][field]
            base=trainer.module("joint_deployment_features",trainer.OLD/"code/train_event_decisions.py")
            sys.path.insert(0,str(trainer.RUNTIME))
            _,sources,index,windows,events,local,joint,_=trainer.load_dataset(DATASET)
            allowed=sorted(read(trainer.ALLOWED)["video_ids"])
            supervised_window_indices={p["window_index"] for p in joint["positive_windows"]}|set(joint["background_windows"])
            legal=sorted({i for e in events for i in e["local_rows"]}|set(local["background_indices"])|
                {i for wi in supervised_window_indices for i in windows[wi]["member_rows"]})
            assert len(legal)==8051
            fold=dict(fold_id="full121_deployment",held_out_family=None,train_video_ids=allowed,held_out_video_ids=[],
                train_rows=list(range(len(index))),held_out_rows=[],held_out_window_indices=[],
                train_joint_event_indices=list(range(len(events))),train_background_indices=local["background_indices"],
                train_background_windows=joint["background_windows"],normalization_rows=legal)
            member=membership(events,windows,joint,fold)
            copied=inspect.getsource(fit_deployment).split("    model.eval()",1)[0]
            original=inspect.getsource(trainer.fit_fold).split("    model.eval()",1)[0]
            assert copied.replace("def fit_deployment(","def fit_fold(",1)==original
            save(args.output/"training_plan.json",dict(protocol=frozen,protocol_sha256=sha(PROTOCOL),
                research_protocol_sha256=sha(EXP/"protocol.json"),dataset_manifest_sha256=sha(DATASET/"manifest.json"),
                actual_fits=1,training_video_ids=allowed,normalization_rows=len(legal),
                normalization_membership_sha256=member["normalization_membership_sha256"],
                training_local_events=member["training_local_events"],training_window_events=member["training_window_events"],
                unchanged_training_body_verified=True,training_body_sha256=hashlib.sha256(original.encode()).hexdigest(),
                loss_function_reused="train_joint_events.batch_losses",model_evaluation_runs=0,scoring_runs=0))
            source_paths=[Path(__file__),TRAINER,PROTOCOL,EXP/"protocol.json",trainer.OLD/"code/train_event_decisions.py",trainer.ALLOWED,
                *sorted((trainer.RUNTIME/"event_joint_v001").glob("*.py")),
                *[trainer.OLD/"versions/v001/participant/pingpang/participant/event_decision_v001"/n for n in ("normalization.py","trajectory_features.py")]]
            save(args.output/"source_seal.json",dict(sources_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in source_paths},
                dataset_manifest_sha256=sha(DATASET/"manifest.json"),
                candidate_sources={k:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for k,p in sources.items()},
                python=sys.version,torch_version=torch.__version__))
            with np.load(sources["features"],allow_pickle=False) as archive:
                sequence,summary=archive["sequence"],archive["summary"]
            receipt=fit_deployment(sequence,summary,windows,events,joint,fold,cfg,args.output/"fit",base)
            status["fits_completed"]=1
            save(args.output/"run_status.json",status)
            args.weights.mkdir(parents=True)
            for name in ("model.pt","normalization.json"):
                shutil.copyfile(args.output/"fit"/name,args.weights/name)
                assert sha(args.weights/name)==sha(args.output/"fit"/name)
            result=dict(receipt,source_seal_sha256=sha(args.output/"source_seal.json"),
                protocol_sha256=sha(PROTOCOL),dataset_manifest_sha256=sha(DATASET/"manifest.json"),
                deployment_weights={name:dict(path=(args.weights/name).resolve().relative_to(ROOT).as_posix(),sha256=sha(args.weights/name))
                    for name in ("model.pt","normalization.json")},command=sys.argv,
                started_utc=status["started_utc"],finished_utc=datetime.now(timezone.utc).isoformat(),
                wall_seconds=time.perf_counter()-tick,completed=True,exit_code=0,training_video_count=121,
                full_video_inference_fps=None,official_score=None,public15_used=False,protected33_used=False,network_calls=0)
            save(args.output/"report.json",result)
            save(EXP/"analysis/deployment_fit_v001.json",result)
            status.update(completed=True,exit_code=0)
            print(json.dumps(result,ensure_ascii=False),flush=True)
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

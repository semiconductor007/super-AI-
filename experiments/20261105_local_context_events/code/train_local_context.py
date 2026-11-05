"""Freeze each existing nine-source local expert and fit one contextual correction."""
import argparse
from collections import defaultdict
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

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = EXP / "versions/v001/participant/pingpang"
PROTOCOL = EXP / "protocol_v001.json"
PARENT = ROOT / "experiments/20261105_coverage_aware_events"
DATASET = PARENT / "runs/dataset_v001"
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
OLD_DATA = OLD / "runs/dataset_v002"
OLD_RUN = OLD / "runs/lofo_v001"
PARENT_HELPER = PARENT / "code/train_dense_context.py"
EVALUATOR = EXP / "code/evaluate_local_context.py"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


parent = module("frozen_dense_loss_helper", PARENT_HELPER)
read, save, sha = parent.read, parent.save, parent.sha


def configuration():
    cfg = read(PROTOCOL)
    training = cfg["training"]
    assert cfg["schema"] == "local_context_center_events.v1"
    assert training["fits"] == 10 and training["epochs"] == 80 and training["seed"] == 20261103
    assert training["optimizer"] == "AdamW" and training["learning_rate"] == .001 and training["weight_decay"] == .0001
    assert training["event_batch_size"] == 64 and training["threads"] == 2 and training["interop_threads"] == 1
    assert cfg["model"]["trainable_parameters"] == 9347 and cfg["model"]["total_parameters"] == 22601
    assert training["checkpoint"] == "Fixed last epoch" and training["variants"] == 1
    assert cfg["dataset"]["reuse_exact"] and not cfg["local_base"]["normalization_refit"]
    assert not any(cfg["operations"][name] for name in ("public15_used", "protected33_used", "ssh"))
    return cfg


def runtime_modules():
    sys.path.insert(0, str(RUNTIME))
    from participant.local_context_v001.model import LocalContextModel
    from participant.event_decision_v001 import normalization, trajectory_features
    return LocalContextModel, normalization, trajectory_features


def old_assets(folds, allowed):
    old_index = parent.lines(OLD_DATA / "index.jsonl")
    old_supervision = read(OLD_DATA / "supervision.json")
    old_folds = read(OLD_DATA / "folds.json")["folds"]
    manifest = read(OLD_DATA / "manifest.json")
    for name in ("index.jsonl", "supervision.json", "folds.json"):
        assert sha(OLD_DATA / name) == manifest["output_sha256"][name]
    assert len(old_index) == 8466 and {r["video_id"] for r in old_index} <= allowed
    result = []
    for current, old in zip(folds, old_folds):
        folder = OLD_RUN / "folds" / f"{old['fold_id']:02d}"
        member, receipt = read(folder / "membership.json"), read(folder / "fit_result.json")
        assert member["fold"] == old
        for key in ("fold_id", "held_out_family", "train_video_ids", "held_out_video_ids"):
            assert current[key] == old[key]
        train, held = set(old["train_video_ids"]), set(old["held_out_video_ids"])
        assert not train & held and train | held == allowed
        assert receipt["fold_id"] == old["fold_id"] and receipt["held_out_family"] == old["held_out_family"]
        assert receipt["parameters"] == 13254 and receipt["epochs"] == 80
        for name, key in (("model.pt", "model_sha256"), ("normalization.json", "normalization_sha256"), ("membership.json", "membership_sha256")):
            assert sha(folder / name) == receipt[key]
        bags = [old_supervision["bags"][i] for i in old["train_bag_indices"]]
        legal = sorted({i for b in bags for i in b["indices"]} | set(old["train_background_indices"]))
        assert legal == member["normalization_rows"] and len(legal) == receipt["normalization_rows"]
        assert set(legal) <= set(old["train_rows"]) and not set(legal) & set(old["held_out_rows"])
        assert not set(legal) & set(old_supervision["excluded_indices"])
        assert all(old_index[i]["video_id"] in train for i in legal)
        assert all(old_index[i]["video_id"] in held and old_index[i]["camera_family"] == old["held_out_family"] for i in old["held_out_rows"])
        result.append(dict(fold_id=old["fold_id"], held_out_family=old["held_out_family"],
            folder=folder.relative_to(ROOT).as_posix(), old_model_sha256=receipt["model_sha256"],
            old_normalization_sha256=receipt["normalization_sha256"], old_membership_sha256=receipt["membership_sha256"],
            original_normalization_rows=len(legal), original_normalization_membership_sha256=parent.member_sha(legal),
            old_held_out_rows=old["held_out_rows"], original_train_video_ids=old["train_video_ids"], original_held_out_video_ids=old["held_out_video_ids"]))
    assert len(result) == len(folds) == 10
    return old_index, result


def source_paths(evaluator):
    paths = [Path(__file__).resolve(), PROTOCOL, PARENT_HELPER, parent.PROTOCOL, parent.ALLOWED,
        DATASET / "manifest.json", EXP / "analysis/mechanisms_v001.json", OLD_DATA / "manifest.json",
        OLD_DATA / "index.jsonl", OLD_DATA / "supervision.json", OLD_DATA / "folds.json",
        OLD_RUN / "oof_probabilities.npy", EVALUATOR]
    paths.extend(DATASET / name for name in read(DATASET / "manifest.json")["output_sha256"])
    for package in ("local_context_v001", "event_decision_v001"):
        paths.extend(sorted((RUNTIME / "participant" / package).glob("*.py")))
    for fold in range(10):
        paths.extend(OLD_RUN / "folds" / f"{fold:02d}" / name for name in ("model.pt", "normalization.json", "membership.json", "fit_result.json"))
    paths.extend(evaluator.source_paths())
    return sorted(set(Path(path).resolve() for path in paths))


def prepare_plan(dataset):
    assert dataset.resolve() == DATASET.resolve(), "Reuse frozen dense dataset without rebuilding"
    cfg = configuration()
    assert read(EXP / "analysis/mechanisms_v001.json")["passed"]
    manifest, index, windows, supervision, folds, allowed = parent.load_dataset(dataset)
    _, assets = old_assets(folds, allowed)
    evaluator = module("local_context_evaluation", EVALUATOR)
    planned = []
    for fold, asset in zip(folds, assets):
        bags, background, legal = parent.membership(supervision, fold)
        planned.append(dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
            training_video_ids=fold["train_video_ids"], held_out_video_ids=fold["held_out_video_ids"],
            training_events=len(bags), training_background_rows=len(background), training_supervised_rows=len(legal),
            training_supervised_membership_sha256=parent.member_sha(legal), held_out_rows=len(fold["held_out_rows"]),
            optimizer_steps=80*math.ceil(len(bags)/64), frozen_base=asset))
    sources = source_paths(evaluator)
    return dict(prepared=True, configuration=cfg, protocol_sha256=sha(PROTOCOL), dataset_manifest_sha256=sha(dataset / "manifest.json"),
        dataset_path=dataset.relative_to(ROOT).as_posix(), dataset_counts=manifest["counts"],
        source_sha256={path.relative_to(ROOT).as_posix():sha(path) for path in sources},
        reused_event_loss_function_sha256=hashlib.sha256(inspect.getsource(parent.event_loss_terms).encode()).hexdigest(),
        loss_helper_sha256=sha(PARENT_HELPER), folds=planned, candidates=len(index), windows=len(windows),
        total_parameters=22601, trainable_parameters=9347, frozen_parameters=13254,
        training_fits=0, normalization_fits=0, scoring_runs=0, model_forwards=0,
        old_oof_check="During each fold's one frozen encoding, compare original held8466-row probabilities <=2e-6; never train from oldOOF",
        cache="One fold-specific frozen context288/local-logit cache for all17028 rows, bound to model/norm/dataset SHA; held-source rows never loss centers",
        public15_used=False, protected33_used=False, network_calls=0)


def batch_losses(model, context, base_logits, bags, background):
    import torch
    centers = sorted({i for bag in bags for i in bag["indices"]} | set(background))
    row_map = {i:j for j,i in enumerate(centers)}
    logits = base_logits[centers] + model.context_head(context[centers])
    mil, other = parent.event_loss_terms(logits, [[row_map[i] for i in bag["indices"]] for bag in bags], [bag["class_id"] for bag in bags])
    logp = torch.log_softmax(logits, -1)
    bg_loss = -logp[[row_map[i] for i in background], 2].mean() if background else logits.sum()*0
    loss = .5*((mil+other).mean()+bg_loss)
    return loss, dict(event_mil=float(mil.mean().detach()), other_contact=float(other.mean().detach()),
        background_ce=float(bg_loss.detach()), events=len(bags), background=len(background))


def fit_fold(sequence, summary, index, windows, supervision, fold, asset, old_index, old_probabilities, cfg, out):
    import torch
    model_class, normalization, trajectory_features = runtime_modules()
    out.mkdir(parents=True, exist_ok=False)
    folder = ROOT / asset["folder"]
    norm = read(folder / "normalization.json")
    bags, background, legal = parent.membership(supervision, fold)
    training = cfg["training"]
    torch.manual_seed(training["seed"])
    rng = np.random.default_rng(training["seed"])
    model = model_class().cpu().train()
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["classes"] == ["table_contact", "racket_hit", "background"]
    assert checkpoint["epoch"] == 80 and checkpoint["seed"] == training["seed"]
    model.local.load_state_dict(checkpoint["model_state_dict"], strict=True)
    assert sum(p.numel() for p in model.parameters()) == 22601
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 9347
    assert not model.local.training and all(not p.requires_grad for p in model.local.parameters())
    shutil.copyfile(folder / "normalization.json", out / "normalization.json")
    assert sha(out / "normalization.json") == asset["old_normalization_sha256"]
    save(out / "membership.json", dict(fold=fold, original_base=asset, training_supervised_rows=legal,
        training_supervised_membership_sha256=parent.member_sha(legal), normalization_refitted=False))
    x = torch.from_numpy(normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(trajectory_features.transform(summary, norm["summary"]))
    started = time.perf_counter()
    with torch.no_grad():
        embeddings = torch.cat([model.encode(x[start:start+512],z[start:start+512]) for start in range(0,len(index),512)])
        context = model.context_features(embeddings, [w["member_rows"] for w in windows], [w["center_row_index"] for w in windows]).detach()
        base_logits = model.local_logits(embeddings).detach()
        local_probabilities = torch.softmax(base_logits,-1).numpy()
    encoding_seconds = time.perf_counter()-started
    dense_by_id = {row["candidate_id"]:row["row_index"] for row in index}
    old_held = asset["old_held_out_rows"]
    dense_old_held = [dense_by_id[old_index[i]["candidate_id"]] for i in old_held]
    max_diff = float(np.max(np.abs(local_probabilities[dense_old_held]-old_probabilities[old_held])))
    save(out / "original_oof_check.json", dict(original_held_rows=len(old_held), maximum_absolute_probability_difference=max_diff,
        tolerance=2e-6, passed=max_diff<=2e-6, source="Existing fold-specific frozen encoding, no extra model forward",
        old_model_sha256=asset["old_model_sha256"], old_normalization_sha256=asset["old_normalization_sha256"]))
    assert max_diff <= 2e-6, "Frozen local function differs from original held-source OOF"
    np.savez_compressed(out / "frozen_context.npz", context=context.numpy(), local_logits=base_logits.numpy())
    save(out / "frozen_context_provenance.json", dict(fold_id=fold["fold_id"], rows=len(index), context_dimensions=288,
        old_model_sha256=asset["old_model_sha256"], old_normalization_sha256=asset["old_normalization_sha256"],
        dataset_manifest_sha256=sha(DATASET / "manifest.json"), cache_sha256=sha(out / "frozen_context.npz"),
        encoding_seconds=encoding_seconds, old_oof_only_used_for_held_check=True, training_from_old_oof=False))
    del x,z,embeddings
    optimizer = torch.optim.AdamW(model.context_head.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    batches = math.ceil(len(bags)/64)
    tick = time.perf_counter()
    with (out / "epochs.jsonl").open("x",encoding="utf-8") as log:
        for epoch in range(1,81):
            started = time.perf_counter()
            order = rng.permutation(len(bags))
            bg_batches = np.array_split(rng.permutation(background),batches)
            sums = defaultdict(float)
            for batch,start in enumerate(range(0,len(bags),64)):
                selected_bags = [bags[i] for i in order[start:start+64]]
                optimizer.zero_grad(set_to_none=True)
                loss,m = batch_losses(model,context,base_logits,selected_bags,bg_batches[batch].tolist())
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                sums["event_mil"] += m["event_mil"]*m["events"]
                sums["other_contact"] += m["other_contact"]*m["events"]
                sums["background_ce"] += m["background_ce"]*m["background"]
            log.write(json.dumps(dict(epoch=epoch,event_mil=sums["event_mil"]/len(bags),other_contact=sums["other_contact"]/len(bags),
                background_ce=sums["background_ce"]/len(background),optimizer_steps=epoch*batches,epoch_seconds=time.perf_counter()-started))+"\n")
            log.flush()
            if epoch%20 == 0:
                print(f"local context fold {fold['fold_id']} epoch {epoch}/80, elapsed {time.perf_counter()-tick:.1f}s",flush=True)
    fit_seconds = time.perf_counter()-tick
    assert all(torch.equal(value,checkpoint["model_state_dict"][name]) for name,value in model.local.state_dict().items())
    assert all(parameter.grad is None for parameter in model.local.parameters())
    model.eval()
    held = np.asarray(fold["held_out_rows"],dtype=np.int64)
    with torch.no_grad():
        corrected = base_logits[held]+model.context_head(context[held])
        corrected_probs = torch.softmax(corrected,-1).numpy()
    local_logits = base_logits[held].numpy()
    torch.save(dict(model_state_dict=model.state_dict(),classes=["table_contact","racket_hit","background"],
        architecture="LocalContextModel",seed=training["seed"],epoch=80,held_out_family=fold["held_out_family"],
        old_model_sha256=asset["old_model_sha256"],normalization_refitted=False),out / "model.pt")
    for name,value in (("held_rows.npy",held),("held_out_probabilities.npy",corrected_probs),
        ("held_out_logits.npy",corrected.numpy()),("held_out_local_probabilities.npy",local_probabilities[held]),("held_out_local_logits.npy",local_logits)):
        np.save(out/name,value)
    result = dict(fold_id=fold["fold_id"],held_out_family=fold["held_out_family"],training_events=len(bags),
        training_background_rows=len(background),training_supervised_rows=len(legal),normalization_rows=asset["original_normalization_rows"],
        held_out_rows=len(held),epochs=80,seed=training["seed"],optimizer_steps=80*batches,fit_seconds=fit_seconds,
        frozen_encoding_seconds=encoding_seconds,original_oof_probability_max_abs_diff=max_diff,
        old_model_sha256=asset["old_model_sha256"],old_normalization_sha256=asset["old_normalization_sha256"],
        old_membership_sha256=asset["old_membership_sha256"],local_weights_exactly_unchanged=True,
        parameters=22601,trainable_parameters=9347,normalization_fits=0,
        model_sha256=sha(out/"model.pt"),normalization_sha256=sha(out/"normalization.json"),membership_sha256=sha(out/"membership.json"),
        frozen_context_sha256=sha(out/"frozen_context.npz"),epochs_log_sha256=sha(out/"epochs.jsonl"))
    save(out/"fit_result.json",result)
    return held,local_logits,local_probabilities[held],corrected.numpy(),corrected_probs,result


def execute(dataset,out,prepared_plan):
    import torch
    plan = read(prepared_plan)
    for name,digest in plan["source_sha256"].items():
        assert sha(ROOT/name)==digest,"Prepared source changed: "+name
    cfg = configuration()
    _,index,windows,supervision,folds,allowed = parent.load_dataset(dataset)
    old_index,assets = old_assets(folds,allowed)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    save(out/"training_plan.json",plan)
    save(out/"source_seal.json",dict(source_sha256=plan["source_sha256"],dataset_manifest_sha256=sha(dataset/"manifest.json"),
        torch_version=torch.__version__,python=sys.version))
    with np.load(dataset/"features.npz",allow_pickle=False) as archive:
        sequence,summary=archive["sequence"],archive["summary"]
    old_probs=np.load(OLD_RUN/"oof_probabilities.npy",allow_pickle=False)
    assert old_probs.shape==(8466,3)
    arrays={name:np.full((len(index),3),np.nan,dtype=np.float32) for name in ("local_logits","local_probabilities","logits","probabilities")}
    seen,receipts=np.zeros(len(index),dtype=np.int32),[]
    for fold,asset in zip(folds,assets):
        held,ll,lp,cl,cp,receipt=fit_fold(sequence,summary,index,windows,supervision,fold,asset,old_index,old_probs,cfg,out/"folds"/f"{fold['fold_id']:02d}")
        for name,value in (("local_logits",ll),("local_probabilities",lp),("logits",cl),("probabilities",cp)):
            arrays[name][held]=value
        seen[held]+=1
        receipts.append(receipt)
        status=read(out/"run_status.json");status["fits_completed"]=len(receipts);save(out/"run_status.json",status)
        print(f"fold {fold['fold_id']} complete: fit {receipt['fit_seconds']:.1f}s",flush=True)
    assert np.all(seen==1) and all(np.isfinite(value).all() for value in arrays.values())
    for name,value in arrays.items():
        np.save(out/f"oof_{name}.npy",value)
    evaluator=module("local_context_evaluation",EVALUATOR)
    evaluation=evaluator.evaluate(out,index,arrays["local_probabilities"],arrays["probabilities"],allowed)
    report=dict(protocol_sha256=sha(PROTOCOL),dataset_manifest_sha256=sha(dataset/"manifest.json"),prepared_plan_sha256=sha(prepared_plan),
        source_seal_sha256=sha(out/"source_seal.json"),fits=receipts,training_fits=10,normalization_fits=0,final_full121_fit=False,
        evaluation=evaluation,public15_used=False,protected33_used=False,network_calls=0)
    save(out/"report.json",report);save(EXP/"analysis/comparison_v001.json",report)
    print(json.dumps(dict(training_fits=10,normalization_fits=0,completed=True),ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-plan",action="store_true");mode.add_argument("--execute",action="store_true")
    parser.add_argument("--dataset",type=Path,default=DATASET);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--prepared-plan",type=Path)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Preserve existing output; no automatic rerun")
    if args.prepare_plan:
        plan=prepare_plan(args.dataset);save(args.output,plan)
        print(json.dumps(dict(prepared=True,training_fits=0,normalization_fits=0,folds=10,
            parameters=22601,trainable=9347,plan_sha256=sha(args.output))),flush=True)
        return 0
    if args.prepared_plan is None:parser.error("--execute requires --prepared-plan")
    args.output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=None,fits_completed=0)
    save(args.output/"run_status.json",status);(args.output/"pid.txt").write_text(str(os.getpid())+"\n",encoding="ascii")
    tick,code=time.perf_counter(),1
    with (args.output/"console.log").open("x",encoding="utf-8") as log:
      with contextlib.redirect_stdout(parent.Tee(sys.stdout,log)),contextlib.redirect_stderr(parent.Tee(sys.stderr,log)):
        try:
            execute(args.dataset,args.output,args.prepared_plan);code=0
        except BaseException:
            traceback.print_exc()
        finally:
            status=read(args.output/"run_status.json")
            status.update(completed=code==0,exit_code=code,ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-tick)
            save(args.output/"run_status.json",status);(args.output/"exit_code.txt").write_text(str(code)+"\n",encoding="ascii")
    return code


if __name__=="__main__":
    raise SystemExit(main())

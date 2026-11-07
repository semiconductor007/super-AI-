"""One fixed addition of cross-window evidence to the existing geometry head."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DATA = ROOT/"experiments/20261105_coverage_aware_events/runs/dataset_v001"
PREVIOUS = ROOT/"experiments/20261106_streaming_3d_restore"
INVENTORY = EXP/"runs/consistency_inventory_v001"
MODULE = EXP/"versions/v001/participant/pingpang/participant/geometry_consistency_v001/model.py"
LOSS_HELPER = ROOT/"experiments/20261105_coverage_aware_events/code/train_dense_context.py"
PLAN = EXP/"consistency_protocol_v001.json"
FEATURES_SOURCE = MODULE.with_name("features.py")
PARENT_HEAD = ROOT/"experiments/20261107_geometry_decision_rethink"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def inputs():
    allowed = set(read(ROOT/"experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    prior = read(PREVIOUS/"runs/cached_fusion_v002/input_seal.json")
    receipt = read(ROOT/"experiments/20261105_coverage_aware_events/analysis/combined_runtime_v002.json")
    assert receipt["passed"] and not receipt["protected33_used"]
    assert {r["video_id"] for r in receipt["videos"]} == allowed and len(allowed) == 121
    paths = dict(inventory=INVENTORY/"all_inferred_windows.jsonl", schema=INVENTORY/"schema.json",
        supervision=DATA/"supervision.json", folds=DATA/"folds.json",
        branches=ROOT/"experiments/20261105_coverage_aware_events/runs/combined_runtime_v001/predictions.jsonl",
        nominations=PREVIOUS/"runs/cached_fusion_v002/3d_nominations.json",
        timeline=ROOT/"experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json",
        scorer=ROOT/"experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py",
        old2d=ROOT/"experiments/20261105_coverage_aware_events/runs/lofo_v001/evaluation/window_dense_union/strict.json",
        old3d=PREVIOUS/"runs/cached_fusion_v002/strict.json",
        parent_head=PARENT_HEAD/"runs/geometry_prototype_v002/report.json",
        parent_head_strict=PARENT_HEAD/"runs/geometry_prototype_v002/strict.json")
    manifest = read(DATA/"manifest.json")
    for name in ("supervision", "folds"):
        assert sha(paths[name]) == manifest["output_sha256"][paths[name].name]
    for name in ("branches", "timeline", "scorer", "old2d"):
        assert sha(paths[name]) == prior["inputs"][paths[name].relative_to(ROOT).as_posix()]
    rows = lines(paths["inventory"])
    assert len(rows) == 7574 and all(r["video_id"] in allowed for r in rows)
    supervision, folds = read(paths["supervision"]), read(paths["folds"])["folds"]
    assert all(b["video_id"] in allowed for b in supervision["bags"])
    assert set().union(*(set(f["held_out_video_ids"]) for f in folds)) == allowed
    row_by_dense = {r["dense_row_index"]: i for i, r in enumerate(rows)}
    assert len(row_by_dense) == len(rows)
    bags = [dict(**{k:v for k,v in b.items() if k != "indices"},
                 indices=[row_by_dense[i] for i in b["indices"]])
            for b in supervision["bags"] if set(b["indices"]) <= set(row_by_dense)]
    background = [row_by_dense[i] for i in supervision["background_indices"] if i in row_by_dense]
    return allowed, paths, rows, bags, background, folds


def prepare():
    allowed, paths, rows, bags, background, folds = inputs()
    model = module("geometry_linear", MODULE)
    x = model.matrix(rows)
    plans = []
    for f in folds:
        training, held = set(f["train_video_ids"]), set(f["held_out_video_ids"])
        assert not training & held and training | held == allowed
        train_bags = [b for b in bags if b["video_id"] in training]
        train_bg = [i for i in background if rows[i]["video_id"] in training]
        plans.append(dict(fold_id=f["fold_id"], held_family=f["held_out_family"],
            held_rows=sum(r["video_id"] in held for r in rows),
            train_bags=dict(Counter(b["kind"] for b in train_bags)), train_background=len(train_bg)))
    assert Counter(b["kind"] for b in bags) == {"table_contact":267,"racket_hit":220}
    plan = dict(schema="geometry_consistency.linear_source_held_out.v1", created_utc=datetime.now(timezone.utc).isoformat(),
        hypothesis="Add fixed cross-window estimates of the same native instant to the previous head; all other training and selection choices unchanged",
        feature_names=model.FEATURES, feature_count=len(model.FEATURES), parameters=3*(2*len(model.FEATURES)+1),
        model="Affine three-class head, no hidden layer; per-feature missing flags",
        training=dict(epochs=200, seed=20261107, optimizer="AdamW", learning_rate=.02, weight_decay=.01,
            threads=2, normalization="Legal training-fold complete bags and background only; missing mean imputation and z clipping [-5,5]",
            loss="Equal source means of 0.5*(event max-MIL plus opposite-contact exclusion)+0.5*background NLL",
            checkpoint="fixed final epoch", variants=1, hyperparameter_search=False),
        selection=dict(pool="Current final 2D plus original 360 geometry nominations only",
            geometry_admission="learned table probability strictly exceeds hit and background",
            priority="Same-frame selected 2D support, then independent admitted geometry, then unchanged 2D",
            within_geometry="learned table-versus-best-other margin, not absolute estimated height",
            minimum_separation_seconds=.08, exact_2d_when_no_geometry=True,
            base_2d_score_used_in_geometry_training=False, learned_score_combiner=False),
        counts=dict(geometry_windows=len(rows), videos=len({r['video_id'] for r in rows}),
            geometry_sources=len({r['camera_family'] for r in rows}), full_bags=dict(Counter(b['kind'] for b in bags)),
            legal_background=len(background)), folds=plans,
        input_sha256={k:sha(p) for k,p in paths.items()},
        sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__), MODULE, LOSS_HELPER, FEATURES_SOURCE, EXP/"code/build_consistency.py")},
        public15_used=False, protected33_used=False, full_runtime_fps=None,
        interpretation="Exploratory repeated-development source-held-out result, not independent blind test. Geometry available in 6 sources; 4 retain 2D. No assumption of calibrated height or probabilities.")
    save(PLAN, plan)
    print(json.dumps({"prepared":True,"counts":plan["counts"],"parameters":plan["parameters"]}))


def execute(out):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    allowed, paths, rows, bags, background, folds = inputs()
    plan = read(PLAN)
    assert all(sha(paths[k]) == v for k,v in plan["input_sha256"].items())
    assert all(sha(ROOT/k) == v for k,v in plan["sources"].items())
    model = module("geometry_linear", MODULE)
    helper = module("parent_dense_training", LOSS_HELPER)
    raw = model.matrix(rows)
    oof = np.full((len(rows), 3), np.nan)
    fit_reports = []
    for f in folds:
        held = [i for i,r in enumerate(rows) if r["video_id"] in f["held_out_video_ids"]]
        if not held:
            fit_reports.append(dict(fold_id=f["fold_id"], status="no_geometry_held_rows", training_fits=0))
            continue
        begin = time.perf_counter()
        train_bags = [b for b in bags if b["video_id"] in f["train_video_ids"]]
        bg = [i for i in background if rows[i]["video_id"] in f["train_video_ids"]]
        legal = sorted({i for b in train_bags for i in b["indices"]} | set(bg))
        assert not set(legal) & set(held)
        observed = np.isfinite(raw[legal]); count = observed.sum(axis=0)
        mean = np.where(observed, raw[legal], 0.).sum(axis=0)/np.maximum(count,1)
        variance = np.where(observed, (raw[legal]-mean)**2, 0.).sum(axis=0)/np.maximum(count,1)
        normalizer = dict(mean=mean.tolist(), scale=np.maximum(np.sqrt(variance),1e-5).tolist())
        x = torch.from_numpy(model.normalize(raw, normalizer))
        torch.manual_seed(plan["training"]["seed"])
        head = torch.nn.Linear(x.shape[1],3)
        torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.02, weight_decay=.01)
        groups = sorted({rows[i]["camera_family"] for i in legal})
        grouped = [(g,[b for b in train_bags if rows[b["indices"][0]]["camera_family"] == g],
                    [i for i in bg if rows[i]["camera_family"] == g]) for g in groups]
        losses = []
        for epoch in range(200):
            optimizer.zero_grad(); logits = head(x); source_losses = []
            for _, event_bags, negatives in grouped:
                assert event_bags and negatives
                mil, other = helper.event_loss_terms(logits, [b["indices"] for b in event_bags],
                                                     [b["class_id"] for b in event_bags])
                source_losses.append(.5*(mil+other).mean()-.5*torch.log_softmax(logits[negatives],-1)[:,2].mean())
            loss = torch.stack(source_losses).mean()
            if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
            loss.backward(); optimizer.step()
            if epoch % 20 == 0 or epoch == 199: losses.append(dict(epoch=epoch+1, training_loss=float(loss.detach())))
        weights = dict(feature_names=model.FEATURES, normalizer=normalizer,
            weight=head.weight.detach().numpy().tolist(), bias=head.bias.detach().numpy().tolist())
        probability = model.probabilities(raw[held],weights)
        with torch.inference_mode(): expected = torch.softmax(head(x[held]),-1).numpy()
        assert np.max(np.abs(probability-expected)) < 2e-6
        oof[held] = probability
        report = dict(fold_id=f["fold_id"], held_family=f["held_out_family"], held_row_count=len(held),
            train_legal_rows=len(legal), train_bags=dict(Counter(b["kind"] for b in train_bags)),
            train_sources=groups, held_source_used_in_fit=False, train_background=len(bg),
            training_fits=1, epochs=200, seconds=time.perf_counter()-begin, losses=losses)
        save(out/"folds"/str(f["fold_id"])/"weights.json",weights)
        save(out/"folds"/str(f["fold_id"])/"membership.json",dict(legal_rows=legal,held_rows=held,**report))
        fit_reports.append(report)
        print(json.dumps({k:v for k,v in report.items() if k != "losses"}),flush=True)
    assert np.isfinite(oof).all()
    np.save(out/"oof_geometry_probabilities.npy",oof)
    branches = {r["video_id"]:r for r in lines(paths["branches"])}
    nominations = {vid:[] for vid in allowed}
    for r in read(paths["nominations"]):
        assert r["video_id"] in allowed
        nominations[r["video_id"]].append(r)
    probabilities_by_video = {vid:{} for vid in allowed}
    for row,p in zip(rows,oof): probabilities_by_video[row["video_id"]][row["native_frame_id"]] = p
    predictions, decisions = [], []
    for vid in sorted(allowed):
        events, decision = model.choose(branches[vid],nominations[vid],probabilities_by_video[vid])
        if decision["fallback"]: assert events is branches[vid]["union"]
        predictions.extend(dict(**{k:v for k,v in e.items() if k not in {"clip_id","native_frame_id"}},
                                clip_id=vid,native_frame_id=e["frame_id"]) for e in events)
        decisions.append(dict(video_id=vid,output_events=len(events),**decision))
    scorer = module("frozen_timeline",paths["scorer"])
    timeline = read(paths["timeline"])
    result = scorer.evaluate(timeline,predictions,0.)
    assert result["eligible_positive_events"] == 680
    save(out/"predictions.json",predictions);save(out/"strict.json",result)
    before, old3d = read(paths["old2d"]), read(paths["old3d"])
    parent_head = read(paths["parent_head_strict"])
    old_hits, old3d_hits, new_hits = ({p["event_id"] for p in r["matching"]["pairs"]}
                                    for r in (before,old3d,result))
    def compact(r):
        return dict(metrics=r["metrics_on_evaluable_regions"], per_source=r["per_camera_family"],
                    macro_f1=sum(v["f1"] for v in r["per_camera_family"])/len(r["per_camera_family"]))
    summary = dict(completed=True, protocol_sha256=sha(PLAN), prototype=compact(result),
        baseline_2d=compact(before), prior_3d=compact(old3d), parent_geometry_head=compact(parent_head),
        recovered_vs_2d=sorted(new_hits-old_hits),lost_vs_2d=sorted(old_hits-new_hits),
        old18_recovered_retained=sorted((old3d_hits-old_hits)&new_hits),
        old18_recovered_lost=sorted((old3d_hits-old_hits)-new_hits),
        folds=fit_reports, decisions=decisions, training_fits=sum(f["training_fits"] for f in fit_reports),
        scoring_runs=1, public15_used=False, protected33_used=False, full_video_inference_runs=0,
        pretrained_model_forwards=0, ssh=False, deployment_weights_fitted=False,
        full_inference_fps=None, input_sha256=plan["input_sha256"], prediction_sha256=sha(out/"predictions.json"),
        limitations=["Repeated development source leave-out, not independent generalization",
          "Six sources have geometry; two dominate complete positive bags",
          "No learned 2D scores entered training; fixed joint priority is not calibrated probability fusion",
          "Candidate pool remains original 3D nominations plus final 2D; outside-pool recall unresolved",
          "Overlapping windows are correlated context, not independent physical measurements",
          "No new spatial calculation, no coordinate score and no runtime speed claim"])
    save(out/"report.json",summary);save(EXP/"analysis/consistency_prototype_v001.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--run-name",default="consistency_prototype_v001");args=parser.parse_args()
    if args.prepare: prepare(); return
    if Path(args.run_name).name != args.run_name: raise ValueError("Expected local run name")
    out=EXP/"runs"/args.run_name;out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();status=dict(started_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,completed=False,exit_code=1)
    try:
        report=execute(out);status.update(completed=True,exit_code=0)
        print(json.dumps(dict(metrics=report["prototype"]["metrics"],
              retained_old18=len(report["old18_recovered_retained"]),
              recovered=len(report["recovered_vs_2d"]),lost=len(report["lost_vs_2d"]))))
    except BaseException:
        status["error"]=traceback.format_exc();raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-started)
        save(out/"run_status.json",status);(out/"exit_code.txt").write_text(str(status["exit_code"])+"\n")


if __name__ == "__main__": main()

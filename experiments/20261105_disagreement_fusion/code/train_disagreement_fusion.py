"""One fixed nested-source LOFO fit of the residual independent-expert arbiter."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = EXP / "versions/v001/participant/pingpang"
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
DATA = OLD / "runs/dataset_v002"
WINDOW = ROOT / "experiments/20261104_event_presence_location"
PREVIOUS = ROOT / "experiments/20261105_joint_event_context/runs/lofo_resume_v001"
CROSSFIT = EXP / "runs/expert_crossfit_v001"
CROSSPLAN = EXP / "analysis/expert_crossfit_plan_v001.json"
ZERO = EXP / "analysis/zero_residual_v001.json"
TEST_FEATURES = EXP / "runs/zero_residual_v001/features.npz"
PROTOCOL = EXP / "fusion_protocol_v001.json"
ALLOWED = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
TIMELINE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def member_sha(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()


def configuration():
    cfg = read(PROTOCOL)
    assert cfg["training"] == dict(outer_fits=10, epochs=80, seed=20261103, optimizer="AdamW",
        learning_rate=.001, weight_decay=.0001, threads=2, interop_threads=1,
        checkpoint="Fixed last epoch, one candidate, no sweep")
    assert cfg["model"]["parameters"] == 483 and cfg["features"]["dimensions"] == 26
    assert cfg["supervision"]["event_bags"] == 1076 and cfg["supervision"]["known_background_rows"] == 5306
    assert cfg["supervision"]["total_loss"] == "0.5mean_event_maxMIL +0.5mean_backgroundCE"
    return cfg


def load_dataset():
    index = [json.loads(s) for s in (DATA / "index.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    windows = read(WINDOW / "runs/dataset_v001/windows.json")
    supervision, folds = read(DATA / "supervision.json"), read(DATA / "folds.json")["folds"]
    allowed = set(read(ALLOWED)["video_ids"])
    assert len(allowed) == 121 and len(index) == len(windows) == 8466 and len(folds) == 10
    assert len(supervision["bags"]) == 1076 and len(supervision["background_indices"]) == 5306
    assert dict(Counter(b["class_id"] for b in supervision["bags"])) == {0: 595, 1: 481}
    legal = {i for b in supervision["bags"] for i in b["indices"]} | set(supervision["background_indices"])
    assert len(legal) == 8051 and len(set(range(8466))-legal) == 415
    assert [r["row_index"] for r in index] == list(range(8466))
    assert [w["window_index"] for w in windows] == list(range(8466))
    assert {r["video_id"] for r in index} <= allowed
    assert {w["video_id"] for w in windows} <= allowed
    video_folds = {}
    for fold in folds:
        assert set(fold["train_video_ids"]) | set(fold["held_out_video_ids"]) == allowed
        assert set(fold["train_video_ids"]).isdisjoint(fold["held_out_video_ids"])
        for vid in fold["held_out_video_ids"]:
            assert vid not in video_folds
            video_folds[vid] = fold["fold_id"]
        assert all(index[i]["camera_family"] == fold["held_out_family"] for i in fold["held_out_rows"])
        membership(supervision, fold)
    return index, windows, supervision, folds, allowed, video_folds


def membership(supervision, fold):
    bags = [supervision["bags"][i] for i in fold["train_bag_indices"]]
    bg = fold["train_background_indices"]
    legal = sorted({i for b in bags for i in b["indices"]} | set(bg))
    assert set(legal) <= set(fold["train_rows"]) and not set(legal) & set(fold["held_out_rows"])
    assert bags and bg
    return bags, bg, legal


def validated_crossplan(folds):
    plan = read(CROSSPLAN)
    assert plan["protocol_sha256"] == sha(EXP / "expert_crossfit_protocol_v001.json")
    assert len(plan["sets"]) == 12 and len(plan["outer_assemblies"]) == 10
    entries = {e["set_id"]: e for e in plan["sets"]}
    A, B = set(range(0, 10, 2)), set(range(1, 10, 2))
    for e in entries.values():
        assert set(e["prediction_source_fold_ids"]) == set(range(10))-set(e["training_source_fold_ids"])
        assert sha(ROOT / e["membership_path"]) == e["membership_sha256"]
    assemblies = {a["outer_held_out_fold_id"]: a for a in plan["outer_assemblies"]}
    for fold in folds:
        h = fold["fold_id"]
        side, other, group, other_group = ("A", "B", A, B) if h in A else ("B", "A", B, A)
        expected = [{"expert_set": f"{side}_without_{h:02d}", "score_source_fold_ids": sorted(other_group)},
            {"expert_set": other, "score_source_fold_ids": sorted(group-{h})}]
        assert assemblies[h]["arbiter_training_parts"] == expected
        seen = set()
        for part in expected:
            e = entries[part["expert_set"]]
            ids = set(part["score_source_fold_ids"])
            assert h not in e["training_source_fold_ids"] and h not in ids
            assert ids <= set(e["prediction_source_fold_ids"]) and not ids & seen
            seen |= ids
        assert seen == set(range(10))-{h}
    return plan, entries, assemblies


def source_paths():
    return [Path(__file__), PROTOCOL, EXP / "expert_crossfit_protocol_v001.json", CROSSPLAN, ALLOWED,
        DATA / "manifest.json", DATA / "index.jsonl", DATA / "supervision.json", DATA / "folds.json",
        WINDOW / "runs/dataset_v001/manifest.json", WINDOW / "runs/dataset_v001/windows.json", SCORER,
        *sorted((RUNTIME / "participant/event_disagreement_v001").glob("*.py")),
        RUNTIME / "participant/event_decision_v001/selection.py",
        RUNTIME / "participant/event_window_v001/selection.py",
        RUNTIME / "participant/event_union_v001/runtime.py"]


def prepare_plan():
    cfg = configuration()
    index, windows, supervision, folds, allowed, _ = load_dataset()
    crossplan, _, assemblies = validated_crossplan(folds)
    planned = []
    for fold in folds:
        bags, bg, legal = membership(supervision, fold)
        planned.append(dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
            training_video_ids=fold["train_video_ids"], held_out_video_ids=fold["held_out_video_ids"],
            training_events=len(bags), training_background_rows=len(bg),
            normalization_rows=len(legal), normalization_membership_sha256=member_sha(legal),
            held_out_rows=len(fold["held_out_rows"]), assembly=assemblies[fold["fold_id"]],
            epochs=80, seed=20261103, optimizer_steps=80*math.ceil(len(bags)/64)))
    paths = source_paths()
    assert (RUNTIME / "participant/event_disagreement_v001/features.py").exists()
    assert (RUNTIME / "participant/event_disagreement_v001/model.py").exists()
    return dict(schema="residual_fusion_training_plan.v1", prepared=True,
        prepared_utc=datetime.now(timezone.utc).isoformat(), configuration=cfg,
        protocol_sha256=sha(PROTOCOL), crossfit_plan_sha256=sha(CROSSPLAN),
        sources_sha256={relative(p): sha(p) for p in paths},
        candidates=len(index), windows=len(windows), videos=len(allowed), legal_normalization_full_pool=8051,
        folds=planned, required_completed_expert_fits=24,
        execution_dependencies=[relative(CROSSFIT / "report.json"), relative(ZERO), relative(TEST_FEATURES)],
        outer_test_features="Existing original nine-source expert OOF from zero-residual receipt only on held source",
        training_features="Nested source crossfit; every generating expert excludes the outer held source and its own predicted source",
        training_fits=0, scoring_runs=0, public15_used=False, protected33_used=False)


def runtime_modules():
    sys.path.insert(0, str(RUNTIME))
    from participant.event_disagreement_v001 import features
    from participant.event_disagreement_v001.model import ResidualFusionModel
    from participant.event_decision_v001.selection import select_events
    return features, ResidualFusionModel, select_events


def load_pair(entry, index, windows):
    """Read a completed set once; selection of permitted score sources is later explicit."""
    arrays, provenance = {}, {}
    for expert in ("old", "window"):
        directory = CROSSFIT / "sets" / entry["set_id"] / expert
        receipt_path = directory / "crossfit_receipt.json"
        receipt = read(receipt_path)
        assert receipt["completed"] and receipt["membership_sha256"] == entry["membership_sha256"]
        assert receipt["training_source_fold_ids"] == entry["training_source_fold_ids"]
        assert receipt["prediction_source_fold_ids"] == entry["prediction_source_fold_ids"]
        needed = ["held_rows.npy"] + (["probabilities.npy"] if expert == "old" else
            ["held_window_indices.npy", "held_out_presence_probabilities.npy", "held_out_location_logits.npy"])
        for filename in needed:
            assert sha(directory / filename) == receipt["output_sha256"][filename]
            arrays[expert+"/"+filename] = np.load(directory / filename, allow_pickle=False)
        provenance[expert] = dict(path=relative(receipt_path), sha256=sha(receipt_path),
            model_sha256=receipt["fit"]["model_sha256"], normalization_sha256=receipt["fit"]["normalization_sha256"],
            output_sha256={n: receipt["output_sha256"][n] for n in needed})
    old_rows, window_rows = arrays["old/held_rows.npy"], arrays["window/held_rows.npy"]
    expected_rows = [i for i, r in enumerate(index) if r["video_id"] in entry["prediction_video_ids"]]
    expected_windows = [i for i, w in enumerate(windows) if w["video_id"] in entry["prediction_video_ids"]]
    assert old_rows.tolist() == window_rows.tolist() == expected_rows
    assert arrays["window/held_window_indices.npy"].tolist() == expected_windows
    old = np.full((len(index), 3), np.nan, dtype=np.float64)
    location = np.full((len(index), 2), np.nan, dtype=np.float64)
    presence = np.full((len(windows), 3), np.nan, dtype=np.float64)
    old[old_rows] = arrays["old/probabilities.npy"]
    location[window_rows] = arrays["window/held_out_location_logits.npy"]
    presence[expected_windows] = arrays["window/held_out_presence_probabilities.npy"]
    assert np.isfinite(old[old_rows]).all() and np.isfinite(location[window_rows]).all() and np.isfinite(presence[expected_windows]).all()
    return dict(old=old, presence=presence, location=location, provenance=provenance)


def build_training_features(fold, assembly, entries, pair_cache, index, windows, video_folds, features_module):
    raw = np.full((len(index), 26), np.nan, dtype=np.float64)
    base = np.full((len(index), 3), np.nan, dtype=np.float64)
    seen = np.zeros(len(index), dtype=np.int32)
    by_video, windows_by_video = defaultdict(list), defaultdict(list)
    for r in index:
        by_video[r["video_id"]].append(r)
    for w in windows:
        windows_by_video[w["video_id"]].append(w)
    provenance = []
    for part in assembly["arbiter_training_parts"]:
        name = part["expert_set"]
        if name not in pair_cache:
            pair_cache[name] = load_pair(entries[name], index, windows)
        pair = pair_cache[name]
        videos = sorted(vid for vid, fid in video_folds.items() if fid in part["score_source_fold_ids"])
        assert set(videos) <= set(fold["train_video_ids"])
        for vid in videos:
            rows, vid_windows = by_video[vid], windows_by_video[vid]
            if not rows:
                assert not vid_windows
                continue
            ids = [r["row_index"] for r in rows]
            wids = [w["window_index"] for w in vid_windows]
            remap = {g: i for i, g in enumerate(ids)}
            local_rows = [dict(r, row_index=i) for i, r in enumerate(rows)]
            local_windows = [dict(w, center_row_index=remap[w["center_row_index"]],
                member_rows=[remap[j] for j in w["member_rows"]]) for w in vid_windows]
            x, b, _ = features_module.build_features(local_rows, local_windows, pair["old"][ids],
                pair["presence"][wids], pair["location"][ids])
            assert x.shape == (len(ids), 26) and b.shape == (len(ids), 3)
            raw[ids], base[ids] = x, b
            seen[ids] += 1
        provenance.append(dict(**part, training_source_fold_ids=entries[name]["training_source_fold_ids"],
            score_video_ids=videos, receipts=pair["provenance"]))
    assert np.all(seen[fold["train_rows"]] == 1) and np.all(seen[fold["held_out_rows"]] == 0)
    assert np.isfinite(raw[fold["train_rows"]]).all() and np.isfinite(base[fold["train_rows"]]).all()
    return raw, base, provenance


def batch_loss(model, x, base, bags, background):
    import torch
    selected = sorted({i for b in bags for i in b["indices"]} | set(background))
    remap = {i: j for j, i in enumerate(selected)}
    logits = base[selected] + model(x[selected]).to(torch.float64)
    logp = torch.log_softmax(logits, dim=-1)
    width = max(len(b["indices"]) for b in bags)
    padded = np.zeros((len(bags), width), dtype=np.int64)
    mask = np.zeros_like(padded, dtype=bool)
    for i, b in enumerate(bags):
        n = len(b["indices"])
        padded[i, :n] = [remap[j] for j in b["indices"]]
        mask[i, :n] = True
    classes = torch.tensor([b["class_id"] for b in bags], dtype=torch.long)
    gathered = logp[torch.from_numpy(padded), classes[:, None]].masked_fill(~torch.from_numpy(mask), -torch.inf)
    event_loss = -gathered.max(dim=1).values.mean()
    background_loss = -logp[[remap[j] for j in background], 2].mean() if background else logits.sum()*0
    return .5*(event_loss+background_loss), event_loss, background_loss


def fit_fold(raw, base, supervision, fold, cfg, features_module, model_class, provenance, out):
    import torch
    out.mkdir(parents=True)
    bags, background, legal = membership(supervision, fold)
    held = np.asarray(fold["held_out_rows"], dtype=np.int64)
    statistics = features_module.fit_statistics(raw[legal])
    x = torch.from_numpy(features_module.transform(raw, statistics))
    base_tensor = torch.from_numpy(base)
    assert x.dtype == torch.float32 and base_tensor.dtype == torch.float64
    torch.manual_seed(cfg["training"]["seed"])
    rng = np.random.default_rng(cfg["training"]["seed"])
    model = model_class().cpu().train()
    assert sum(p.numel() for p in model.parameters()) == 483
    with torch.no_grad():
        assert torch.count_nonzero(model(x[:32])).item() == 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    batches = math.ceil(len(bags)/64)
    begin = time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, 81):
            order = rng.permutation(len(bags))
            negative_batches = np.array_split(rng.permutation(background), batches)
            event_sum = background_sum = 0.
            for batch, start in enumerate(range(0, len(bags), 64)):
                selected_bags = [bags[i] for i in order[start:start+64]]
                negative = negative_batches[batch].tolist()
                optimizer.zero_grad(set_to_none=True)
                loss, event_loss, background_loss = batch_loss(model, x, base_tensor, selected_bags, negative)
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                event_sum += float(event_loss.detach())*len(selected_bags)
                background_sum += float(background_loss.detach())*len(negative)
            log.write(json.dumps(dict(epoch=epoch, event_max_mil=event_sum/len(bags),
                background_ce=background_sum/len(background), optimizer_steps=epoch*batches))+"\n")
            log.flush()
    fit_seconds = time.perf_counter()-begin
    model.eval()
    begin = time.perf_counter()
    with torch.inference_mode():
        logits = base_tensor[held] + model(x[held]).to(torch.float64)
        probabilities = torch.softmax(logits, -1).numpy()
        logits = logits.numpy()
    infer_seconds = time.perf_counter()-begin
    torch.save(dict(model_state_dict=model.state_dict(), classes=["table_contact", "racket_hit", "background"],
        feature_names=list(features_module.FEATURE_NAMES), seed=20261103, epoch=80), out / "model.pt")
    save(out / "normalization.json", statistics)
    save(out / "membership.json", dict(fold=fold, normalization_rows=legal,
        normalization_membership_sha256=member_sha(legal), nested_feature_provenance=provenance,
        outer_test_feature_path=relative(TEST_FEATURES), outer_test_feature_sha256=sha(TEST_FEATURES)))
    result = dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
        training_events=len(bags), training_background_rows=len(background), normalization_rows=len(legal),
        normalization_membership_sha256=member_sha(legal), held_out_rows=len(held), epochs=80, seed=20261103,
        optimizer_steps=80*batches, fit_seconds=fit_seconds, held_out_model_seconds=infer_seconds,
        model_sha256=sha(out / "model.pt"), normalization_sha256=sha(out / "normalization.json"),
        membership_sha256=sha(out / "membership.json"), parameters=483)
    save(out / "fit_result.json", result)
    return held, logits, probabilities, result


def compact(result):
    families = result["per_camera_family"]
    return dict(metrics=result["metrics_on_evaluable_regions"], total_predictions=result["total_predictions"],
        excluded=result["unknown_excluded_predictions"]+result["partial_positive_excluded_predictions"],
        source_macro_f1=sum(f["f1"] for f in families)/len(families), families=families)


def changes(after, before):
    missed_a, missed_b = set(after["missed_event_ids"]), set(before["missed_event_ids"])
    a, b = compact(after), compact(before)
    old_groups = {f["camera_family"]: f for f in b["families"]}
    return dict(recovered_event_ids=sorted(missed_b-missed_a), lost_event_ids=sorted(missed_a-missed_b),
        aggregate_delta={k: a["metrics"][k]-b["metrics"][k] for k in ("tp", "fp", "fn", "f1")},
        source_macro_f1_delta=a["source_macro_f1"]-b["source_macro_f1"],
        sources=[dict(camera_family=f["camera_family"],
            delta={k: f[k]-old_groups[f["camera_family"]][k] for k in ("tp", "fp", "fn", "f1")}) for f in a["families"]])


def evaluate(out, index, probabilities, allowed, select_events):
    timeline = read(TIMELINE)
    assert {c["clip_id"] for c in timeline["clips"]} == allowed
    previous = read(PREVIOUS / "report.json")["evaluation"]
    assert sha(SCORER) == previous["evaluator_sha256"] and sha(TIMELINE) == previous["timeline_sha256"]
    spec = importlib.util.spec_from_file_location("frozen_disagreement_event_scorer", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    by_video = defaultdict(list)
    for r in index:
        by_video[r["video_id"]].append(r)
    predictions = []
    for vid in sorted(allowed):
        rows = by_video[vid]
        selected = select_events(rows, probabilities[[r["row_index"] for r in rows]], minimum_separation_seconds=.08)
        predictions.extend(dict(clip_id=vid, native_frame_id=p["frame_id"], **p) for p in selected)
    controls = {name: PREVIOUS / "evaluation" / name for name in ("p1", "previous_complete_2d", "window", "union", "joint_events")}
    arms = {name: read(path / "predictions.json") for name, path in controls.items()}
    arms["residual_fusion"] = predictions
    reports, details = {}, {}
    for arm, rows in arms.items():
        assert all(p["clip_id"] in allowed for p in rows)
        save(out / arm / "predictions.json", rows)
        reports[arm], details[arm] = {}, {}
        for label, tolerance in (("strict", 0.), ("tolerance40ms", .04)):
            result = scorer.evaluate(timeline, rows, tolerance)
            assert result["eligible_positive_events"] == 680
            if arm in controls:
                original = read(controls[arm] / (label+".json"))
                assert result["metrics_on_evaluable_regions"] == original["metrics_on_evaluable_regions"]
                assert result["matching"] == original["matching"] and result["missed_event_ids"] == original["missed_event_ids"]
            save(out / arm / (label+".json"), result)
            reports[arm][label], details[arm][label] = compact(result), result
    comparisons = {label: {arm: changes(details["residual_fusion"][label], details[arm][label]) for arm in controls}
        for label in ("strict", "tolerance40ms")}
    save(out / "matched_event_changes.json", comparisons)
    recovered_union = set(details["window"]["strict"]["missed_event_ids"])-set(details["union"]["strict"]["missed_event_ids"])
    assert len(recovered_union) == 51
    new_missed = set(details["residual_fusion"]["strict"]["missed_event_ids"])
    diagnosis = read(EXP / "analysis/loss_stage_diagnosis_v001.json")
    assert len(diagnosis["events"]) == 42
    target_groups = {}
    for group in ("window_matched_joint_missed", "union_recovered_joint_missed"):
        rows = [r for r in diagnosis["events"] if r["target_group"] == group]
        ids = {r["event_id"] for r in rows}
        target_groups[group] = dict(events=len(ids), recovered=len(ids-new_missed),
            recovered_event_ids=sorted(ids-new_missed), still_missed_event_ids=sorted(ids & new_missed),
            recovered_by_previous_stage=dict(Counter(r["joint"]["first_failing_stage"] for r in rows if r["event_id"] not in new_missed)))
    targets = dict(original_union_recovered=51, retained_original_union_recoveries=len(recovered_union-new_missed),
        retained_event_ids=sorted(recovered_union-new_missed), lost_event_ids=sorted(recovered_union & new_missed),
        previous_joint_losses=target_groups)
    save(out / "targeted_recovery.json", targets)
    return dict(arms=reports, comparisons=comparisons, targeted_recovery=targets,
        controls_metric_and_matching_exact=True, evaluator_sha256=sha(SCORER), timeline_sha256=sha(TIMELINE),
        new_candidate_scoring_runs=2, control_reproduction_scoring_runs=10, official_score=None,
        full_video_inference_fps=None, independent_generalization=False,
        caveat="121 repeated-development source LOFO; nested experts trained on four/five sources, held-test experts on nine")


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams: stream.write(value)
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def execute(out, prepared_plan):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen_plan = read(prepared_plan)
    for path, digest in frozen_plan["sources_sha256"].items():
        assert sha(ROOT / path) == digest, "Prepared source changed: "+path
    cfg = configuration()
    index, windows, supervision, folds, allowed, video_folds = load_dataset()
    _, entries, assemblies = validated_crossplan(folds)
    cross_status, cross_report = read(CROSSFIT / "run_status.json"), read(CROSSFIT / "report.json")
    assert cross_status["completed"] and cross_status["exit_code"] == 0 and cross_status["fits_completed"] == 24
    assert cross_report["completed"] and cross_report["completed_fits"] == 24 and cross_report["plan_sha256"] == sha(CROSSPLAN)
    zero = read(ZERO)
    assert zero["passed"] is True
    features_module, model_class, select_events = runtime_modules()
    with np.load(TEST_FEATURES, allow_pickle=False) as archive:
        test_raw, test_base = archive["features"], archive["base_logits"]
    assert test_raw.shape == (8466, 26) and test_base.shape == (8466, 3)
    assert test_raw.dtype == test_base.dtype == np.float64 and np.isfinite(test_raw).all() and np.isfinite(test_base).all()
    save(out / "training_plan.json", frozen_plan)
    save(out / "effective_configuration.json", cfg)
    save(out / "source_seal.json", dict(sources_sha256=frozen_plan["sources_sha256"],
        crossfit_report_sha256=sha(CROSSFIT / "report.json"), zero_residual_receipt_sha256=sha(ZERO),
        outer_test_features_sha256=sha(TEST_FEATURES), torch_version=torch.__version__, python=sys.version))
    scores = np.full((8466, 3), np.nan, dtype=np.float64)
    logits = np.full_like(scores, np.nan)
    seen = np.zeros(8466, dtype=np.int32)
    cache, receipts = {}, []
    for fold in folds:
        tick = time.perf_counter()
        raw, base, provenance = build_training_features(fold, assemblies[fold["fold_id"]], entries, cache,
            index, windows, video_folds, features_module)
        feature_seconds = time.perf_counter()-tick
        held = fold["held_out_rows"]
        raw[held], base[held] = test_raw[held], test_base[held]
        assert np.isfinite(raw).all() and np.isfinite(base).all()
        held, fold_logits, fold_probabilities, receipt = fit_fold(raw, base, supervision, fold, cfg,
            features_module, model_class, provenance, out / "folds" / f"{fold['fold_id']:02d}")
        scores[held], logits[held] = fold_probabilities, fold_logits
        seen[held] += 1
        receipt["nested_feature_construction_seconds"] = feature_seconds
        receipts.append(receipt)
        status = read(out / "run_status.json")
        status["fits_completed"] = len(receipts)
        save(out / "run_status.json", status)
        print(f"fusion fold {fold['fold_id']} complete: {receipt['fit_seconds']:.1f}s", flush=True)
    assert np.all(seen == 1) and np.isfinite(scores).all()
    np.save(out / "oof_probabilities.npy", scores)
    np.save(out / "oof_logits.npy", logits)
    evaluation = evaluate(out / "evaluation", index, scores, allowed, select_events)
    report = dict(protocol_sha256=sha(PROTOCOL), prepared_plan_sha256=sha(prepared_plan),
        source_seal_sha256=sha(out / "source_seal.json"), fits=receipts, training_fits=10,
        expert_fits_reused=24, evaluation=evaluation, final_full121_fit=False,
        public15_used=False, protected33_used=False, network_calls=0)
    save(out / "report.json", report)
    save(EXP / "analysis/fusion_comparison_v001.json", report)
    print(json.dumps({arm: result["strict"]["metrics"] for arm, result in evaluation["arms"].items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-plan", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared-plan", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing output; no automatic rerun or overwrite")
    if args.prepare_plan:
        save(args.output, prepare_plan())
        print(json.dumps(dict(prepared=True, folds=10, training_fits=0, plan_sha256=sha(args.output))), flush=True)
        return 0
    if args.prepared_plan is None:
        parser.error("--execute requires --prepared-plan")
    args.output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, pid=os.getpid(),
        completed=False, exit_code=None, fits_completed=0)
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid())+"\n", encoding="ascii")
    code, tick = 1, time.perf_counter()
    with (args.output / "console.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                execute(args.output, args.prepared_plan)
                code = 0
            except BaseException:
                traceback.print_exc()
            finally:
                status = read(args.output / "run_status.json")
                status.update(completed=code == 0, exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.perf_counter()-tick)
                save(args.output / "run_status.json", status)
                (args.output / "exit_code.txt").write_text(str(code)+"\n", encoding="ascii")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

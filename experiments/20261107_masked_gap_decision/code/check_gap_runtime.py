"""One cached-trajectory replay; no model fitting, scoring or visual inference."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
INNER = EXP / "versions/runtime_v001/participant/pingpang/participant"
TRAIN_INNER = EXP / "versions/v001/participant/pingpang/participant"
RES = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    namespace = types.ModuleType("runtime_candidate")
    namespace.__path__ = [str(INNER)]
    sys.modules[namespace.__name__] = namespace
    module = importlib.import_module("runtime_candidate.masked_gap_v001.runtime")
    runtime_features = importlib.import_module("runtime_candidate.masked_gap_v001.features")
    sys.path.insert(0, str(TRAIN_INNER))
    spec = importlib.util.spec_from_file_location("frozen_train_features", TRAIN_INNER / "masked_gap_v001/features.py")
    train_features = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_features)

    paths = dict(videos=RES / "runtime/videos.json", observations=RES / "runtime/observations.jsonl",
        folds=RES / "splits/lofo_by_video.json",
        baseline=ROOT / "experiments/20261105_coverage_aware_events/runs/combined_runtime_v001/predictions.jsonl",
        expected=EXP / "runs/lofo_v001/predictions_by_video.json",
        expected_decisions=EXP / "runs/lofo_v001/natural_oof.json",
        feature_inventory=EXP / "runs/dataset_v001/features.npy",
        natural_proposals=ROOT / "experiments/20261107_gap_contact_prototype/runs/gap_prototype_v001/proposals.jsonl",
        allowlist=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        deployment_weights=EXP / "weights/masked_gap_v001/model.json")
    allowed = set(read(paths["allowlist"])["video_ids"])
    videos = {video["clip_id"]: video for video in read(paths["videos"])["clips"]}
    assert set(videos) == allowed and len(allowed) == 121
    observed = {}
    for row in lines(paths["observations"]):
        assert row["video_id"] in allowed
        observed.setdefault(row["video_id"], []).append(row)
    baseline = {row["video_id"]: row["union"] for row in lines(paths["baseline"])}
    expected = {row["video_id"]: row["events"] for row in read(paths["expected"])}
    expected_decisions = {row["candidate_id"]: row for row in read(paths["expected_decisions"])}
    assert set(baseline) == set(expected) == allowed
    folds = read(paths["folds"])["folds"]
    runtimes, fold_for_video, weight_paths = {}, {}, []
    for fold in folds:
        path = EXP / "runs/lofo_v001/weights" / f"fold_{fold['fold_id']:02d}.json"
        weight_paths.append(path)
        runtimes[fold["fold_id"]] = module.Runtime(path)
        for video_id in fold["held_out_video_ids"]:
            assert video_id not in fold_for_video
            fold_for_video[video_id] = fold["fold_id"]
    assert set(fold_for_video) == allowed

    train_text = (TRAIN_INNER / "masked_gap_v001/features.py").read_text(encoding="utf-8")
    run_text = (INNER / "masked_gap_v001/features.py").read_text(encoding="utf-8")
    assert train_text.replace("from gap_contact_v001.proposal import CONFIG, _fit",
                              "from ..gap_contact_v001.proposal import CONFIG, _fit") == run_text
    for relative in ("masked_gap_v001/model.py", "gap_contact_v001/proposal.py", "gap_contact_v001/__init__.py"):
        assert (TRAIN_INNER / relative).read_bytes() == (INNER / relative).read_bytes()
    compile((INNER / "masked_gap_v001/solution.py").read_text(encoding="utf-8"), "solution.py", "exec")

    maximum_numeric_error = 0.

    def equal(actual, target, trail="root"):
        nonlocal maximum_numeric_error
        if isinstance(target, dict):
            assert isinstance(actual, dict) and actual.keys() == target.keys(), trail
            for key, value in target.items():
                equal(actual[key], value, trail + "." + key)
        elif isinstance(target, list):
            assert isinstance(actual, list) and len(actual) == len(target), trail
            for i, value in enumerate(target):
                equal(actual[i], value, trail + f"[{i}]")
        elif isinstance(target, float):
            error = abs(actual - target)
            maximum_numeric_error = max(maximum_numeric_error, error)
            assert np.isclose(actual, target, rtol=1e-11, atol=1e-11), (trail, actual, target)
        else:
            assert actual == target, (trail, actual, target)

    tick = time.perf_counter()
    results, rows, zero_proposal, natural_count = {}, [], [], 0
    final_transition_gaps = 0
    for video_id in sorted(allowed):
        video = videos[video_id]
        raw_events = copy.deepcopy(baseline[video_id])
        result = runtimes[fold_for_video[video_id]].apply(video, observed[video_id], baseline[video_id])
        receipt = result["receipt"]
        assert receipt["source_pts_gaps"] == video["source_pts_gaps"], video_id
        final_transition_gaps += sum(gap["at_final_transition"] for gap in receipt["source_pts_gaps"])
        assert baseline[video_id] == raw_events, "Input old events changed"
        selected = {event["candidate_id"]: event for event in result["events"]}
        assert all(selected[event["candidate_id"]] == event for event in raw_events)
        equal(result["events"], expected[video_id], video_id + ".events")
        for decision in receipt["decisions"]:
            old = expected_decisions[decision["candidate_id"]]
            assert decision["predicted_class"] == old["predicted_class"]
            equal(decision["probabilities"], old["probabilities"], decision["candidate_id"] + ".probabilities")
            equal(decision["logits"], old["logits"], decision["candidate_id"] + ".logits")
            natural_count += 1
        if not receipt["proposals"]:
            assert result["events"] == sorted(raw_events, key=lambda e: (e["pts_seconds"], e["frame_id"]))
            zero_proposal.append(video_id)
        results[video_id] = result
        rows.append(dict(video_id=video_id, fold_id=fold_for_video[video_id],
            old_events=len(raw_events), new_events=len(result["events"]),
            proposed=len(receipt["proposals"]), admitted=len(receipt["accepted_ids"]),
            diagnostic_gaps=len(receipt["source_pts_gaps"]),
            postprocess_seconds=receipt["timing_seconds"]["gap_total"]))
    replay_seconds = time.perf_counter() - tick
    assert natural_count == 116 and sum(row["old_events"] for row in rows) == 763
    assert zero_proposal

    feature_inventory = np.load(paths["feature_inventory"])
    feature_count, feature_error = 0, 0.
    for proposal in lines(paths["natural_proposals"]):
        vid = proposal["video_id"]
        gaps = {(gap["left_frame"], gap["right_frame"]): gap for gap in proposal["gaps"]}
        by_frame = {row["native_frame"]: row for row in observed[vid] if not row["center_is_padding"]}
        for candidate in proposal["candidates"]:
            gap = gaps[(candidate["left_frame"], candidate["right_frame"])]
            support = [by_frame[f] for f in gap["left_support_frames"] + gap["right_support_frames"]]
            original = train_features.extract(videos[vid], observed[vid], candidate, gap)
            actual = runtime_features.extract(videos[vid], support, candidate, gap)
            np.testing.assert_array_equal(actual, original)
            row_index = expected_decisions[candidate["candidate_id"]]["row_index"]
            np.testing.assert_allclose(actual, feature_inventory[row_index], rtol=1e-12, atol=1e-12)
            feature_error = max(feature_error, float(np.max(np.abs(actual - feature_inventory[row_index]))))
            feature_count += 1
    assert feature_count == 116

    sample = next(vid for vid in sorted(allowed) if results[vid]["receipt"]["proposals"])
    empty_sample = zero_proposal[0]
    reused = runtimes[fold_for_video[sample]]
    first = reused.apply(videos[sample], observed[sample], baseline[sample])
    reused.apply(videos[empty_sample], observed[empty_sample], baseline[empty_sample])
    again = reused.apply(videos[sample], observed[sample], baseline[sample])
    equal(first["events"], again["events"], "cross_video_reuse")
    equal(first["receipt"]["decisions"], again["receipt"]["decisions"], "cross_video_decisions")

    class BaseFixture:
        def __init__(self):
            self.calls = 0
            self.result = dict(events=baseline[sample], decision_seconds=0.125,
                               candidates=object(), windows=object(), other_array=np.ones((2, 3)))

        def predict(self, video, observations, originals, external):
            self.calls += 1
            return self.result

    fixture = BaseFixture()
    run_dir = EXP / "runs/runtime_replay_v001"
    wrapper = module.Runtime(reused.weights, base=fixture, receipt_dir=run_dir / "receipt_probe")
    no_cached_gap_metadata = {key: value for key, value in videos[sample].items() if key != "source_pts_gaps"}
    wrapped = wrapper.predict(no_cached_gap_metadata, observed[sample], [])
    assert fixture.calls == 1
    assert wrapped.keys() == fixture.result.keys()
    assert all(wrapped[key] is value for key, value in fixture.result.items() if key != "events")
    equal(wrapped["events"], first["events"], "wrapped_events")
    saved_receipt = read(run_dir / "receipt_probe" / (sample + ".json"))
    assert saved_receipt["source_pts_gaps"] == videos[sample]["source_pts_gaps"]

    deployed = module.Runtime(paths["deployment_weights"])
    deployed_result = deployed.apply(videos[sample], observed[sample], baseline[sample])
    from_dict = module.Runtime(read(paths["deployment_weights"])).apply(videos[sample], observed[sample], baseline[sample])
    equal(deployed_result["events"], from_dict["events"], "deployment_file_vs_dictionary")
    equal(deployed_result["receipt"]["decisions"], from_dict["receipt"]["decisions"], "deployment_decisions")

    source_paths = list(INNER.rglob("*.py")) + [Path(__file__).resolve()]
    report = dict(passed=True, completed_utc=datetime.now(timezone.utc).isoformat(),
        replay=dict(videos=121, natural_proposals=natural_count, old_events=763,
            final_events=sum(row["new_events"] for row in rows),
            admitted=sum(row["admitted"] for row in rows), maximum_numeric_error=maximum_numeric_error,
            class_frame_pts_xy_and_probabilities_match=True, all_original_event_fields_preserved=True,
            elapsed_seconds=replay_seconds, per_video=rows),
        checks=dict(feature_import_only_difference=True, frozen_model_and_proposal_bytes_identical=True,
            short_support_features_equal_full_observations=True, feature_inventory_rows=feature_count,
            feature_inventory_max_absolute_error=feature_error, gap_metadata_equal_videos=121,
            diagnostic_gaps=sum(row["diagnostic_gaps"] for row in rows), final_transition_gaps=final_transition_gaps,
            zero_proposal_videos_unchanged=len(zero_proposal), cross_video_state_independent=True,
            wrapper_calls_base_once=True, wrapper_other_result_values_identical=True,
            standalone_receipt_written=True, deployment_file_loaded=True,
            deployment_probe_video=sample, deployment_probe_proposals=len(deployed_result["receipt"]["proposals"])),
        input_sha256={key: sha(path) for key, path in paths.items()},
        weights_sha256={path.name: sha(path) for path in weight_paths},
        source_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in source_paths},
        elapsed_seconds=time.perf_counter() - started,
        limitations=["Only cached trajectories; no original 2D forward, training, scoring or SSH",
                     "Timing does not establish full-video inference FPS",
                     "Diagnostic PTS gaps use the fixed cache rule, not a guarantee of arbitrary VFR robustness",
                     "Deployment weights received a loading/inference smoke check, not held-out evaluation"])
    output = EXP / "analysis/runtime_replay_v001.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(passed=True, videos=121, natural_proposals=natural_count,
                         admitted=report["replay"]["admitted"], max_error=maximum_numeric_error,
                         output=str(output)), ensure_ascii=False))


if __name__ == "__main__":
    main()

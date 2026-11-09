"""Score the sealed CHANNEL_TABLE A/B on the three fixed evaluation scopes."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import mean
import sys


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
EXPERIMENTS = ROOT / "experiments"
PROTOCOL = EXP / "protocol_v001.json"
SPLIT = EXP / "data/external_split_v001.json"
SPLIT_SHA = "21c391aa4db5c11584793e48247012e3899649df34f0d2785a4a9aea81cdbcbf"
PRIOR_33 = EXPERIMENTS / "20261108_final_pair_confirmation33/protocol_v001.json"
PRIOR_33_SHA = "acf1330785d120e8cbbc445a1536ae85a40d431ac7cd4f010ea7bffc73bf6cc5"
PUBLIC_MANIFEST = EXPERIMENTS / "20261108_branch_consolidation/runs/packet_v001/bundle/input/manifest.json"
PUBLIC_GT = ROOT / "participant/pingpang/public_data/gt_public.jsonl"
ARMS = {"external_holdout": ("A", "B"), "confirmation33": ("A", "B"),
        "public15": ("A1", "B1", "B2", "A2")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def check_seal(run):
    seal_path = run / "prediction_seal.json"
    seal_hash = sha(seal_path)
    seal = read(seal_path)
    require(seal.get("completed") is True and seal.get("protocol_sha256") == sha(PROTOCOL)
            and seal.get("split_sha256") == sha(SPLIT) == SPLIT_SHA,
            "A/B outputs, protocol and frozen external split must be sealed before scoring")
    required_arms = {f"{scope}/{arm}" for scope, names in ARMS.items() for arm in names}
    require(seal.get("exit_codes") == dict.fromkeys(required_arms, 0), "Incomplete sealed A/B runs")
    for relative in required_arms:
        for filename in ("predictions.jsonl", "run_status.json"):
            key = f"{relative}/{filename}"
            require(seal.get("files", {}).get(key) == sha(run / key), f"Missing or changed sealed input: {key}")
    return seal, seal_hash


def complete(status, predictions, expected):
    rows = status["videos"]
    by_id = {r["video_id"]: r for r in rows}
    counts = Counter(r["video_id"] for r in predictions)
    require(status["status"] == "ok" and len(rows) == len(by_id) and set(by_id) == set(expected)
            and set(counts) <= set(expected), "Run coverage differs from the fixed manifest")
    require(all(r["status"] == "ok" and r["frames"] == expected[v] and r["predictions"] == counts[v]
                for v, r in by_id.items()), "Incomplete video or prediction-count mismatch")
    totals, validation = status["totals"], status["validation"]
    actual = dict(videos=len(expected), ok=len(expected), failed=0, skipped=0,
                  frames=sum(expected.values()), predictions=len(predictions))
    require(all(totals[k] == n for k, n in actual.items()) and validation["n_errors"] == 0
            and validation["n_lines"] == len(predictions), "Failed output validation or coverage")
    require(all(type(r["frame_id"]) is int and 0 <= r["frame_id"] < expected[r["video_id"]]
                for r in predictions), "Output frame outside original video")
    return dict(**actual, timing=status["timing"], performance=status["performance"])


def paired_hits(a, b):
    return dict(recovered=len(b - a), lost=len(a - b), common=len(a & b))


def score_external(runs, split, helper):
    selected = split["heldout_clip_ids"]
    source = EXPERIMENTS / "20261109_external130_fixed_comparison"
    receipt_path = source / "analysis/labels_v006_receipt.json"
    require(sha(receipt_path) == split["input_sha256"]["label_receipt"], "Changed v006 receipt")
    receipt = read(receipt_path)["files"]
    label_root = source / "runs/labels_v006"
    files = ("manifest.json", "selection_policy.json", "VERSION.json",
             "evaluation_tools/engine_v1.py", "evaluation_tools/evaluate_package.py")
    for relative in (*files, *(f"annotations/{clip}.json" for clip in selected)):
        require(sha(label_root / relative) == receipt[relative]["sha256"],
                f"Changed heldout scorer input: {relative}")
    module("engine_v1", label_root / files[3])
    wrapper = module("external130_reused_safe_wrapper", label_root / files[4])
    manifest, selection, version = (read(label_root / relative) for relative in files[:3])
    annotations = {clip: read(label_root / f"annotations/{clip}.json") for clip in selected}
    # Only the scope membership changes. Matching and SAFE ignore handling are the original implementation.
    scope = "all130_diagnostic"
    scoped_selection = dict(selection, scopes={**selection["scopes"], scope: {"video_ids": selected}})
    package = dict(manifest=manifest, annotations=annotations, selection=scoped_selection,
                   selection_policy_sha256=receipt["selection_policy.json"]["sha256"],
                   version_sha256=receipt["VERSION.json"]["sha256"], package_version=version["version"],
                   manifest_sha256=receipt["manifest.json"]["sha256"])
    expected = {r["video_id"]: r["frame_count"] for r in split["videos"] if r["role"] == "heldout"}
    require(len(expected) == 32 and set(expected) == set(selected), "Unexpected external holdout membership")
    report, hits = {}, defaultdict(dict)
    for arm, (predictions, status) in runs.items():
        report[arm] = {"runtime": complete(status, predictions, expected)}
        evaluated = wrapper.evaluate_loaded(package, predictions, scope, "safe")
        for variant in ("representative_time", "representative_spatiotemporal"):
            scored = evaluated["variants"][variant]
            hits[variant][arm] = {(r["video_id"], r["event_id"]) for r in scored["event_details"]
                                  if r["status"] == "TP"}
            report[arm][variant] = helper.add_breakdowns(scored, selected, package)
        require(report[arm]["representative_time"]["micro"]["scored_events"]
                == split["counts"]["heldout_safe_events"] == 204, "Changed SAFE holdout denominator")
    return dict(arms=report, changes={k: paired_hits(v["A"], v["B"]) for k, v in hits.items()},
                groups=split["heldout_groups"], scope="fixed external heldout matches, approximate XY and mixed labels")


def score_33(runs):
    require(sha(PRIOR_33) == PRIOR_33_SHA, "Prior fixed33 evaluator protocol changed")
    refs = read(PRIOR_33)["fixed_files"]
    for name in ("timeline", "scorer"):
        require(sha(ROOT / refs[name]["path"]) == refs[name]["sha256"], f"Changed prior fixed33 {name}")
    scorer = module("fixed33_reused_scorer", ROOT / refs["scorer"]["path"])
    timeline = read(ROOT / refs["timeline"]["path"])
    clips = scorer.validate_timeline(timeline)
    expected = {clip: len(meta["pts_seconds"]) for clip, meta in clips.items()}
    require(len(expected) == 33 and sum(expected.values()) == 3912, "Unexpected fixed33 timeline")
    report, hits = {}, defaultdict(dict)
    for arm, (predictions, status) in runs.items():
        report[arm] = {"runtime": complete(status, predictions, expected)}
        events = [dict(clip_id=r["video_id"], native_frame_id=r["frame_id"],
                       pts_seconds=clips[r["video_id"]]["pts_seconds"][r["frame_id"]], x=r["x"], y=r["y"])
                  for r in predictions]
        for key, tolerance in (("strict", 0.0), ("tolerance40ms", 0.04)):
            scored = scorer.evaluate(timeline, events, tolerance)
            hits[key][arm] = {r["event_id"] for r in scored["matching"]["pairs"]}
            groups = defaultdict(Counter)
            for r in scored["per_clip"]:
                groups[clips[r["clip_id"]]["source_group"]].update({k: r[k] for k in ("tp", "fp", "fn")})
            report[arm][key] = dict(metrics=scored["metrics_on_evaluable_regions"],
                                    per_camera_family=scored["per_camera_family"],
                                    per_source_group={g: scorer.metric(c["tp"], c["fp"], c["fn"])
                                                      for g, c in sorted(groups.items())},
                                    excluded_unknown=scored["unknown_excluded_predictions"],
                                    excluded_partial=scored["partial_positive_excluded_predictions"])
    return dict(arms=report, changes={k: paired_hits(v["A"], v["B"]) for k, v in hits.items()},
                scope="fixed 33 comparison only; no coordinate score or independent hidden test")


def score_public(run, runs, seal):
    helper = module("public15_reused_helper", EXPERIMENTS / "20261103_public15_baseline/code/evaluate_public15.py")
    helper.require_hash(PUBLIC_MANIFEST, helper.MANIFEST_SHA, "official public15 manifest")
    helper.require_hash(PUBLIC_GT, helper.GT_SHA, "official public15 GT")
    scorer = helper.import_scorer()
    report = {}
    for arm, (predictions, status) in runs.items():
        folder = run / "public15" / arm
        performance = complete(status, predictions, helper.PUBLIC_FRAMES)
        scored = scorer.evaluate(PUBLIC_MANIFEST, PUBLIC_GT, folder / "predictions.jsonl", folder / "run_status.json")
        require(scored["performance"]["complete_run_verified"] and scored["performance"]["total_score_eligible"],
                "Public15 score has incomplete runtime")
        report[arm] = dict(runtime=performance, scores=scored["scores"], metrics=scored["aggregate_event_metrics"],
                           per_angle=scored["per_angle"])
    files = seal["files"]
    repeat = {name: files[f"public15/{name}1/predictions.jsonl"] == files[f"public15/{name}2/predictions.jsonl"]
              for name in ("A", "B")}
    averages = {name: {metric: mean(report[f"{name}{i}"]["scores"][metric] for i in (1, 2))
                       for metric in ("accuracy_out_of_75", "performance_out_of_25", "total_out_of_100")}
                for name in ("A", "B")}
    return dict(arms=report, mean_scores=averages, repeated_prediction_bytes_equal=repeat,
                scope="exposed public15, official-compatible local score")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_root.resolve()
    require(not args.output.exists(), "Use a new scoring output directory")
    seal, seal_sha = check_seal(run)
    external = module("external130_reused_adapter", EXPERIMENTS / "20261109_external130_fixed_comparison/code/score_external130.py")
    runs = {scope: {arm: (external.read_predictions(run / scope / arm / "predictions.jsonl"),
                          read(run / scope / arm / "run_status.json")) for arm in names}
            for scope, names in ARMS.items()}
    results = dict(schema="channel_external_refit_sealed_pair_score.v1", prediction_seal_sha256=seal_sha,
                   protocol_sha256=seal["protocol_sha256"], split_sha256=seal["split_sha256"],
                   external_holdout=score_external(runs["external_holdout"], read(SPLIT), external),
                   public15=score_public(run, runs["public15"], seal),
                   confirmation33=score_33(runs["confirmation33"]))
    require(check_seal(run)[1] == seal_sha, "Prediction seal changed during scoring")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "comparison.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

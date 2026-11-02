"""Synthetic contract checks only; fixtures are not project inference results."""
import argparse
import json
from pathlib import Path
import sys
import traceback

import evaluation_known_events as evaluation
import data_inventory as inventory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    passed = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        passed.append(name)

    def event(name, frames, kind="landing"):
        return {"event_id": name, "frames": frames, "kind": kind}

    def source(name, interval, kind="landing", **changes):
        return {"event_id": name, "event_type": kind, "frame_interval": interval,
                "event_existence_confidence": "high", "needs_event_review": False,
                "phase": "unknown", **changes}

    def row(events, uncertainties=()):
        return {"num_frames": 10, "frame_index_base": 0,
                "frame_order": "decoded_presentation_order", "events": events,
                "other_contacts_and_uncertainties": list(uncertainties)}

    def refuse(name, operation, contains=None):
        try:
            operation()
        except ValueError as exc:
            check(name, contains is None or contains in str(exc))
        else:
            raise AssertionError("Expected refusal: " + name)

    rc = 1
    report = {"scope": "Synthetic evaluator contract checks only; no actual model predictions or protected content", "model_calls": 0}
    try:
        m = evaluation.maximum_matching
        check("one_prediction_covers_at_most_one_event", m([event("a", [1]), event("b", [1])], [1])["covered"] == 1)
        check("same_frame_duplicates_do_not_inflate_recall", m([event("a", [1]), event("b", [1])], [1, 1, 1])["covered"] == 1)
        check("one_event_not_counted_twice", m([event("a", [1, 2])], [1, 2])["covered"] == 1)
        check("maximum_matching_reassigns_overlapping_bags", m([event("a", [1, 2]), event("b", [1])], [1, 2])["covered"] == 2)
        check("closed_interval_zero_and_last_frame", m([event("a", [0, 1]), event("b", [8, 9])], [0, 9])["covered"] == 2)
        check("no_second_detector_lag_offset", m([event("a", [5])], [5])["covered"] == 1 and m([event("a", [5])], [4])["covered"] == 0)
        check("empty_outputs_are_zero_recall", evaluation.metric([event("a", [1])], [])["known_event_recall"] == 0)
        check("empty_denominator_is_null", evaluation.metric([], [1])["known_event_recall"] is None)
        catalog = evaluation.event_catalog(row([source("B", [1, 3]), source("H", [3, 4], "racket_hit", needs_event_review=True)]))
        check("source_uncertainty_crops_without_midpoint", catalog["usable"][0]["frames"] == [1, 2] and len(catalog["cropped_intervals"]) == 1)
        catalog = evaluation.event_catalog(row([source("B", [2, 3])], [{"frame_interval": [2, 3]}]))
        check("fully_unknown_bag_excluded", not catalog["usable"] and len(catalog["source_qualified"]) == 1)
        catalog = evaluation.event_catalog(row([source("B", [2, 3])], [{"description": "location unknown"}]))
        check("missing_unknown_interval_not_invented", catalog["usable"][0]["frames"] == [2, 3] and catalog["unmapped_uncertainty_records"] == [0])
        catalog = evaluation.event_catalog(row([source("B", [2, 3], phase="post_rally")]))
        check("post_rally_not_qualified", not catalog["source_qualified"] and catalog["unknown_frames"] == [2, 3])
        catalog = evaluation.event_catalog(row([source("B", [2, 3]), source("H", [6, 7], "racket_hit")]))
        categories = evaluation.classify_predictions(catalog, [2, 6, 9])
        check("hit_and_unlabelled_outputs_are_not_FP", categories == {"landing_only_interval": 1, "hit_only_interval_confusion_candidate": 1, "outside_known_intervals_unjudged": 1})
        refused = a.output / "synthetic_protected.jsonl"
        refused.write_bytes(b'{"video_id":"protected", BROKEN NEVER PARSED}\n')
        refuse("protected_id_rejected_before_JSON_decode", lambda: evaluation.read_predictions(refused, {"allowed"}, {"protected"}, {}), "unauthorized")
        invalid = a.output / "synthetic_wrong_frame.jsonl"
        invalid.write_text(json.dumps({"video_id": "allowed", "frame_id": 10, "x": 1, "y": 2}) + "\n", encoding="utf-8")
        refuse("out_of_range_prediction_rejected", lambda: evaluation.read_predictions(invalid, {"allowed"}, {"protected"}, {"allowed": {"n_frames": 10}}))
        valid = a.output / "synthetic_valid.jsonl"
        valid.write_text(json.dumps({"video_id": "allowed", "frame_id": 0, "x": 1, "y": 2}) + "\n", encoding="utf-8")
        check("official_prediction_schema_read", evaluation.read_predictions(valid, {"allowed"}, {"protected"}, {"allowed": {"n_frames": 10}}) == {"allowed": [0]})
        status_path = a.output / "synthetic_failed_status.json"
        status_path.write_text(json.dumps({"status": "ok", "validation": {"n_errors": 0}, "videos": [{"video_id": "allowed", "status": "failed", "frames": 0, "predictions": 1}]}), encoding="utf-8")
        refuse("overall_ok_does_not_hide_failed_video", lambda: evaluation.status_check(status_path, {"allowed"}, {"protected"}, {"allowed": {"n_frames": 10}}, {"allowed": [0]}))
        # Exercise the score CLI with explicitly synthetic sources. Production
        # source loading was independently exercised by prepare on native121.
        fixture = a.output / "synthetic_cli"
        fixture.mkdir()
        allowed, protected = {"a", "b"}, {"protected"}
        metadata = {vid: {"n_frames": 10} for vid in allowed}
        families = {"a": "group_a", "b": "group_b"}
        catalogs = {vid: evaluation.event_catalog(row([source("B", [2, 3])])) for vid in allowed}
        signatures = {"synthetic_fixture": True, "input_manifest": "synthetic", "native_index": "synthetic"}
        inventory.save(fixture / "protocol.json", evaluation.protocol(families, catalogs, signatures))
        cli = ["evaluation_known_events.py", "score", "--labels", "unused_synthetic",
               "--input-manifest", "unused_synthetic", "--native-index", "unused_synthetic",
               "--protocol", str(fixture / "protocol.json"), "--output", str(fixture / "score"),
               "--batch-status", str(fixture / "synthetic_batch_status.json")]
        batch_arms, paths = [], {}
        for name, covered in (("S0", {"a"}), ("S1", {"a", "b"})):
            prediction = fixture / (name + "_synthetic.jsonl")
            prediction.write_text("".join(json.dumps({"video_id": vid, "frame_id": 2, "x": 1, "y": 2}) + "\n" for vid in sorted(covered)), encoding="utf-8")
            status = fixture / (name + "_synthetic_status.json")
            inventory.save(status, {"status": "ok", "validation": {"n_errors": 0}, "videos": [
                {"video_id": vid, "status": "ok", "frames": 10, "predictions": int(vid in covered)} for vid in sorted(allowed)]})
            cli.extend(["--arm", name + "=" + str(prediction), "--run-status", name + "=" + str(status)])
            paths[name] = prediction
            batch_arms.append({"name": name, "status": "finished", "exit_code": 0,
                               "predictions_sha256": inventory.sha(prediction), "probe": {"raw_ball_sha256": "a" * 64}})
        batch = {"synthetic_fixture": True, "completed": True, "exit_code": 0,
                 "status": "cpu_decode_gpu_model_acceptance_complete", "raw_ball_stream_identical": True,
                 "asset_verification": {"input_manifest_sha256": "synthetic", "native_index_sha256": "synthetic",
                     "development_list_sha256": evaluation.DEVELOPMENT_SHA, "protected_list_sha256": evaluation.PROTECTED_SHA},
                 "arms": batch_arms}
        inventory.save(fixture / "synthetic_batch_status.json", batch)
        bad_batch = fixture / "synthetic_incomplete_batch.json"
        inventory.save(bad_batch, {**batch, "completed": False})
        refuse("incomplete_batch_rejected_before_pair_score", lambda: evaluation.batch_check(bad_batch, paths, signatures))
        bad_stream = fixture / "synthetic_different_stream.json"
        inventory.save(bad_stream, {**batch, "raw_ball_stream_identical": False})
        refuse("different_upstream_stream_rejected", lambda: evaluation.batch_check(bad_stream, paths, signatures))
        original_loader, old_argv = evaluation.load_sources, sys.argv
        try:
            evaluation.load_sources = lambda _: (allowed, protected, metadata, families, catalogs, signatures)
            sys.argv = cli
            result_code = evaluation.main()
        finally:
            evaluation.load_sources, sys.argv = original_loader, old_argv
        scored = inventory.load(fixture / "score/coverage.json")
        check("score_CLI_synthetic_two_arm_group_change", result_code == 0
              and scored["arms"]["S0"]["totals"]["primary"]["covered_landings"] == 1
              and scored["arms"]["S1"]["totals"]["primary"]["covered_landings"] == 2
              and sum(v["covered_change"] for v in scored["source_group_changes"]) == 1)
        report["completed"] = True
        rc = 0
    except Exception:
        report.update(completed=False, error=traceback.format_exc())
    report.update(checks_passed=passed, count=len(passed), evaluator_sha256=inventory.sha(evaluation.__file__),
                  checks_sha256=inventory.sha(__file__), exit_code=rc)
    inventory.save(a.output / "run_status.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

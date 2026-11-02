"""Bounded local comparison of sealed real S0/P1 artifacts, without new models."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import evaluation_known_events as evaluator

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
EVIDENCE = ROOT / "cache/server_native121_evidence_v001"
OUTPUT = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "analysis/baseline_native121_comparison.json"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def event_state(events, frames):
    result = evaluator.maximum_matching(events, frames)
    size = result["covered"]
    supported = set(result["individually_supported_ids"])
    states = {}
    for event in events:
        eid = event["event_id"]
        mandatory = eid in supported and evaluator.maximum_matching([x for x in events if x["event_id"] != eid], frames)["covered"] < size
        states[eid] = {"interval_supported": eid in supported, "matched_in_every_maximum_matching": mandatory}
    return states


def category(catalog, frame):
    value = evaluator.classify_predictions(catalog, [frame])
    assert sum(value.values()) == 1
    return next(iter(value))


def replay_removed(index, original, candidate, removed_by_video, source_hashes):
    """Only videos containing an S0 event removed by S1; explicit verified PTS."""
    runtime = ROOT / "versions/v001/participant/pingpang"
    sys.path.insert(0, str(runtime))
    from core.types import VideoMeta, RunContext
    from participant.official_entry import Solution as S0
    from participant.p1_entry import Solution as S1
    manifest = load(ROOT / "versions/v001/runtime_manifest.json")
    for row in manifest["files"]:
        path = ROOT / "versions/v001/participant" / row["path"]
        assert sha(path) == row["sha256"]
    needed = set(removed_by_video)
    raw = defaultdict(list)
    for row in rows(EVIDENCE / "S0/probe_raw_ball.jsonl"):
        if row["video_id"] in needed:
            raw[row["video_id"]].append(row)

    class Detector:
        def __init__(self, values): self.values, self.pos = values, 0
        def reset(self): self.pos = 0
        def detect(self, *unused):
            row = self.values[self.pos]
            assert row["input_frame_id"] == self.pos
            self.pos += 1
            return row["detection"]

    proofs = []
    exact_videos, exact_frames = [], 0
    video_metadata = {row["video_id"]: row for row in load(ROOT / "cache/native121/manifest.json")["videos"]}
    for vid in sorted(needed):
        clip = index[vid]
        meta = VideoMeta.from_entry(video_metadata[vid])
        # fps is unused: every process_frame receives its verified native PTS.
        outputs, release, diagnostics, emission_history, original_state = {}, {}, [], [], {}
        for name, klass in (("S0", S0), ("S1", S1)):
            sol = klass()
            sol.det = Detector(raw[vid])
            sol.context = RunContext(str(ROOT / "cache/native121"), str(ROOT / "runs"), "cache_only")
            sol.reset(meta)
            if name == "S1":
                def sink(record):
                    if record["candidate_native_frame"] in removed_by_video[vid]:
                        diagnostics.append(dict(record))
                sol.diagnostic_sink = sink
            out = []
            for row, pts in zip(raw[vid], clip["pts_seconds"]):
                fid = row["input_frame_id"]
                before_emit = sol.last_emit
                emitted = [v.to_dict() for v in sol.process_frame(None, {"video_id": vid, "frame_id": fid, "pts": pts, "width": meta.width, "height": meta.height})]
                out.extend(emitted)
                if name == "S0":
                    original_state[(fid, "process_frame")] = {"last_emit_before": before_emit, "last_emit_after": sol.last_emit}
                    for e in emitted:
                        release[e["frame_id"]] = {"at_input_frame": fid, "phase": "process_frame"}
            before_emit = sol.last_emit
            emitted = [v.to_dict() for v in sol.finish_video(meta)]
            out.extend(emitted)
            if name == "S0":
                original_state[(clip["frame_count"] - 1, "finish_video")] = {"last_emit_before": before_emit, "last_emit_after": sol.last_emit}
                for e in emitted:
                    release[e["frame_id"]] = {"at_input_frame": clip["frame_count"] - 1, "phase": "finish_video"}
            else:
                emission_history = sol.emission_history
            wanted = original[vid] if name == "S0" else candidate[vid]
            assert out == [{k: row[k] for k in ("frame_id", "x", "y")} for row in wanted], (vid, name)
            outputs[name] = out
        exact_videos.append(vid)
        exact_frames += clip["frame_count"]
        for removed in sorted(removed_by_video[vid]):
            when = release[removed]
            relevant = [x for x in diagnostics if x["candidate_native_frame"] == removed and all(x[k] == v for k, v in when.items())]
            assert len(relevant) == 1, (vid, removed, when, relevant)
            decision = relevant[0]
            blocking = [x for x in emission_history if x["candidate_input_frame"] == decision["last_emit_input_before"]]
            assert len(blocking) == 1
            assert decision["reason"] == "minimum_gap" and decision["original_amplitudes_pass"] is True and decision["local_maximum"] is True
            blocker = blocking[0]
            proofs.append({"video_id": vid, "removed_S0_frame": removed, "S0_release": when, "P1_rejection_reason": decision["reason"], "gap_input_frames": decision["gap_input_frames"], "original_amplitudes_pass": True, "original_fall_native_px": decision["original_fall_native_px"], "original_rise_native_px": decision["original_rise_native_px"], "blocking_S1_frame": blocker["candidate_native_frame"], "blocking_branch": blocker["branch"], "blocking_input_frame": blocker["candidate_input_frame"], "blocking_emission_at": blocker["at_input_frame"], "blocking_phase": blocker["phase"], "blocking_fallback_fall_native_px": blocker["fallback_fall_native_px"], "blocking_fallback_rise_native_px": blocker["fallback_rise_native_px"]})
            if blocker["branch"] == "original":
                state = original_state[(blocker["at_input_frame"], blocker["phase"])]
                prior_native = state["last_emit_before"] - 1
                gap = blocker["candidate_input_frame"] - state["last_emit_before"]
                previous = [x for x in proofs if x["video_id"] == vid and x["removed_S0_frame"] == prior_native]
                assert state["last_emit_before"] == state["last_emit_after"] and gap < 10 and len(previous) == 1
                assert blocker["candidate_native_frame"] not in {x["frame_id"] for x in original[vid]}
                proofs[-1]["cascade"] = {"earlier_P1_fallback_frame": previous[0]["blocking_S1_frame"], "first_suppressed_S0_frame": prior_native, "thereby_enabled_P1_original_frame": blocker["candidate_native_frame"], "then_suppressed_S0_frame": removed, "S0_last_emit_input_at_blocker_release": state["last_emit_before"], "S0_gap_at_blocker_candidate": gap, "first_suppression_proof": {"video_id": vid, "removed_S0_frame": prior_native}}
    return {"mode": "sealed_raw_detector_cache_with_explicit_native_pts", "videos": exact_videos, "video_count": len(exact_videos), "frames_each_arm": exact_frames, "both_final_outputs_exactly_reproduced": True, "real_model_calls": 0, "gpu_calls": 0, "runtime_changed": False, "proofs": proofs}


def main():
    if OUTPUT.exists():
        raise FileExistsError("Refusing to replace completed comparison")
    coverage_path = ROOT / "runs/evaluation_native121_real_v001/coverage.json"
    coverage = load(coverage_path)
    batch = load(EVIDENCE / "batch_status.json")
    verification = load(ROOT / "analysis/verification_native121_v001.json")
    assert verification["batch_accepted"] is True and batch["completed"] is True and batch["raw_ball_stream_identical"] is True
    assert sha(Path(evaluator.__file__)) == coverage["protocol"]["signatures"]["evaluator"]
    args = SimpleNamespace(labels=WORKSPACE / "04_训练集事件标注_154段.json", input_manifest=ROOT / "cache/native121/manifest.json", native_index=ROOT / "cache/native121/native_index.json")
    allowed, protected, metadata, families, catalogs, signatures = evaluator.load_sources(args)
    assert signatures == coverage["protocol"]["signatures"]
    prediction = {name: rows(EVIDENCE / name / "predictions.jsonl") for name in ("S0", "S1")}
    by_video = {name: defaultdict(list) for name in prediction}
    for name, values in prediction.items():
        for row in values:
            assert row["video_id"] in allowed and row["video_id"] not in protected
            by_video[name][row["video_id"]].append(row)
    keyed = {name: {(x["video_id"], x["frame_id"]): (x["x"], x["y"]) for x in values} for name, values in prediction.items()}
    assert all(len(keyed[name]) == len(prediction[name]) for name in prediction), "Duplicate native-frame outputs require multiset analysis"
    added = sorted(keyed["S1"].keys() - keyed["S0"].keys())
    removed = sorted(keyed["S0"].keys() - keyed["S1"].keys())
    shared = keyed["S1"].keys() & keyed["S0"].keys()
    xy_changes = [{"video_id": v, "frame_id": f, "S0": keyed["S0"][(v, f)], "S1": keyed["S1"][(v, f)]} for v, f in sorted(shared) if keyed["S0"][(v, f)] != keyed["S1"][(v, f)]]
    added_cats = Counter(category(catalogs[v], f) for v, f in added)
    removed_cats = Counter(category(catalogs[v], f) for v, f in removed)
    changes, support_gains, support_losses, assignment_only, matched_changes = [], [], [], [], []
    for vid in sorted(allowed):
        left, right = (coverage["arms"][name]["videos"][vid] for name in ("S0", "S1"))
        frames = {name: [x["frame_id"] for x in by_video[name][vid]] for name in ("S0", "S1")}
        events = [x for x in catalogs[vid]["usable"] if x["kind"] == "landing"]
        states = {name: event_state(events, frames[name]) for name in ("S0", "S1")}
        a, b = ({m["event_id"] for m in x["primary"]["matches"]} for x in (left, right))
        for event in events:
            eid = event["event_id"]
            old, new = states["S0"][eid], states["S1"][eid]
            item = {"video_id": vid, "event_id": eid, "native_interval": event["native_interval"], "S0": old, "S1": new}
            if not old["interval_supported"] and new["interval_supported"]:
                support_gains.append(item)
            if old["interval_supported"] and not new["interval_supported"]:
                support_losses.append(item)
            if (eid in a) != (eid in b):
                matched_changes.append({**item, "deterministic_assignment_S0": eid in a, "deterministic_assignment_S1": eid in b})
                if old["interval_supported"] and new["interval_supported"]:
                    assignment_only.append(item)
        local_added, local_removed = ([f for v, f in values if v == vid] for values in (added, removed))
        changes.append({"video_id": vid, "family": families[vid], "eligible_landings": left["primary"]["eligible_landings"], "S0_covered": left["primary"]["covered_landings"], "S1_covered": right["primary"]["covered_landings"], "covered_delta": right["primary"]["covered_landings"] - left["primary"]["covered_landings"], "added_frames": local_added, "removed_frames": local_removed})
    removed_by_video = defaultdict(set)
    for vid, fid in removed:
        removed_by_video[vid].add(fid)
    native_index = {x["clip_id"]: x for x in load(args.native_index)["clips"]}
    replay = replay_removed(native_index, by_video["S0"], by_video["S1"], removed_by_video, signatures)
    for proof in replay["proofs"]:
        vid = proof["video_id"]
        proof["removed_output_category"] = category(catalogs[vid], proof["removed_S0_frame"])
        proof["blocking_output_category"] = category(catalogs[vid], proof["blocking_S1_frame"])
        proof["removed_frame_eligible_landing_ids"] = [x["event_id"] for x in catalogs[vid]["usable"] if x["kind"] == "landing" and proof["removed_S0_frame"] in x["frames"]]
        proof["video_coverage_delta"] = next(x["covered_delta"] for x in changes if x["video_id"] == vid)
    arms = {x["name"]: x for x in batch["arms"]}
    perf = {}
    for name, arm in arms.items():
        perf[name] = {"timing": arm["verified"]["timing"], "performance": arm["verified"]["performance"], "process_wall_seconds": arm["wall_seconds"], "sum_decode_sec": arm["verified"]["sum_decode_sec"], "sum_solution_sec": arm["verified"]["sum_solution_sec"], "sum_write_sec": arm["verified"]["sum_write_sec"], "pts_index_seconds_sum": arm["probe"]["pts_index_seconds_sum"], "logging_overhead_seconds": arm["probe"]["logging_overhead_seconds"], "backend": arm["verified"]["model_backend"]}
    infer_delta = perf["S1"]["timing"]["infer_sec"] - perf["S0"]["timing"]["infer_sec"]
    pts_delta = perf["S1"]["pts_index_seconds_sum"] - perf["S0"]["pts_index_seconds_sum"]
    output = {"created_utc": datetime.now(timezone.utc).isoformat(), "purpose": "Stage1 bounded local comparison; no algorithm edits or new real-model runs", "scope": {"videos": 121, "frames_each_arm": 19778, "development_exposure": True, "protected_video_records_parsed": 0, "real_model_calls_this_analysis": 0, "ssh_connections_this_analysis": 0}, "source_hashes": {**signatures, "coverage_json": sha(coverage_path), "batch_status_json": sha(EVIDENCE / "batch_status.json"), "transport_verification": sha(ROOT / "analysis/verification_native121_v001.json"), "protocol_file_sha256": coverage["protocol_file_sha256"], "comparison_script": sha(__file__), "predictions": {name: sha(EVIDENCE / name / "predictions.jsonl") for name in prediction}, "raw_ball_streams": {name: sha(EVIDENCE / name / "probe_raw_ball.jsonl") for name in prediction}}, "coverage": {"totals": {name: coverage["arms"][name]["totals"] for name in prediction}, "source_group_changes": coverage["source_group_changes"], "video_improved": sum(x["covered_delta"] > 0 for x in changes), "video_equal": sum(x["covered_delta"] == 0 for x in changes), "video_regressed": sum(x["covered_delta"] < 0 for x in changes), "video_changes": changes}, "prediction_changes": {"S0": len(prediction["S0"]), "S1": len(prediction["S1"]), "added_native_frames": len(added), "removed_native_frames": len(removed), "shared_native_frames": len(shared), "same_frame_XY_changed": len(xy_changes), "XY_changes": xy_changes, "added_categories": dict(added_cats), "removed_categories": dict(removed_cats), "category_caution": "Unknown/hit-only outputs are unjudged or confusion candidates, not counted true false positives."}, "known_event_changes": {"interpretation": "Maximum-cardinality counts are fixed; deterministic matched-event identities can be ambiguous where label intervals overlap. Interval support means at least one prediction in that event bag, not necessarily a distinct matched event. Mandatory means the event is matched in every maximum matching, checked by removing the event and recomputing achievable cardinality.", "interval_support_gains": support_gains, "interval_support_losses": support_losses, "support_gained_and_mandatory_in_S1": sum(x["S1"]["matched_in_every_maximum_matching"] for x in support_gains), "support_lost_and_mandatory_in_S0": sum(x["S0"]["matched_in_every_maximum_matching"] for x in support_losses), "deterministic_matched_identity_changes": matched_changes, "identity_changed_while_supported_in_both": assignment_only}, "removed_output_attribution": replay, "performance": {"arms": perf, "infer_seconds_delta": infer_delta, "P1_extra_native_PTS_decode_seconds": pts_delta, "arithmetic_delta_after_subtracting_PTS": infer_delta - pts_delta, "interpretation": ["P1's extra native PTS index decode is directly timed and included in solution/infer; it is not the 80ms event rule's computation cost.", "Residual subtraction is arithmetic, not controlled causal attribution. One ordered run per arm, cold/warm prepare, host/GPU/cache variability, diagnostics and rounded timing remain.", "No guaranteed recoverable time or parallel speedup can be inferred. Removing/overlapping an extra decode requires a separately bounded implementation and measurement.", "S0 cold engine build versus S1 cached load must not be presented as P1 end-to-end acceleration.", "This is official CPU/PyAV decode plus GPU TensorRT with diagnostics, not GPU-decoder or clean-speed acceptance. Peak RAM/VRAM unknown."]}, "next_question": "Investigate how to supply or reuse verified native PTS without an extra complete decode while preserving frame/PTS identity; separately examine event competition and unjudged added outputs before adopting algorithm changes.", "limits": ["Known-event subset coverage gain alone does not establish full precision/F1, hidden score, or independent generalization.", "New unjudged outputs require adjudication within predeclared coverage scope before algorithm adoption; no per-video patches were made."]}
    assert output["source_hashes"]["raw_ball_streams"]["S0"] == output["source_hashes"]["raw_ball_streams"]["S1"]
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(OUTPUT), "added": len(added), "removed": len(removed), "xy_changed": len(xy_changes), "support_gains": len(support_gains), "support_losses": len(support_losses), "assignment_only_changes": len(assignment_only), "video_regressions": output["coverage"]["video_regressed"], "replayed_videos": replay["video_count"], "removed_blocker_branches": dict(Counter(x["blocking_branch"] for x in replay["proofs"]))}, ensure_ascii=False))


if __name__ == "__main__":
    main()

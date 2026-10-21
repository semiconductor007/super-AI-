"""CPU-only source/scheduling audit; never opens videos, GT or model weights.

Optional --diagnostics-root must name ONE existing public-15 run's diagnostics.
Missing detailed evidence is an admission failure, never an invented speedup.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace


EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
BASE = REPO / "experiments/20261021_threeclass_candidate/versions/v001/participant"
AUTO = BASE / "pingpang/participant/z_auto_v001"
PUBLIC_IDS = ["v000001", "v000010", "v000019", "v000028", "v000037",
              "v000038", "v000047", "v000057", "v000066", "v000075",
              "v000085", "v000094", "v000095", "v000106", "v000117"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def selector_class():
    # Execute the actual selector AST without importing torch/cv2 or other code.
    source = AUTO / "streaming.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == "ReferenceSelection")
    scope = {"time": time}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    return scope["ReferenceSelection"]


def scheduling_checks():
    selector = selector_class()
    cases = []
    for n in (1, 2, 3, 116, 211):
        order = list(dict.fromkeys([n//2, n//4, 3*n//4, 0, n-1]))
        for usable in [*order, None]:
            clock = {"input_frame": None}
            calls = []

            class Table:
                def infer_reference(self, rgb):
                    calls.append({"reference": rgb, "input_frame": clock["input_frame"]})
                    return {"geometry": {"usable": rgb == usable}}

            obj = selector(Table(), SimpleNamespace(n_frames=n))
            references = {}
            for f in range(n):
                clock["input_frame"] = f
                if f in order:
                    references[f] = f
                obj.advance(references, f)
            expected = order if usable is None else order[:order.index(usable)+1]
            assert [r["frame_id"] for r in obj.review] == expected
            assert (None if obj.chosen is None else obj.chosen["frame_id"]) == usable
            assert [c["reference"] for c in calls] == expected
            assert all(c["input_frame"] >= c["reference"] for c in calls)
            cases.append({"n_frames": n, "first_usable": usable, "calls": calls,
                          "selected_available_at": obj.available_at_input_frame,
                          "remaining_input_frames": None if obj.chosen is None else
                          n-1-obj.available_at_input_frame})
    return cases


def detailed_timings(root):
    rows, missing = [], []
    for video in PUBLIC_IDS:
        p, e = root / (video+"_performance.json"), root / (video+"_events.json")
        if not p.is_file() or not e.is_file():
            missing.append(video)
            continue
        perf, event = read(p), read(e)
        auto = event["automatic_z"]
        stream = auto.get("streaming", perf.get("streaming", {}))
        review = auto["reference_review"]
        rows.append({"video_id": video,
                     "performance_sha256": digest(p), "events_sha256": digest(e),
                     "table_reference_sec": perf["table_reference_sec"],
                     "image_cache_sec": perf["image_cache_sec"],
                     "finish_wait_sec": stream.get("finish_wait_sec"),
                     "reference_frame": auto["reference_frame"],
                     "reviewed_frames": [r["frame_id"] for r in review],
                     "reference_available_at_input_frame": stream.get("reference_available_at_input_frame"),
                     "first_submission_input_frame": stream.get("first_submission_input_frame"),
                     "registration_lifetime_sec": stream.get("registration_lifetime_sec")})
    return {"public_videos": rows, "missing_video_ids": missing,
            "complete": not missing,
            "summed_table_reference_sec": sum(r["table_reference_sec"] for r in rows),
            "warning": "Stage totals are not recoverable wall time. No per-call timing or GPU overlap trace is implied."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics-root", type=Path)
    parser.add_argument("--output", type=Path, default=EXPERIMENT/"analysis/local_audit.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing results; choose a new --output")
    files = [AUTO/"streaming.py", AUTO/"models.py", AUTO/"solution.py",
             BASE/"pingpang/core/trt.py", BASE/"pingpang/core/runner.py"]
    cases = scheduling_checks()
    reverse = read(REPO/"experiments/20261021_threeclass_candidate/received/结果摘要/反序完整运行.json")
    old = next(x for x in reverse["completed"] if x["arm"] == "threeclass")
    fresh = read(REPO/"experiments/20261021_static_revisit/analysis/server_result.json")
    history = [{"fps": x["performance"]["infer_fps"], "prediction_sha256": x["prediction_sha256"]}
               for x in fresh["runs"] if x["arm"] == "baseline"]
    manifest = read(REPO/"experiments/20261021_threeclass_candidate/received/runtime_manifest.json")
    present, missing = [], []
    for row in manifest["files"]:
        path = BASE/row["path"]
        if path.is_file():
            present.append({"path": row["path"], "matches": digest(path) == row["sha256"]})
        else:
            missing.append(row["path"])
    detail = detailed_timings(args.diagnostics_root) if args.diagnostics_root else None
    result = {
        "status": "local_first_step_complete_gpu_overlap_not_proven",
        "data_scope": "source and public-15 historical summaries only; no protected 66 assets accessed",
        "source_sha256": {str(p.relative_to(REPO)): digest(p) for p in files},
        "schedule_case_count": len(cases), "schedule_cases": cases,
        "schedule_result": "exact priority and first-usable behavior verified on the actual selector AST",
        "historical_baseline": {"fps": old["performance"]["infer_fps"],
                                "prediction_sha256": old["prediction_sha256"]},
        "recent_same_code_baselines": history,
        "baseline_is_cross_run_constant": False,
        "source_manifest": {"present": len(present), "all_present_hashes_match": all(x["matches"] for x in present),
                            "missing_assets": missing},
        "public_detailed_timings": detail,
        "admission": {"implement_async_prototype": False,
                      "reason": "The claimed 5.33 seconds of recoverable overlap has not been measured. Need public-15 detailed timing/critical-path evidence first.",
                      "full_fps": None, "gpu_memory_delta_mb": None,
                      "per_frame_overhead_ms": None, "per_video_overhead_ms": None,
                      "total_15_video_overhead_sec": None},
        "counts": {"training": 0, "model_forwards": 0, "full_inference_runs": 0,
                   "ssh_connections": 0, "parameter_sweeps": 0}}
    assert all(x["matches"] for x in present), "Parent source mismatch"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": result["status"], "schedule_cases": len(cases),
                      "parent_files_verified": len(present), "missing_assets": len(missing),
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

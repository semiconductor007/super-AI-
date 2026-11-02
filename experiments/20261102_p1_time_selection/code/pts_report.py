"""Summarize already completed local evidence; do not run more experiments."""
from pathlib import Path
import hashlib
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/pts_verify_v001"
def load(p): return json.loads(p.read_text("utf-8"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
status = load(RUN / "run_status.json")
assert status["completed"] and status["exit_code"] == 0
timing = [load(p) for p in sorted(RUN.glob("timing_*.json"))]
baseline = [x for x in timing if x["arm"] == "baseline"]
parallel = [x for x in timing if x["arm"] == "parallel"]
wall = {k: statistics.mean(x["wall_seconds"] for x in values) for k, values in (("baseline", baseline), ("parallel", parallel))}
summary = {
    "status": "local_equivalence_and_index_cost_passed_gpu_end_to_end_pending",
    "candidate_entry": "participant.p1_pts_parallel:Solution",
    "runtime_manifest_sha256": sha(ROOT / "versions/pts_v001/runtime_manifest.json"),
    "runtime_parent_files_unchanged": 54, "runtime_added_files": 3,
    "local_run_started_utc": status["started_utc"], "local_run_finished_utc": status["finished_utc"],
    "fixed_scope": {"videos": 121, "frames": 19778, "development_only": True, "labels_read": False, "gpu_model_calls": 0, "training_runs": 0, "ssh_connections": 0},
    "equivalence": {"all_pts_exact_each_of_four_passes": True, "same_process_frame_and_finish_output": True,
                    "same_emission_history": True, "events_each_arm": status["cache_replay"]["events_each_arm"],
                    "matches_sealed_server_P1_output": True, "synthetic_contracts": len(status["synthetic_contracts"]),
                    "cancellation": load(RUN / "lifecycle.json"), "infrastructure": load(RUN / "infrastructure.json")},
    "ABBA_local_indexing": {"order": [x["arm"] for x in timing], "wall_seconds": [x["wall_seconds"] for x in timing],
                           "index_seconds_sum": [x["index_seconds_sum"] for x in timing], "mean_wall_seconds": wall,
                           "mean_wall_reduction_percent": 100 * (1 - wall["parallel"] / wall["baseline"]),
                           "indexing_only_speed_ratio": wall["baseline"] / wall["parallel"],
                           "peak_working_set_MiB": [x["memory"]["PeakWorkingSetSize"] / 1048576 for x in timing],
                           "max_python_pts_list_bytes": max(x["max_python_pts_bytes"] for x in timing),
                           "parallel_fallbacks_each_pass": [sum(row["pts_parallel_fallback"] is not None for row in x["rows"]) for x in parallel]},
    "resource_contract": {"parallel_codec_threads_requested": 2, "python_workers": 0, "active_index_containers_maximum": 1,
                          "cross_video_prefetch": False, "python_pts_storage": "O(video_frame_count), unchanged list representation",
                          "absolute_memory_cap": None, "memory_limit_note": "Codec reference buffers depend on codec/resolution; measured process peaks are observations, not universal bounds."},
    "asset_gate": {k: v for k, v in load(RUN / "asset_seal.json").items() if k != "media"},
    "asset_gate_timing_note": "Additional byte-level video/runtime seal was checked after ABBA and replay; future runbook makes it a preflight. No timing rerun was needed.",
    "limits": ["Local Windows CPU/PyAV17.1 index timings are not GPU inference FPS.",
               "Cannot subtract this reduction from the older server 51.2185 seconds or promise recovered end-to-end time.",
               "No live model prepare/inference in this experiment; cached detection replay proves downstream equivalence only.",
               "Official GPU decoder frame correspondence remains a separate unresolved gate.",
               "No broad codec correctness claim from finite tests; unsupported capabilities, exceptions, corrupt flags and format changes use the original path."],
    "sources": {"pyav_threading_docs": "https://pyav.org/docs/stable/cookbook/basics.html#threading", "ffmpeg_threading_docs": "https://github.com/FFmpeg/FFmpeg/blob/master/doc/multithreading.txt"},
    "evidence": {p.name: sha(p) for p in sorted(RUN.glob("*.json"))}
}
target = ROOT / "analysis/pts_result.json"
target.parent.mkdir(exist_ok=True)
assert not target.exists()
target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"summary": str(target), "wall_means": wall, "reduction_percent": summary["ABBA_local_indexing"]["mean_wall_reduction_percent"]}))

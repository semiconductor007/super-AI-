"""Summarize collected spatial computation coverage and cost without labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collection", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.collection = a.collection.resolve()
    if a.output.exists():
        raise FileExistsError("Preserve prior summary")
    collection_path = next(a.collection.glob("collection_*.json"))
    collection = read(collection_path)
    run = a.collection / "extracted/runs/spatial_v001"
    status = read(run / "batch_status.json")
    outer = read(a.collection / "extracted/runs/launcher_timing.json")
    groups_path = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/metadata/video_groups.json"
    policy_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    groups, allowed = read(groups_path), set(read(policy_path)["video_ids"])
    assert set(groups) == allowed and len(allowed) == 121
    assert status["completed"] and status["exit_code"] == outer["exit_code"] == collection["launcher_exit_code"] == 0
    assert status["execute_requested"] and status["training_runs"] == status["scoring_runs"] == 0
    assert len(status["videos"]) == 121 and {r["video_id"] for r in status["videos"]} == allowed
    rows, timings, counts = [], Counter(), Counter()
    unavailability, rejected_refs, registration_reasons = Counter(), Counter(), Counter()
    families = defaultdict(Counter)
    evidence_shas = {}
    for receipt in status["videos"]:
        vid = receipt["video_id"]
        path = run / "videos" / vid / "evidence.json"
        assert receipt["status"] == "completed" and sha(path) == receipt["evidence_sha256"]
        evidence_shas[vid] = receipt["evidence_sha256"]
        e = read(path)
        assert e["video_id"] == vid and len(e["windows"]) == receipt["candidates"]
        reference = e["reference"]
        available = reference["status"] == "available"
        selected = next((r for r in reference["attempts"] if r["frame_id"] == reference["selected_frame_id"]), None)
        branch = selected["branch"] if selected else None
        inferred = sum(w["status"] == "inferred" for w in e["windows"])
        missing = Counter(w["reason"] for w in e["windows"] if w["status"] != "inferred")
        rejected_refs.update(r["geometry"]["reason"] for r in reference["attempts"] if not r["geometry"]["usable"])
        registration_reasons.update(r["reason"] for r in e["registration"] if r["status"] != "accepted")
        unavailability.update(missing)
        current = Counter(videos=1, native_frames=e["meta"]["frame_count"], windows=len(e["windows"]),
            table_reference_available_videos=int(available), strict_reference_videos=int(branch == "strict"),
            repaired_reference_videos=int(branch == "repair"), lifting_available_videos=int(inferred > 0),
            lifting_inferred_windows=inferred, lifting_unavailable_windows=len(e["windows"]) - inferred)
        counts.update(current); families[groups[vid]].update(current)
        timings.update(e["timing_seconds"])
        rows.append(dict(video_id=vid, family=groups[vid], reference_available=available, reference_branch=branch,
                         windows=len(e["windows"]), inferred_windows=inferred, unavailable_reasons=dict(missing),
                         extract_wall_seconds=e["timing_seconds"]["extract_total_wall"]))
    family_rows = []
    for family, row in sorted(families.items()):
        family_rows.append(dict(family=family, **dict(row), inferred_window_fraction=row["lifting_inferred_windows"] / row["windows"]))
    assert counts["windows"] == 17028 and counts["native_frames"] == 19778
    assert counts["lifting_inferred_windows"] == status["model_count_delta"]["lifting_windows_completed"]
    report = dict(schema="spatial_server_execution_summary.v1", completed=True,
        summarized_utc=datetime.now(timezone.utc).isoformat(), counts=dict(counts),
        inferred_window_fraction=counts["lifting_inferred_windows"] / counts["windows"],
        unavailability_reasons=dict(unavailability), rejected_reference_attempt_reasons=dict(rejected_refs),
        nonaccepted_registration_reasons=dict(registration_reasons), families=family_rows, videos=rows,
        started_utc=status["started_utc"], finished_utc=status["finished_utc"],
        runner_wall_seconds=status["runner_wall_seconds"], outer_wall_seconds=outer["process_wall_seconds"],
        video_timing_sums_seconds=dict(timings), model_calls=status["model_count_delta"],
        model_timing_seconds=status["models_final"]["timing_seconds"],
        model_load_seconds=status["models_final"]["model_load_seconds"],
        resource_observed_peaks=status["resource_observed_peaks"], resource_scope=status["resource_scope"],
        collection=dict(verified_members=len(collection["files"]), excluded_files=len(collection["excluded"]),
                        archive_bytes=collection["archive_bytes"], archive_sha256=collection["archive_sha256"],
                        launcher_exit_code=collection["launcher_exit_code"], gpu_after=collection["gpu_after"]),
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in
            (Path(__file__), collection_path, run / "batch_status.json", groups_path, policy_path)},
        evidence_sha256=evidence_shas, GT_read=False, training_runs=0, event_scores_computed=False,
        physical_accuracy_validated=False, complete_inference_fps=None,
        semantics="Coverage of finite public-model computation, not physical or event accuracy. Decode/table/registration/lifting only; no ball detector/event classifier.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(counts=report["counts"], unavailability=report["unavailability_reasons"],
        timings=report["video_timing_sums_seconds"], families=family_rows), ensure_ascii=False))


if __name__ == "__main__":
    main()

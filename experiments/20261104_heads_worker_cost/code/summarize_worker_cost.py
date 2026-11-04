"""Summarize one completed ABBA cost batch; no model, labels or accuracy scoring."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

ORDER = ["A1", "B1", "B2", "A2"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(run):
    batch = read(run / "batch_receipt.json")
    if not batch["completed"] or batch["model_runs_started"] != 4:
        raise ValueError("Only one complete four-arm batch can support this summary")
    if [r["arm"] for r in batch["arms"]] != ORDER:
        raise ValueError("ABBA order differs")
    rows = []
    predictions = None
    for item in batch["arms"]:
        arm = item["arm"]
        folder = run / arm
        receipt_path = folder / "arm_receipt.json"
        if sha(receipt_path) != item["receipt_sha256"]:
            raise ValueError("Arm receipt identity differs")
        receipt = read(receipt_path)
        if not receipt["completed"] or receipt["exit_code"] or receipt["stop_reason"]:
            raise ValueError("Failed arm cannot be summarized as a passed comparison")
        if receipt["protocol_sha256"] != batch["protocol_sha256"]:
            raise ValueError("Arm protocol identity differs")
        for name in ("predictions.jsonl", "run_status.json"):
            if sha(folder / name) != receipt[name + "_sha256"]:
                raise ValueError("Arm output identity differs")
        status = read(folder / "run_status.json")
        events = [json.loads(x) for x in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x]
        if predictions is None:
            predictions = events
        if events != predictions:
            raise ValueError("Final predictions differ")
        if arm != "A1" and not receipt["equivalence_to_A1"]["equivalent"]:
            raise ValueError("Full input/decision equivalence was not verified")
        performance, timing = status["performance"], status["timing"]
        rows.append(dict(arm=arm, frames=performance["total_frames"],
                         timing=timing, performance=performance,
                         process_wall_seconds=receipt["process_wall_seconds"],
                         head_seconds_including_thread_or_ipc=receipt["head_seconds_including_thread_or_ipc"],
                         feature_seconds=receipt["feature_seconds"],
                         resources=receipt["resource_observed_peaks"],
                         worker_exit=receipt.get("worker_cleanup", receipt.get("worker_exit")),
                         worker_preparation=receipt["solution_info"]["heads_runtime"].get("worker"),
                         probability_max_abs_difference=receipt.get("equivalence_to_A1", {}).get("probability_max_abs_difference", 0.)))
    averages = {}
    for kind in ("A", "B"):
        selected = [r for r in rows if r["arm"].startswith(kind)]
        seconds = statistics.mean(r["process_wall_seconds"] for r in selected)
        averages[kind] = dict(mean_process_wall_seconds=seconds,
                             combined_process_throughput_fps=sum(r["frames"] for r in selected) / sum(r["process_wall_seconds"] for r in selected),
                             mean_head_seconds=statistics.mean(r["head_seconds_including_thread_or_ipc"] for r in selected))
    pairs = []
    lookup = {r["arm"]: r for r in rows}
    for a, b in (("A1", "B1"), ("A2", "B2")):
        pairs.append(dict(reference=a, candidate=b,
                          process_seconds_saved=lookup[a]["process_wall_seconds"] - lookup[b]["process_wall_seconds"]))
    relative = 1 - averages["B"]["mean_process_wall_seconds"] / averages["A"]["mean_process_wall_seconds"]
    return dict(schema="heads_worker_cost_summary.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
                batch_receipt_sha256=sha(run / "batch_receipt.json"), protocol_sha256=batch["protocol_sha256"],
                model_runs_in_summary=0, training_runs=0, GT_read=False, scoring_runs=0,
                source_complete_inference_runs=4, exposed_public_videos=15, native_frames_per_run=2109,
                all_outputs_equal=True, outputs_per_run=len(predictions), arms=rows, averages=averages,
                pairs=pairs, relative_mean_full_process_time_reduction=relative,
                both_pairs_faster=all(p["process_seconds_saved"] > 0 for p in pairs),
                limits="Two runs per arm, ABBA descriptive comparison only. No hidden score, independent generalization, significance or stable cross-environment speed claim. Full process wall includes worker startup and atexit close. RSS is sampled process-tree memory; GPU is device-wide.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    doc = summarize(args.run_root.resolve())
    doc["summarizer_sha256"] = sha(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"output": str(args.output), "averages": doc["averages"],
                      "relative_reduction": doc["relative_mean_full_process_time_reduction"],
                      "both_pairs_faster": doc["both_pairs_faster"]}))


if __name__ == "__main__":
    main()

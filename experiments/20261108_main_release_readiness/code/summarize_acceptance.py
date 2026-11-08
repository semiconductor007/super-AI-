"""Summarize collected release acceptance evidence without scoring or rerunning."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence_root.resolve()
    destination = Path(__file__).resolve().parents[1] / "analysis/runtime_result_v001.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing summary: {destination}")
    missing, sources, issues = [], {}, []

    def read(relative, text=False):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            return None
        data = path.read_bytes()
        sources[relative] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        try:
            value = data.decode("utf-8").strip()
            return value if text else json.loads(value)
        except (UnicodeError, ValueError) as error:
            issues.append(f"Unreadable {relative}: {error}")
            return None

    prefix = "runs/acceptance_v001/"
    batch = read(prefix + "batch_receipt.json") or {}
    outer = read("runs/launcher_timing.json") or {}
    raw_exit = read("runs/launcher_exit_code.txt", text=True)
    try:
        exit_code = int(raw_exit) if raw_exit is not None else None
    except ValueError:
        exit_code = None
        issues.append("launcher_exit_code.txt is not an integer")
    if exit_code is not None and exit_code != 0:
        issues.append(f"Outer launcher exited {exit_code}")
    if outer and outer.get("exit_code") != exit_code:
        issues.append("Outer exit code and timing receipt disagree")
    commands = {item["name"]: item for item in batch.get("commands", [])}
    runs = {}
    for name, count, frames in (("pingpang_cold", 15, 2109), ("pingpang_warm", 15, 2109), ("basketball_cold", 2, 1500)):
        status = read(prefix + f"runs/{name}/run_status.json") or {}
        timing, totals = status.get("timing", {}), status.get("totals", {})
        videos, validation = status.get("videos", []), status.get("validation", {})
        complete = (status.get("status") == "ok" and totals.get("videos") == count
                    and totals.get("ok") == count and totals.get("frames") == frames
                    and len(videos) == count and all(v.get("status") == "ok" for v in videos)
                    and sum(v.get("frames", 0) for v in videos) == frames)
        if not complete or validation.get("n_errors") != 0:
            issues.append(f"{name}: complete frames/status/format not established")
        command = commands.get(name, {})
        runs[name] = {"status": status.get("status"), "totals": totals,
            "complete_public_frames": complete, "validation": validation,
            "backend": status.get("solution_info", {}).get("backend"),
            "infer_fps": status.get("performance", {}).get("infer_fps"),
            "timing": timing, "process_wall_seconds": command.get("elapsed_seconds"),
            "exit_code": command.get("exit_code"), "timed_out": command.get("timed_out")}
    comparisons = read(prefix + "prediction_comparison.json") or {}
    for name in ("cold_vs_warm", "cold_vs_reference", "warm_vs_reference"):
        comparison = comparisons.get(name)
        if not comparison:
            issues.append(f"Missing comparison: {name}")
        elif comparison.get("equal") is not True:
            issues.append(f"{name}: fixed prediction equivalence not established")
    if batch.get("completed") is not True:
        issues.append("Batch did not record completed=true")
    result = {"schema": "main_release_runtime_summary.v1", "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "evidence_root": str(root), "status": batch.get("status", "unknown"),
        "completed": batch.get("completed"), "plan_validated": batch.get("plan_validated"),
        "model_runs_started": batch.get("model_runs_started"), "started_at": batch.get("started_at"),
        "finished_at": batch.get("finished_at"), "batch_error": batch.get("error"),
        "launcher_exit_code": exit_code, "launcher_timing": outer, "runs": runs,
        "prediction_comparisons": comparisons, "paired_task_output_bytes": batch.get("paired_task_output_bytes"),
        "extra_environment": batch.get("extra_environment"), "missing_evidence": missing,
        "unresolved_items": issues, "sources": sources,
        "scope": "Actual explicit run.py acceptance; no scoring, training, retries, or protected33 access.",
        "not_verified": ["Platform anchor selection", "Exported platform image content", "Hidden evaluation"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "status": result["status"], "unresolved_items": issues,
                      "missing_evidence": missing}, ensure_ascii=False))


if __name__ == "__main__":
    main()

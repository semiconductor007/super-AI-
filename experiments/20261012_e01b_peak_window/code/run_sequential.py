"""Freeze and run one E01b trial. All GPU subprocesses are sequential."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE_EXP = Path(__file__).resolve().parents[1]
EXP = BASE_EXP / "runs/full_v1"
sys.path.insert(0, str(ROOT / "participant/pingpang"))


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def git_status():
    return subprocess.run(["git", "-c", "core.quotepath=false", "status", "--porcelain", "-z"],
                          cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8").split("\0")


def run(name, command):
    started = stamp()
    with (EXP / f"logs/{name}.log").open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        save(EXP / "active_child.json", {"stage": name, "pid": child.pid, "command": command, "started_at": started})
        code = child.wait()
    save(EXP / f"analysis/{name}_exit.json", {"name": name, "command": command, "pid": child.pid,
         "started_at": started, "finished_at": stamp(), "exit_code": code}, exclusive=True)
    print(name, "exit", code, flush=True)
    if code:
        raise RuntimeError(f"{name} failed; preserved outputs and stopped before the next stage")


def gpu_idle():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                            capture_output=True, text=True)
    if result.returncode or result.stdout.strip():
        raise RuntimeError("GPU unavailable or another compute process is active; stop")


def verify_run(folder, metadata):
    data = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
    actual = {v["video_id"]: v for v in data.get("videos", [])}
    assert data["status"] == "ok" and set(actual) == {v["video_id"] for v in metadata}
    for video in metadata:
        row = actual[video["video_id"]]
        assert row["status"] == "ok" and row["frames"] == video["n_frames"]
        assert not row.get("cpu_fallback", False)
    return data


def main():
    # Reject unavailable/busy GPUs before importing TensorRT or creating a run.
    gpu_idle()
    frozen = json.loads((BASE_EXP / "protocol.json").read_text(encoding="utf-8"))
    for relative, expected in frozen["source_sha256"].items():
        assert sha(ROOT / relative) == expected, f"Frozen E01b source changed: {relative}"
    from core.trt import expected_engine_path
    started = stamp()
    EXP.mkdir(parents=True, exist_ok=False)
    for directory in ["logs", "analysis", "runs", "cache"]:
        (EXP / directory).mkdir()
    model = ROOT / "participant/pingpang/participant/weights/ball.onnx"
    assert sha(model) == "a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543"
    source_cache = ROOT / "experiments/20261010_roi_improvement/runs/official_v1/official_public/trt_cache"
    engine = expected_engine_path(source_cache, model)
    assert engine.is_file(), engine
    metadata = json.loads((ROOT / "participant/pingpang/public_data/manifest.json").read_text(encoding="utf-8"))["videos"]
    assert len(metadata) == 15 and sum(v["n_frames"] for v in metadata) == 2109
    protected = {ROOT / "STATUS.md", ROOT / "participant/run_all.sh", model}
    if (ROOT / "AGENTS.md").exists():
        protected.add(ROOT / "AGENTS.md")
    for task in ["pingpang", "basketball"]:
        base = ROOT / "participant" / task
        integrity = base / ".integrity.json"
        protected.add(integrity)
        for relative, expected in json.loads(integrity.read_text(encoding="utf-8"))["protected"].items():
            path = base / relative
            assert sha(path) == expected
            protected.add(path)
        for path in (base / "participant").rglob("*.py"):
            if path.name not in ["ball_detector_e01b.py", "solution_e01b.py"]:
                protected.add(path)
        protected.update((base / "participant").rglob("*.json"))
    locked = {str(path.relative_to(ROOT)): sha(path) for path in sorted(protected)}
    inputs = {str(ROOT / "participant/pingpang/public_data" / v["path"]): sha(ROOT / "participant/pingpang/public_data" / v["path"]) for v in metadata}
    sources = [ROOT / "participant/pingpang/participant/ball_detector_e01.py",
               ROOT / "participant/pingpang/participant/ball_detector_e01b.py",
               ROOT / "participant/pingpang/participant/solution_e01b.py",
               ROOT / "participant/pingpang/participant/solution_e01.py", Path(__file__), BASE_EXP / "code/audit_same_heat.py",
               BASE_EXP / "code/check_decoder.py", ROOT / "experiments/blurball_20260929/code/scoring/score.py",
               ROOT / "participant/pingpang/public_data/manifest.json", ROOT / "participant/pingpang/public_data/gt_public.jsonl"]
    original_status = git_status()
    protocol = {"schema_version": 1, "trial": "E01b", "created_at": started, "status": "frozen_before_results",
        "server_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "original_git_status": original_status, "model_sha256": sha(model),
        "engine_source": str(engine), "engine_sha256": sha(engine), "input_video_sha256": inputs,
        "locked_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources}, "protected_file_sha256": locked,
        "decode_threshold": 0.7, "trajectory_confidence": 0.75, "output_channel": 1,
        "selection": "peak then mass then first raster pixel", "connectivity": 8, "peak_radius_heatmap_pixels": 2,
        "baseline": "E01 selected-region centroid", "candidate": "same-region 5x5 peak centroid",
        "peak_tie": "first raster pixel inside selected region", "window": "clip border; selected region only",
        "other_event_rules": "unchanged official Y extrema and 10-frame gap; same fid-1 alignment and boundary behavior",
        "stages": ["checks", "same_heat_audit", "baseline_full", "candidate_full", "score_and_preservation"],
        "parallel_gpu_runs": False, "training_runs": 0, "scope": "15-video public development regression",
        "external_or_holdout_evaluation": False,
        "limitations": ["No new holdout or certified contact annotations", "No public parameter search", "No default switch", "Audit timing is not benchmark FPS"]}
    save(EXP / "protocol.json", protocol, exclusive=True)
    status = {"status": "running", "started_at": started, "stage": "checks", "training_runs": 0,
              "formal_inference_runs": 0, "audit_detector_passes": 0, "pid": os.getpid()}
    save(EXP / "run_status.json", status)
    try:
        for task in ["pingpang", "basketball"]:
            run(f"{task}_integrity", [sys.executable, str(ROOT / f"participant/{task}/integrity.py"), "--verify"])
            run(f"{task}_environment", [sys.executable, str(ROOT / f"participant/{task}/scripts/check_env.py")])
        run("unit_checks", [sys.executable, "-B", str(BASE_EXP / "code/check_decoder.py"), "-v"])
        gpu_idle()
        status["stage"] = "same_heat_audit"
        save(EXP / "run_status.json", status)
        run("same_heat_audit", [sys.executable, "-B", str(BASE_EXP / "code/audit_same_heat.py"), "--experiment", str(EXP), "--engine", str(engine)])
        status["audit_detector_passes"] = 1
        outputs = {}
        for name, entry in [("baseline", "participant.solution_e01:Solution"), ("candidate", "participant.solution_e01b:Solution")]:
            gpu_idle()
            status["stage"] = f"{name}_full"
            save(EXP / "run_status.json", status)
            output = EXP / f"runs/{name}_full"
            output.mkdir(exist_ok=False)
            target_engine = expected_engine_path(output / "trt_cache", model)
            target_engine.parent.mkdir(parents=True)
            shutil.copyfile(engine, target_engine)
            assert sha(target_engine) == protocol["engine_sha256"]
            run(f"{name}_full", [sys.executable, "-B", str(ROOT / "participant/pingpang/run.py"),
                "--input", str(ROOT / "participant/pingpang/public_data"), "--output", str(output),
                "--solution", entry, "--decoder", "gpu", "--timeout-sec", "7200"])
            completed = verify_run(output, metadata)
            assert sha(target_engine) == protocol["engine_sha256"]
            assert completed["solution_info"]["backend"] == "tensorrt_cached"
            status["formal_inference_runs"] += 1
            outputs[name] = output
        scorer_path = ROOT / "experiments/blurball_20260929/code/scoring/score.py"
        assert sha(scorer_path) == "2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5"
        spec = importlib.util.spec_from_file_location("frozen_e01b_scorer", scorer_path)
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        reports = {}
        for name, output in outputs.items():
            report = scorer.evaluate(ROOT / "participant/pingpang/public_data/manifest.json",
                ROOT / "participant/pingpang/public_data/gt_public.jsonl", output / "predictions.jsonl", output / "run_status.json")
            assert report["performance"]["complete_run_verified"]
            save(output / "public_score.json", report, exclusive=True)
            reports[name] = report
        preservation = {relative: sha(ROOT / relative) == expected for relative, expected in locked.items()}
        assert all(preservation.values())
        after = git_status()
        allowed = ["experiments/20261012_e01b_peak_window/", "participant/pingpang/participant/ball_detector_e01b.py", "participant/pingpang/participant/solution_e01b.py"]
        old_changes = {row for row in original_status if row and not any(row[3:].startswith(p) for p in allowed)}
        assert {row for row in after if row and not any(row[3:].startswith(p) for p in allowed)} == old_changes
        save(EXP / "analysis/preservation.json", {"status": "passed", "files": preservation, "old_git_state_preserved": True}, exclusive=True)
        summary = {"status": "complete", "protocol_sha256": sha(EXP / "protocol.json"),
            "baseline": {k: reports["baseline"][k] for k in ["aggregate_event_metrics", "per_angle", "scores", "performance"]},
            "candidate": {k: reports["candidate"][k] for k in ["aggregate_event_metrics", "per_angle", "scores", "performance"]},
            "accuracy_delta": reports["candidate"]["scores"]["accuracy_out_of_75"] - reports["baseline"]["scores"]["accuracy_out_of_75"],
            "evidence": {str(p.relative_to(ROOT)): sha(p) for output in outputs.values() for p in [output / "predictions.jsonl", output / "run_status.json", output / "public_score.json"]},
            "default_changed": False, "adopted": False, "generalization": "unknown", "next_trial": "E02; not started"}
        save(EXP / "analysis/comparison.json", summary, exclusive=True)
        status.update(status="complete", stage="complete", finished_at=stamp(), exit_code=0)
    except Exception as error:
        status.update(status="failed", error=repr(error), finished_at=stamp(), exit_code=1)
        raise
    finally:
        save(EXP / "run_status.json", status)
    print("E01B_COMPLETE_NEXT_TRIAL_NOT_STARTED", flush=True)


if __name__ == "__main__":
    main()

"""Synthetic completed smoke and adversarial collection checks; no real model/data."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

import verify_smoke_outputs as verifier


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fixture(root):
    bundle, run = root / "bundle", root / "collected/runs/smoke_v001"
    bundle.mkdir(parents=True)
    run.mkdir(parents=True)
    ids = ["00_001", "01_001", "05_001", "06_001", "10_001", "13_001", "17_001", "19_001", "21_001", "22_001"]
    lengths = [193, 109, 839, 74, 95, 136, 693, 96, 143, 702]
    sizes = [7, 5, 53, 4, 4, 7, 31, 2, 4, 26]
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    resources = {"device": "cuda:0", "lifting_batch_size": 16, "registration_workers": 1,
                 "cv_threads": 1, "torch_threads": 2, "outer_timeout_seconds": 1200, "kill_grace_seconds": 30}
    save(bundle / "data/evidence_plan_v001.json", {"smoke_video_ids": ids, "fixed_resources": resources,
         "videos": [{"video_id": v, "camera_family": str(i)} for i, v in enumerate(ids)]})
    public = {"table_public_sha256": digest("synthetic table"), "lifting_public_sha256": digest("synthetic lifting"),
              "dependencies_sha256": digest("synthetic dependencies")}
    save(bundle / "data/evidence_protocol_v001.json", {"models": public})
    save(bundle / "PAYLOAD_MANIFEST.json", {"synthetic_only": True})
    save(bundle / "data/probe_raw_ball.jsonl", {"synthetic_only": True})
    (bundle / "rules").mkdir()
    (bundle / "rules/AGENTS.md").write_text("Synthetic rules identity only.\n")
    python = "/opt/fixed-env/bin/python"
    commands = [["nvidia-smi", "-L"], ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]]
    for task in ("pingpang", "basketball"):
        commands.extend([[python, "-B", f"/mnt/storage/participant/{task}/integrity.py", "--verify"],
                         [python, "-B", f"/mnt/storage/participant/{task}/scripts/check_env.py"]])
    save(run / "plan.json", {"execute": True, "commands": commands, "smoke_video_ids": ids,
         "fixed_resources": resources, "rules_snapshot_sha256": verifier.sha(bundle / "rules/AGENTS.md")})
    for i, cmd in enumerate(commands):
        stem = run / "checks" / f"preflight_{i:02d}"
        save(stem.with_suffix(".command.json"), {"argv": cmd, "pid": 1200+i})
        save(stem.with_suffix(".receipt.json"), {"exit_code": 0, "wall_seconds": .1})
        stem.with_suffix(".log").write_text("" if i == 1 else "synthetic successful check\n")
    env = {"torch": "2.1.2+cu118", "numpy": "1.26.4", "pyav": "17.1.0", "opencv": "4.8.1",
           "physical_gpu": 0, "cv_threads": 1, "torch_threads": 2, "cuda_build": "11.8", "python": "synthetic"}
    save(run / "environment.json", env)
    identity = {"table_sha256": public["table_public_sha256"], "lifting_sha256": public["lifting_public_sha256"],
                "dependency_sha256": public["dependencies_sha256"], "device": "cuda:0", "batch_size": 16,
                "torch_threads": 2, "cv_threads": 1, "strict_load": True, "warmup_calls": 0,
                "pretrained_backbone_download": False, **{k: env[k] for k in ("torch", "numpy", "opencv")}}
    counts = dict.fromkeys(verifier.COUNT_KEYS, 0)
    model = lambda: {**identity, "counts": dict(counts)}
    save(run / "models_loaded.json", model())
    videos, candidates, entries = [], [], []
    for vid, n, nc in zip(ids, lengths, sizes):
        meta = {"clip_id": vid, "frame_count": n, "pts_seconds": [f*.04 for f in range(n)], "media_sha256": digest(vid)}
        videos.append(meta)
        folder = run / "videos" / vid
        folder.mkdir(parents=True)
        rgb = [{"frame_id": f, "pts_seconds": meta["pts_seconds"][f], "rgb_sha256": digest(f"{vid}:{f}")} for f in range(n)]
        (folder / "rgb_frames.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rgb))
        save(folder / "rgb_frames.receipt.json", {"completed": True, "frames": n,
             "rgb_hash_file_sha256": verifier.sha(folder / "rgb_frames.jsonl")})
        before = model()
        windows = []
        for j in range(nc):
            fid = j+4
            cid = f"{vid}:{fid}"
            candidates.append({"video_id": vid, "candidate_id": cid, "native_frame": fid, "center_observation": {"x": 100., "y": 120.}})
            row = {"candidate_id": cid, "center_frame_id": fid, "center_pts_seconds": meta["pts_seconds"][fid],
                   "center_xy": [100., 120.]}
            if j == nc-1:
                row.update(status="unavailable", reason="insufficient_registered_context", model_available=False, raw_xyz_m=None)
            else:
                fs = list(range(fid-2, fid+3))
                row.update(status="inferred", reason="finite_model_output", model_available=True,
                           native_frames=fs, actual_times_seconds=[meta["pts_seconds"][f] for f in fs],
                           raw_xyz_m=[[.1, .2, .3] for _ in fs], legacy_world_xyz_m=[[.5625, 1.47, -.46] for _ in fs],
                           legacy_z_bottom_m=[-.48 for _ in fs], center_token_index=2)
            windows.append(row)
        for k, v in zip(verifier.COUNT_KEYS, [1, 1, (nc-2)//16+1, (nc-2)//16+1, nc-1, nc-1]):
            counts[k] += v
        evidence = {"video_id": vid, "meta": {"media_sha256": meta["media_sha256"]},
                    "resource_policy": {"per_video_caches_released": True}, "image_identity": {"source_frames": rgb},
                    "windows": windows, "reference": {"attempts": [{"frame_id": n//2, "geometry": {"reason": "synthetic_usable"}}],
                    "selected_frame_id": n//2}, "timing_seconds": {"extract_total_wall": .2}}
        save(folder / "evidence.json", evidence)
        entry = {"video_id": vid, "status": "completed", "evidence_sha256": verifier.sha(folder / "evidence.json"),
                 "rgb_hashes_sha256": verifier.sha(folder / "rgb_frames.jsonl"),
                 "window_statuses": dict(Counter(w["status"] for w in windows)),
                 "unknown_reasons": {"insufficient_registered_context": 1}, "wall_seconds": .3,
                 "model_receipt_before": before, "model_receipt_after": model()}
        entries.append(entry)
        save(folder / "receipt.json", entry)
    save(bundle / "data/videos.json", {"clips": videos})
    (bundle / "data/candidates.jsonl").write_text("".join(json.dumps(c)+"\n" for c in candidates))
    status = {"completed": True, "exit_code": 0, "execute_requested": True, "training_runs": 0, "scoring_runs": 0,
              "event_outputs": False, "input_identity_verified": True, "models_closed": True, "model_load_attempts": 1,
              "automatic_retries": 0, "automatic_expansion": False, "videos": entries, "models_final": model(),
              "runner_wall_seconds": 5., "resource_observed_peaks": {}}
    for k, rel in (("plan_sha256", "data/evidence_plan_v001.json"), ("protocol_sha256", "data/evidence_protocol_v001.json"),
                   ("payload_manifest_sha256", "PAYLOAD_MANIFEST.json"), ("raw_ball_sha256", "data/probe_raw_ball.jsonl")):
        status[k] = verifier.sha(bundle / rel)
    save(run / "batch_status.json", status)
    (run / "exit_code.txt").write_text("0\n")
    (run.parent / "launcher_exit_code.txt").write_text("0\n")
    save(run.parent / "launcher_timing.json", {"exit_code": 0, "process_wall_seconds": 6.})
    return bundle, run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    try:
        bundle, run = fixture(args.output / "fixture")
        report = verifier.verify(bundle, run)
        assert report["candidate_windows"] == 143 and report["window_statuses"] == {"inferred": 133, "unavailable": 10}
        save(args.output / "positive_report.json", report)
        rows.append({"name": "complete_synthetic_10_3080_143", "passed": True})

        def reject(name, relative, update=None, text=None, missing=False, expected=""):
            path = run / relative
            original = path.read_bytes()
            backup = path.with_name(path.name+".synthetic_missing")
            try:
                if missing:
                    path.rename(backup)
                elif text is not None:
                    path.write_text(text)
                else:
                    value = json.loads(original)
                    update(value)
                    save(path, value)
                try:
                    verifier.verify(bundle, run)
                except (ValueError, FileNotFoundError) as exc:
                    assert expected in str(exc), (name, str(exc))
                    rows.append({"name": name, "passed": True, "rejected_with": str(exc)})
                else:
                    raise AssertionError("Did not reject: "+name)
            finally:
                if missing:
                    backup.rename(path)
                else:
                    path.write_bytes(original)

        reject("outer_timeout_not_inner_success", "../launcher_exit_code.txt", text="124\n", expected="outer launcher")
        reject("missing_outer_receipt", "../launcher_timing.json", missing=True, expected="launcher_timing")
        reject("outer_timing_exit_mismatch", "../launcher_timing.json", lambda x: x.update(exit_code=1), expected="Outer timing")
        reject("outer_wall_shorter_than_runner", "../launcher_timing.json", lambda x: x.update(process_wall_seconds=4), expected="shorter")
        reject("missing_official_receipt", "checks/preflight_05.receipt.json", missing=True, expected="preflight_05")
        reject("failed_official_check", "checks/preflight_02.receipt.json", lambda x: x.update(exit_code=1), expected="Preflight failed")
        reject("changed_official_command", "checks/preflight_02.command.json", lambda x: x["argv"].append("--skip"), expected="command/PID")
        reject("occupied_gpu_precheck", "checks/preflight_01.log", text="123, other-python\n", expected="existing GPU")
        reject("changed_fixed_environment", "environment.json", lambda x: x.update(torch="2.2.0"), expected="Fixed torch")
        reject("unclosed_model", "batch_status.json", lambda x: x.update(models_closed=False), expected="lifecycle")
        reject("changed_batch_size", "models_loaded.json", lambda x: x.update(batch_size=8), expected="execution contract")
        reject("hidden_prevideo_model_calls", "models_loaded.json", lambda x: x["counts"].update(table_model_attempts=1), expected="before first video")
        reject("final_counter_discontinuity", "batch_status.json", lambda x: x["models_final"]["counts"].update(lifting_model_attempts=999), expected="Final model counter")
        # Keep duplicated per-video receipt consistent; only the batch16 counter claim is invalid.
        status_path, per_path = run / "batch_status.json", run / "videos/00_001/receipt.json"
        status_bytes, per_bytes = status_path.read_bytes(), per_path.read_bytes()
        try:
            status = json.loads(status_bytes)
            status["videos"][0]["model_receipt_after"]["counts"]["lifting_model_attempts"] += 1
            save(status_path, status)
            save(per_path, status["videos"][0])
            try:
                verifier.verify(bundle, run)
            except ValueError as exc:
                assert "batch16" in str(exc)
                rows.append({"name": "per_video_batch16_call_count", "passed": True, "rejected_with": str(exc)})
            else:
                raise AssertionError("Incorrect batch16 claim was accepted")
        finally:
            status_path.write_bytes(status_bytes)
            per_path.write_bytes(per_bytes)
        report = verifier.verify(bundle, run)
        rows.append({"name": "positive_restored_after_adversarial_checks", "passed": report["passed"]})
    except BaseException:
        rows.append({"name": "unexpected_check_failure", "passed": False, "traceback": traceback.format_exc()})
    receipt = {"schema": "result_verifier_synthetic_checks.v2", "created_utc": datetime.now(timezone.utc).isoformat(),
               "checks": rows, "passed": all(r["passed"] for r in rows), "verifier_sha256": verifier.sha(Path(verifier.__file__)),
               "check_source_sha256": verifier.sha(Path(__file__)), "synthetic_only": True, "model_calls": 0,
               "server_connections": 0, "real_labels_read": False}
    save(args.output / "receipt.json", receipt)
    print(json.dumps({"passed": receipt["passed"], "checks": len(rows), "receipt": str(args.output / "receipt.json")}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

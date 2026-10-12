"""Fixed 15 E01 snapshots: CPU geometry diagnostic, no event score or FPS."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "participant/pingpang"))
import numpy as np
from participant.ball_detector_e01 import extract_candidates
from participant.ball_detector_e01b import decode_peak_window


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    source = ROOT / "experiments/20261012_e01_components"
    snapshots = json.loads((source / "runs/same_heat_audit/summary.json").read_text(encoding="utf-8"))["representative_heatmaps"]
    assert len(snapshots) == 15
    paths = [ROOT / row["path"] for row in snapshots]
    for row, path in zip(snapshots, paths):
        assert sha(path) == row["sha256"]
    sources = list((EXP / "code").glob("*.py")) + [ROOT / "participant/pingpang/participant" / name for name in
        ["ball_detector_e01.py", "ball_detector_e01b.py", "solution_e01.py", "solution_e01b.py", "solution.py"]]
    protocol = {"trial": "E01b", "status": "frozen_before_cpu_diagnostic", "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "baseline": "E01 selected-region weighted centroid", "candidate": "same-region peak-centered 5x5 weighted centroid",
        "peak_radius_heatmap_pixels": 2, "peak_tie": "first raster pixel within selected region", "border": "clip square",
        "window_membership": "selected region only; threshold >0.7; connectivity 8",
        "selection": "unchanged E01 peak, mass, raster ranking", "confidence": "unchanged selected-region peak",
        "event_rules": "unchanged original: confidence 0.75, Y extrema, 10-frame gap, fid-1 once",
        "parameter_search": False, "training_runs": 0, "gpu_inference_runs": 0,
        "cached_inputs": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "evaluation_scope": "15 selected heatmaps from E01; incomplete sequence; no scores or FPS",
        "full_run_required": "fresh same-heat audit, E01 full baseline, E01b full candidate, sequential GPU0"}
    save(EXP / "protocol.json", protocol)
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as cache:
            heat = cache["heat"]
            width, height = int(cache["original_width"]), int(cache["original_height"])
            points = extract_candidates(heat, width, height)
            old = points[0] if points else None
            new = decode_peak_window(heat, width, height)
            assert (old is None) == (new is None)
            if old:
                assert all(getattr(old, k) == getattr(new, k) for k in ["conf", "mass", "area", "first_pixel"])
            rows.append({"source": str(path.relative_to(ROOT)), "observation_frame_id": int(cache["observation_frame_id"]),
                "baseline": vars(old) if old else None, "candidate": vars(new) if new else None,
                "center_distance_image_px": math.hypot(old.x - new.x, old.y - new.y) if old else None})
    distances = [r["center_distance_image_px"] for r in rows if r["center_distance_image_px"] is not None]
    summary = {"status": "complete_cpu_diagnostic_only", "heatmaps": len(rows), "valid_detections": len(distances),
        "changed_centers": sum(d > 1e-8 for d in distances), "max_center_distance_image_px": max(distances, default=0),
        "region_selection_and_confidence_preserved": True, "rows": rows,
        "event_metrics": None, "inference_fps": None, "full_gpu_trial_completed": False,
        "conclusion": "Center differences do not establish improved ball localization or contact event accuracy."}
    save(EXP / "analysis/cached_heat_diagnostic.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""One fixed read-only-cache probe: generate all predictions before reading GT.

This measures ball-coordinate coverage near 30 known contact events. It does
not generate contact events, event precision/F1, or complete inference FPS.
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
CAPTURE_EXP = ROOT / "experiments/20261014_combo_conflict_heatmap"
CAPTURE = CAPTURE_EXP / "runs/capture_v001/capture"
PUBLIC = ROOT / "experiments/20261013_e03_e06_combo/versions/v001/participant/pingpang/public_data"
MODULE = EXP / "versions/v001/participant/pingpang/participant/ball_components_v001/decoder.py"
RUN = EXP / "runs/components_probe_v001"
VIDEOS = ("v000001", "v000085", "v000106", "v000117")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def mechanism_checks(decoder):
    empty = decoder.decode(np.zeros((10, 20), np.float32), 200, 100)
    assert empty == dict(all_pixel=None, components=[], largest_mass=None)
    one = np.zeros((10, 20), np.float32)
    one[3:5, 6:8] = [[.8, .9], [.95, .85]]
    a = decoder.decode(one, 200, 100)
    assert len(a["components"]) == 1
    assert all(a["all_pixel"][k] == a["largest_mass"][k] for k in a["all_pixel"])
    two = np.zeros((10, 20), np.float32)
    two[4, 2], two[4, 16] = .9, .8
    b = decoder.decode(two, 200, 100)
    assert len(b["components"]) == 2 and 20 < b["all_pixel"]["x"] < 160
    assert b["largest_mass"]["x"] == 20
    scaled = decoder.decode(one, 400, 200)
    assert scaled["all_pixel"]["x"] == 2 * a["all_pixel"]["x"]
    assert scaled["all_pixel"]["y"] == 2 * a["all_pixel"]["y"]
    return dict(empty=True, single_component_exact=True, separated_peaks_not_averaged=True,
                original_size_scaling=True, synthetic_checks=4)


def coverage(options, gt):
    pairs = [(r, p) for r in options for p in r["points"]]
    if not pairs:
        return dict(covered=False, candidate_count=0, best_distance_px=None,
                    best_native_frame=None, no_detection_in_time_window=True)
    best_row, best_point = min(pairs, key=lambda pair: dist(pair[1], gt))
    distance = dist(best_point, gt)
    return dict(covered=distance <= 50.0, candidate_count=len(pairs),
                best_distance_px=distance, best_native_frame=best_row["native_frame"],
                best_point=best_point, no_detection_in_time_window=False)


def run():
    start = time.perf_counter()
    spec = importlib.util.spec_from_file_location("fixed_ball_components", MODULE)
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    checks = mechanism_checks(decoder)
    receipt = read(CAPTURE / "capture_receipt.json")
    status = read(CAPTURE.parent / "batch_status.json")
    assert sha(CAPTURE / "capture_receipt.json") == status["capture_receipt_sha256"]
    assert receipt["status"] == status["status"] == "ok"
    manifest = read(PUBLIC / "manifest.json")
    metas = {v["video_id"]: v for v in manifest["videos"] if v["video_id"] in VIDEOS}
    lock = read(ROOT / "experiments/20261013_e03_e06_combo/server_input_manifest.json")["files"]
    assert sha(PUBLIC / "manifest.json") == lock["manifest.json"]
    write(RUN / "protocol.json", dict(created_at=stamp(), video_ids=VIDEOS, threshold=.7,
        connectivity=8, selector="maximum heat mass; lower component label breaks ties",
        raw_heat_channel=1, point_time="input frame minus one, input zero excluded padding",
        coordinate_coverage="per known valid contact, any frame within +/-1 and distance <=50 original pixels",
        gt_not_loaded_yet=True, parameter_search=False, full_event_scoring=False,
        source_sha256=sha(MODULE), analysis_source_sha256=sha(Path(__file__)),
        capture_receipt_sha256=sha(CAPTURE / "capture_receipt.json"),
        manifest_sha256=sha(PUBLIC / "manifest.json")))
    generated = []
    raw_verified = []
    model_tick = time.perf_counter()
    for vid in VIDEOS:
        meta = metas[vid]
        for input_frame in range(meta["n_frames"]):
            rel = f"{vid}/heatmaps/input_{input_frame:06d}.npy"
            path = CAPTURE / rel
            digest = sha(path)
            assert digest == receipt["raw_files"][rel], rel
            heat = np.load(path, allow_pickle=False)
            assert heat.shape == (288, 512) and heat.dtype == np.float32
            result = decoder.decode(heat, meta["width"], meta["height"])
            generated.append(dict(video_id=vid, input_frame=input_frame,
                native_frame=input_frame - 1 if input_frame else None,
                center_is_padding=input_frame == 0,
                native_seconds=(input_frame - 1) / meta["fps"] if input_frame else None,
                time_basis="this historical fixed-public manifest only",
                width=meta["width"], height=meta["height"], **result))
            raw_verified.append(dict(path=rel, sha256=digest))
    generation_seconds = time.perf_counter() - model_tick
    assert len(generated) == len(raw_verified) == len(receipt["raw_files"]) == 702
    output_path = RUN / "frame_candidates.jsonl"
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in generated:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write(RUN / "generation_seal.json", dict(completed_at=stamp(), gt_not_loaded_yet=True,
        frame_candidates_sha256=sha(output_path), raw_files=raw_verified,
        cached_decode_seconds=generation_seconds, formal_fps=None))
    print("Generated and sealed all 702 frame candidates before reading GT.", flush=True)

    # Diagnostics may contain GT flags; load them only AFTER candidate sealing.
    exact_count = 0
    for vid in VIDEOS:
        original = rows(CAPTURE / vid / "diagnostics.jsonl")
        predicted = [r for r in generated if r["video_id"] == vid]
        assert len(original) == len(predicted)
        for old, new in zip(original, predicted):
            assert old["input_frame_id"] == new["input_frame"]
            assert old["center_frame_is_padding"] == new["center_is_padding"]
            gold, point = old["official_detection"], new["all_pixel"]
            assert (gold is None) == (point is None)
            if point is not None:
                assert all(gold[k] == point[k] for k in ("x", "y", "conf")), (vid, new["input_frame"])
            exact_count += 1
    assert sha(PUBLIC / "gt_public.jsonl") == lock["gt_public.jsonl"]
    gt_loaded_at = stamp()
    all_gt = rows(PUBLIC / "gt_public.jsonl")
    gt_rows = [(i, g) for i, g in enumerate(all_gt) if g["valid"] and g["video_id"] in VIDEOS]
    assert len(gt_rows) == 30
    real = [r for r in generated if not r["center_is_padding"]]
    outcomes = []
    for index, gt in gt_rows:
        near = [r for r in real if r["video_id"] == gt["video_id"] and abs(r["native_frame"] - gt["frame_id"]) <= 1]
        arms = {}
        for name in ("all_pixel", "largest_mass", "any_component_oracle"):
            options = []
            for row in near:
                points = row["components"] if name == "any_component_oracle" else ([] if row[name] is None else [row[name]])
                options.append(dict(native_frame=row["native_frame"], points=points))
            arms[name] = coverage(options, gt)
        outcomes.append(dict(event_id=f"public_gt_row_{index}", source_gt_row_zero_based=index,
            gt=gt, **arms, added_largest=not arms["all_pixel"]["covered"] and arms["largest_mass"]["covered"],
            lost_largest=arms["all_pixel"]["covered"] and not arms["largest_mass"]["covered"],
            added_any_component=not arms["all_pixel"]["covered"] and arms["any_component_oracle"]["covered"]))
    write(RUN / "gt_coordinate_coverage.json", dict(gt_loaded_at=gt_loaded_at,
        gt_sha256=sha(PUBLIC / "gt_public.jsonl"), outcomes=outcomes,
        note="Any-component coverage uses GT to select the best blob and is an oracle, not an implemented decision rule."))
    multi = [r for r in real if len(r["components"]) > 1]
    changes = [dict(video_id=r["video_id"], native_frame=r["native_frame"],
        component_count=len(r["components"]), displacement_px=dist(r["all_pixel"], r["largest_mass"]),
        component_pair_distance_px=max(dist(a, b) for a in r["components"] for b in r["components"]),
        all_pixel=r["all_pixel"], largest_mass=r["largest_mass"]) for r in multi]
    write(RUN / "multicomponent_changes.json", changes)
    ds = np.asarray([r["displacement_px"] for r in changes])
    by_video = {}
    for vid in VIDEOS:
        selected = [r for r in real if r["video_id"] == vid]
        events = [r for r in outcomes if r["gt"]["video_id"] == vid]
        by_video[vid] = dict(real_frames=len(selected),
            component_histogram=dict(Counter(len(r["components"]) for r in selected)),
            valid_contact_events=len(events),
            coordinate_covered={arm: sum(r[arm]["covered"] for r in events)
                for arm in ("all_pixel", "largest_mass", "any_component_oracle")})
    summary = dict(schema="fixed_ball_components_probe_v001", completed_at=stamp(),
        scope="4 previously exposed, error-selected public clips; historical ch1 heatmaps only",
        source_sha256=sha(MODULE), analysis_source_sha256=sha(Path(__file__)),
        frame_candidates_sha256=sha(output_path), mechanism_checks=checks,
        raw_heatmaps=702, raw_sha_verified=702, original_decoder_exact_matches=exact_count,
        padding_excluded=4, real_center_frames=len(real), native_last_frames_absent=4,
        multi_component_frames=len(multi),
        changed_non_gt_frames_count=sum(dist(r["all_pixel"], r["largest_mass"]) > 1e-9 for r in real if r["all_pixel"] is not None),
        changed_count_scope="All real frames without consulting GT, not a count restricted to unlabelled frames",
        largest_mass_displacement_px=dict(min=float(ds.min()), median=float(np.median(ds)),
            p90=float(np.percentile(ds, 90)), max=float(ds.max()), over50=int((ds > 50).sum())),
        known_valid_contact_events=30,
        ball_coordinate_coverage={arm: sum(r[arm]["covered"] for r in outcomes)
            for arm in ("all_pixel", "largest_mass", "any_component_oracle")},
        no_original_detection_in_pm1=sum(r["all_pixel"]["no_detection_in_time_window"] for r in outcomes),
        largest_mass_added=[r["event_id"] for r in outcomes if r["added_largest"]],
        largest_mass_lost=[r["event_id"] for r in outcomes if r["lost_largest"]],
        oracle_added=[r["event_id"] for r in outcomes if r["added_any_component"]],
        by_video=by_video, cached_generation_seconds=generation_seconds,
        total_seconds=time.perf_counter() - start, formal_fps=None,
        training_runs=0, new_neural_forward_calls=0, ssh_calls=0,
        limitations=["Coordinate coverage near known contacts is not event precision, recall or F1.",
            "Four exposed clips were historically selected for errors; not development121 generalization.",
            "Only ch1 was saved; overlapping temporal-channel fusion cannot be evaluated here.",
            "Connected components can be fragments of one blurred ball, not distinct objects.",
            "No new current-chain events, official score, runtime speed or adoption conclusion."])
    write(RUN / "summary.json", summary)
    write(EXP / "analysis/components_probe_v001.json", summary)
    observed = rows(ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/observations.jsonl")
    counts = Counter()
    for r in observed:
        if r["center_is_padding"]:
            counts["padding"] += 1
            continue
        counts["real_center_frames"] += 1
        d = r["detection"]
        counts["none" if d is None else "returned_below_reliable_075" if d["conf"] < .75 else "reliable"] += 1
    findings = dict(schema="frontend_findings_v001", date="2026-11-07",
        official_decoder=dict(input="3 RGB frames normalized to 1x9x288x512", used_output_channel=1,
            threshold=.7, center="weighted centroid of all above-threshold pixels",
            confidence="maximum heat value, not a calibrated probability of correct center",
            code="experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang/participant/ball_detector.py"),
        current_121_observations=dict(counts),
        observation_count_note="None includes out-of-view, occlusion and visually difficult frames; not a measured true-ball miss rate. No full heatmaps are saved in this121 cache.",
        current_fn_boundary="Before masked-gap:100 FN comprise10 no reliable candidates,79 not nominated correctly,11 within-branch conflicts. Those79 cannot all be attributed to detector errors.",
        prior_endpoint_failure=dict(record="experiments/20261014_combo_tip_trial/实验记录.md",
            public15_total_parent=75.453, candidate=75.313, final_xy_only_accuracy_delta=-1.563,
            conclusion="Fixed previous-motion blur endpoint rule failed; not retried here"),
        historical_heatmap_scope=dict(raw_maps=702, real_centers=698, multi_component_frames=18,
            capture_receipt="experiments/20261014_combo_conflict_heatmap/runs/capture_v001/capture/capture_receipt.json",
            historical_engine_sha256=receipt["engine_sha256"]),
        primary_sources=[
            dict(url="https://github.com/nttcom/WASB-SBDT/blob/main/src/detectors/postprocessor.py",
                 transferable="Separate connected blobs and retain weighted centers plus mass.",
                 limit="Model-specific score/threshold and tracker behavior cannot be copied as validated choices."),
            dict(url="https://github.com/qaz812345/TrackNetV3/blob/master/predict.py",
                 transferable="Combine overlapping-window predictions and handle incomplete boundary windows.",
                 limit="Author model uses different sequence context; current cache only contains ch1."),
            dict(url="https://people.cs.nycu.edu.tw/~yushuen/data/TrackNetV3.pdf",
                 transferable="Distinguish missing due to occlusion from leaving camera view before trajectory repair.",
                 limit="Badminton-specific height rule and trained rectifier are not directly transferable.")],
        current_result=summary["ball_coordinate_coverage"],
        next_decision_basis="Use this fixed probe as a mechanism check. Any development121 heatmap collection and current full-chain comparison require a separately prepared batch; no claim of benefit from more blobs alone.")
    write(EXP / "analysis/frontend_findings_v001.json", findings)
    print(json.dumps({k: summary[k] for k in ["multi_component_frames", "ball_coordinate_coverage", "largest_mass_added", "largest_mass_lost", "largest_mass_displacement_px", "total_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=False)
    started_at = stamp()
    with (RUN / "console.log").open("x", encoding="utf-8") as log:
        try:
            with redirect_stdout(log), redirect_stderr(log):
                run()
            write(RUN / "run_status.json", dict(status="completed", exit_code=0,
                started_at=started_at, finished_at=stamp()))
            (RUN / "exit_code.txt").write_text("0\n", encoding="utf-8")
        except Exception:
            traceback.print_exc(file=log)
            write(RUN / "run_status.json", dict(status="failed", exit_code=1,
                started_at=started_at, finished_at=stamp()))
            (RUN / "exit_code.txt").write_text("1\n", encoding="utf-8")
            raise
    print((RUN / "console.log").read_text(encoding="utf-8"))

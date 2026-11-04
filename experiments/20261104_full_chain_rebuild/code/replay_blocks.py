"""Run the four frozen whole-chain interventions on existing allowed caches only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/20261104_full_chain_rebuild"
RUNTIME = ROOT / "experiments/20261021_static_revisit/versions/v001/participant/pingpang"
CORE = EXP / "versions/v001/participant/pingpang/participant/full_chain_replay_v001.py"
NATIVE = ROOT / "experiments/20261026_pipeline_generalization_refactor/cache/20261102_g2_native15_evidence/payload/runs/native15_time2d_cpu_v001/G2"
PUBLIC = ROOT / "experiments/20261021_static_revisit/runs/full_v001/static_revisit"
RECEIPT = ROOT / "experiments/20261026_pipeline_generalization_refactor/analysis/native15_input_receipt.json"
INDEX = ROOT / "experiments/20261102_research_foundation/cache/native121/native_index.json"
POLICY = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
TIMELINE = ROOT / "experiments/20261103_annotation_reuse/runs/reuse_prepare_v001/timeline.json"
MANIFEST = ROOT / "participant/pingpang/public_data/manifest.json"
GT = ROOT / "participant/pingpang/public_data/gt_public.jsonl"
TEMPORAL_SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
PUBLIC_SCORER = ROOT / "experiments/20261103_public15_baseline/code/frozen_scorer.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def triples(rows):
    return [(p["frame_id"], p["x"], p["y"]) for p in rows]


def predictions(path):
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["video_id"]].append({k: r[k] for k in ("frame_id", "x", "y")})
    return out


def observations(diag, pts):
    rows = []
    for raw in diag["raw_detections"]:
        if raw["center_is_padding"]:
            continue
        f = raw["observed_frame_id"]
        row = dict(frame_id=f, timestamp_sec=pts[f], visible=False)
        d = raw["detection"]
        if d is not None and d["conf"] >= .75:
            row.update(visible=True, x=d["x"], y=d["y"], confidence=d["conf"])
        rows.append(row)
    return rows


def public_score(scorer, manifest, gt, rows):
    by_video = {v["video_id"]: scorer.score_events(rows[v["video_id"]], gt[v["video_id"]]) for v in manifest}
    by_angle = {}
    for angle in scorer.ANGLES:
        group = [by_video[v["video_id"]] for v in manifest if v["angle"] == angle]
        by_angle[angle] = scorer.prf(*(sum(x[k] for x in group) for k in ("tp", "fp", "fn")))
    pooled = scorer.prf(*(sum(x[k] for x in by_video.values()) for k in ("tp", "fp", "fn")))
    return dict(pooled=pooled, by_angle=by_angle, by_video=by_video,
                accuracy_points_out_of75=sum(x["f1"] * 25 for x in by_angle.values()),
                speed_points=None, total_competition_score=None)


def run(out):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(RUNTIME))
    import participant
    core = module("participant.full_chain_replay_v001", CORE)
    from participant.contact_pair_v001.runtime import Head
    from participant.ds_unified_v001.gate import Gate
    head, gate = Head(), Gate("threeclass")
    ts = module("frozen_temporal_scorer", TEMPORAL_SCORER)
    ps = module("frozen_public_scorer", PUBLIC_SCORER)
    receipt = read(RECEIPT)["files"]
    index = {v["source_video_id"]: v for v in read(INDEX)["clips"]}
    allowed = set(read(POLICY)["video_ids"])
    source_ids = {v["source_video_id"] for v in receipt}
    assert len(receipt) == len(source_ids) == 15 and source_ids <= allowed
    timeline = read(TIMELINE)
    timeline["clips"] = [v for v in timeline["clips"] if v["clip_id"] in source_ids]
    assert len(timeline["clips"]) == 15
    ts.validate_timeline(timeline)
    manifest = read(MANIFEST)["videos"]
    gt = ps.load_events(GT, {v["video_id"]: v for v in manifest}, ground_truth=True)
    native_inputs = []
    for r in receipt:
        v = index[r["source_video_id"]]
        assert v["media_sha256"] == r["sha256"] and v["frame_count"] == r["native_frames"]
        native_inputs.append(dict(video_id=r["clip_id"], source_id=r["source_video_id"],
                                  meta=dict(width=v["width"], height=v["height"], n_frames=v["frame_count"], fps=r["manifest_integer_fps"]),
                                  pts=v["pts_seconds"], family=v["camera_family"]))
    public_inputs = [dict(video_id=v["video_id"], source_id=v["video_id"], meta=v,
                          pts=[f / v["fps"] for f in range(v["n_frames"])], family=v["angle"]) for v in manifest]
    report = dict(scope="Historical, exposed cached-evidence mechanism analysis; no independent generalization or inference FPS",
                  training_runs=0, new_video_inference_runs=0, protected33_used=False,
                  native15_source_ids=sorted(source_ids), native15_families=sorted({v["family"] for v in native_inputs}),
                  public_clock="Historical manifest-frame/FPS clock reproduced; not a native-time robustness claim",
                  native_clock="Original native PTS from development121 index", results={})
    tracked = [CORE, Path(__file__), EXP / "protocol.json", RECEIPT, INDEX, POLICY, TIMELINE, MANIFEST, GT, TEMPORAL_SCORER, PUBLIC_SCORER,
               RUNTIME / "participant/weights/contact_pair_v001/temporal_best.pth", RUNTIME / "participant/weights/contact_fallback_v001.npz"]
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in tracked}
    stage_fields = {"01_b0": ("baseline_events",), "02_e03": ("combined_before_filter",),
                    "03_e06": ("combo_final_original",), "04_e05": ("final_release_output",),
                    "05_z_only": ("automatic_z", "events"), "06_fusion": ("automatic_z", "fused"),
                    "07_joint": ("z_joint_v001", "final_output"), "08_plane": ("z_plane_v001", "final_output"),
                    "09_short_gap": ("z_gap_v001", "after_short_gap"), "10_gap_no_heads": ("z_gap_v001", "final_output"),
                    "11_tcn": ("contact_pair_v001", "final_output"), "12_mlp": ("ds_unified_v001", "final_output")}
    for label, cache, inputs in [("native15", NATIVE, native_inputs), ("public15", PUBLIC, public_inputs)]:
        original = predictions(cache / "predictions.jsonl")
        hashes[str((cache / "predictions.jsonl").relative_to(ROOT)).replace("\\", "/")] = sha(cache / "predictions.jsonl")
        data = {arm: defaultdict(dict) for arm in core.ARMS}
        checks = []
        calls = {arm: dict(tcn_forwards=0, mlp_calls=0) for arm in core.ARMS}
        for v in inputs:
            vid = v["video_id"]
            path = cache / "diagnostics" / (vid + "_events.json")
            d = read(path)
            hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = sha(path)
            obs = observations(d, v["pts"])
            for arm in core.ARMS:
                result = core.replay(d, v["meta"], obs, arm=arm, head=head, gate=gate)
                if arm == "full":
                    equal = {}
                    for name, fields in stage_fields.items():
                        target = d
                        for field in fields:
                            target = target[field]
                        equal[name] = triples(result["stages"][name]) == triples(target)
                    equal["13_static_final"] = triples(result["final_events"]) == triples(original[vid])
                    checks.append(dict(video_id=vid, exact_stage_matches=equal))
                    if not all(equal.values()):
                        write(out / label / "reproduction_mismatch.json", dict(checks=checks, stages=result["stages"]))
                        raise AssertionError(f"{label}/{vid}: full replay differs at {[k for k,x in equal.items() if not x]}")
                for name, events in result["stages"].items():
                    data[arm][name][vid] = events
                diag = result["diagnostic"]
                calls[arm]["tcn_forwards"] += diag["contact_pair_v001"].get("model_forwards", 0)
                calls[arm]["mlp_calls"] += diag["ds_unified_v001"].get("cpu_mlp_calls", 0)
                write(out / label / arm / "decisions" / (vid + ".json"), {
                    k: diag[k] for k in ("local_release", "z_joint_v001", "z_plane_v001", "z_gap_v001", "contact_pair_v001", "ds_unified_v001", "static_revisit_v001")})
            print(f"{label} {vid}: exact full replay and four arms complete", flush=True)
        write(out / label / "reproduction.json", checks)
        report["results"][label] = dict(exact_full_reproduced_videos=len(checks), arms={})
        for arm in core.ARMS:
            stage_scores = {}
            for stage, byvideo in data[arm].items():
                if label == "public15":
                    scored = public_score(ps, manifest, gt, byvideo)
                    stage_scores[stage] = {k: scored[k] for k in ("pooled", "by_angle", "accuracy_points_out_of75")}
                    if stage == "13_static_final":
                        write(out / label / arm / "public_score.json", scored)
                else:
                    rows = [dict(clip_id=v["source_id"], native_frame_id=e["frame_id"], pts_seconds=v["pts"][e["frame_id"]], x=e["x"], y=e["y"])
                            for v in inputs for e in byvideo[v["video_id"]]]
                    scored = ts.evaluate(timeline, rows, 0.)
                    stage_scores[stage] = {k: scored[k] for k in ("metrics_on_evaluable_regions", "unknown_excluded_predictions", "per_camera_family")}
                    if stage == "13_static_final":
                        write(out / label / arm / "strict.json", scored)
                        relaxed = ts.evaluate(timeline, rows, .040)
                        write(out / label / arm / "tolerance40ms.json", relaxed)
                        stage_scores[stage]["tolerance40ms"] = relaxed["metrics_on_evaluable_regions"]
                write(out / label / arm / "stage_outputs" / (stage + ".json"), byvideo)
            final = data[arm]["13_static_final"]
            predfile = out / label / arm / "predictions.jsonl"
            predfile.write_text("".join(json.dumps(dict(video_id=v["video_id"], **e)) + "\n" for v in inputs for e in final[v["video_id"]]), encoding="utf-8")
            report["results"][label]["arms"][arm] = dict(stages=stage_scores, model_calls=calls[arm])
    for p in sorted((RUNTIME / "participant").rglob("*.py")):
        hashes[str(p.relative_to(ROOT)).replace("\\", "/")] = sha(p)
    write(out / "input_source_hashes.json", hashes)
    write(out / "summary.json", report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), status="running", command=sys.argv,
                  python=sys.executable, torch_threads=2, torch_interop_threads=1,
                  cached_replay_only=True, inference_fps=None, full_pipeline_fps=None)
    write(out / "run_status.json", status)
    try:
        report = run(out)
        status.update(status="complete", exit_code=0)
        print(json.dumps({dataset: {arm: a["stages"]["13_static_final"] for arm, a in d["arms"].items()} for dataset, d in report["results"].items()}, ensure_ascii=False), flush=True)
    except Exception:
        status.update(status="failed", exit_code=1)
        (out / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), cpu_replay_wall_seconds=time.perf_counter() - start)
        write(out / "run_status.json", status)


if __name__ == "__main__":
    main()

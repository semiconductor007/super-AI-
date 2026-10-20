"""Bounded local audit of frozen pipeline evidence; never trains or edits runtime.

Run with the existing CPU environment. Outputs only to this audit's new runs/
directory. Public stages are same-stream diagnostics, not independent holdout
results or a complete leave-one-component-out experiment.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def events(path):
    out = defaultdict(list)
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["video_id"]].append(row)
    return out


def identity(p):
    return p["frame_id"], p["x"], p["y"]


def points(rows):
    return [{k: r[k] for k in ("frame_id", "x", "y")} for r in rows]


def load_function(path, name, namespace):
    # Load only the reviewed pure evaluation function, not a training main.
    tree = ast.parse(Path(path).read_text(encoding="utf8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/mCloudDownload"))
    parser.add_argument("--run", default="audit_v001")
    args = parser.parse_args()
    if Path(args.run).name != args.run:
        raise ValueError("Run must be one new directory name")
    root = args.root
    exp = root / "experiments/20261020_pipeline_combination_audit"
    out = exp / "runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    status = dict(started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  status="running", training_runs=0, full_video_inference_runs=0,
                  ssh_calls=0, gpu_forwards=0)
    tracked = set()

    def track(path):
        path = Path(path)
        tracked.add(path)
        return path

    def save(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf8")

    save("run_status.json", status)
    try:
        import numpy as np
        runtime = root / "experiments/20261018_p3_compact_diagnostics/versions/v001/participant/pingpang"
        source = runtime / "participant"
        integration = root / "experiments/20261018_event_selector_integration"
        verifier = root / "experiments/20261016_event_verifier"
        cache = verifier / "runs/pilot_v001_features"
        ds = root / "deepseek_audit/20261020_pingpang_idea_review"
        sys.path[:0] = [str(runtime), str(integration / "code")]
        import frozen_scorer as scorer
        from participant.contact_pair_v001.features import make_features, NAMES
        from participant.e03_e06_v001.supplement import supplement
        from participant.e06_v001.prior import select, Config
        from participant.z_joint_v001.fusion import baseline_fuse, supported_fuse
        from participant.z_plane_v001.evidence_filter import filter_events as plane
        from participant.z_gap_v001.strategies import filter_events as short
        from participant.z_gap_v001.one_sided import filter_events as one

        track(integration / "code/frozen_scorer.py")
        for path in source.rglob("*.py"):
            track(path)
        for path in source.rglob("*.json"):
            track(path)
        weights = track(ds / "candidate/model/existence_gate_v001.npz")
        cfg = read(track(ds / "candidate/participant/pingpang/participant/existence_gate_v001/config.json"))
        assert sha(weights) == cfg["checkpoint_sha256"]
        arrays = np.load(weights, allow_pickle=False)
        assert list(arrays["features"]) == NAMES == cfg["features"]
        assert float(arrays["threshold"]) == cfg["threshold"]
        threshold = cfg["threshold"]
        gate_calls = 0

        def gate(features):
            nonlocal gate_calls
            gate_calls += 1
            x = (features.astype(np.float64) - arrays["mu"]) / arrays["sd"]
            x = np.maximum(x @ arrays["W1"].T + arrays["b1"], 0)
            x = np.maximum(x @ arrays["W2"].T + arrays["b2"], 0)
            scores = (x @ arrays["W3"].T + arrays["b3"])[:, 0]
            assert np.isfinite(scores).all()
            return scores

        manifest = read(track(root / "participant/pingpang/public_data/manifest.json"))["videos"]
        gt = events(track(root / "participant/pingpang/public_data/gt_public.jsonl"))
        final = events(track(integration / "runs/full_v001/candidate/predictions.jsonl"))
        aggregate = defaultdict(lambda: defaultdict(Counter))
        per_video = []
        transitions = []
        overlaps = []
        geometry = []
        substitutions = []
        costs = Counter()
        replay_checks = Counter()
        for v in manifest:
            vid = v["video_id"]
            d = read(track(integration / f"runs/full_v001/candidate/diagnostics/{vid}_events.json"))
            perf = read(track(integration / f"runs/full_v001/candidate/diagnostics/{vid}_performance.json"))
            for key, value in perf.items():
                if key.endswith("_sec") and isinstance(value, (int, float)):
                    costs[key] += value
            dimensions = dict(width=v["width"], height=v["height"])
            fps = d["automatic_z"].get("actual_container_fps") or v["fps"]
            x = make_features(d, v["n_frames"], width=v["width"], height=v["height"], fps=fps)
            scores = gate(x)
            stage = {
                "01_b0": d["baseline_events"],
                "02_b0_e03_before_e06": d["combined_before_filter"],
                "03_e06": d["combo_final_original"],
                "04_e05_2d": d["final_release_output"],
                "05_z_only": d["automatic_z"]["events"],
                "06_z_first_fusion": d["automatic_z"]["fused"],
                "07_joint": d["z_joint_v001"]["final_output"],
                "08_plane": d["z_plane_v001"]["final_output"],
                "09_short_gap": d["z_gap_v001"]["after_short_gap"],
                "10_gap_no_heads": d["z_gap_v001"]["final_output"],
                "11_old_head": d["contact_pair_v001"]["final_output"],
            }
            assert points(final[vid]) == points(stage["11_old_head"])
            stage["12_new_head_only"] = [p for p in stage["10_gap_no_heads"] if scores[p["frame_id"]] >= threshold]
            stage["13_both_heads"] = [p for p in stage["11_old_head"] if scores[p["frame_id"]] >= threshold]
            checks = [
                (supplement(stage["01_b0"], d["e03"]["candidates"])[0], stage["02_b0_e03_before_e06"]),
                (select(stage["02_b0_e03_before_e06"], d["e06"]["prior"], Config())[0], stage["03_e06"]),
                (baseline_fuse(stage["05_z_only"], stage["04_e05_2d"])[0], stage["06_z_first_fusion"]),
                (supported_fuse(stage["05_z_only"], stage["04_e05_2d"], d["automatic_z"]["candidates"],
                                v["width"], v["height"])[0], stage["07_joint"]),
                (plane(stage["07_joint"], d, "plane3")[0], stage["08_plane"]),
                (short(stage["08_plane"], d, dimensions, "short_gap_plane")[0], stage["09_short_gap"]),
                (one(stage["09_short_gap"], d, dimensions)[0], stage["10_gap_no_heads"]),
            ]
            for actual, expected in checks:
                assert actual == expected, f"Replay differs for {vid}"
                replay_checks["exact_stage_replays"] += 1
            measured = {}
            for name, ps in stage.items():
                metric = scorer.score_events(points(ps), gt[vid])
                counts = {k: metric[k] for k in ("tp", "fp", "fn", "predictions", "ignored_predictions")}
                aggregate[name][v["angle"]].update(counts)
                measured[name] = counts
            per_video.append(dict(video_id=vid, angle=v["angle"], stages=measured))
            order = ["01_b0", "02_b0_e03_before_e06", "03_e06", "04_e05_2d",
                     "06_z_first_fusion", "07_joint", "08_plane", "09_short_gap",
                     "10_gap_no_heads", "11_old_head", "13_both_heads"]
            for before, after in zip(order, order[1:]):
                a, b = {identity(p) for p in stage[before]}, {identity(p) for p in stage[after]}
                transitions.append(dict(video_id=vid, before=before, after=after,
                    removed=[list(p) for p in sorted(a-b)], added=[list(p) for p in sorted(b-a)],
                    tp_change=measured[after]["tp"]-measured[before]["tp"],
                    fp_change=measured[after]["fp"]-measured[before]["fp"]))
            # Evaluate all three geometric predicates on the SAME pre-filter pool.
            pool = stage["07_joint"]
            keys = {identity(p) for p in pool}
            funcs = {"plane": lambda ps: plane(ps, d, "plane3")[0],
                     "short": lambda ps: short(ps, d, dimensions, "short_gap_plane")[0],
                     "one": lambda ps: one(ps, d, dimensions)[0]}
            rejected = {name: keys-{identity(p) for p in fn(pool)} for name, fn in funcs.items()}
            perm_equal = True
            for order3 in itertools.permutations(funcs):
                ps = pool
                for name in order3:
                    ps = funcs[name](ps)
                perm_equal &= ps == stage["10_gap_no_heads"]
            no_plane = funcs["one"](funcs["short"](pool))
            geometry.append(dict(video_id=vid, actual_fps=d["automatic_z"].get("actual_container_fps"),
                pool_size=len(pool), rejected={k:[list(p) for p in sorted(val)] for k,val in rejected.items()},
                plane_not_short=[list(p) for p in sorted(rejected["plane"]-rejected["short"])],
                no_plane_equals_parent=no_plane == stage["10_gap_no_heads"],
                all_six_orders_equal=perm_equal))
            direct = {identity(p) for p in stage["05_z_only"]}
            deleted_by_ds = {identity(p) for p in stage["11_old_head"]}-{identity(p) for p in stage["13_both_heads"]}
            overlaps.append(dict(video_id=vid, direct_z_count=len(direct),
                new_head_deleted_direct_z=[list(p) for p in sorted(direct & deleted_by_ds)]))
            for change in d["contact_pair_v001"]["changes"]:
                old, new = change["old"]["candidate"], change["new"]["candidate"]
                substitutions.append(dict(video_id=vid, old=points([old])[0], new=points([new])[0],
                    old_exists_score=float(scores[old["frame_id"]]), new_exists_score=float(scores[new["frame_id"]]),
                    old_kept_by_new_head=bool(scores[old["frame_id"]]>=threshold),
                    new_kept_by_new_head=bool(scores[new["frame_id"]]>=threshold),
                    new_would_pass_all_geometry=all(bool(fn([new])) for fn in funcs.values())))

        stage_totals = {}
        for name, angles in aggregate.items():
            total = sum((q for q in angles.values()), Counter())
            score = sum(25*scorer.prf(angles[a]["tp"], angles[a]["fp"], angles[a]["fn"])["f1"] for a in scorer.ANGLES)
            stage_totals[name] = dict(total=total, per_angle=angles, accuracy_points=score)
        save("public_stage_audit.json", dict(scope="Same-stream public development diagnostics; not hidden or blind",
             stage_totals=stage_totals, per_video=per_video, transitions=transitions,
             replay_checks=replay_checks, geometry=geometry, direct_z=overlaps, old_head_changes=substitutions,
             historical_timing_sums=costs, timing_warning="Overlapping clocks; do not add these into full FPS. Historical pre-P1 run."))

        # Re-evaluate on actual cached output using precisely the existing
        # interval masking, assignment and coverage functions.
        namespace = dict(itertools=itertools, math=math, Counter=Counter)
        clusters = load_function(track(verifier / "versions/v001/participant/pingpang/participant/event_verifier_v001/interval_loss.py"), "clusters", namespace)
        coverage = load_function(track(verifier / "code/run_pair_selection.py"), "coverage", namespace)
        idx = read(track(cache / "index.json"))
        lookup = {s["segment_id"]:s for s in idx["segments"]}
        old_parent = events(track(cache / "predictions.jsonl"))
        internal = {}
        for role, run, evaluation in [("development", "pair_selection_v003", "development_evaluation.json"),
                                      ("confirmation", "confirmation_selection_v001", "confirmation_evaluation.json")]:
            path = verifier / "runs" / run
            previous = read(track(path / evaluation))
            old_head = events(track(path / "predictions.jsonl"))
            totals = defaultdict(Counter)
            details = []
            for rec in previous["segments"]:
                sid = rec["segment_id"]
                seg = lookup[sid]
                groups, excluded = clusters(seg["events"], seg["unknown_frames"])
                es = [e for group in groups for e in group["events"]]
                feature_path = track(cache / seg["path"])
                assert sha(feature_path) == seg["sha256"]
                x = np.load(feature_path, allow_pickle=False)["features"]
                scores = gate(x)
                arms = {"no_heads":old_parent[sid], "old_head":old_head[sid],
                        "new_head_only":[p for p in old_parent[sid] if scores[p["frame_id"]]>=threshold],
                        "both_heads":[p for p in old_head[sid] if scores[p["frame_id"]]>=threshold]}
                metrics = {}
                for name, ps in arms.items():
                    q = coverage(es, ps)
                    metrics[name] = q
                    totals[name].update(outputs=len(ps), eligible_landings=q["eligible_landings"],
                                        covered_landings=q["one_to_one_covered_landings"])
                    totals[name].update(q["categories"])
                lost = sorted(set(metrics["old_head"]["individually_covered_ids"]) -
                              set(metrics["both_heads"]["individually_covered_ids"]))
                details.append(dict(segment_id=sid, metrics=metrics, lost_by_new_head=lost))
            internal[role] = dict(totals=totals, segments=details,
                scope="Existing grouped set already opened; interval coverage only, no full-video FP/F1 or XY accuracy")
        save("internal_head_combinations.json", internal)
        save("input_identity.json", dict(
            candidate_commit="6ba55c3a1997fafda9c556b2648799a68d539e99",
            entry="participant.contact_position_v001.solution:Solution",
            runtime_root=str(runtime.parent), existence_threshold=threshold,
            files=[dict(path=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(tracked)],
            audit_script_sha256=sha(__file__)))
        status.update(status="ok", exit_code=0, existence_mlp_batches=gate_calls,
                      exact_public_stage_checks=int(replay_checks["exact_stage_replays"]))
        summary = {"public":stage_totals,
                          "internal":{r:q["totals"] for r,q in internal.items()},
                          "geometry_no_plane_equal":all(q["no_plane_equals_parent"] for q in geometry),
                          "geometry_permutations_equal":all(q["all_six_orders_equal"] for q in geometry),
                          "old_head_substitutions":substitutions,
                          "historical_cost_sums":costs}
        log = json.dumps(summary, ensure_ascii=True)
        (out / "run.log").write_text(log + "\n", encoding="utf8")
        print(log)
    except BaseException as exc:
        status.update(status="failed", exit_code=1, error=repr(exc))
        raise
    finally:
        status["finished_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
        save("run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()

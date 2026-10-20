"""Check the supplied final-event ledger without rewriting its source files.

CPU only. Recompute the nine supplied policies; do not search thresholds.
Historical missing evidence is distinguished from a negative observation.
"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/mCloudDownload"))
    parser.add_argument("--run", default="supplement_v001")
    args = parser.parse_args()
    root = args.root
    assert Path(args.run).name == args.run
    out = root / "experiments/20261020_pipeline_combination_audit/runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    status = dict(started_at=datetime.now().astimezone().isoformat(), status="running",
                  training_runs=0, gpu_forwards=0, full_video_inference_runs=0, ssh_calls=0)

    def save(name, data):
        (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf8")

    save("run_status.json", status)
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)
        ds = root / "deepseek_audit/20261020_pingpang_idea_review"
        integration = root / "experiments/20261018_event_selector_integration"
        runtime = root / "experiments/20261018_p3_compact_diagnostics/versions/v001/participant/pingpang"
        sys.path[:0] = [str(integration / "code"), str(runtime)]
        import frozen_scorer as fs
        from participant.contact_pair_v001.features import make_features
        from participant.contact_pair_v001.runtime import Head
        from participant.z_plane_v001.evidence_filter import filter_events as plane_filter

        paths = [ds / p for p in (
            "给组合审计的交接.md", "analysis/audit_readme.md",
            "analysis/f1_evidence_table.json", "analysis/f1_evidence_table.csv",
            "analysis/signal_effects.csv", "code/f1_cross_model.py", "code/f3_export_for_audit.py",
            "candidate/model/existence_gate_v001.npz")]
        paths += [integration / "code/frozen_scorer.py",
                  integration / "runs/full_v001/candidate/predictions.jsonl",
                  root / "participant/pingpang/public_data/manifest.json",
                  root / "participant/pingpang/public_data/gt_public.jsonl",
                  runtime / "participant/weights/contact_pair_v001/temporal_best.pth"]
        table = json.loads(read(paths[2]))
        csv_table = list(csv.DictReader(read(paths[3]).splitlines()))
        by = {(r["video"], r["frame"]): r for r in table}
        assert len(by) == len(table) == len(csv_table) == 110
        for r, c in zip(table, csv_table):
            assert all(str(r[k]) == c[k] for k in c), "CSV differs from JSON"
        videos = json.loads(read(root / "participant/pingpang/public_data/manifest.json"))["videos"]

        def lines(p):
            result = defaultdict(list)
            for line in read(p).splitlines():
                if line.strip():
                    r = json.loads(line)
                    result[r["video_id"]].append(r)
            return result

        gt = lines(root / "participant/pingpang/public_data/gt_public.jsonl")
        preds = lines(integration / "runs/full_v001/candidate/predictions.jsonl")
        assert set(by) == {(v, p["frame_id"]) for v, ps in preds.items() for p in ps}
        head = Head()
        weights = np.load(ds / "candidate/model/existence_gate_v001.npz", allow_pickle=False)
        max_head_error = max_exist_error = 0.
        missing_plane, missing_short, fresh_differences, unavailable_reference = [], [], [], []
        reasons = Counter()
        for v in videos:
            vid = v["video_id"]
            path = integration / f"runs/full_v001/candidate/diagnostics/{vid}_events.json"
            paths.append(path)
            d = json.loads(read(path))
            metric = fs.score_events(preds[vid], gt[vid])
            matched = {m["prediction_line"] for m in metric["matches"]}
            ignored = set(metric["ignored_prediction_lines"])
            fps = d["automatic_z"].get("actual_container_fps") or v["fps"]
            x = make_features(d, v["n_frames"], width=v["width"], height=v["height"], fps=fps)
            # Use the actual deployed CPU head's backend setting.
            with torch.backends.mkldnn.flags(enabled=False), torch.inference_mode():
                hs = torch.softmax(head.model((torch.from_numpy(x)-head.mean)/head.std), -1).numpy()[:, 1]
            a = (x.astype(np.float64) - weights["mu"]) / weights["sd"]
            a = np.maximum(a @ weights["W1"].T + weights["b1"], 0)
            a = np.maximum(a @ weights["W2"].T + weights["b2"], 0)
            es = (a @ weights["W3"].T + weights["b3"])[:, 0]
            key = lambda p: (p["frame_id"], p["x"], p["y"])
            historical = {key(r["event"]): r["evidence"] for r in d["z_plane_v001"]["decisions"]}
            short = {key(r["event"]): r for r in d["z_gap_v001"]["short_gap_decisions"]}
            direct = {key(p) for p in d["automatic_z"]["events"]}
            _, fresh = plane_filter(preds[vid], d, "plane3")
            fresh = {key(r["event"]): r["evidence"] for r in fresh}
            if d["automatic_z"].get("reference_frame") is None:
                unavailable_reference.append(dict(video=vid, angle=v["angle"]))
            for i, p in enumerate(preds[vid], 1):
                r, k = by[(vid, p["frame_id"])], key(p)
                label = "TP" if i in matched else ("ignore" if i in ignored else "FP")
                assert r["label"] == label and r["angle"] == v["angle"]
                max_head_error = max(max_head_error, abs(r["head"] - float(hs[p["frame_id"]])))
                max_exist_error = max(max_exist_error, abs(r["exist"] - float(es[p["frame_id"]])))
                assert (r["head"] <= .1) == (float(hs[p["frame_id"]]) <= .1)
                assert (r["exist"] < -.764) == (float(es[p["frame_id"]]) < -.764)
                old = historical.get(k, {})
                assert r["plane_reject"] == bool(old.get("reject_plane"))
                assert r["height_reject"] == bool(old.get("reject_height"))
                assert r["plane_eligible"] == bool(old.get("eligible"))
                assert r["short_reject"] == bool(short.get(k, {}).get("geometry", {}).get("reject"))
                assert r["z_direct"] == (k in direct)
                if k not in historical:
                    missing_plane.append(dict(video=vid, frame=p["frame_id"]))
                if k not in short:
                    missing_short.append(dict(video=vid, frame=p["frame_id"]))
                reasons[old.get("reason", "eligible" if old.get("eligible") else "missing_historical_entry")] += 1
                diff = {name: [bool(old.get(name)), bool(fresh[k].get(name))]
                        for name in ("eligible", "reject_plane", "reject_height")
                        if bool(old.get(name)) != bool(fresh[k].get(name))}
                if diff:
                    fresh_differences.append(dict(video=vid, frame=p["frame_id"], differences=diff))
        assert max_head_error < 1e-5 and max_exist_error < 1e-9
        rules = {
            "existence_low(< -0.764)": lambda r: r["exist"] < -.764,
            "head_hit(<= 0.10)": lambda r: r["head"] <= .10,
            "plane_reject": lambda r: r["plane_reject"],
            "height_reject": lambda r: r["height_reject"],
            "short_gap_reject": lambda r: r["short_reject"],
            "AND existence+head": lambda r: r["exist"] < -.764 and r["head"] <= .10,
            "OR existence|head": lambda r: r["exist"] < -.764 or r["head"] <= .10,
            "AND existence+geometry": lambda r: r["exist"] < -.764 and (r["plane_reject"] or r["short_reject"]),
            "AND all three": lambda r: r["exist"] < -.764 and r["head"] <= .10 and (r["plane_reject"] or r["short_reject"]),
        }

        def effect(fn):
            angles = defaultdict(Counter)
            deleted = Counter()
            for v in videos:
                kept = []
                for p in preds[v["video_id"]]:
                    r = by[(v["video_id"], p["frame_id"])]
                    if fn(r):
                        deleted[r["label"]] += 1
                    else:
                        kept.append(p)
                s = fs.score_events(kept, gt[v["video_id"]])
                angles[v["angle"]].update({k: s[k] for k in ("tp", "fp", "fn")})
            total = sum(25*2*c["tp"]/(2*c["tp"]+c["fp"]+c["fn"]) for c in angles.values())
            return angles, deleted, total

        base, _, base_score = effect(lambda r: False)
        results = []
        supplied = {r["rule"]: r for r in csv.DictReader(read(ds / "analysis/signal_effects.csv").splitlines())}
        csv_errors = []
        for name, fn in rules.items():
            angles, removed, score = effect(fn)
            row = dict(rule=name, deleted=sum(removed.values()), deleted_true=removed["TP"],
                       deleted_false=removed["FP"], deleted_ignore=removed["ignore"],
                       score=round(score, 6), delta=round(score-base_score, 6))
            for angle, suffix in zip(fs.ANGLES, ("0", "45", "90")):
                row.update({k+suffix: angles[angle][k] for k in ("tp", "fp", "fn")})
            for k, value in row.items():
                if k != "rule" and abs(float(supplied[name][k])-value) > 1e-6:
                    csv_errors.append(dict(rule=name, column=k, supplied=supplied[name][k], corrected=value))
            results.append(row)
        with (out / "signal_effects_corrected.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
        # Sensitivity illustration, not a fitted policy or hidden-data estimate.
        # Fix the observed removed-FP allocation (3,12,1), vary only TP losses.
        ranges = []
        for n in (5, 9, 10):
            scores = []
            for a in range(n+1):
                for b in range(n-a+1):
                    losses = (a, b, n-a-b)
                    if any(loss > base[angle]["tp"] for loss, angle in zip(losses, fs.ANGLES)):
                        continue
                    score = 0.
                    for angle, loss, fp_removed in zip(fs.ANGLES, losses, (3, 12, 1)):
                        t, f, m = (base[angle][k] for k in ("tp", "fp", "fn"))
                        score += 25*2*(t-loss)/(2*(t-loss)+f-fp_removed+m+loss)
                    scores.append(score-base_score)
            ranges.append(dict(true_deletions=n, min_delta=min(scores), max_delta=max(scores)))
        report = dict(
            baseline_accuracy=base_score, rows_verified=len(table),
            old_head_cpu_batches=15, existence_numpy_batches=15,
            max_head_score_error=max_head_error, max_existence_score_error=max_exist_error,
            nine_rule_results=results, supplied_csv_errors=csv_errors,
            historical_plane_reason_counts=dict(reasons),
            missing_historical_plane_entries=missing_plane,
            missing_historical_short_entries=missing_short,
            fresh_plane_evidence_differences=fresh_differences,
            unavailable_reference_videos=unavailable_reference,
            break_even_sensitivity_fixed_fp_removals=[3, 12, 1],
            break_even_sensitivity=ranges,
            scope="Fixed final-output deletion replay; not upstream reordering or independent generalization",
            inputs=[dict(path=str(p.relative_to(root)), sha256=sha(p)) for p in paths],
            script_sha256=sha(__file__))
        save("supplement_check.json", report)
        status.update(status="ok", exit_code=0, old_head_cpu_batches=15, existence_numpy_batches=15)
        print(json.dumps({k: report[k] for k in ("rows_verified", "max_head_score_error",
              "supplied_csv_errors", "historical_plane_reason_counts",
              "fresh_plane_evidence_differences", "break_even_sensitivity")}, ensure_ascii=True, indent=2))
    except Exception:
        status.update(status="failed", exit_code=1)
        raise
    finally:
        status["finished_at"] = datetime.now().astimezone().isoformat()
        save("run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", "ascii")


if __name__ == "__main__":
    main()

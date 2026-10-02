#!/usr/bin/env python3
"""Read training/evaluation records and build report data without running models.

Outputs: summary.json, comparison.csv, training_curve.csv and standard plots.
Uses only the standard library for CSV/JSON and an SVG plot.
The separate plot_training.py can create PNG in a local matplotlib environment.
Never imports torch, changes source records, installs packages or accesses a GPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def rows_from_history(history, selected, best_overall):
    rows, seen = [], set()
    for row in history:
        epoch = row["epoch"]
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0 or epoch in seen:
            raise ValueError("epochs.jsonl requires unique nonnegative integer epochs")
        seen.add(epoch)
        val = row["validation"]
        rows.append({"epoch": epoch, "train_loss": row.get("train_loss"),
                     "validation_loss": val.get("loss"),
                     "validation_hit_rate_10": val.get("hit_rate_10px_at1080p"),
                     "validation_hit_rate_20": val.get("hit_rate_20px_at1080p"),
                     "validation_hit_rate_50": val.get("hit_rate_50px_at1080p"),
                     "validation_detection_coverage": val.get("detection_coverage"),
                     "validation_labelled_frames": val.get("labelled_frames"),
                     "validation_detected_frames": val.get("detected_frames"),
                     "training_seconds": row.get("training_seconds"),
                     "wall_seconds": row.get("wall_seconds"),
                     "is_selected_trained": epoch == selected,
                     "is_best_overall": epoch == best_overall})
    rows.sort(key=lambda row: row["epoch"])
    if rows and [row["epoch"] for row in rows] != list(range(rows[-1]["epoch"] + 1)):
        raise ValueError("Epoch history has gaps or no epoch-0 baseline")
    return rows


def selection_check(rows, audit):
    def rank(row):
        hit, loss = row["validation_hit_rate_10"], row["validation_loss"]
        if not finite(hit) or not finite(loss):
            raise ValueError("Selection metrics must be finite for every epoch")
        return hit, -loss
    trained = [row for row in rows if row["epoch"] >= 1]
    expected_trained = max(trained, key=rank)["epoch"] if trained else None
    expected_overall = max(rows, key=rank)["epoch"] if rows else None
    recorded_trained = audit.get("checkpoint_selection", {}).get("selected_epoch")
    recorded_overall = audit.get("best_overall", {}).get("epoch")
    return {"expected_best_trained_epoch": expected_trained,
            "recorded_best_trained_epoch": recorded_trained,
            "expected_best_overall_epoch": expected_overall,
            "recorded_best_overall_epoch": recorded_overall,
            "trained_selection_matches_history": expected_trained == recorded_trained and expected_trained is not None,
            "overall_selection_matches_history": expected_overall == recorded_overall,
            "method": "maximize internal hit_rate_10px_at1080p, then minimize masked sigmoid MSE; ties keep earliest epoch"}


def score_row(label, path):
    score = read_json(path)
    metrics = score["aggregate_event_metrics"]
    points = score["scores"]
    perf = score["performance"]
    by_angle = {row["angle"]: row for row in score["per_angle"]}
    return {"run": label, "f1_0": by_angle["0度"]["f1"],
            "f1_45": by_angle["45度"]["f1"], "f1_90": by_angle["90度"]["f1"],
            "tp": metrics["tp"], "fp": metrics["fp"], "fn": metrics["fn"],
            "predictions": metrics["predictions"], "ignored_predictions": metrics["ignored_predictions"],
            "accuracy_out_of_75": points["accuracy_out_of_75"],
            "performance_out_of_25": points["performance_out_of_25"],
            "total_out_of_100": points["total_out_of_100"],
            "infer_fps": perf["primary_fps"], "prepare_sec": perf.get("prepare_sec"),
            "infer_sec": perf.get("infer_sec"), "total_sec": perf.get("total_sec"),
            "end_to_end_fps": perf.get("end_to_end_fps_including_prepare"),
            "conservative_total_including_prepare": points.get("conservative_total_including_prepare"),
            "complete_run_verified": perf["complete_run_verified"],
            "within_7200_seconds": perf["within_7200_seconds"],
            "score_path": str(Path(path).resolve()), "score_sha256": sha256(path)}


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def svg_curves(rows, selected, best_overall, path):
    """Self-contained scientific line charts; no raster or plotting dependencies."""
    colors = ["#2166ac", "#b2182b", "#238b45"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="480" viewBox="0 0 1200 480">',
           '<rect width="1200" height="480" fill="white"/>',
           '<style>text{font-family:Arial,sans-serif;font-size:13px;fill:#222}.title{font-size:18px;font-weight:bold}</style>',
           '<text x="40" y="27" class="title">BlurBall training: internal held-out localization, not competition bounce score</text>']
    max_epoch = max(row["epoch"] for row in rows) if rows else 1
    xspan = max(1, max_epoch)
    panels = [(60, "Masked sigmoid MSE", [("train_loss", "Training loss"), ("validation_loss", "Held-out loss")]),
              (650, "Held-out localization hit rate", [("validation_hit_rate_10", "10 px @1080p"), ("validation_hit_rate_20", "20 px @1080p"), ("validation_hit_rate_50", "50 px @1080p")])]
    for origin, title, series in panels:
        left, top, width, height = origin, 95, 500, 265
        values = [float(row[key]) for key, _ in series for row in rows if finite(row[key])]
        ymax = 1.0 if origin > 100 else max(values, default=1.0) * 1.08
        ymax = max(ymax, 1e-12)
        X = lambda epoch: left + width * epoch / xspan
        Y = lambda value: top + height * (1 - value / ymax)
        svg.append(f'<text x="{left}" y="65" class="title">{html.escape(title)}</text>')
        for step in range(6):
            value = ymax * step / 5
            y = Y(value)
            svg.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left+width}" y2="{y:.2f}" stroke="#e4e4e4"/>')
            svg.append(f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end">{value:.3g}</text>')
        for epoch in range(max_epoch + 1):
            x = X(epoch)
            svg.append(f'<text x="{x:.2f}" y="{top+height+22}" text-anchor="middle">{epoch}</text>')
        for epoch, label, color, y in [(selected, "selected trained", "#6a3d9a", 80), (best_overall, "best overall", "#666", 390)]:
            if epoch is not None:
                x = X(epoch)
                svg.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+height}" stroke="{color}" stroke-dasharray="5,4"/>')
                svg.append(f'<text x="{min(max(x,left+70),left+width-70):.2f}" y="{y}" text-anchor="middle" fill="{color}">{label}: epoch {epoch}</text>')
        for index, (key, label) in enumerate(series):
            color = colors[index]
            valid = [row for row in rows if finite(row[key])]
            points = ' '.join(f'{X(row["epoch"]):.2f},{Y(row[key]):.2f}' for row in valid)
            if points:
                svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for row in valid:
                svg.append(f'<circle cx="{X(row["epoch"]):.2f}" cy="{Y(row[key]):.2f}" r="3" fill="{color}"/>')
            x = left + index * 165
            svg.append(f'<line x1="{x}" y1="425" x2="{x+20}" y2="425" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<text x="{x+25}" y="429">{html.escape(label)}</text>')
        svg.append(f'<text x="{left+width/2}" y="455" text-anchor="middle">Epoch (0 = pretrained before training)</text>')
    svg.append('</svg>')
    Path(path).write_text('\n'.join(svg), encoding='utf-8')


def plot_curves(rows, selected, best_overall, out):
    svg_path = out / "training_curves.svg"
    svg_curves(rows, selected, best_overall, svg_path)
    return {"backend": "standard-library SVG", "files": [str(svg_path)],
            "note": "Use separate plot_training.py in an existing/local plotting environment for PNG; this data builder has no third-party dependencies."}


def build(args):
    train_run = Path(args.train_run).resolve()
    history_path, audit_path = train_run / "epochs.jsonl", train_run / "training_audit.json"
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    audit = read_json(audit_path) if audit_path.exists() else {}
    selected = audit.get("checkpoint_selection", {}).get("selected_epoch")
    overall = audit.get("best_overall", {}).get("epoch")
    rows = rows_from_history(history, selected, overall)
    if not rows:
        raise ValueError("No complete epoch records")
    selection = selection_check(rows, audit)
    warnings = []
    if not audit_path.exists():
        warnings.append("training_audit.json is not available yet; this is a progress snapshot without an audited trained checkpoint.")
    if audit_path.exists() and (not selection["trained_selection_matches_history"] or not selection["overall_selection_matches_history"]):
        warnings.append("Audit checkpoint selection differs from epoch history; resolve before publishing trained results.")
    if audit_path.exists() and audit.get("history") != history:
        warnings.append("training_audit.history does not exactly match epochs.jsonl; training may be active or publication incomplete.")
    if audit.get("partial_epoch_smoke_run"):
        warnings.append("This is a partial-epoch smoke run, not a complete training experiment.")
    for key in ("public_validation_gt_used_for_training", "public_validation_gt_used_for_selection"):
        if audit.get(key) is not False:
            warnings.append(f"Training audit does not explicitly confirm {key}=false.")
    old = Path(args.baseline_root).resolve()
    if not (old / "baseline/score.json").exists() and (old / "results/baseline/score.json").exists():
        old = old / "results"
    candidates = [("reference_baseline", old / "baseline/score.json"),
                  ("pretrained_robust", old / "run_robust/score.json"),
                  ("pretrained_official", old / "run_official/score.json")]
    if args.evaluation_root:
        new = Path(args.evaluation_root).resolve()
        candidates += [("trained_robust", new / "run_robust/score.json"),
                       ("trained_official", new / "run_official/score.json")]
    comparison, missing = [], []
    for label, path in candidates:
        if path.exists():
            comparison.append(score_row(label, path))
        else:
            missing.append({"run": label, "path": str(path)})
    if missing:
        warnings.append("Some evaluation scores are absent; missing runs are not assigned estimated scores.")
    by_name = {row["run"]: row for row in comparison}
    deltas = {}
    for mode in ("robust", "official"):
        trained = by_name.get("trained_" + mode)
        pretrained = by_name.get("pretrained_" + mode)
        reference = by_name.get("reference_baseline")
        if trained:
            for label, against in (("pretrained_same_postprocessor", pretrained), ("reference_baseline", reference)):
                if against and finite(trained["total_out_of_100"]) and finite(against["total_out_of_100"]):
                    deltas[f"trained_{mode}_minus_{label}"] = trained["total_out_of_100"] - against["total_out_of_100"]
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "comparison.csv", comparison)
    write_csv(out / "training_curve.csv", rows)
    plot = plot_curves(rows, selected, overall, out)
    summary = {
        "scope": "Training diagnostics and public-validation local reproduction, not the official hidden leaderboard.",
        "sources": [{"path": str(path), "sha256": sha256(path)} for path in (history_path, audit_path) if path.exists()],
        "training_audit_available": audit_path.exists(),
        "training_epochs_completed": max(row["epoch"] for row in rows),
        "selected_trained_epoch": selected, "best_overall_epoch": overall,
        "checkpoint_sha256": audit.get("checkpoint_sha256"),
        "checkpoint_selection": audit.get("checkpoint_selection"),
        "selection_consistency": selection,
        "trained_beats_pretrained_on_internal_metric": audit.get("trained_beats_pretrained_on_selection_metric"),
        "epoch0_metrics": rows[0],
        "selected_trained_metrics": next((row for row in rows if row["epoch"] == selected), None),
        "last_epoch_metrics": rows[-1],
        "training_wall_seconds": audit.get("wall_seconds"),
        "training_peak_allocated_mib": audit.get("peak_cuda_allocated_bytes", 0) / 1024**2 if audit.get("peak_cuda_allocated_bytes") is not None else None,
        "training_peak_reserved_mib": audit.get("peak_cuda_reserved_bytes", 0) / 1024**2 if audit.get("peak_cuda_reserved_bytes") is not None else None,
        "stopped_early": audit.get("stopped_early"),
        "partial_epoch_smoke_run": audit.get("partial_epoch_smoke_run"),
        "fixed_configuration": audit.get("config"),
        "comparison": comparison, "score_deltas": deltas,
        "missing_scores": missing, "plots": plot, "warnings": warnings,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out), "selected_trained_epoch": selected,
                      "plot_backend": plot["backend"], "score_deltas": deltas, "warnings": warnings}, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-run", required=True)
    parser.add_argument("--baseline-root", required=True, help="Old results directory containing baseline, run_robust, run_official")
    parser.add_argument("--evaluation-root", help="New directory containing run_robust and run_official; optional for training-only progress")
    parser.add_argument("--output-dir", required=True, help="New destination; must not already exist")
    args = parser.parse_args()
    try:
        build(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Report-data error: {exc}\n")


if __name__ == "__main__":
    main()

"""Offline diagnostics for thresholded ball heatmaps.

This module deliberately does not import the competition runner, change the
official decoder, or emit predictions.jsonl.  It accepts a saved 2-D heatmap
and reports connected components plus shape statistics needed by P1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """Return 8-connected component coordinates as ``(N, 2)`` arrays."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out: list[np.ndarray] = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        seen[y0, x0] = True
        points: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            points.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        out.append(np.asarray(points, dtype=np.int32))
    return out


def _weighted_center(points_yx: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("component weights must have a positive finite sum")
    y = float((points_yx[:, 0] * weights).sum() / total)
    x = float((points_yx[:, 1] * weights).sum() / total)
    return x, y


def _endpoint_center(points_yx: np.ndarray, values: np.ndarray, axis: np.ndarray, sign: int, radius: float) -> tuple[float, float]:
    center = np.average(points_yx[:, ::-1], axis=0, weights=values)
    xy = points_yx[:, ::-1].astype(np.float64)
    projection = (xy - center) @ axis
    extreme = float(projection.min() if sign < 0 else projection.max())
    keep = np.abs(projection - extreme) <= radius
    return _weighted_center(points_yx[keep], values[keep])


def analyze_heatmap(
    heatmap: np.ndarray,
    threshold: float = 0.7,
    endpoint_radius: float = 2.0,
    orig_width: float | None = None,
    orig_height: float | None = None,
) -> dict:
    """Analyze all thresholded components without changing any detector output."""
    heat = np.asarray(heatmap, dtype=np.float64)
    if heat.ndim != 2:
        raise ValueError(f"expected a 2-D heatmap, got shape {heat.shape}")
    if not np.isfinite(heat).all():
        raise ValueError("heatmap contains non-finite values")
    if (orig_width is None) != (orig_height is None):
        raise ValueError("orig_width and orig_height must be supplied together")
    if orig_width is not None and (orig_width <= 0 or orig_height <= 0):
        raise ValueError("original dimensions must be positive")
    mask = heat > threshold
    records: list[dict] = []
    for index, points in enumerate(_components(mask)):
        values = heat[points[:, 0], points[:, 1]]
        xy = points[:, ::-1].astype(np.float64)
        center = np.average(xy, axis=0, weights=values)
        centered = xy - center
        covariance = (centered * values[:, None]).T @ centered / float(values.sum())
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        axis = eigenvectors[:, order[0]].astype(np.float64)
        if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
            axis = -axis
        projections = centered @ axis
        principal = float(eigenvalues[0])
        minor = float(eigenvalues[1]) if len(eigenvalues) > 1 else 0.0
        ratio = principal / max(principal + minor, 1e-12)
        span = float(projections.max() - projections.min())
        residual = float(np.sqrt(minor) / max(span, 1.0))
        row = {
            "component_index": index,
            "area": int(len(points)),
            "component_area": int(len(points)),
            "score_sum": float(values.sum()),
            "component_score": float(values.sum()),
            "peak": float(values.max()),
            "component_peak": float(values.max()),
            "centroid_x": float(center[0]),
            "centroid_y": float(center[1]),
            "principal_ratio": ratio,
            "line_fit_residual": residual,
            "projection_min": float(projections.min()),
            "projection_max": float(projections.max()),
            "axis_x": float(axis[0]),
            "axis_y": float(axis[1]),
            "endpoint_min_x": _endpoint_center(points, values, axis, -1, endpoint_radius)[0],
            "endpoint_min_y": _endpoint_center(points, values, axis, -1, endpoint_radius)[1],
            "endpoint_max_x": _endpoint_center(points, values, axis, 1, endpoint_radius)[0],
            "endpoint_max_y": _endpoint_center(points, values, axis, 1, endpoint_radius)[1],
            "y_max_endpoint_x": float(xy[np.argmax(xy[:, 1]), 0]),
            "y_max_endpoint_y": float(xy[np.argmax(xy[:, 1]), 1]),
        }
        if orig_width is not None:
            sx = float(orig_width) / heat.shape[1]
            sy = float(orig_height) / heat.shape[0]
            for name in (
                "centroid_x", "endpoint_min_x", "endpoint_max_x", "y_max_endpoint_x",
            ):
                row[f"orig_{name}"] = row[name] * sx
            for name in (
                "centroid_y", "endpoint_min_y", "endpoint_max_y", "y_max_endpoint_y",
            ):
                row[f"orig_{name}"] = row[name] * sy
            row["scale_x"] = sx
            row["scale_y"] = sy
        records.append(row)
    selected_peak = max(records, key=lambda row: (row["peak"], row["score_sum"], -row["component_index"])) if records else None
    selected_mass = max(records, key=lambda row: (row["score_sum"], row["peak"], -row["component_index"])) if records else None
    return {
        "height": int(heat.shape[0]),
        "width": int(heat.shape[1]),
        "threshold": float(threshold),
        "orig_width": float(orig_width) if orig_width is not None else None,
        "orig_height": float(orig_height) if orig_height is not None else None,
        "component_count": len(records),
        "components": records,
        "selected_by_peak": selected_peak,
        "selected_by_score_sum": selected_mass,
        "selection_is_diagnostic_only": True,
    }


def _synthetic_cases() -> Iterable[tuple[str, np.ndarray]]:
    blob = np.zeros((32, 48), dtype=np.float64)
    blob[14:18, 22:26] = 0.9
    line = np.zeros((32, 48), dtype=np.float64)
    for i in range(12):
        line[8 + i, 12 + i] = 0.8 + 0.01 * i
    yield "blob", blob
    yield "line", line


def run_synthetic_checks() -> None:
    results = {name: analyze_heatmap(heat) for name, heat in _synthetic_cases()}
    assert results["blob"]["component_count"] == 1
    assert results["line"]["component_count"] == 1
    assert results["line"]["selected_by_peak"]["principal_ratio"] > results["blob"]["selected_by_peak"]["principal_ratio"]
    assert results["line"]["selected_by_peak"]["endpoint_max_x"] > results["line"]["selected_by_peak"]["centroid_x"]
    print(json.dumps({"status": "ok", "cases": results}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heatmap", type=Path)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--orig-width", type=float)
    parser.add_argument("--orig-height", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--synthetic-check", action="store_true")
    args = parser.parse_args()
    if args.synthetic_check:
        run_synthetic_checks()
        return
    if args.heatmap is None:
        parser.error("--heatmap is required unless --synthetic-check is used")
    result = analyze_heatmap(
        np.load(args.heatmap), threshold=args.threshold,
        orig_width=args.orig_width, orig_height=args.orig_height,
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

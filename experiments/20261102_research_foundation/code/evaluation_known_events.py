"""Frozen native-frame known-event coverage; never full precision/F1.

Prepare the protocol before predictions exist. Score only fully processed
authorized original videos, without any additional frame offset or FPS mapping.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import traceback

import data_inventory as inventory

DEVELOPMENT_SHA = "9cfc47ae2259a09e45fe62d9891cbbeafdbad6d6fca5eb9d58d8c54b28b32a5f"
PROTECTED_SHA = "891cfe5d8ae10316e0709be46a343b7c0fe4fac7e16984c7dacb06271388c117"
INPUT_MANIFEST_SHA = "5e9a48240e84f5bbde8ed021812a5d05130afa9e4593b1bd46f96747dc4b7ac3"
NATIVE_INDEX_SHA = "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81"
PRED_ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')
PROTOCOL_VERSION = "native-known-event-coverage-v001"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def exact(path, expected):
    actual = inventory.sha(path)
    if actual != expected:
        raise ValueError(f"Source identity changed: {path}")
    return actual


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def interval_frames(item, count):
    interval = item.get("frame_interval")
    if (not isinstance(interval, list) or len(interval) != 2
            or not all(integer(v) for v in interval)
            or not 0 <= interval[0] <= interval[1] < count):
        raise ValueError("Invalid original native closed interval")
    return set(range(interval[0], interval[1] + 1))


def maximum_matching(events, prediction_frames):
    """Maximum cardinality event-to-unique-frame matching, deterministic ties.

    A duplicate prediction at one frame cannot satisfy two annotated contacts.
    One event can receive at most one prediction; no nearest-center shortcut.
    """
    frames = sorted(set(prediction_frames))
    ordered = sorted(events, key=lambda e: (min(e["frames"]), max(e["frames"]), e["event_id"]))
    edges = [[f for f in frames if f in event["frames"]] for event in ordered]
    occupied = {}

    def augment(event_index, seen):
        for frame in edges[event_index]:
            if frame in seen:
                continue
            seen.add(frame)
            if frame not in occupied or augment(occupied[frame], seen):
                occupied[frame] = event_index
                return True
        return False

    for event_index in range(len(ordered)):
        augment(event_index, set())
    matches = sorted([{"event_id": ordered[k]["event_id"], "frame_id": f}
                      for f, k in occupied.items()], key=lambda row: row["event_id"])
    return {"matches": matches, "covered": len(matches),
            "individually_supported_ids": [event["event_id"] for event, edge in zip(ordered, edges) if edge]}


def qualified(event):
    return (event.get("event_existence_confidence") == "high"
            and event.get("needs_event_review") is False
            and event.get("phase") is not None and event["phase"] != "post_rally")


def event_catalog(row):
    count = row["num_frames"]
    if row.get("frame_index_base") != 0 or row.get("frame_order") != "decoded_presentation_order":
        raise ValueError("Labels are not original zero-based display-order frames")
    events = row["events"]
    if len({e["event_id"] for e in events}) != len(events):
        raise ValueError("Duplicate source event IDs")
    unknown = set()
    source_qualified = []
    excluded = []
    unknown_sources = []
    for event in events:
        frames = interval_frames(event, count)
        if event["event_type"] not in ("landing", "racket_hit"):
            raise ValueError("Unexpected source event type")
        if qualified(event):
            source_qualified.append({"event_id": event["event_id"], "kind": event["event_type"],
                                     "frames": sorted(frames), "native_interval": event["frame_interval"]})
        else:
            unknown.update(frames)
            unknown_sources.append({"event_id": event["event_id"], "reason": "source_ineligible_event",
                                    "frame_interval": event["frame_interval"]})
            excluded.append({"event_id": event["event_id"], "kind": event["event_type"],
                             "reason": "source_ineligible_event"})
    unmapped_uncertainties = []
    for number, event in enumerate(row.get("other_contacts_and_uncertainties", [])):
        if "frame_interval" not in event:
            unmapped_uncertainties.append(number)
            continue
        frames = interval_frames(event, count)
        unknown.update(frames)
        unknown_sources.append({"source_list_index": number, "reason": "source_other_contact_or_uncertainty",
                                "frame_interval": event["frame_interval"]})
    usable, cropped = [], []
    for event in source_qualified:
        remaining = sorted(set(event["frames"]) - unknown)
        if len(remaining) != len(event["frames"]):
            cropped.append({"event_id": event["event_id"], "kind": event["kind"],
                            "source_frames": event["frames"], "usable_frames": remaining})
        if remaining:
            usable.append({**event, "frames": remaining})
        else:
            excluded.append({"event_id": event["event_id"], "kind": event["kind"],
                             "reason": "source_uncertainty_covers_entire_interval"})
    # The native protocol does not invent new unknown regions or reinterpret
    # conflicting annotations. Record label sampling ambiguity, retaining its
    # qualified denominator; maximum matching exposes the attainable coverage.
    support = sorted(set().union(*(set(e["frames"]) for e in usable))) if usable else []
    feasible = maximum_matching(usable, support)["covered"] == len(usable)
    return {"source_qualified": source_qualified, "usable": usable,
            "unknown_frames": sorted(unknown), "unknown_sources": unknown_sources,
            "unmapped_uncertainty_records": unmapped_uncertainties,
            "cropped_intervals": cropped, "excluded_events": excluded,
            "all_contact_labels_have_distinct_native_frame_assignment": feasible}


def metric(events, frames):
    result = maximum_matching([e for e in events if e["kind"] == "landing"], frames)
    denominator = sum(e["kind"] == "landing" for e in events)
    return {"eligible_landings": denominator, "covered_landings": result["covered"],
            "missed_landings": denominator - result["covered"],
            "known_event_recall": result["covered"] / denominator if denominator else None,
            "matches": result["matches"], "individually_supported_ids": result["individually_supported_ids"]}


def classify_predictions(catalog, frames):
    landing = set().union(*(set(e["frames"]) for e in catalog["usable"] if e["kind"] == "landing"))
    hit = set().union(*(set(e["frames"]) for e in catalog["usable"] if e["kind"] == "racket_hit"))
    unknown = set(catalog["unknown_frames"])
    counts = Counter()
    for frame in frames:
        if frame in unknown:
            category = "source_unknown_interval"
        elif frame in landing and frame in hit:
            category = "landing_and_hit_interval"
        elif frame in landing:
            category = "landing_only_interval"
        elif frame in hit:
            category = "hit_only_interval_confusion_candidate"
        else:
            category = "outside_known_intervals_unjudged"
        counts[category] += 1
    return dict(counts)


def read_predictions(path, allowed, protected, metadata):
    """Authorize the sole video_id token before decoding other JSON fields."""
    rows = defaultdict(list)
    with Path(path).open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            ids = PRED_ID.findall(raw)
            if len(ids) != 1:
                raise ValueError(f"Prediction line {number} has ambiguous video_id")
            vid = ids[0].decode("ascii")
            if vid in protected or vid not in allowed:
                raise ValueError(f"Prediction line {number} has unauthorized video_id")
            def object_pairs(items):
                if len({key for key, _ in items}) != len(items):
                    raise ValueError("Duplicate JSON object key")
                return dict(items)
            row = json.loads(raw, object_pairs_hook=object_pairs)
            if set(row) != {"video_id", "frame_id", "x", "y"} or row["video_id"] != vid:
                raise ValueError(f"Unexpected official prediction schema on line {number}")
            frame = row["frame_id"]
            if not integer(frame) or not 0 <= frame < metadata[vid]["n_frames"]:
                raise ValueError("Prediction frame outside original native video")
            if any(isinstance(row[k], bool) or not isinstance(row[k], (int, float))
                   or not math.isfinite(row[k]) for k in ("x", "y")):
                raise ValueError("Non-finite or nonnumeric prediction coordinates")
            rows[vid].append(frame)
    return {vid: rows[vid] for vid in sorted(allowed)}


def status_check(path, allowed, protected, metadata, predictions):
    status = inventory.load(path)
    videos = status.get("videos", [])
    ids = [row["video_id"] for row in videos]
    if set(ids) & set(protected) or set(ids) != set(allowed) or len(ids) != len(allowed):
        raise ValueError("Official run_status IDs are not the exact authorized input set")
    if status.get("status") != "ok" or status.get("validation", {}).get("n_errors") != 0:
        raise ValueError("Official runner/schema acceptance failed")
    for row in videos:
        vid = row["video_id"]
        if (row.get("status") != "ok" or row.get("frames") != metadata[vid]["n_frames"]
                or row.get("cpu_fallback") or row.get("predictions") != len(predictions[vid])):
            raise ValueError("Incomplete input processing, fallback or prediction count mismatch")


def batch_check(path, prediction_paths, signatures):
    batch = inventory.load(path)
    if (batch.get("completed") is not True or batch.get("exit_code") != 0
            or batch.get("status") != "cpu_decode_gpu_model_acceptance_complete"
            or batch.get("raw_ball_stream_identical") is not True):
        raise ValueError("Paired scoring requires a completed same-stream real batch")
    assets = batch.get("asset_verification", {})
    for key, expected in (("input_manifest_sha256", signatures["input_manifest"]),
                          ("native_index_sha256", signatures["native_index"]),
                          ("development_list_sha256", DEVELOPMENT_SHA),
                          ("protected_list_sha256", PROTECTED_SHA)):
        if assets.get(key) != expected:
            raise ValueError("Batch input identity differs from frozen evaluation protocol")
    records = batch.get("arms", [])
    arms = {row["name"]: row for row in records}
    if set(arms) != set(prediction_paths) or len(records) != len(prediction_paths):
        raise ValueError("Paired batch arm identities differ")
    raw_hashes = set()
    for name, prediction in prediction_paths.items():
        row = arms[name]
        if row.get("exit_code") != 0 or row.get("status") != "finished":
            raise ValueError("Batch arm was not completed")
        exact(prediction, row["predictions_sha256"])
        raw = row.get("probe", {}).get("raw_ball_sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", raw):
            raise ValueError("Missing raw detector stream identity")
        raw_hashes.add(raw)
    if len(raw_hashes) != 1:
        raise ValueError("Batch detector streams are not identical")


def load_sources(a):
    exp = Path(__file__).resolve().parents[1]
    dev_path, protected_path = exp / "data/development_videos.json", exp / "data/protected_videos.json"
    exact(dev_path, DEVELOPMENT_SHA); exact(protected_path, PROTECTED_SHA)
    dev, protected = inventory.load(dev_path), inventory.load(protected_path)
    allowed, denied = set(dev["video_ids"]), set(protected["video_ids"])
    if len(allowed) != 121 or len(denied) != 33 or allowed & denied:
        raise ValueError("Invalid current data roles")
    exact(a.labels, inventory.LABEL_SHA)
    exact(a.input_manifest, INPUT_MANIFEST_SHA)
    exact(a.native_index, NATIVE_INDEX_SHA)
    manifest, index = inventory.load(a.input_manifest), inventory.load(a.native_index)
    metadata = {v["video_id"]: v for v in manifest["videos"]}
    indexed = {v["clip_id"]: v for v in index["clips"]}
    if (set(metadata) != allowed or len(manifest["videos"]) != 121
            or set(indexed) != allowed or len(index["clips"]) != 121):
        raise ValueError("Only the exact native121 input is accepted")
    labels = inventory.allowed_records(a.labels, allowed, denied, allowed | denied)
    families = {vid: family for family, data in dev["families"].items() for vid in data["video_ids"]}
    catalogs = {}
    for vid in sorted(allowed):
        m, n, label = metadata[vid], indexed[vid], labels[vid]
        if (n["source_video_id"] != vid or n["media_sha256"] != label["source_sha256"]
                or n["frame_count"] != m["n_frames"] or m["n_frames"] != label["num_frames"]
                or n["width"] != m["width"] or n["height"] != m["height"]
                or m["width"] != label["frame_width"] or m["height"] != label["frame_height"]
                or len(n["pts_seconds"]) != m["n_frames"] or n["camera_family"] != families[vid]):
            raise ValueError(f"Native input/label identity mismatch for {vid}")
        pts = n["pts_seconds"]
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in pts) or any(b <= c for c, b in zip(pts, pts[1:])):
            raise ValueError("Invalid native timestamp index")
        catalogs[vid] = event_catalog(label)
    signatures = {"source_labels": inventory.sha(a.labels), "input_manifest": inventory.sha(a.input_manifest),
                  "native_index": inventory.sha(a.native_index), "development_ids": DEVELOPMENT_SHA,
                  "protected_ids": PROTECTED_SHA, "evaluator": inventory.sha(__file__),
                  "label_record_reader": inventory.sha(Path(inventory.__file__)), "catalog": digest(catalogs)}
    return allowed, denied, metadata, families, catalogs, signatures


def denominators(catalog):
    source = sum(e["kind"] == "landing" for e in catalog["source_qualified"])
    usable = sum(e["kind"] == "landing" for e in catalog["usable"])
    return {"source_qualified_landings": source, "effective_landings": usable,
            "landings_excluded_by_source_uncertainty": source - usable,
            "landing_intervals_cropped": sum(e["kind"] == "landing" for e in catalog["cropped_intervals"]),
            "unmapped_uncertainty_records": len(catalog["unmapped_uncertainty_records"]),
            "videos_with_label_sampling_conflict": int(not catalog["all_contact_labels_have_distinct_native_frame_assignment"])}


def grouped_denominators(families, catalogs):
    groups = defaultdict(Counter)
    for vid, catalog in catalogs.items():
        groups[families[vid]].update(denominators(catalog))
        groups[families[vid]]["videos"] += 1
    return {key: dict(value) for key, value in sorted(groups.items())}


def protocol(families, catalogs, signatures):
    totals = Counter()
    for value in catalogs.values():
        totals.update(denominators(value))
    return {"protocol_version": PROTOCOL_VERSION, "signatures": signatures,
            "qualification": "Source high confidence AND needs_event_review=false AND phase!=post_rally",
            "native_coordinates": "Original zero-based decoded presentation-order closed frame intervals; predictions already include detector lag correction. No second offset, resampling, frame tolerance or FPS assumption.",
            "unknown_policy": "Only source ineligible-event intervals and source other_contacts_and_uncertainties frame intervals. Subtract their exact native frames from qualified event bags; exclude bags only if emptied. Missing uncertainty intervals are reported, never invented.",
            "label_sampling_conflicts": "Report without reinterpreting labels or inventing unknown regions; retain qualified denominator and use maximum one-to-one matching.",
            "matching": "Deterministic maximum cardinality matching of landing events to unique prediction frame IDs. Same-frame duplicates cannot create additional coverage. Matched event identity may be ambiguous for overlapping bags.",
            "paired_batch_gate": "Two-arm comparison requires completed real batch, identical upstream detector streams and matching input/index/prediction SHA256 records.",
            "primary": "Effective known-landing subset recall after source-uncertainty exclusion",
            "secondary": "Original source-qualified landing subset recall before exclusion; diagnostic only",
            "unmatched_predictions": "Unjudged. Hit-only intervals are confusion candidates, not true false positives.",
            "no_metrics": ["full-video precision", "full-video F1", "XY accuracy", "official hidden score", "independent generalization", "speed"],
            "historical_comparison": "New native-frame protocol; do not subtract old 25Hz or +/-20ms-derived scores",
            "totals": dict(totals),
            "groups": grouped_denominators(families, catalogs),
            "protected_contents_analyzed": False, "prediction_used_to_choose_denominator": False}


def parse_arms(values):
    result = {}
    for value in values:
        name, raw = value.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in result:
            raise ValueError("Invalid or duplicate arm name")
        result[name] = Path(raw)
    return result


def evaluate(arms, catalogs, families):
    reports = {}
    for name, predictions in arms.items():
        videos = {}
        groups = defaultdict(lambda: {"primary": Counter(), "source_qualified": Counter(), "categories": Counter()})
        for vid, catalog in catalogs.items():
            frames = predictions[vid]
            primary = metric(catalog["usable"], frames)
            secondary = metric(catalog["source_qualified"], frames)
            categories = classify_predictions(catalog, frames)
            videos[vid] = {"family": families[vid], "primary": primary, "source_qualified": secondary,
                           "prediction_lines": len(frames), "unique_prediction_frames": len(set(frames)),
                           "duplicate_frame_predictions": len(frames) - len(set(frames)), "categories": categories,
                           "denominators": denominators(catalog)}
            for key, value in (("primary", primary), ("source_qualified", secondary)):
                groups[families[vid]][key].update({k: value[k] for k in ("eligible_landings", "covered_landings", "missed_landings")})
            groups[families[vid]]["categories"].update(categories)
        totals = {key: sum((g[key] for g in groups.values()), Counter()) for key in ("primary", "source_qualified", "categories")}
        for group in [*groups.values(), totals]:
            for key in ("primary", "source_qualified"):
                q = group[key]
                q["known_event_recall"] = q["covered_landings"] / q["eligible_landings"] if q["eligible_landings"] else None
        reports[name] = {"totals": totals, "groups": dict(sorted(groups.items())), "videos": videos}
    differences = []
    names = list(arms)
    if len(names) == 2:
        a, b = names
        for family in sorted(set(families.values())):
            left, right = reports[a]["groups"][family]["primary"], reports[b]["groups"][family]["primary"]
            differences.append({"family": family, "baseline": a, "candidate": b,
                                "eligible_landings": left["eligible_landings"],
                                "covered_change": right["covered_landings"] - left["covered_landings"],
                                "known_event_recall_change": right["known_event_recall"] - left["known_event_recall"] if left["known_event_recall"] is not None else None})
    return {"arms": reports, "source_group_changes": differences}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "score"))
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--input-manifest", type=Path, required=True)
    ap.add_argument("--native-index", type=Path, required=True)
    ap.add_argument("--protocol", type=Path)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--run-status", action="append", default=[])
    ap.add_argument("--batch-status", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    receipt = {"argv": sys.argv, "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
               "mode": a.mode, "model_calls": 0, "training_runs": 0, "protected_contents_analyzed": False}
    code = 1
    try:
        allowed, protected, metadata, families, catalogs, signatures = load_sources(a)
        frozen = protocol(families, catalogs, signatures)
        if a.mode == "prepare":
            if a.arm or a.run_status or a.protocol or a.batch_status:
                raise ValueError("Prepare precedes prediction reading; do not supply arms/status/protocol")
            inventory.save(a.output / "protocol.json", frozen)
            inventory.save(a.output / "eligibility_details.json", {vid: {"family": families[vid],
                           **denominators(c), "excluded_events": c["excluded_events"],
                           "cropped_intervals": c["cropped_intervals"], "unmapped_uncertainty_records": c["unmapped_uncertainty_records"]}
                           for vid, c in catalogs.items()})
            receipt["result"] = "native_coverage_protocol_prepared_no_predictions_read"
        else:
            if a.protocol is None:
                raise ValueError("Score requires a pre-existing frozen protocol")
            if inventory.load(a.protocol) != frozen:
                raise ValueError("Protocol/code/input/eligibility changed; cannot score under old seal")
            paths, statuses = parse_arms(a.arm), parse_arms(a.run_status)
            if not paths or len(paths) > 2 or paths.keys() != statuses.keys():
                raise ValueError("Provide 1-2 matching arm and run-status names")
            if len(paths) == 2:
                if a.batch_status is None:
                    raise ValueError("Two-arm scoring requires --batch-status from the completed real batch")
                batch_check(a.batch_status, paths, signatures)
                receipt["batch_source"] = {"path": str(a.batch_status.resolve()), "sha256": inventory.sha(a.batch_status)}
            predictions = {}
            receipt["prediction_sources"] = {}
            for name, path in paths.items():
                predictions[name] = read_predictions(path, allowed, protected, metadata)
                status_check(statuses[name], allowed, protected, metadata, predictions[name])
                receipt["prediction_sources"][name] = {"path": str(path.resolve()), "sha256": inventory.sha(path),
                    "run_status_path": str(statuses[name].resolve()), "run_status_sha256": inventory.sha(statuses[name])}
            result = {"protocol": frozen, "protocol_file_sha256": inventory.sha(a.protocol),
                      **evaluate(predictions, catalogs, families)}
            inventory.save(a.output / "coverage.json", result)
            receipt["result"] = "known_event_subset_coverage_only"
        receipt["signatures"] = signatures
        receipt["totals"] = frozen["totals"]
        receipt["completed"] = True
        code = 0
    except Exception:
        receipt.update(completed=False, error=traceback.format_exc())
    finally:
        receipt["exit_code"] = code
        receipt["finished_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
        inventory.save(a.output / "run_status.json", receipt)
    print(json.dumps({key: receipt.get(key) for key in ("completed", "result", "totals", "exit_code", "error")}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

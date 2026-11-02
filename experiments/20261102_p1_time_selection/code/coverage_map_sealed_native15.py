"""Map sealed development timeline to byte-identical allowed originals; no inference.

This does not annotate missing coverage. The historical evaluator is copied unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone


EXPECTED = {
    "timeline": "1eaddefb8544298ffcccd22f279ef916ed87107b1f45fbdbf2e21945435f9fee",
    "evaluator": "051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3",
    "source_index": "dd3d02fc01320613658080e2402fcdf67df54e93d44d03e4c75975dd712cf90e",
    "development": "9cfc47ae2259a09e45fe62d9891cbbeafdbad6d6fca5eb9d58d8c54b28b32a5f",
    "native121_index": "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81",
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check(value, message):
    if not value:
        raise ValueError(message)


def segments(states, pts, state):
    out = []
    for f, s in enumerate(states):
        if s != state:
            continue
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [{"frame_interval": r, "pts_interval_seconds": [pts[r[0]], pts[r[1]]]} for r in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--source-package", required=True, type=Path)
    ap.add_argument("--native15-root", required=True, type=Path)
    ap.add_argument("--av-library", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    check(not a.output.exists(), "Use a new output directory")
    foundation = a.workspace / "experiments/20261102_research_foundation"
    paths = {
        "timeline": a.source_package / "annotation/timeline.json",
        "evaluator": a.source_package / "evaluation/evaluate_timeline.py",
        "source_index": a.source_package / "data/native_index.json",
        "development": foundation / "data/development_videos.json",
        "native121_index": foundation / "cache/native121/native_index.json",
        "preselected19": foundation / "data/asset_next_coverage_audit_v001.json",
    }
    for key, expected in EXPECTED.items():
        check(sha(paths[key]) == expected, "Pinned source hash differs: " + key)
    dev = set(load(paths["development"])["video_ids"])
    native121 = {c["clip_id"]: c for c in load(paths["native121_index"])["clips"]}
    queue = load(paths["preselected19"])
    queue_ids = {r["video_id"] for r in queue["selected"]}
    check(len(dev) == len(native121) == 121 and set(native121) == dev, "Development allowlist mismatch")
    check(len(queue_ids) == 19 and queue_ids <= dev, "Queue outside allowed development IDs")
    original = load(paths["timeline"])
    index15 = {c["clip_id"]: c for c in load(paths["source_index"])["clips"]}
    check(len(index15) == len(original["clips"]) == 15, "Fixed native15 size changed")
    check(all(c["source_train88_id"] in dev for c in index15.values()), "Native15 outside allowed development")
    seal = load(a.source_package / "annotation/SEAL.json")
    release = load(a.source_package / "evaluation/RELEASE_EVALUATOR_SEAL.json")
    check(seal["timeline_sha256"] == release["timeline_sha256"] == EXPECTED["timeline"], "Timeline seal differs")
    check(release["code"]["evaluate_timeline.py"] == EXPECTED["evaluator"], "Evaluator seal differs")
    check(sha(a.source_package / "PROTOCOL.json") == load(a.source_package / "PROTOCOL_SEAL.json")["sha256"], "Protocol seal differs")
    spec = importlib.util.spec_from_file_location("coverage_sealed_evaluator", paths["evaluator"])
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    validated = evaluator.validate_timeline(original)
    sys.path.append(str(a.av_library))
    import av

    mappings = []
    mapped = copy.deepcopy(original)
    mapped["scope"] = "Existing exposed native15 temporal development coverage mapped to allowed original IDs; not full121 or independent test."
    mapped["mapping_provenance"] = {
        "source_timeline_sha256": EXPECTED["timeline"],
        "source_index_sha256": EXPECTED["source_index"],
        "native121_index_sha256": EXPECTED["native121_index"],
        "only_top_level_clip_id_changes": True,
        "event_ids_and_nested_source_refs_remain_historical": True,
        "frame_offset": 0,
        "time_offset_seconds": 0,
        "annotation_changes": 0,
    }
    for c in mapped["clips"]:
        old_id = c["clip_id"]
        s = index15[old_id]
        vid = s["source_train88_id"]
        target = native121[vid]
        p15 = a.native15_root / s["path"]
        p121 = foundation / "cache/native121" / target["path"]
        digest15, digest121 = sha(p15), sha(p121)
        check(digest15 == digest121 == s["media_sha256"] == target["media_sha256"] == c["media_sha256"], old_id + ": media mismatch")
        check(s["pts_seconds"] == c["pts_seconds"] == target["pts_seconds"], old_id + ": PTS arrays mismatch")
        check(s["frame_count"] == c["frame_count"] == target["frame_count"], old_id + ": frame count mismatch")
        check(s["camera_family"] == c["camera_family"] == target["camera_family"], old_id + ": family mismatch")
        check((s["width"], s["height"]) == (target["width"], target["height"]), old_id + ": dimensions mismatch")
        check(c["source_train88_id"] == vid, old_id + ": source ID mismatch")
        decoded_pts = []
        with av.open(str(p121)) as container:
            for frame in container.decode(video=0):
                check(frame.pts is not None and frame.time_base is not None, vid + ": missing native clock")
                check((frame.width, frame.height) == (target["width"], target["height"]), vid + ": decoded dimensions mismatch")
                decoded_pts.append(float(frame.pts * frame.time_base))
        check(decoded_pts == c["pts_seconds"], vid + ": decoded frame/PTS mapping not exact")
        states = validated[old_id]["states"]
        eligible = [e for e in c["events"] if e["kind"] == "table_contact" and all(states[f] == "evaluable" for f in range(e["frame_interval"][0], e["frame_interval"][1]+1))]
        c["clip_id"] = vid
        unchanged = copy.deepcopy(c)
        unchanged["clip_id"] = old_id
        check(unchanged == next(x for x in original["clips"] if x["clip_id"] == old_id), vid + ": annotation mutated")
        mappings.append({
            "native15_id": old_id, "original_video_id": vid, "camera_family": target["camera_family"],
            "in_preselected19": vid in queue_ids, "media_sha256": digest121,
            "native15_media_path": str(p15), "original_media_path": str(p121),
            "frames": len(decoded_pts), "frame_map": "original_frame_id = native15_frame_id; zero-based display order",
            "pts_mapping_exact": True, "max_pts_error_seconds": 0.0,
            "decoded_again_this_run": True, "no_transcode_no_resampling": True,
            "evaluable_contiguous_frame_ranges": segments(states, decoded_pts, "evaluable"),
            "unknown_contiguous_frame_ranges": segments(states, decoded_pts, "unknown"),
            "unknown_time_gaps": c.get("unknown_time_gaps", []),
            "eligible_table_events": len(eligible),
            "eligible_event_authority": dict(Counter(e["authority"] for e in eligible)),
            "event_ids": [e["event_id"] for e in eligible],
        })
        print("verified", old_id, "->", vid, len(decoded_pts), "native frames", flush=True)

    mapped4 = copy.deepcopy(mapped)
    mapped4["scope"] = "Preselected19 intersect existing sealed native15: four originals, exposed provisional temporal development coverage only."
    mapped4["clips"] = [c for c in mapped4["clips"] if c["clip_id"] in queue_ids]
    check(len(mapped4["clips"]) == 4, "Expected four preselected intersections")
    scope_summary = {}
    for key, data in [("native15", mapped), ("preselected19_intersection4", mapped4)]:
        clipdata = evaluator.validate_timeline(data)
        report = evaluator.evaluate(data, [], 0.0)
        scope_summary[key] = {
            "video_ids": list(clipdata), "families": sorted({c["camera_family"] for c in data["clips"]}),
            "coverage": evaluator.coverage(clipdata),
            "eligible_table_events": report["eligible_positive_events"],
            "eligible_event_authority": dict(Counter(e["authority"] for c in data["clips"] for e in c["events"] if e["kind"] == "table_contact" and all(clipdata[c["clip_id"]]["states"][f] == "evaluable" for f in range(e["frame_interval"][0], e["frame_interval"][1]+1)))),
            "timeline_sha256": None,
        }
    review_queue = []
    mapped_by_id = {c["clip_id"]: c for c in mapped["clips"]}
    for row in queue["selected"]:
        vid = row["video_id"]
        native = native121[vid]
        check(row["source_sha256"] == native["media_sha256"] and row["native_frames"] == native["frame_count"], vid + ": queue identity mismatch")
        states = evaluator.validate_timeline({"clips": [mapped_by_id[vid]]})[vid]["states"] if vid in mapped_by_id else ["unknown"] * native["frame_count"]
        review_queue.append({
            "video_id": vid, "camera_family": row["family"], "media_sha256": native["media_sha256"],
            "media_path": str(foundation / "cache/native121" / native["path"]),
            "frame_count": native["frame_count"],
            "existing_sealed_timeline": vid in mapped_by_id,
            "review_required_ranges": segments(states, native["pts_seconds"], "unknown"),
            "review_policy": "Review complete listed ranges with boundary context, record all table/racket/other/uncertain events and exhaustive evaluable/unknown partition. No prediction-based selection, no automatic empty=negative, no forced25fps.",
        })
    a.output.mkdir(parents=True)
    source_files = ["PROTOCOL.json", "PROTOCOL_SEAL.json", "data/native_index.json", "annotation/timeline.json", "annotation/SEAL.json", "annotation/BOUNDARY_CLOSURE.json", "annotation/CLOSURE_VALIDATION.json", "evaluation/evaluate_timeline.py", "evaluation/test_evaluate_timeline.py", "evaluation/RELEASE_EVALUATOR_SEAL.json"]
    source_manifest = []
    for rel in source_files:
        src = a.source_package / rel
        dst = a.output / "sealed_source" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        check(sha(src) == sha(dst), "Snapshot mismatch: " + rel)
        source_manifest.append({"relative_path": rel, "sha256": sha(src), "bytes": src.stat().st_size})
    for key, data in [("native15", mapped), ("preselected19_intersection4", mapped4)]:
        path = a.output / ("timeline_" + key + "_original_ids.json")
        write(path, data)
        scope_summary[key]["timeline_sha256"] = sha(path)
    write(a.output / "mapping_proof.json", {"scope_summary": scope_summary, "mappings": mappings})
    write(a.output / "review_queue19.json", {"source_queue_sha256": sha(paths["preselected19"]), "selection": queue["selection"], "new_annotations": 0, "rows": review_queue})
    receipt = {
        "status": "passed", "finished_utc": datetime.now(timezone.utc).isoformat(),
        "executor": "Codex stage2_coverage local CPU mapping audit", "pyav_version": av.__version__,
        "source_package": str(a.source_package), "source_snapshot": source_manifest,
        "input_hashes": {k: {"path": str(p), "sha256": sha(p)} for k,p in paths.items()},
        "script_sha256": sha(__file__), "evaluator_sha256": EXPECTED["evaluator"],
        "decoded_frames": sum(m["frames"] for m in mappings),
        "protected_video_or_label_payloads_opened": 0, "new_annotations": 0,
        "prediction_inputs_opened": 0, "training_runs": 0, "model_forward_runs": 0, "ssh_connections": 0,
        "scope_summary": scope_summary,
        "missing_timeline_preselected_ids": [r["video_id"] for r in review_queue if not r["existing_sealed_timeline"]],
        "limitations": [
            "Identical bytes and native PTS permit identity mapping, not stronger annotation authority.",
            "Sealed timeline includes prior agent adjudications and historical candidate-driven reviews; no independent or human-gold claim.",
            "Full temporal precision/F1 only inside declared evaluable ranges; unknown and acquisition gaps remain excluded.",
            "No XY truth or official competition score. No claim of full121 false-positive coverage.",
            "Existing15 support one fixed provisional mechanism trial, not adoption or generalization conclusions; missing two development families and preselected19 gaps remain.",
        ],
        "outputs": {p.relative_to(a.output).as_posix(): sha(p) for p in sorted(a.output.rglob("*")) if p.is_file()},
    }
    write(a.output / "receipt.json", receipt)
    print(json.dumps({"status": "passed", "coverage": {k:v["coverage"]["total"] for k,v in scope_summary.items()}, "missing_preselected": len(receipt["missing_timeline_preselected_ids"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()

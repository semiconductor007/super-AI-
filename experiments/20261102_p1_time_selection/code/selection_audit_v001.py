"""Development-only cached P1 competition audit; no model calls or runtime edits."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
FOUNDATION = HERE.parent / "20261102_research_foundation"
sys.path.insert(0, str(FOUNDATION / "code"))
sys.path.append(str(Path.home() / "AppData/Local/Temp/codex-github-ssh-20261002/e06-segmentation-env310/Lib/site-packages"))
import evaluation_known_events as evaluator
sys.path.insert(0, str(FOUNDATION / "versions/v001/participant/pingpang"))
from core.types import VideoMeta, RunContext
from participant.p1_entry import Solution as P1


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def stat(values):
    return {"n": len(values), "min": min(values) if values else None,
            "median": statistics.median(values) if values else None,
            "max": max(values) if values else None}


def category(catalog, frame):
    return next(iter(evaluator.classify_predictions(catalog, [frame])))


class Detector:
    def __init__(self, rows):
        self.rows, self.pos = rows, 0

    def reset(self):
        self.pos = 0

    def detect(self, *args):
        row = self.rows[self.pos]
        assert row["input_frame_id"] == self.pos
        self.pos += 1
        return row["detection"]


class AuditP1(P1):
    """Inspect the exact superclass decisions; never change its candidate set."""
    def reset(self, meta):
        super().reset(meta)
        self.qualifying_candidates = {}
        self.diagnostic_sink = self.inspect_candidate

    def _emit(self, need_future):
        self._candidate_positions = {row[0]: j for j, row in enumerate(self.traj)}
        return super()._emit(need_future)

    def inspect_candidate(self, record):
        fid = record["candidate_input_frame"]
        if fid in self.qualifying_candidates or not record["local_maximum"]:
            return
        j = self._candidate_positions[fid]
        if record["original_amplitudes_pass"]:
            branch = "original"
            before = after = []
        else:
            before, after = self._fallback_window(j, -1), self._fallback_window(j, 1)
            if (not before or not after or max(p["center_minus_y"] for p in before) < 2.0
                    or max(p["center_minus_y"] for p in after) < 1.0):
                return
            branch = "fallback"
        previous = record["last_emit_input_before"]
        elapsed = (self.native_pts[fid-1] - self.native_pts[previous-1]
                   if previous >= 1 else None)
        self.qualifying_candidates[fid] = {
            **record, "independent_branch": branch,
            "independent_before_window": before, "independent_after_window": after,
            "elapsed_seconds_from_last_emit": elapsed,
        }


def main():
    output = HERE / "analysis/selection_audit_v001.json"
    detail = HERE / "runs/selection_audit_v001/qualifying_candidates.json"
    if output.exists() or detail.exists():
        raise FileExistsError("Preserve completed audit")
    evidence = FOUNDATION / "cache/server_native121_evidence_v001"
    coverage = load(FOUNDATION / "runs/evaluation_native121_real_v001/coverage.json")
    args = SimpleNamespace(labels=HERE.parents[1] / "04_训练集事件标注_154段.json",
        input_manifest=FOUNDATION / "cache/native121/manifest.json",
        native_index=FOUNDATION / "cache/native121/native_index.json")
    allowed, protected, metadata, families, catalogs, signatures = evaluator.load_sources(args)
    assert signatures == coverage["protocol"]["signatures"]
    manifest = load(FOUNDATION / "versions/v001/runtime_manifest.json")
    for row in manifest["files"]:
        assert sha(FOUNDATION / "versions/v001/participant" / row["path"]) == row["sha256"]
    raw_path = evidence / "S0/probe_raw_ball.jsonl"
    assert sha(raw_path) == "24921f813a3b376a937e9d83775fa88798947cd55083f5167caf5bd8e58cad9f"
    assert sha(raw_path) == sha(evidence / "S1/probe_raw_ball.jsonl")
    raw, actual = defaultdict(list), defaultdict(list)
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["video_id"] is None:
            continue
        assert row["video_id"] in allowed and row["video_id"] not in protected
        raw[row["video_id"]].append(row)
    for line in (evidence / "S1/predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["video_id"] in allowed
        actual[row["video_id"]].append({k: row[k] for k in ("frame_id", "x", "y")})
    index = {row["clip_id"]: row for row in load(args.native_index)["clips"]}
    videos, details, no_gate_frames, baseline_frames = {}, {}, {}, {}
    blocked, potential_events, no_candidate_events = [], [], []
    for vid in sorted(allowed):
        meta, clip = VideoMeta.from_entry(metadata[vid]), index[vid]
        pts = clip["pts_seconds"]
        sol = AuditP1()
        sol.det = Detector(raw[vid])
        sol.context = RunContext(str(FOUNDATION / "cache/native121"), str(HERE / "runs"), "cache_only")
        sol.reset(meta)
        replay = []
        for row, time in zip(raw[vid], pts):
            replay.extend(v.to_dict() for v in sol.process_frame(None, {
                "video_id": vid, "frame_id": row["input_frame_id"], "pts": time,
                "width": meta.width, "height": meta.height}))
        replay.extend(v.to_dict() for v in sol.finish_video(meta))
        assert sol.det.pos == len(pts) == len(raw[vid])
        assert replay == actual[vid], (vid, "Exact baseline replay failed")
        candidates = sorted(sol.qualifying_candidates.values(), key=lambda r: r["candidate_input_frame"])
        candidate_frames = [r["candidate_native_frame"] for r in candidates]
        emitted_frames = [r["frame_id"] for r in replay]
        assert set(emitted_frames) <= set(candidate_frames)
        no_gate_frames[vid], baseline_frames[vid] = candidate_frames, emitted_frames
        details[vid] = candidates
        median_dt = statistics.median(b-a for a, b in zip(pts, pts[1:]))
        lost = []
        for r in candidates:
            frame = r["candidate_native_frame"]
            if frame in emitted_frames:
                continue
            assert r["reason"] == "minimum_gap", (vid, r)
            blocker = r["last_emit_input_before"]-1
            item = {"video_id": vid, "family": families[vid], "frame": frame,
                    "branch": r["independent_branch"], "candidate_category": category(catalogs[vid], frame),
                    "blocker_frame": blocker, "blocker_category": category(catalogs[vid], blocker),
                    "gap_frames": r["gap_input_frames"], "gap_seconds": r["elapsed_seconds_from_last_emit"]}
            blocked.append(item)
            lost.append(item)
        for event in catalogs[vid]["usable"]:
            if event["kind"] != "landing" or set(event["frames"]) & set(emitted_frames):
                continue
            item = {"video_id": vid, "family": families[vid], "event_id": event["event_id"],
                    "interval": event["native_interval"], "qualifying_frames": sorted(set(event["frames"]) & set(candidate_frames)),
                    "median_frame_seconds": median_dt}
            if item["qualifying_frames"]:
                item["blocked_candidates"] = [r for r in lost if r["frame"] in event["frames"]]
                potential_events.append(item)
            else:
                no_candidate_events.append(item)
        videos[vid] = {"family": families[vid], "native_median_fps": 1/median_dt,
                       "ten_frame_seconds": stat([pts[j]-pts[j-10] for j in range(10, len(pts))]),
                       "qualifying_candidates": len(candidates), "baseline_emissions": len(replay),
                       "blocked_qualifying_candidates": len(lost),
                       "blocked_category_counts": dict(Counter(r["candidate_category"] for r in lost)),
                       "gap_seconds_blocked": stat([r["gap_seconds"] for r in lost]),
                       "gap_seconds_emitted": stat([pts[b]-pts[a] for a, b in zip(emitted_frames, emitted_frames[1:])])}
    evaluated = evaluator.evaluate({"baseline_P1": baseline_frames, "no_gap_upper_bound_only": no_gate_frames}, catalogs, families)
    save(detail, details)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Diagnose P1 minimum-gap competition on frozen native121 raw detections, without selecting a replacement rule",
        "scope": {"videos": 121, "frames": sum(len(r) for r in raw.values()), "baseline_exact_replay": True,
                  "real_model_calls": 0, "protected_label_records_parsed": 0, "runtime_modified": False,
                  "no_gap_is_candidate_adoption": False},
        "source_hashes": {**signatures, "raw_ball": sha(raw_path), "S1_predictions": sha(evidence / "S1/predictions.jsonl"),
                          "audit_code": sha(__file__), "candidate_details": sha(detail)},
        "counts": {"qualifying_candidates": sum(len(r) for r in details.values()), "baseline_emissions": sum(len(r) for r in baseline_frames.values()),
                   "blocked_qualifying_candidates": len(blocked), "unsupported_landing_events_with_qualifying_candidate": len(potential_events),
                   "unsupported_landing_events_without_qualifying_candidate": len(no_candidate_events),
                   "blocked_by_category": dict(Counter(r["candidate_category"] for r in blocked)),
                   "blocker_by_category": dict(Counter(r["blocker_category"] for r in blocked)),
                   "blocked_by_branch": dict(Counter(r["branch"] for r in blocked))},
        "native_ten_frame_time_seconds": stat([v["ten_frame_seconds"]["median"] for v in videos.values()]),
        "blocked_gap_seconds": stat([r["gap_seconds"] for r in blocked]),
        "coverage": evaluated, "videos": videos, "blocked_candidates": blocked,
        "unsupported_landing_events_with_qualifying_candidate": potential_events,
        "unsupported_landing_events_without_qualifying_candidate": no_candidate_events,
        "limitations": ["No-gap set is only an upper-bound diagnosis, not a deployable or selected candidate.",
            "Existing labels do not establish continuous coverage; unjudged outputs are not false positives and recall is not full F1.",
            "A stable physical time replacement needs a justified time constant and may reduce high-FPS outputs; no time threshold chosen here.",
            "Independent candidate geometry is fixed once the normal two future accepted observations exist; finish tail remains one-future.",
            "Every replay passed explicit PTS and used frozen detector numbers; no decoded pixels, detector runtime or official hidden score was measured."]}
    save(output, report)
    print(json.dumps({"output": str(output), "counts": report["counts"], "native_ten_frame_time_seconds": report["native_ten_frame_time_seconds"],
        "coverage_totals": {k: v["totals"] for k, v in evaluated["arms"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()

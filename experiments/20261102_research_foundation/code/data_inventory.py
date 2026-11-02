"""Inventory authorized assets without parsing protected label records.

Mixed legacy JSON is byte-indexed by pretty-printed record boundaries and IDs.
Only allowlisted slices are JSON-decoded. Protected video ZIP members are never
opened. Whole-file SHA hashing is identity verification, not label analysis.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import zipfile

SPLIT_SHA = "917dac17a08c0fac41ed4ed9c2f6159be34fb1bcd7cebb54bd9d4c955a396957"
LABEL_SHA = "dd831b355926b1eee8521e8efafda60a02d4072288ce9b561898ac21f0646b76"
ARCHIVE_SHA = "c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17"
ID_RE = re.compile(rb'(?m)^      "video_id": "([^"\r\n]+)",?\r?$')
ROW_RE = re.compile(rb'(?ms)^    \{\r?\n.*?^    \},?\r?$')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def allowed_records(path, allowed, protected, expected_all):
    """Fail closed on ambiguity; authorization precedes JSON decoding.

    Formatting is intentionally strict. A source reformat requires a reviewed
    adapter rather than silently falling back to json.load on all 154 records.
    """
    allowed, protected, expected_all = map(set, (allowed, protected, expected_all))
    if allowed & protected or not allowed <= expected_all:
        raise ValueError("Requested IDs intersect protected IDs or are unknown")
    raw = Path(path).read_bytes()
    spans = {}
    for m in ROW_RE.finditer(raw):
        ids = ID_RE.findall(m.group())
        if not ids:
            continue
        if len(ids) != 1:
            raise ValueError("Ambiguous record ID")
        vid = ids[0].decode("ascii")
        if vid in spans:
            raise ValueError("Duplicate record ID")
        spans[vid] = (m.start(), m.end())
    if set(spans) != expected_all:
        raise ValueError("Record framing/ID set changed")
    rows = {}
    for vid in sorted(allowed):
        if vid in protected:
            raise AssertionError("Protected record rejected before decode")
        a, b = spans[vid]
        row = json.loads(raw[a:b].strip().rstrip(b","))
        if row["video_id"] != vid:
            raise ValueError("Decoded ID mismatch")
        rows[vid] = row
    return rows


def run(root, shared, output):
    root, shared, output = Path(root), Path(shared), Path(output)
    if output.exists():
        raise FileExistsError(output)
    split_path = root / "experiments/20261016_event_verifier/analysis/split.json"
    if sha(split_path) != SPLIT_SHA:
        raise ValueError("Split changed")
    split = load(split_path)
    allowed = set(split["train"]) | set(split["development"])
    protected = set(split["confirmation"])
    assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
    exp = Path(__file__).resolve().parents[1]
    policy_ids = exp / "data/development_videos.json"
    policy_protected = exp / "data/protected_videos.json"
    if policy_ids.exists():
        assert set(load(policy_ids)["video_ids"]) == allowed
    if policy_protected.exists():
        assert set(load(policy_protected)["video_ids"]) == protected
    # Exercise refusal before opening a file; missing-path failure must not win.
    try:
        allowed_records(root / "not_opened_protected_probe.json", protected,
                        protected, allowed | protected)
    except ValueError:
        refusal_passed = True
    else:
        raise AssertionError("Protected authorization gate failed")
    label_path = root / "04_训练集事件标注_154段.json"
    prepared_path = root / "experiments/20261016_event_verifier/prepared/dataset.json"
    archive_path = root / "官方乒乓球数据_20261011/01_官方原版训练集_154段.zip"
    if sha(label_path) != LABEL_SHA or sha(archive_path) != ARCHIVE_SHA:
        raise ValueError("Original input identity changed")
    labels = allowed_records(label_path, allowed, protected, allowed | protected)
    prepared = allowed_records(prepared_path, allowed, protected, allowed | protected)
    families = {v: f["family"] for role in ("train", "development")
                for f in split["families"][role] for v in f["video_ids"]}
    rows = []
    with zipfile.ZipFile(archive_path) as z:
        members = set(z.namelist())
        for vid in sorted(allowed):
            v, p = labels[vid], prepared[vid]
            member = v["video_path"]
            if member not in members:
                raise FileNotFoundError(member)
            # The membership/ID authorization above happens before ZIP reads.
            raw = z.read(member)
            actual = hashlib.sha256(raw).hexdigest()
            if actual != v["source_sha256"] or actual != p["video_sha256"]:
                raise ValueError("Video hash mismatch " + vid)
            eligible = [e for e in v["events"]
                        if e["event_existence_confidence"] == "high"
                        and not e["needs_event_review"] and e["phase"] != "post_rally"]
            neg = v.get("reviewed_non_event_intervals", [])
            provenance = v.get("annotation_provenance", {})
            rows.append(dict(video_id=vid, family=families[vid], group=p["group"],
                previous_role="train" if vid in split["train"] else "development",
                source_zip_member=member, source_sha256=actual, bytes=len(raw),
                official_boxes_zip_member=v.get("source_official_boxes_path"),
                official_boxes_present=v.get("source_official_boxes_path") in members,
                video_sha_verified=True, width=v["frame_width"], height=v["frame_height"],
                native_frames=v["num_frames"], native_average_rate=p["native_average_rate"],
                native_pts_count=len(p["native_times"]),
                native_pts_strictly_increasing=all(b > a for a, b in zip(p["native_times"], p["native_times"][1:])),
                old_25hz_continuous_segments=len(p["continuous_segments"]),
                labels=dict(events=len(v["events"]), eligible_event_counts=dict(Counter(e["event_type"] for e in eligible)),
                    eligible_events=len(eligible), exact_event_frames=sum(e.get("frame_id") is not None for e in v["events"]),
                    exact_xy_claims=sum(bool(e.get("position", {}).get("is_exact")) for e in v["events"]),
                    explicit_negative_intervals=len(neg),
                    explicit_negative_frames=sum(e["frame_interval"][1]-e["frame_interval"][0]+1 for e in neg),
                    uncertain_contacts=len(v.get("other_contacts_and_uncertainties", [])),
                    complete_pass_claim=provenance.get("complete_video_pass_done"),
                    human_expert_validated_claim=provenance.get("human_expert_validated"),
                    final_training_ready_claim=provenance.get("final_training_ready"),
                    full_timeline_completeness_independently_verified=False)))
    native_path = shared / "data/native_index.json"
    timeline_path = shared / "annotation/timeline.json"
    native = load(native_path)["clips"]
    assert len(native) == 15
    assert all(v["source_train88_id"] in allowed and v["source_train88_id"] not in protected for v in native)
    timeline = load(timeline_path)
    assert all(v["source_train88_id"] in allowed and v["source_train88_id"] not in protected for v in timeline["clips"])
    native15 = []
    native_root = root / "experiments/20261026_pipeline_generalization_refactor/cache/native15"
    for v in native:
        local = native_root / "videos" / (v["clip_id"] + ".mp4")
        verified = local.is_file() and sha(local) == v["media_sha256"]
        if not verified:
            raise ValueError("Native15 local media mismatch " + v["clip_id"])
        t = next(t for t in timeline["clips"] if t["clip_id"] == v["clip_id"])
        native15.append(dict(clip_id=v["clip_id"], source_video_id=v["source_train88_id"],
            family=families[v["source_train88_id"]], frames=v["frame_count"],
            media_sha256=v["media_sha256"], local_path=str(local.relative_to(root)),
            events=len(t["events"]), partition_items=len(t["partition"])))
    public_root = root / "participant/pingpang/public_data"
    public_manifest = load(public_root / "manifest.json")
    public_videos = public_manifest["videos"]
    public_gt = [json.loads(line) for line in (public_root / "gt_public.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    public_rows = []
    public_archive = root / "官方乒乓球数据_20261011/02_官方原版公开验证集_15段.zip"
    with zipfile.ZipFile(public_archive) as z:
        for name in ("manifest.json", "gt_public.jsonl"):
            if z.read("public_data/" + name) != (public_root / name).read_bytes():
                raise ValueError("Public local metadata and archive differ: " + name)
        for v in public_videos:
            p = public_root / v["path"]
            member = "public_data/" + v["path"]
            raw = z.read(member)
            g = [r for r in public_gt if r["video_id"] == v["video_id"]]
            public_rows.append(dict(video_id=v["video_id"], expected_extracted_path=str(p.relative_to(root)),
                extracted_present=p.is_file(), source_zip_member=member,
                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), gt_rows=len(g),
                valid_gt_rows=sum(r.get("valid") is True for r in g),
                xy_and_frame_fields_present=all(all(k in r for k in ("x", "y", "frame_id", "valid")) for r in g)))
    selected = []
    for family in sorted(set(families.values())):
        candidates = [v for v in sorted(allowed) if families[v] == family]
        ranked = sorted(candidates, key=lambda v: hashlib.sha256(("foundation-v001:" + v).encode()).hexdigest())
        selected.extend(dict(video_id=v, family=family) for v in ranked[:2])
    summary = dict(development_videos=len(rows), protected_videos_parsed=0,
        protected_videos_opened=0, development_families=len(set(families.values())),
        development_source_folders=len(set(r["group"] for r in rows)),
        verified_video_bytes=sum(r["bytes"] for r in rows),
        native_frames=sum(r["native_frames"] for r in rows),
        old_25hz_continuous_segments=sum(r["old_25hz_continuous_segments"] for r in rows),
        eligible_events=sum(r["labels"]["eligible_events"] for r in rows),
        eligible_event_counts=dict(sum((Counter(r["labels"]["eligible_event_counts"]) for r in rows), Counter())),
        videos_with_explicit_negative_intervals=sum(bool(r["labels"]["explicit_negative_intervals"]) for r in rows),
        independently_verified_full_timeline_videos=0,
        exact_xy_claims=sum(r["labels"]["exact_xy_claims"] for r in rows),
        source_dimensions=sorted({(r["width"], r["height"]) for r in rows}),
        native15_frames=sum(r["frames"] for r in native15),
        native15_families=len({r["family"] for r in native15}),
        public_videos=len(public_rows), public_gt_rows=len(public_gt),
        public_video_extracted_count=sum(r["extracted_present"] for r in public_rows),
        public_valid_gt_rows=sum(r.get("valid") is True for r in public_gt))
    result = dict(schema=1, created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        scope="Local authorized asset identity and label-structure inventory. No new decoding, inference, training, SSH, or protected-label analysis.",
        source_split_sha256=SPLIT_SHA, source_label_sha256=LABEL_SHA,
        source_archive_sha256=ARCHIVE_SHA, prepared_sha256=sha(prepared_path),
        policy_manifest_sha256=sha(policy_ids) if policy_ids.exists() else None,
        protected_manifest_sha256=sha(policy_protected) if policy_protected.exists() else None,
        native15_index_sha256=sha(native_path), native15_timeline_sha256=sha(timeline_path),
        public_manifest_sha256=sha(public_root / "manifest.json"),
        public_gt_sha256=sha(public_root / "gt_public.jsonl"), script_sha256=sha(__file__),
        public_archive_sha256=sha(public_archive),
        authorization_gate=dict(protected_request_rejected_before_file_open=refusal_passed,
            mixed_json_method="Strict byte record/ID indexing; only authorized record slices JSON-decoded; other records not parsed or analyzed.",
            whole_file_hashing="Identity only; raw-source records and archive members preserved."),
        summary=summary, development_assets=rows, native15_assets=native15, public_assets=public_rows,
        next_coverage_audit=dict(selection="2 IDs per allowed camera family, ascending SHA256('foundation-v001:'+video_id); source metadata only, no score/label-driven selection", selected=selected,
            status="Proposed finite coverage audit set; no new annotations or inference performed", protected_ids_in_selection=0),
        metric_limits=["121 source labels support known-event interval coverage and known-contact confusion; unlabelled predictions are not automatically false positives.",
            "Prepared 25Hz mappings are historical assets, not an FPS admission rule or the new runner input. Native PTS remain available.",
            "Native15 timeline supports the separately sealed partial-coverage temporal evaluation only; unknown partitions remain excluded and labels are provisional.",
            "Source training XY positions are estimates, not verified exact official GT. Public15 provides exposed official frame/XY reference; report it as development local recomputation.",
            "Camera families are conservative grouping proxies, not established independent source matches. Grouped development checks are needed; no new blind validation claim."])
    save(output, result)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--shared-start", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.root, args.shared_start, args.output)

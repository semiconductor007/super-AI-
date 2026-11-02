"""Read-only independent source-claim audit; permitted 121 records only."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import sys

ROOT = Path(r"D:\mCloudDownload")
HERE = ROOT / "experiments/20261103_annotation_reuse"
FOUND = ROOT / "experiments/20261102_research_foundation"
sys.path.insert(0, str(FOUND / "code"))
from data_inventory import allowed_records, load, sha

protocol_path = HERE / "analysis/protocol_v001.json"
protocol = load(protocol_path)
for key in ("labels", "development", "protected_ids", "native_index", "inventory_tool", "original_annotation_task"):
    source = protocol["source_inputs"][key]
    assert sha(ROOT / source["path"]) == source["sha256"], key
allowed = set(load(FOUND / "data/development_videos.json")["video_ids"])
protected = set(load(FOUND / "data/protected_videos.json")["video_ids"])
assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
label_path = ROOT / "04_训练集事件标注_154段.json"
labels = allowed_records(label_path, allowed, protected, allowed | protected)
native = {r["clip_id"]: r for r in load(FOUND / "cache/native121/native_index.json")["clips"]}
assert set(native) == allowed
per_video = []
completion_counts = Counter()
def valid_interval(span, n):
    return isinstance(span, list) and len(span) == 2 and all(type(x) is int for x in span) and 0 <= span[0] <= span[1] < n
for vid, r in sorted(labels.items()):
    p = r.get("annotation_provenance", {})
    n = r["num_frames"]
    expected = [0, n - 1]
    if p.get("complete_video_pass_done") is True and p.get("training_video_reviewed_frame_interval") == expected:
        style = "complete_pass_true_and_training_span"
        field_path = "annotation_provenance.training_video_reviewed_frame_interval"
        span = p["training_video_reviewed_frame_interval"]
    elif p.get("reviewed_video_span") == expected:
        style = "reviewed_video_span"
        field_path = "annotation_provenance.reviewed_video_span"
        span = p["reviewed_video_span"]
    else:
        style = "unqualified"
        field_path = None
        span = None
    completion_counts[style] += 1
    per_video.append({
        "video_id": vid, "annotation_status": r.get("annotation_status"),
        "num_frames": n, "completion_declaration_style": style,
        "completion_span_field": field_path, "declared_span": span,
        "declared_span_is_entire_video": span == expected,
        "complete_video_pass_done_field": p.get("complete_video_pass_done"),
        "frame_index_base": r.get("frame_index_base"),
        "frame_order": r.get("frame_order"),
        "native_frame_count_matches": n == native[vid]["frame_count"],
        "media_sha256_matches_native_index": r["source_sha256"] == native[vid]["media_sha256"],
        "human_expert_validated": p.get("human_expert_validated"),
        "final_training_ready": p.get("final_training_ready"),
        "official_validation_answers_read": p.get("official_validation_answers_read"),
        "event_count": len(r["events"]),
        "needs_event_review_true": sum(e.get("needs_event_review") is True for e in r["events"]),
        "other_contacts_and_uncertainties_count": len(r.get("other_contacts_and_uncertainties", [])),
        "invalid_event_frame_intervals": [e.get("event_id") for e in r["events"] if not valid_interval(e.get("frame_interval"), n)],
        "invalid_other_frame_intervals": [e.get("event_id") for e in r.get("other_contacts_and_uncertainties", []) if not valid_interval(e.get("frame_interval"), n)],
        "source_record_ref": "04_训练集事件标注_154段.json::video_id=" + vid,
    })
assert completion_counts == {"complete_pass_true_and_training_span": 95, "reviewed_video_span": 26}
assert all(r["declared_span_is_entire_video"] and r["native_frame_count_matches"] and r["media_sha256_matches_native_index"] and r["frame_index_base"] == 0 for r in per_video)

annotations = []
comparisons = []
review_root = ROOT / "experiments/20261102_coverage19_review"
for path in sorted((review_root / "annotation").glob("*/*.json")):
    # Apply ID gate before opening any review payload.
    if path.stem not in allowed or path.stem in protected:
        continue
    a = load(path)
    assert a["video_id"] == path.stem and a["authority"] == "agent_visual"
    vid = a["video_id"]
    assert a["media_sha256"] == labels[vid]["source_sha256"]
    assert a["frame_count"] == labels[vid]["num_frames"]
    annotations.append({"video_id": vid, "path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)})
    old = [e for e in labels[vid]["events"] if e.get("event_type") == "landing"]
    for ix, event in enumerate(a["events"]):
        if event["kind"] != "table_contact" or event["confidence"] != "high":
            continue
        lo, hi = event["frame_interval"]
        matches = [e for e in old if max(lo,e["frame_interval"][0]) <= min(hi,e["frame_interval"][1])]
        def fields(e):
            return {"event_id": e.get("event_id"), "frame_interval": e["frame_interval"],
                    "event_existence_confidence": e.get("event_existence_confidence"),
                    "needs_event_review": e.get("needs_event_review"), "phase": e.get("phase")}
        gap = lambda e: max(0, e["frame_interval"][0] - hi, lo - e["frame_interval"][1])
        nearest = sorted(old, key=lambda e: (gap(e), e["frame_interval"][0]))[:2]
        comparisons.append({
            "video_id": vid, "new_annotation_path": path.relative_to(ROOT).as_posix(),
            "new_event_index": ix, "new_frame_interval": event["frame_interval"],
            "old_landing_count_in_video": len(old),
            "overlapping_old_landings": [fields(e) for e in matches],
            "classification": "original_has_overlapping_landing_support" if matches else "nonoverlap_timing_disagreement_or_unresolved",
            "nearest_old_landings_diagnostic_only": [{**fields(e), "interval_endpoint_gap_frames": gap(e)} for e in nearest],
            "direct_missing_label_evidence": False,
        })
assert len(annotations) == 18, len(annotations)
assert len({a["video_id"] for a in annotations}) == 18
assert "22_001" not in {a["video_id"] for a in annotations}
assert len(comparisons) == 13, len(comparisons)
summary = {
    "allowed_label_records_decoded": len(labels), "protected_label_records_decoded": 0,
    "completion_declaration_counts": dict(completion_counts),
    "full_span_matches": sum(r["declared_span_is_entire_video"] for r in per_video),
    "annotation_status_counts": dict(Counter(r["annotation_status"] for r in per_video)),
    "event_type_counts": dict(Counter(e["event_type"] for r in labels.values() for e in r["events"])),
    "needs_event_review_true_in_events": sum(r["needs_event_review_true"] for r in per_video),
    "other_contacts_and_uncertainties_count": sum(r["other_contacts_and_uncertainties_count"] for r in per_video),
    "invalid_event_frame_intervals": sum(len(r["invalid_event_frame_intervals"]) for r in per_video),
    "invalid_other_frame_intervals": sum(len(r["invalid_other_frame_intervals"]) for r in per_video),
    "expert_validated_counts": dict(Counter(str(r["human_expert_validated"]) for r in per_video)),
    "final_training_ready_counts": dict(Counter(str(r["final_training_ready"]) for r in per_video)),
    "official_validation_answers_read_counts": dict(Counter(str(r["official_validation_answers_read"]) for r in per_video)),
    "sealed_annotation_files_compared": len(annotations), "sealed_high_table_contacts": len(comparisons),
    "overlapping_original_landing_support": sum(bool(r["overlapping_old_landings"]) for r in comparisons),
    "nonoverlap_timing_disagreement_or_unresolved": sum(not r["overlapping_old_landings"] for r in comparisons),
    "direct_missing_label_evidence_from_this_comparison": 0,
    "new_video_frames_viewed": 0, "prediction_payloads_read": 0, "gt_changes": 0, "ssh": 0,
}
out = {
    "schema": "source-annotation-independent-audit-v001",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "auditor": "/root/coverage19_a",
    "scope": "Source declarations and frozen annotation interval agreement only; no new media, predictions, or protected payloads.",
    "source_refs": {
        "protocol": {"path": protocol_path.relative_to(ROOT).as_posix(), "sha256": sha(protocol_path)},
        **{k: protocol["source_inputs"][k] for k in ("labels","development","protected_ids","native_index","inventory_tool","original_annotation_task")},
        "audit_code": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha(__file__)},
    },
    "summary": summary, "per_video_source_fields": per_video,
    "sealed_review_inputs": annotations, "high_table_contact_comparisons": comparisons,
    "interpretation": [
        "95+26 are verified source full-video completion declarations with exact [0,N-1] spans; this audit does not independently replay the original annotation process.",
        "137 event-review flags and 18 separate other-contact/uncertainty records are confirmed local uncertainties, not evidence that the rest of each video was unreviewed.",
        "data_inventory full_timeline_completeness_independently_verified=False and total zero are assigned constants, not measured missing-label counts.",
        "Source-declared completion can support explicitly provisional development temporal precision/recall/F1 after local unknown intervals are excluded and all identity/frame gates pass.",
        "Source-declared completion is not expert no-omission certification; agent annotation error outside declared doubts remains possible. Do not describe the result as independent or official.",
        "Full-interval exclusion and overlap closure are appropriate safeguards. Never remove an uncertain label but retain that interval as definite negative.",
        "Strict interval overlap checks support label correspondence only. Nonoverlap, if any, does not by itself identify a missing event or prove either annotation wrong.",
        "The 13-event audit is small, selected and positive-only; agreement cannot prove all 121 videos have no omissions or validate every negative interval.",
    ],
}
target = HERE / "analysis/source_audit_v001.json"
with target.open("x", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
    f.write("\n")
lines = [
    "# 原标注来源声明与封存抽查区间独立审计",
    "",
    "审计者：/root/coverage19_a。只在本地读取允许开发的121条旧标注与18份已封存抽查标注；保护33仅用于ID拒绝门，没有解码其内容。本任务新增看帧0、预测读取0、改标0、SSH0。",
    "",
    "## 核心结论",
    "",
    "- 95条同时声明 complete_video_pass_done=true 和 training_video_reviewed_frame_interval=[0,N-1]；另26条声明 reviewed_video_span=[0,N-1]。121条状态均为 completed_with_review_candidates，媒体SHA和帧数与native121索引一致，帧号均为0基。两种写法均有全片范围声明，26条不能被字段缺失误判为未完成。",
    "- 1481条事件中772条landing、709条racket_hit；needs_event_review=true共137条。另有18条other_contacts_and_uncertainties，它们是单独的局部疑点记录。",
    "- 原任务书明确要求全视频触台/击球，允许看不清时保留区间与不确定性。data_inventory中的独立完整性False/总数0为代码预设，不能当成已测得漏标。",
    "- 按来源完成声明、排除局部unknown并作整事件重叠闭合后，开展明确标为暂定的开发时间评价是合理的。此审计没有独立重放原标注过程，也不提供专家无漏标保证；全片声明本身不消除其余标签误差。",
    "",
    "## 已封存抽查与原landing对应",
    "",
    f"18份标注中13个high table_contact：{summary['overlapping_original_landing_support']}个与同视频原landing区间相交；{summary['nonoverlap_timing_disagreement_or_unresolved']}个不相交。22_001未完成，不计入。这是少量正事件的一致性抽查，不能证明所有负区间或全体121无漏标。不相交只能先记时间区间分歧/待解决，不能自动写为漏标。",
    "",
    "| 视频 | 新触台区间 | 相交原landing | 判断 |",
    "| --- | --- | --- | --- |",
]
for c in comparisons:
    supports = "; ".join(f"{e['event_id']} {e['frame_interval']}" for e in c["overlapping_old_landings"]) or "无"
    lines.append(f"| {c['video_id']} | {c['new_frame_interval']} | {supports} | {'原标注已有区间支持' if supports != '无' else '时间区间分歧/待解决'} |")
lines += [
    "", "## 来源与边界", "",
    "- 原任务要求：experiments/20261011_official_data_handoff/交接说明.md，段落“给标注agent的交接说明”。",
    "- 原记录：04_训练集事件标注_154段.json；只通过foundation/code/data_inventory.allowed_records解码允许121条。逐视频字段、完成声明路径、输入SHA、18份抽查文件SHA和每个事件对应详见source_audit_v001.json。",
    "- 本轮口径：experiments/20261103_annotation_reuse/analysis/protocol_v001.json。独立审计不读取root/C实现与任何预测，不验证最终评分数字。",
    "- 既有标注全部为agent来源，human_expert_validated=false、final_training_ready=false；这些字段不自动使时间标签失效，也不能被改写为专家验收。官方公开答案已有曝光，应保持开发评价措辞。",
    "- 本审计只核验声明实际存在及其跨度/身份一致，不声称这些声明等同于原操作过程的独立验收。137条与18条按记录计数，不将相交疑点区间累加成独立事件总数。",
    "",
]
md = HERE / "analysis/source_audit_v001.md"
with md.open("x", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines))
print(json.dumps({"summary": summary, "artifacts": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in (target,md)]},ensure_ascii=False,indent=2))


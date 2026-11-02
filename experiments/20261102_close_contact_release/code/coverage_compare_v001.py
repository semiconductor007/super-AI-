"""Compare one frozen candidate with P1 using the unchanged sealed evaluator.

The added duplicate analysis is descriptive only and does not change scoring.
All per-prediction detail remains in runs; analysis contains compact summaries.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


WORKSPACE = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
PREVIOUS = WORKSPACE / "experiments/20261102_p1_time_selection"
MAPPED = PREVIOUS / "runs/coverage_mapping_v001"
ADAPTER = PREVIOUS / "code/coverage_evaluate_fixed_scope.py"
PROTOCOL = EXPERIMENT / "analysis/protocol_v003.json"
BASELINE = WORKSPACE / "experiments/20261102_research_foundation/cache/server_native121_evidence_v001/S1/predictions.jsonl"
CANDIDATE = EXPERIMENT / "runs/release_v001/predictions.jsonl"
ARMS = {"parent": BASELINE, "candidate": CANDIDATE}
SCOPES = ("native15", "preselected19_intersection4")
EXPECTED = {
    PROTOCOL: "ec4d5c6d04d87463a53dfb209a80ad88db8f3156adf6bb2d4ed6fd66622ca65a",
    BASELINE: "f86e186a655086a0fa43776b0b27fe2b11e13d44b2068c28f6b5fc069048cf56",
    CANDIDATE: "8ca58b565f8e011842766e1d2653335afd382a1156cdb1571e24480ece4a652a",
    ADAPTER: "bc36eefce713db1cf3ea632f9a0e1bcce4df5c3dcd7860732c40937d1cf0c3d6",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_source(path, allowed):
    text = path.read_text(encoding="utf-8-sig")
    ids = re.findall(r'"video_id"\s*:\s*"([^"]+)"', text)
    assert ids and set(ids) <= allowed, "Reject source before event payload decoding"
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert all(r["video_id"] in allowed for r in rows)
    return rows


def enrich(result, rows, membership, clips):
    selected = [(i, r) for i, r in enumerate(rows) if r["video_id"] in clips]
    assert len(selected) == len(result["event_outcomes"])
    adjacency = result["matching"]["adjacency"]
    assigned = {p["prediction_id"]: p["event_id"] for p in result["matching"]["pairs"]}
    enriched = []
    for (source_index, row), outcome in zip(selected, result["event_outcomes"]):
        assert (row["video_id"], row["frame_id"]) == (outcome["clip_id"], outcome["native_frame_id"])
        compatible = [event for event, predictions in adjacency.items() if outcome["prediction_id"] in predictions]
        enriched.append({**outcome, "source_row_index": source_index, "source_output": row,
                         "parent_source_row_index": membership[source_index],
                         "added": membership[source_index] is None,
                         "matched_event_id": assigned.get(outcome["prediction_id"]),
                         "compatible_event_ids": compatible,
                         "same_event_redundancy": outcome["assessment"] == "fp_in_evaluable_range" and bool(compatible)})
    return enriched


def summarize_arm(result, enriched):
    positions = Counter((r["clip_id"], r["native_frame_id"]) for r in enriched)
    return {"metrics": result["metrics_on_evaluable_regions"],
            "total_predictions": result["total_predictions"],
            "unknown_excluded": result["unknown_excluded_predictions"],
            "partial_positive_excluded": result["partial_positive_excluded_predictions"],
            "same_event_redundancy_fp_subset": sum(r["same_event_redundancy"] for r in enriched),
            "exact_same_frame_extra_predictions": sum(n - 1 for n in positions.values()),
            "matching_identity_may_be_ambiguous": result["matching"]["identity_assignment_may_be_ambiguous"]}


def main():
    started = datetime.now(timezone.utc).isoformat()
    for path, expected in EXPECTED.items():
        assert sha(path) == expected, str(path)
    protocol = read(PROTOCOL)
    assert protocol["gates"]["fixed_scopes"] == list(SCOPES)
    detail_dir = EXPERIMENT / "runs/coverage_comparison_v001"
    assert not detail_dir.exists(), "Use a fresh comparison output"
    assert not (EXPERIMENT / "analysis/coverage_result_v001.json").exists()
    detail_dir.mkdir(parents=True)
    allowlist_path = WORKSPACE / protocol["sources"]["development"]["path"]
    assert sha(allowlist_path) == protocol["sources"]["development"]["sha256"]
    allowed = set(read(allowlist_path)["video_ids"])
    rows = {name: load_source(path, allowed) for name, path in ARMS.items()}
    parent_positions = {}
    for i, row in enumerate(rows["parent"]):
        parent_positions.setdefault(canon(row), []).append(i)
    used = Counter()
    candidate_membership = []
    for row in rows["candidate"]:
        key = canon(row)
        positions = parent_positions.get(key, [])
        candidate_membership.append(positions[used[key]] if used[key] < len(positions) else None)
        used[key] += 1
    assert all(used[key] >= len(indices) for key, indices in parent_positions.items()), "Missing/changed parent output"
    assert len(rows["parent"]) == 799 and len(rows["candidate"]) == 855
    memberships = {"parent": list(range(len(rows["parent"]))), "candidate": candidate_membership}
    commands = {}
    for arm, source in ARMS.items():
        output = EXPERIMENT / ("runs/coverage_" + arm + "_v001")
        assert not output.exists(), "Use a fresh evaluator output"
        command = [sys.executable, "-B", str(ADAPTER), "--workspace", str(WORKSPACE),
                   "--mapped-assets", str(MAPPED), "--predictions", str(source),
                   "--arm", "frozen_release_v001_" + arm, "--output", str(output)]
        result = subprocess.run(command, capture_output=True, encoding="utf-8")
        (detail_dir / (arm + "_stdout.log")).write_text(result.stdout, encoding="utf-8")
        (detail_dir / (arm + "_stderr.log")).write_text(result.stderr, encoding="utf-8")
        commands[arm] = {"argv": command, "exit_code": result.returncode}
        write(detail_dir / "execution_status.json", {"started_utc": started, "commands": commands})
        assert result.returncode == 0, result.stderr
    scopes = {}
    for scope in SCOPES:
        timeline = read(MAPPED / ("timeline_" + scope + "_original_ids.json"))
        clips = {r["clip_id"] for r in timeline["clips"]}
        scopes[scope] = {}
        for name in ("strict", "tolerance40ms"):
            results = {arm: read(EXPERIMENT / ("runs/coverage_" + arm + "_v001") / scope / (name + ".json")) for arm in ARMS}
            enriched = {arm: enrich(results[arm], rows[arm], memberships[arm], clips) for arm in ARMS}
            arms = {arm: summarize_arm(results[arm], enriched[arm]) for arm in ARMS}
            old_by_index = {r["parent_source_row_index"]: r for r in enriched["parent"]}
            added = [r for r in enriched["candidate"] if r["added"]]
            migrations = []
            for r in enriched["candidate"]:
                if r["added"]:
                    continue
                before = old_by_index[r["parent_source_row_index"]]
                if (before["assessment"], before["matched_event_id"]) != (r["assessment"], r["matched_event_id"]):
                    migrations.append({"source_output": r["source_output"], "parent_source_row_index": r["parent_source_row_index"],
                                       "before_assessment": before["assessment"], "after_assessment": r["assessment"],
                                       "before_event_id": before["matched_event_id"], "after_event_id": r["matched_event_id"]})
            before_events = {r["event_id"] for r in results["parent"]["matching"]["pairs"]}
            after_events = {r["event_id"] for r in results["candidate"]["matching"]["pairs"]}
            gained = sorted(after_events - before_events)
            lost = sorted(before_events - after_events)
            delta = {key: arms["candidate"]["metrics"][key] - arms["parent"]["metrics"][key] for key in ("tp", "fp", "fn")}
            redundancy_delta = arms["candidate"]["same_event_redundancy_fp_subset"] - arms["parent"]["same_event_redundancy_fp_subset"]
            added_counts = dict(Counter(r["assessment"] for r in added))
            summary = {"arms": arms, "delta": delta, "same_event_redundancy_delta": redundancy_delta,
                       "added_predictions_in_scope": len(added), "added_assessment_counts": added_counts,
                       "added_predictions_outside_this_scope": sum(i is None for i in candidate_membership) - len(added),
                       "newly_covered_event_ids": gained, "lost_event_ids": lost,
                       "old_output_assessment_or_identity_migrations": len(migrations),
                       "old_tp_to_fp": sum(r["before_assessment"] == "tp" and r["after_assessment"] == "fp_in_evaluable_range" for r in migrations),
                       "per_camera_family_parent": results["parent"]["per_camera_family"],
                       "per_camera_family_candidate": results["candidate"]["per_camera_family"],
                       "gate_fp_nonincrease": delta["fp"] <= protocol["gates"]["maximum_added_fp_each_scope"],
                       "gate_redundancy_nonincrease": redundancy_delta <= protocol["gates"]["maximum_added_same_event_redundancy_each_scope"]}
            scopes[scope][name] = summary
            write(detail_dir / scope / (name + "_detail.json"), {"summary": summary, "added_predictions": added,
                  "old_prediction_migrations": migrations, "parent_outcomes": enriched["parent"], "candidate_outcomes": enriched["candidate"]})
    strict = [scopes[scope]["strict"] for scope in SCOPES]
    has_gain = any(s["newly_covered_event_ids"] for s in strict)
    pass_gates = all(s["gate_fp_nonincrease"] and s["gate_redundancy_nonincrease"] for s in strict) and has_gain
    all_added = [{"source_row_index": i, "source_output": r} for i, r in enumerate(rows["candidate"]) if candidate_membership[i] is None]
    write(detail_dir / "all_added_outputs.json", all_added)
    summary = {"schema": "frozen_release_coverage_comparison.v1", "started_utc": started,
               "finished_utc": datetime.now(timezone.utc).isoformat(), "inputs": {str(p.relative_to(WORKSPACE)): h for p, h in EXPECTED.items()},
               "parent_outputs_preserved_exactly_including_xy": True, "parent_rows": len(rows["parent"]),
               "candidate_rows": len(rows["candidate"]), "added_rows": len(all_added),
               "primary": "strict", "diagnostic_only": "tolerance40ms", "scopes": scopes,
               "any_newly_covered_event_in_fixed_scopes": has_gain, "fixed_coverage_gates_pass": pass_gates,
               "unreviewed_additions_remain_inconclusive": True, "full121_f1": None,
               "independent_generalization": False, "official_score": None,
               "duplicate_definition": "Same-event redundancy = unmatched evaluable FP adjacent to at least one eligible event in unchanged maximum matching; this is an FP subset, never an additional FP count. Exact same-frame extras are separate.",
               "identity_caveat": "Added predictions can reassign matching identities; newly covered events and old output migrations are reported, not merely new rows labeled TP.",
               "limits": "Exposed provisional development timelines only; unknown and partial regions remain excluded; predictions outside each declared scope are unassessed. No media, labels, frozen evaluator, thresholds or runtime code changed.",
               "commands": commands, "script_sha256": sha(Path(__file__)),
               "detailed_outputs": str(detail_dir.relative_to(WORKSPACE)),
               "output_hashes": {str(p.relative_to(EXPERIMENT)): sha(p) for p in sorted(detail_dir.rglob("*")) if p.is_file()}}
    write(EXPERIMENT / "analysis/coverage_result_v001.json", summary)
    lines = ["# 唯一近邻补报候选：封存连续覆盖评价", "", "固定 protocol_v003、两个原有范围及未改评价器；严格帧区间为主评价，40 ms 仅诊断。", "",
             "| 范围 | 父 P1 TP / FP / FN | 候选 TP / FP / FN | unknown 父→候选 | 同事件冗余父→候选 |", "| --- | --- | --- | --- | --- |"]
    for scope in SCOPES:
        s = scopes[scope]["strict"]
        a, b = s["arms"]["parent"], s["arms"]["candidate"]
        counts = lambda arm: " / ".join(str(arm["metrics"][k]) for k in ("tp", "fp", "fn"))
        lines.append(f"| {scope} | {counts(a)} | {counts(b)} | {a['unknown_excluded']}→{b['unknown_excluded']} | {a['same_event_redundancy_fp_subset']}→{b['same_event_redundancy_fp_subset']} |")
    lines += ["", "固定连续覆盖门：" + ("通过。" if pass_gates else "不通过。"),
              "新增 56 条且父 799 条输出及坐标逐项保留。下表只列范围内新增输出；范围外输出没有因此取得误报或正确性结论。", "",
              "| 范围 | 新增条数 | 新增行判定 | 净补回事件数 | 旧 TP→FP |", "| --- | --- | --- | --- | --- |"]
    for scope in SCOPES:
        s = scopes[scope]["strict"]
        lines.append(f"| {scope} | {s['added_predictions_in_scope']} | {json.dumps(s['added_assessment_counts'], ensure_ascii=False)} | {len(s['newly_covered_event_ids'])} | {s['old_tp_to_fp']} |")
    lines += ["", "重复细分中的同事件冗余已经包含在 FP 中，不重复相加。匹配身份可能变化，因此完整保存了新增行、既有行的判定迁移和补回/丢失事件 ID。", "",
              "unknown 保持排除；未覆盖、未知区间不能当作负例。15 段与其 4 段子集不是两套独立验证。标签是此前曝光的临时开发覆盖，不能报告全 121 F1、独立泛化或官方分数。", "",
              "输入、封存协议、实际命令及 SHA256：`coverage_result_v001.json`。逐条证据：`../runs/coverage_comparison_v001/`；原始评价器输出：`../runs/coverage_parent_v001/`、`../runs/coverage_candidate_v001/`。"]
    (EXPERIMENT / "analysis/coverage_result_v001.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"fixed_coverage_gates_pass": pass_gates, "strict": {scope: {k: scopes[scope]['strict'][k] for k in ('delta', 'same_event_redundancy_delta', 'added_assessment_counts', 'old_tp_to_fp')} for scope in SCOPES}}, ensure_ascii=False))


if __name__ == "__main__":
    main()

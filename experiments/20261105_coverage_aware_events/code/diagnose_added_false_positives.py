"""Classify the fixed fusion's added FP frames using saved development evidence."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261105_disagreement_fusion"
OLD = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002"
WINDOW = ROOT / "experiments/20261104_event_presence_location/runs/dataset_v001"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
OUT = EXP / "runs/added_fp_diagnosis_v001"
SUMMARY = EXP / "analysis/added_fp_diagnosis_v001.json"
EPS = 1e-9
FP = "fp_in_evaluable_range"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(p):
    return p.get("clip_id", p.get("video_id")), p.get("native_frame_id", p.get("native_frame"))


def obs_status(o):
    if o is None:
        return "no_native_observation"
    if o["detection"] is None:
        return "missing_detection"
    return "reliable" if o["detection"]["conf"] >= .75 else "low_confidence"


def compact(rows):
    return dict(count=len(rows), categories=dict(Counter(r["category"] for r in rows)),
        near_interval_direction=dict(Counter(r["near_direction"] for r in rows if r["near_direction"])),
        local_supervision=dict(Counter(r["local_supervision"]["state"] for r in rows)),
        local_event_bag_classes=dict(Counter(c for r in rows for c in r["local_supervision"]["bag_classes"])),
        local_exclusion_reasons=dict(Counter(r["local_supervision"]["exclusion_reason"] for r in rows if r["local_supervision"]["exclusion_reason"])),
        center_window_supervision=dict(Counter(r["window_supervision"]["center_state"] for r in rows)),
        center_window_exclusion_reasons=dict(Counter(r["window_supervision"]["center_exclusion_reason"] for r in rows if r["window_supervision"]["center_exclusion_reason"])),
        no_legal_center_window=sum(not r["window_supervision"]["center_has_legal_supervision"] for r in rows),
        no_legal_covering_window=sum(not r["window_supervision"]["any_covering_window_has_legal_supervision"] for r in rows),
        center_observation_status=dict(Counter(r["native_observation"]["center_status"] for r in rows)),
        native_80ms_reliability_break=sum(r["native_observation"]["reliability_break_80ms"] for r in rows),
        neutral_zero_base_prior=sum(r["union_base_prior"] == "neutral_zero_logits" for r in rows))


def execute():
    paths = dict(protocol=EXP / "diagnosis_protocol_v001.json",
        policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        fusion=PARENT / "runs/fusion_lofo_v001/evaluation/residual_fusion/strict.json",
        union=PARENT / "runs/fusion_lofo_v001/evaluation/union/strict.json",
        timeline=RESERVOIR / "training/timeline.json", observations=RESERVOIR / "runtime/observations.jsonl",
        index=OLD / "index.jsonl", local_supervision=OLD / "supervision.json",
        windows=WINDOW / "windows.json", window_supervision=WINDOW / "supervision.json",
        fusion_protocol=PARENT / "fusion_protocol_v001.json")
    protocol = read(paths["protocol"])
    assert protocol["fp_categories_priority"] == ["labeled_racket_interval", "same_table_event_duplicate",
        "outside_table_interval_within_40ms", "other_known_background", "unknown_or_excluded_if_present"]
    old, new = read(paths["union"]), read(paths["fusion"])
    old_map = {key(p): p for p in old["event_outcomes"]}
    new_map = {key(p): p for p in new["event_outcomes"]}
    assert len(old_map) == len(old["event_outcomes"]) and len(new_map) == len(new["event_outcomes"])
    old_keys, new_keys = set(old_map), set(new_map)
    added, removed, common = new_keys-old_keys, old_keys-new_keys, old_keys & new_keys
    introduced_fp = {k for k in new_keys if new_map[k]["assessment"] == FP and old_map.get(k, {}).get("assessment") != FP}
    removed_fp = {k for k in old_keys if old_map[k]["assessment"] == FP and new_map.get(k, {}).get("assessment") != FP}
    transitions = Counter((old_map[k]["assessment"], new_map[k]["assessment"]) for k in common)
    counts = dict(added_frames=len(added), removed_frames=len(removed), common_frames=len(common),
        added_outcomes=dict(Counter(new_map[k]["assessment"] for k in added)),
        removed_outcomes=dict(Counter(old_map[k]["assessment"] for k in removed)),
        common_outcome_transitions={a+"->"+b:n for (a,b),n in sorted(transitions.items())},
        introduced_false_positive_frames=len(introduced_fp), removed_false_positive_frames=len(removed_fp),
        net_false_positives=len(introduced_fp)-len(removed_fp),
        newly_emitted_fp_frames=len(introduced_fp & added),
        common_frame_changed_to_fp=len(introduced_fp & common))
    assert len(introduced_fp) == 70 and len(removed_fp) == 27 and counts["net_false_positives"] == 43
    assert counts["net_false_positives"] == new["metrics_on_evaluable_regions"]["fp"]-old["metrics_on_evaluable_regions"]["fp"]
    for state, field in (("tp", "tp"), (FP, "fp")):
        delta = sum(new_map[k]["assessment"] == state for k in added)-sum(old_map[k]["assessment"] == state for k in removed)
        delta += sum(n*((b == state)-(a == state)) for (a,b), n in transitions.items())
        assert delta == new["metrics_on_evaluable_regions"][field]-old["metrics_on_evaluable_regions"][field]
    allowed = set(read(paths["policy"])["video_ids"])
    clips = {c["clip_id"]: c for c in read(paths["timeline"])["clips"]}
    assert len(allowed) == 121 and set(clips) == allowed
    assert all(k[0] in allowed for k in old_keys | new_keys)
    index = lines(paths["index"])
    by_key = {key(r): r for r in index}
    assert len(index) == len(by_key) == 8466 and all(r["video_id"] in allowed for r in index)
    local, ws = read(paths["local_supervision"]), read(paths["window_supervision"])
    windows = read(paths["windows"])
    assert len(windows) == 8466
    local_bags, covering, positive_windows = defaultdict(list), defaultdict(list), defaultdict(list)
    for b in local["bags"]:
        for i in b["indices"]:
            local_bags[i].append(b)
    background = set(local["background_indices"])
    excluded = {r["row_index"]: r for r in local["excluded_candidates"]}
    assert set(local_bags).isdisjoint(background) and set(excluded).isdisjoint(set(local_bags) | background)
    assert set(local_bags) | background | set(excluded) == set(range(8466))
    centers = {}
    for w in windows:
        assert w["video_id"] in allowed
        centers[w["center_row_index"]] = w
        for i in w["member_rows"]:
            covering[i].append(w)
    for w in ws["positive_windows"]:
        positive_windows[w["window_index"]].append(w)
    window_background = set(ws["background_windows"])
    window_excluded = {w["window_index"]: w["reason"] for w in ws["excluded_windows"]}
    assert len(centers) == 8466 and set(positive_windows) | window_background | set(window_excluded) == set(range(8466))
    observations = defaultdict(dict)
    for o in lines(paths["observations"]):
        assert o["video_id"] in allowed
        if not o["center_is_padding"]:
            observations[o["video_id"]][o["native_frame"]] = o
    eligible = set(new["matching"]["adjacency"])
    prediction_by_id = {p["prediction_id"]: p for p in new["event_outcomes"]}
    matched = {r["event_id"]: prediction_by_id[r["prediction_id"]] for r in new["matching"]["pairs"]}

    def window_state(wi):
        return "positive_event" if wi in positive_windows else "known_background" if wi in window_background else "excluded"

    rows = []
    for identity in sorted(introduced_fp):
        vid, f = identity
        p, candidate = new_map[identity], by_key[identity]
        r, t = candidate["row_index"], candidate["native_pts_seconds"]
        assert p["pts_seconds"] == t == clips[vid]["pts_seconds"][f]
        events = clips[vid]["events"]
        racket = [e for e in events if e["kind"] == "racket_hit" and e["frame_interval"][0] <= f <= e["frame_interval"][1]]
        table = [e for e in events if e["event_id"] in eligible and e["frame_interval"][0] <= f <= e["frame_interval"][1]]
        near = []
        for e in events:
            if e["event_id"] not in eligible:
                continue
            a, b = e["pts_interval_seconds"]
            d = t-a if t < a else t-b if t > b else 0.
            if 0 < abs(d) <= .04+EPS:
                near.append(dict(event_id=e["event_id"], signed_distance_ms=d*1000,
                    matched_by_fusion=e["event_id"] in matched))
        near.sort(key=lambda q: (abs(q["signed_distance_ms"]), q["event_id"]))
        if racket:
            category = "labeled_racket_interval"
        elif table:
            assert all(e["event_id"] in matched for e in table)
            category = "same_table_event_duplicate"
        elif near:
            category = "outside_table_interval_within_40ms"
        elif p["assessment"] == FP:
            category = "other_known_background"
        else:
            category = "unknown_or_excluded_if_present"
        local_state = "event_bag" if r in local_bags else "known_background" if r in background else "excluded"
        center = centers[r]
        ci = center["window_index"]
        cover = covering[r]
        obs = observations[vid].get(f)
        assert obs is not None and obs["detection"] is not None
        assert obs["native_pts_seconds"] == t
        local_frames = [i for i, pt in enumerate(clips[vid]["pts_seconds"]) if abs(pt-t) <= .08+EPS]
        status = Counter(obs_status(observations[vid].get(i)) for i in local_frames)
        gaps = [clips[vid]["pts_seconds"][b]-clips[vid]["pts_seconds"][a] for a,b in zip(local_frames, local_frames[1:])]
        rows.append(dict(video_id=vid, frame_id=f, row_index=r, pts_seconds=t, family=clips[vid]["camera_family"],
            category=category, near_direction=("early" if near[0]["signed_distance_ms"] < 0 else "late") if category == "outside_table_interval_within_40ms" else None,
            fusion_assessment=p["assessment"], previous_union_assessment=old_map.get(identity, {}).get("assessment"),
            union_base_prior="actual_selected_union_winner_logp" if identity in old_map else "neutral_zero_logits",
            labeled_racket_events=[dict(event_id=e["event_id"], frame_interval=e["frame_interval"],
                authority=e.get("authority"), exclusion_reasons=e.get("exclusion_reasons", [])) for e in racket],
            duplicate_table_events=[dict(event_id=e["event_id"], frame_interval=e["frame_interval"],
                matched_prediction_id=matched[e["event_id"]]["prediction_id"],
                matched_native_frame=matched[e["event_id"]]["native_frame_id"]) for e in table],
            near_table_events=near, candidate_sources=candidate["sources"], fusion_probabilities=p["probabilities"],
            local_supervision=dict(state=local_state, bag_event_ids=[b["event_id"] for b in local_bags.get(r, [])],
                bag_classes=sorted({b["class_id"] for b in local_bags.get(r, [])}),
                exclusion_reason=excluded.get(r, {}).get("reason"), excluded_event_ids=excluded.get(r, {}).get("event_ids", [])),
            window_supervision=dict(center_window_id=center["window_id"], center_state=window_state(ci),
                center_has_legal_supervision=ci not in window_excluded, center_exclusion_reason=window_excluded.get(ci),
                center_event_ids=[w["event_id"] for w in positive_windows.get(ci, [])],
                any_covering_window_has_legal_supervision=any(w["window_index"] not in window_excluded for w in cover),
                covering_window_states=dict(Counter(window_state(w["window_index"]) for w in cover)),
                covering_window_exclusion_reasons=dict(Counter(window_excluded[w["window_index"]] for w in cover if w["window_index"] in window_excluded)),
                center_span_ms=1000*(center["end_time"]-center["start_time"]), center_member_frames=[index[i]["native_frame"] for i in center["member_rows"]],
                center_segment_id=center["segment_id"]),
            native_observation=dict(center_status=obs_status(obs), center_confidence=obs["detection"]["conf"],
                native_80ms_statuses=dict(status), native_80ms_frame_ids=local_frames,
                maximum_native_gap_seconds=max(gaps, default=0),
                reliability_break_80ms=any(s != "reliable" for s in status) or any(g > .08+EPS for g in gaps))))
    summary = compact(rows)
    result = dict(schema="fusion_added_fp_diagnosis.v1", generated_utc=datetime.now(timezone.utc).isoformat(),
        reconciled_counts=counts, summary=summary,
        by_family={f:compact([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})},
        by_category={c:compact([r for r in rows if r["category"] == c]) for c in protocol["fp_categories_priority"]},
        category_by_local_supervision={c:dict(Counter(r["local_supervision"]["state"] for r in rows if r["category"] == c)) for c in protocol["fp_categories_priority"]},
        introduced_false_positives=rows,
        removed_false_positive_identities=[dict(video_id=k[0], frame_id=k[1], new_assessment=new_map.get(k, {}).get("assessment")) for k in sorted(removed_fp)],
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths.values()}, source_sha256=sha(Path(__file__)),
        training_runs=0, scoring_runs=0, model_forward_runs=0, public15_used=False, protected33_used=False, ssh=False,
        limitations=["Mechanical overlap with existing labels and saved matching, not visual confirmation of hits, multiple trajectory peaks or detector failure.",
            "All targets are already assessed FP in evaluable regions; training/window exclusion is a separate supervision condition, not a retroactive unknown evaluation label.",
            "40ms is fixed retrospective distance to original PTS intervals; no new matching or tolerance score is computed.",
            "Known background relies on the existing source completion claim and fixed annotation-reuse policy, not independent expert certification.",
            "Unpenalized nonmax bag members and four/five-to-nine source expert feature distribution shift are structural hypotheses; this diagnosis does not establish which caused any specific output."])
    save(SUMMARY, result)
    save(OUT / "summary.json", {k:v for k,v in result.items() if k not in ("introduced_false_positives", "removed_false_positive_identities", "inputs")})
    print(json.dumps(dict(counts=counts, summary=summary, by_family={f:{"count":v["count"],"categories":v["categories"]} for f,v in result["by_family"].items()}), ensure_ascii=False), flush=True)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for stream in self.streams: stream.write(s)
        return len(s)
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    if OUT.exists() or SUMMARY.exists():
        raise FileExistsError("Preserve original diagnostic evidence")
    OUT.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        completed=False, exit_code=None, training_runs=0, scoring_runs=0, model_forward_runs=0)
    save(OUT / "run_status.json", status)
    code, tick = 1, time.perf_counter()
    with (OUT / "console.log").open("x", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                execute()
                code = 0
            except BaseException:
                status["error"] = traceback.format_exc()
                traceback.print_exc()
            finally:
                status.update(completed=code == 0, exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-tick)
                save(OUT / "run_status.json", status)
                (OUT / "exit_code.txt").write_text(str(code)+"\n", encoding="ascii")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

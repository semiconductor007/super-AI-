"""Join blind review evidence to frozen replay without changing the score protocol."""
import argparse
from collections import Counter
import hashlib
import json
from math import hypot
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def region(sample, reference_events):
    if sample["category"] == "fn":
        event = sample["event"]
    else:
        event = reference_events.get(sample["matched_event_id"])
    return event["frame_interval"] if event else [sample["center_frame"]]*2


def stages(replay, interval):
    lo, hi = interval
    contains = lambda frame: lo <= frame <= hi
    in_pool = [(p["native_frame"], probs) for p, probs in
               zip(replay["candidates"], replay["dense_probabilities"])
               if contains(p["native_frame"])]
    dense_best = max(in_pool, key=lambda row: row[1][0], default=None)
    rows = replay["window_parent_rows"]
    window_context = []
    for window, probability in zip(replay["window_context"], replay["window_presence_probabilities"]):
        if any(contains(replay["candidates"][rows[index]]["native_frame"])
               for index in window["member_rows"]):
            window_context.append((window["window_id"], probability))
    window_best = max(window_context, key=lambda row: row[1][0], default=None)
    trace = {k: [p["frame_id"] for p in replay[k] if contains(p["frame_id"])]
             for k in ("dense_events", "window_events", "union_events", "gap_events", "events")}
    trace["p1_candidates"] = [p["native_frame"] for p in replay["p1_candidates"] if contains(p["native_frame"])]
    trace["dense_candidates"] = [f for f, _ in in_pool]
    trace["gap_proposals"] = [p["frame_id"] for p in replay["gap_receipt"]["proposals"]
                              if contains(p["frame_id"])]
    trace["dense_best"] = dense_best
    trace["window_best"] = window_best
    trace["nearby_final_frames"] = [p["frame_id"] for p in replay["events"] if lo-3 <= p["frame_id"] <= hi+3]
    if trace["events"]:
        trace["outcome"] = "final_interval_covered"
    elif trace["gap_events"]:
        trace["outcome"] = "removed_at_table"
    elif trace["union_events"]:
        trace["outcome"] = "lost_after_union"
    elif trace["dense_events"] or trace["window_events"]:
        trace["outcome"] = "lost_at_union"
    elif in_pool or window_context:
        trace["outcome"] = "expert_did_not_emit_in_interval"
    elif trace["gap_proposals"]:
        trace["outcome"] = "gap_proposed_but_not_admitted"
    else:
        trace["outcome"] = "no_event_candidate_in_interval"
    return trace


def read_review(run, suffix):
    rows = {}
    for group in range(1, 4):
        ids = set(read(run/f"blind/group{group}.json"))
        material = read(run/f"reviews/group{group}_{suffix}.json")
        assert len(material) == len(ids) and {r["review_id"] for r in material} == ids
        rows.update({r["review_id"]: r for r in material})
    return rows


def build_variants(run, samples, observations, output):
    reviews = read_review(run, "components")
    ledger = read(run/"secret/component_ledger.json")
    prepared, notes = [], []
    for sample in samples:
        key = sample["review_id"]
        review = reviews[key]
        panels = {r["panel"]: r for r in ledger[key]["panels"]}
        edits, raw_edits = {}, {}
        skipped = []
        for choice in review["choices"]:
            panel = panels[choice["panel"]]
            native = panel["frame_id"]
            cluster = next(c for c in panel["clusters"] if c["id"] == str(choice["option"]))
            original = observations.get((sample["clip_id"], native))
            if not panel["original_row_present"]:
                skipped.append(dict(panel=panel["panel"], reason="no_original_clock_row"))
                continue
            point = next((p for p in cluster["members"] if p["origin"] == "component"), None)
            if point is None or (original and hypot(original["x"]-point["x"], original["y"]-point["y"]) <= 3
                                 and (original["conf"] >= .75 or point["conf"] < .75)):
                skipped.append(dict(panel=panel["panel"], reason="original_already_supports_same_ball"))
                continue
            edits[native] = dict(native_frame=native, x=point["x"], y=point["y"], conf=point["conf"])
        for choice in review["raw_edits"]:
            panel = panels[choice["panel"]]
            native = panel["frame_id"]
            if not panel["original_row_present"] or native in edits:
                continue
            if any(distance <= 3 for distance in (
                    hypot(choice["x"]-p["x"], choice["y"]-p["y"])
                    for cluster in panel["clusters"] for p in cluster["members"]
                    if p["origin"] == "component")):
                skipped.append(dict(panel=panel["panel"], reason="raw_point_already_in_component_cache"))
                continue
            original = observations.get((sample["clip_id"], native))
            raw_edits[native] = dict(native_frame=native, x=choice["x"], y=choice["y"],
                                     conf=original["conf"] if original and original["conf"] >= .75 else .75)
        if edits:
            prepared.append(dict(variant_id=f"{key}_cache", video_id=sample["clip_id"], edits=list(edits.values())))
        if raw_edits:
            prepared.append(dict(variant_id=f"{key}_raw", video_id=sample["clip_id"],
                                 edits=list((edits | raw_edits).values())))
        notes.append(dict(review_id=key, cache_edits=len(edits), raw_edits=len(raw_edits), skipped=skipped))
    review_digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in sorted((run/"reviews").glob("group*.json"))}
    write(output, dict(variants=prepared, review_sha256=review_digests))
    write(output.with_suffix(".notes.json"), notes)
    print(json.dumps(dict(variants=len(prepared), cache=sum(v["variant_id"].endswith("_cache") for v in prepared),
                          raw=sum(v["variant_id"].endswith("_raw") for v in prepared))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--baseline-output", type=Path)
    p.add_argument("--population-output", type=Path)
    p.add_argument("--variant-input", type=Path)
    p.add_argument("--variant-run", type=Path)
    p.add_argument("--result", type=Path)
    a = p.parse_args()
    samples = read(a.sample/"secret/sample48.json")
    seal = read(a.sample/"secret/input_seal.json")
    event_index = {event["event_id"]: dict(event, video_id=clip["clip_id"], source=clip["camera_family"])
                   for clip in read(Path(seal["inputs"]["timeline"]["path"]))["clips"] for event in clip["events"]}
    control_status = read(a.control/"run_status.json")
    assert control_status["completed"] and control_status["control_videos"] == 121
    baseline = []
    for sample in samples:
        interval = region(sample, event_index)
        control = read(a.control/f"control/{sample['clip_id']}.json")
        baseline.append(dict(review_id=sample["review_id"], category=sample["category"], source=sample["source"],
                             video_id=sample["clip_id"], interval=interval, trace=stages(control, interval)))
    if a.baseline_output:
        write(a.baseline_output, baseline)
        print("baseline FN", dict(Counter(row["trace"]["outcome"] for row in baseline if row["category"] == "fn")))
    if a.population_output:
        population = []
        for event_id in read(a.control/"strict.json")["missed_event_ids"]:
            event = event_index[event_id]
            control = read(a.control/f"control/{event['video_id']}.json")
            population.append(dict(event_id=event_id, source=event["source"],
                                   trace=stages(control, event["frame_interval"])))
        counts = Counter(row["trace"]["outcome"] for row in population)
        classes = Counter()
        for row in population:
            best = row["trace"]["dense_best"]
            if best is not None:
                classes[("table_contact", "racket_hit", "background")[max(range(3), key=best[1].__getitem__)]] += 1
        write(a.population_output, dict(stage_counts=counts, dense_best_classes=classes, cases=population))
        print("population FN", dict(counts), dict(classes))
    if a.variant_input:
        obs = {}
        with Path(seal["inputs"]["observations"]["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if not row["center_is_padding"]:
                    obs[row["video_id"], row["native_frame"]] = row["detection"]
        build_variants(a.sample, samples, obs, a.variant_input)
    if a.variant_run:
        assert a.result
        review = read_review(a.sample, "visual")
        ledger = read(a.sample/"secret/component_ledger.json")
        by_id = {item["review_id"]: item for item in baseline}
        sample_by_id = {item["review_id"]: item for item in samples}
        variants = []
        for folder in sorted((a.variant_run/"variants").glob("*")):
            review_id, mode = folder.name.rsplit("_", 1)
            sample, row = sample_by_id[review_id], by_id[review_id]
            outcome = read(folder/"strict.json")
            old = {r["event_id"] for r in outcome["control"]["matching_pairs"]}
            new = {r["event_id"] for r in outcome["variant"]["matching_pairs"]}
            event_id = sample["event"]["event_id"] if sample["category"] == "fn" else sample["matched_event_id"]
            frame_by_panel = {p["panel"]: p["frame_id"] for p in ledger[review_id]["panels"]}
            visible = [frame_by_panel[p] for p in review[review_id]["event_panels"]]
            lo, hi = row["interval"]
            visual_contact = (review[review_id]["event"] == "table_contact" and visible
                              and min(visible) <= hi and max(visible) >= lo)
            variants.append(dict(review_id=review_id, mode=mode, category=row["category"], source=row["source"],
                                 event_confirmed_in_blind_review=bool(visual_contact),
                                 target_event_id=event_id, recovered=event_id is not None and event_id in new-old,
                                 lost=event_id is not None and event_id in old-new,
                                 recovered_events=sorted(new-old), lost_events=sorted(old-new),
                                 before=outcome["control"]["metrics"], after=outcome["variant"]["metrics"],
                                 trace=stages(read(folder/"stage.json"), row["interval"])))
        gate = [r for r in variants if r["mode"] == "cache" and r["category"] == "fn"
                and r["recovered"] and r["event_confirmed_in_blind_review"]]
        result = dict(cases=len(baseline), variants=variants,
                      gate=dict(recovered=len(gate), denominator=24, sources=sorted({r["source"] for r in gate}),
                                provisional_threshold_met=len(gate)>=6 and len({r["source"] for r in gate})>=3),
                      baseline=baseline)
        write(a.result, result)
        print(json.dumps(result["gate"], ensure_ascii=False))


if __name__ == "__main__":
    main()

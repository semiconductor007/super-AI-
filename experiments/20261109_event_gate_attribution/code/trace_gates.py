"""Replay the frozen selectors from saved scores, then join the frozen missed events."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"
REPLAY = EXPERIMENTS / "20261109_trajectory_attribution/runs/replay_control_v002"
RUNTIME = EXPERIMENTS / "20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang"
DEVELOPMENT = EXPERIMENTS / "20261102_research_foundation/data/development_videos.json"
TIMELINE = EXPERIMENTS / "20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"
CLASSES = ("table_contact", "racket_hit", "background")
SEPARATION = .08
EPS = 1e-12


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def table_gate(probabilities):
    return probabilities[0] > max(probabilities[1:])


def margin(probabilities):
    return math.log(max(probabilities[0], 1e-30)) - math.log(max(*probabilities[1:], 1e-30))


def score_record(probabilities):
    winner = max(range(3), key=probabilities.__getitem__)
    return dict(probabilities=probabilities, table_gate=table_gate(probabilities),
                table_log_margin=margin(probabilities), winner=CLASSES[winner])


def window_choices(parent, windows, presence, location):
    choices = []
    for window, probabilities in zip(windows, presence):
        members = sorted(window["member_rows"],
                         key=lambda row: (-location[row][0], parent[row]["native_frame"]))
        choices.append((window, score_record(probabilities), members))
    return choices


def conflicts(proposals, selected):
    conflicts_by_frame = []
    for candidate in proposals:
        pts = candidate["native_pts_seconds"]
        neighbors = [dict(frame=event["frame_id"], pts=event["pts_seconds"],
                          delta_seconds=event["pts_seconds"] - pts, reward=event["reward"])
                     for event in selected if abs(event["pts_seconds"] - pts) < SEPARATION - EPS]
        assert neighbors, candidate["candidate_id"]
        conflicts_by_frame.append(dict(frame=candidate["native_frame"], pts=pts,
                                       selected_conflicting_neighbors=neighbors))
    return conflicts_by_frame


def attribute(event, trace, parent, choices):
    low, high = event["frame_interval"]
    start, end = event["pts_interval_seconds"]
    stages = ("dense_events", "window_events", "union_events", "gap_events", "events")
    inside = lambda frame: low <= frame <= high
    assert all(inside(row["native_frame"]) == (start - EPS <= row["native_pts_seconds"] <= end + EPS)
               for row in trace["candidates"]), event["event_id"]
    assert all(not any(inside(row["frame_id"]) for row in trace[stage]) for stage in stages), event["event_id"]

    dense = [dict(frame=c["native_frame"], pts=c["native_pts_seconds"], candidate_id=c["candidate_id"],
                  **score_record(p)) for c, p in zip(trace["candidates"], trace["dense_probabilities"])
             if inside(c["native_frame"])]
    dense_candidates = {c["native_frame"]: c for c in trace["candidates"]}
    dense_proposals = [dense_candidates[row["frame"]] for row in dense if row["table_gate"]]
    dense_state = "branch_80ms" if dense_proposals else "class_gate" if dense else "no_candidate"

    windows = []
    window_proposals = {}
    for window, scores, ordered in choices:
        if not any(inside(parent[row]["native_frame"]) for row in ordered):
            continue
        location_ranking = [dict(frame=parent[row]["native_frame"], pts=parent[row]["native_pts_seconds"],
                                 table_location_logit=trace["window_location_logits"][row][0]) for row in ordered]
        chosen = parent[ordered[0]]
        if scores["table_gate"] and inside(chosen["native_frame"]):
            window_proposals[chosen["native_frame"]] = chosen
        windows.append(dict(window_id=window["window_id"], center_frame=window["center_frame"],
                            **scores, location_ranking=location_ranking))
    passing = [window for window in windows if window["table_gate"]]
    if window_proposals:
        window_state = "branch_80ms"
    elif passing:
        window_state = "location_argmax_outside"
    else:
        window_state = "class_gate" if windows else "no_parent_window_member"

    return dict(
        event_id=event["event_id"], video_id=trace["video_id"], source=event["camera_family"],
        frame_interval=[low, high], pts_interval_seconds=[start, end],
        dense=dict(state=dense_state, candidates=dense,
                   best_table_log_margin=max(dense, key=lambda row: row["table_log_margin"], default=None),
                   conflicts=conflicts(dense_proposals, trace["dense_events"])),
        window=dict(state=window_state, windows=windows,
                    best_table_log_margin=max(windows, key=lambda row: row["table_log_margin"], default=None),
                    conflicts=conflicts(window_proposals.values(), trace["window_events"])),
        selected_one_native_frame_outside={stage: [row["frame_id"] for row in trace[stage]
                                                  if row["frame_id"] in (low - 1, high + 1)]
                                           for stage in stages},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    sys.path.insert(0, str(RUNTIME))
    from participant.event_decision_v001.selection import select_events
    from participant.event_window_v001.selection import select_window_events
    from participant.event_union_v001.runtime import combine_events

    allowed = set(read(DEVELOPMENT)["video_ids"])
    clips = {clip["clip_id"]: clip for clip in read(TIMELINE)["clips"]}
    assert len(allowed) == 121 and set(clips) == allowed
    missed = set(read(REPLAY / "strict.json")["missed_event_ids"])
    previous = read(REPLAY / "population_fn_trace_v002.json")
    assert len(missed) == 87 and missed == {row["event_id"] for row in previous["cases"]}
    cases, digests = [], {}
    inputs = [DEVELOPMENT, TIMELINE, REPLAY / "strict.json", REPLAY / "population_fn_trace_v002.json",
              Path(__file__), Path(sys.modules[select_events.__module__].__file__),
              Path(sys.modules[select_window_events.__module__].__file__),
              Path(sys.modules[combine_events.__module__].__file__)]
    for video_id in sorted(allowed):
        path = REPLAY / "control" / f"{video_id}.json"
        trace = read(path)
        inputs.append(path)
        assert trace["video_id"] == video_id
        candidates = trace["candidates"]
        parent = [candidates[row] for row in trace["window_parent_rows"]]
        windows, presence = trace["window_context"], trace["window_presence_probabilities"]
        location = trace["window_location_logits"]
        dense = select_events(candidates, trace["dense_probabilities"], minimum_separation_seconds=SEPARATION)
        window = select_window_events(parent, windows, presence, location,
                                      minimum_separation_seconds=SEPARATION)
        assert dense == trace["dense_events"], video_id
        assert window == trace["window_events"], video_id
        assert combine_events(dense, window, minimum_separation_seconds=SEPARATION) == trace["union_events"], video_id
        choices = window_choices(parent, windows, presence, location)
        for event in clips[video_id]["events"]:
            if event["event_id"] in missed:
                assert event["kind"] == "table_contact"
                cases.append(attribute(dict(event, camera_family=clips[video_id]["camera_family"]),
                                       trace, parent, choices))
    assert len(cases) == len(missed) and {case["event_id"] for case in cases} == missed
    for path in inputs:
        digests[path.resolve().relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    crossed = defaultdict(list)
    for case in cases:
        crossed[case["dense"]["state"], case["window"]["state"]].append(case)
    summary = dict(cases=len(cases),
                   counts={expert: Counter(case[expert]["state"] for case in cases)
                           for expert in ("dense", "window")},
                   class_gate_best_table_log_margin_winner={
                       expert: Counter(case[expert]["best_table_log_margin"]["winner"] for case in cases
                                       if case[expert]["state"] == "class_gate") for expert in ("dense", "window")},
                   cross=[dict(dense=dense_state, window=window_state, count=len(group),
                               sources=sorted({case["source"] for case in group}))
                          for (dense_state, window_state), group in sorted(crossed.items())],
                   selected_one_native_frame_outside={stage: sum(bool(case["selected_one_native_frame_outside"][stage])
                                                                 for case in cases)
                                                      for stage in cases[0]["selected_one_native_frame_outside"]},
                   adjacency_definition="One native frame before the start or after the end. This is a temporal "
                                        "neighbor, with no inference that it belongs to the same event.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output / "cases.json", cases)
    write(output / "receipt.json", dict(summary=summary, started_utc=started_utc,
                                       elapsed_seconds=time.perf_counter() - started, exit_code=0,
                                       development_videos=len(allowed), dense_window_union_all_fields_exact=True,
                                       separation_seconds=SEPARATION, selector_inputs_include_gt=False,
                                       variants=0, model_forwards=0, new_scoring_runs=0,
                                       input_sha256=digests))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

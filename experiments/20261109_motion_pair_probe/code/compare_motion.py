"""Select fixed same-source controls and read the exact frozen motion inputs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import atan2, degrees, hypot
from pathlib import Path
import sys

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
EXPS = ROOT / "experiments"
BASE = EXPS / "20261109_trajectory_attribution/runs"
SAMPLE = BASE / "sample_v001"
CONTROL = BASE / "replay_control_v002"
FEATURES = EXPS / "20261105_coverage_aware_events/runs/dataset_v001"
RES = EXPS / "20261103_dual_path_rebuild/runs/reservoir_v001"
NATIVE = EXPS / "20261102_research_foundation/cache/native121"
GATES = EXPS / "20261109_event_gate_attribution"
RUNTIME = EXPS / "20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blind_review_by_id():
    rows = [r for g in range(1,4) for r in read(SAMPLE/f"reviews/group{g}_visual.json")]
    return {row["review_id"]: row for row in rows}


def select_cases():
    samples = {r["review_id"]: r for r in read(SAMPLE/"secret/sample48.json")}
    reviews = blind_review_by_id()
    focal = [r for r in read(GATES/"analysis/result_v001.json")["secondary_visual_checks"]
             if r["category"] == "unexplained_no_visual_match" and r["visual_support"] == "supported"]
    frames = {r["review_id"]: r["dense_best_frame"] for r in read(GATES/"runs/visible_v001/case_index.json")["cases"]}
    timeline = {r["clip_id"]: r for r in read(RES/"training/timeline.json")["clips"]}
    strict = read(CONTROL/"strict.json")
    allowed = set(read(EXPS/"20261102_research_foundation/data/development_videos.json")["video_ids"])
    assert len(allowed) == 121 and set(timeline) == allowed and len(focal) == 3
    sources = sorted({r["source"] for r in focal})
    cached = {v:read(CONTROL/f"control/{v}.json") for v,t in timeline.items() if t["camera_family"] in sources}
    scores = {v:{c["native_frame"]:p for c,p in zip(d["candidates"],d["dense_probabilities"])}
              for v,d in cached.items()}
    cases = []

    def add(source, vid, frame, category, *, previous=None, reference=None):
        assert vid in allowed and frame in scores[vid]
        identity = f"{source}|{vid}|{frame}|{category}"
        tag = "M"+hashlib.sha256(identity.encode()).hexdigest()[:8].upper()
        cases.append(dict(id=tag,source=source,video_id=vid,frame=frame,category=category,
                          prior_review=previous,reference=reference))

    for row in focal:
        key = row["review_id"]
        add(row["source"], samples[key]["clip_id"], frames[key], "missed_contact", previous=key,
            reference=samples[key]["event"]["event_id"])
    for source in sources:
        before = [r for r in samples.values() if r["source"]==source and r["center_frame"] in scores[r["clip_id"]]]
        contact = [r for r in before if r["category"]=="tp" and reviews[r["review_id"]]["event"]=="table_contact"
                   and reviews[r["review_id"]]["visibility"]=="clear"]
        assert len(contact)==1
        r = contact[0]
        add(source,r["clip_id"],r["center_frame"],"accepted_contact",previous=r["review_id"],reference=r["matched_event_id"])
        hits = [r for r in before if r["stratum"]=="hit_fp" and reviews[r["review_id"]]["event"]=="racket_hit"]
        if hits:
            r = min(hits,key=lambda t:t["stable_id"])
            add(source,r["clip_id"],r["center_frame"],"racket_hit",previous=r["review_id"])
        else:
            frames_in_hits = []
            for v in sorted({samples[r["review_id"]]["clip_id"] for r in focal if r["source"]==source}):
                for event in timeline[v]["events"]:
                    if event["kind"]!="racket_hit" or event.get("exclusion_reasons"):
                        continue
                    lo,hi=event["frame_interval"]
                    frames_in_hits.extend((v,f,event["event_id"]) for f in scores[v] if lo<=f<=hi)
            if frames_in_hits:
                v,f,e=min(frames_in_hits,key=lambda t:(-scores[t[0]][t[1]][0],t[0],t[1],t[2]))
                add(source,v,f,"racket_hit",reference=e)
        other = []
        for r in strict["event_outcomes"]:
            vid,frame=r["clip_id"],r["frame_id"]
            if vid not in scores or timeline[vid]["camera_family"]!=source or frame not in scores[vid]:
                continue
            if r["assessment"]!="fp_in_evaluable_range":
                continue
            t = r["pts_seconds"]
            intervals = [e["pts_interval_seconds"] for e in timeline[vid]["events"]]
            intervals += [g["pts_interval_seconds"] for g in timeline[vid]["unknown_time_gaps"]]
            if all(not(lo-.12<=t<=hi+.12) for lo,hi in intervals):
                other.append(r)
        if other:
            r=min(other,key=lambda p:(-scores[p["clip_id"]][p["frame_id"]][0],p["clip_id"],p["frame_id"]))
            add(source,r["clip_id"],r["frame_id"],"provisional_background")
    return cases, cached


def angle(a,b):
    if not hypot(*a) or not hypot(*b):
        return None
    return abs(degrees(atan2(a[0]*b[1]-a[1]*b[0], a[0]*b[0]+a[1]*b[1])))


def measure(out, cases, cached):
    sys.path.insert(0,str(RUNTIME))
    from participant.event_decision_v001.native_features import extract_candidate
    from participant.event_decision_v001.trajectory_features import augment

    video = {r["clip_id"]:r for r in read(RES/"runtime/videos.json")["clips"]}
    native = {r["clip_id"]:r for r in read(NATIVE/"native_index.json")["clips"]}
    obs = defaultdict(list)
    case_videos = {r["video_id"] for r in cases}
    for row in jsonl(RES/"runtime/observations.jsonl"):
        if row["video_id"] in case_videos and not row["center_is_padding"] and row["detection"] is not None:
            obs[row["video_id"]].append(dict(frame_id=row["native_frame"],pts=row["native_pts_seconds"],**row["detection"]))
    ix = {r["candidate_id"]:r for r in jsonl(FEATURES/"index.jsonl")}
    arr = np.load(FEATURES/"features.npz", allow_pickle=False)
    sequence,summary=arr["sequence"],arr["summary"]
    plan = []
    rows = []
    for case in cases:
        v,f=case["video_id"],case["frame"]
        meta=video[v]
        w,h,times=(meta[k] for k in ("width","height","pts_seconds"))
        detail=cached[v]
        idx=next(i for i,c in enumerate(detail["candidates"]) if c["native_frame"]==f)
        candidate=detail["candidates"][idx]
        old=ix[candidate["candidate_id"]]
        for field in ("native_pts_seconds","native_frame","center_observation","video_id"):
            assert old[field]==candidate[field]
        row_index=old["row_index"]
        features=extract_candidate(obs[v],f,times,w,h)
        seq=np.asarray(features["sequence_2d"],dtype=np.float64)
        summ=augment(seq[None],np.asarray([features["summary_2d"]],dtype=np.float64))[0]
        assert np.allclose(seq,sequence[row_index],rtol=1e-6,atol=2e-7), (v,f,"sequence")
        assert np.allclose(summ,summary[row_index],rtol=1e-5,atol=2e-7), (v,f,"summary")
        z={k:float(a) for k,a in zip(arr["summary_names"].tolist(),summary[row_index])}
        window_support=[]
        for window,p in zip(detail["window_context"],detail["window_presence_probabilities"]):
            if any(detail["window_parent_rows"][m]==idx for m in window["member_rows"]):
                window_support.append(dict(window_id=window["window_id"],probabilities=p))
        span=[r for r in obs[v] if abs(r["pts"]-times[f])<=.12+1e-8 and r["frame_id"]!=f]
        fit_angle=angle((w*z["left_vx"],h*z["left_vy"]),(w*z["right_vx"],h*z["right_vy"])) if z["both_known"] else None
        rows.append(dict(case,pts=times[f],width=w,height=h,dense_probabilities=detail["dense_probabilities"][idx],
                         best_window=max(window_support,key=lambda r:r["probabilities"][0],default=None),
                         features=z,slot_frames=[s.get("native_frame") for s in features["slots"]],
                         native_support=[dict(frame=r["frame_id"],dt=r["pts"]-times[f],conf=r["conf"]) for r in span],
                         fit_turn_angle_degrees=fit_angle))
        if case["prior_review"] is not None:
            continue
        ids=[i for i,t in enumerate(times) if abs(t-times[f])<=.32+1e-8]
        center=candidate["center_observation"]
        path=NATIVE/native[v]["path"]
        actual=digest(path)
        assert actual==meta["media_sha256"]==native[v]["media_sha256"]
        side=min(max(224,round(.42*h)),w,h)
        roi=[]
        for i in ids:
            p=min(obs[v],key=lambda p:abs(p["pts"]-times[i])) if obs[v] else center
            x,y=min(max(0,round(p["x"]-side/2)),w-side),min(max(0,round(p["y"]-side/2)),h-side)
            roi.append(dict(frame_id=i,xyxy=[x,y,x+side,y+side]))
        plan.append(dict(review_id=case["id"],clip_id=v,center_seconds=times[f],center_frame=f,width=w,height=h,
                         media=dict(path=str(path),sha256=actual,bytes=path.stat().st_size),
                         frame_ids=ids,pts_seconds=[times[i] for i in ids],
                         relative_seconds=[times[i]-times[f] for i in ids],roi=roi))
    return rows,plan


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    cases,cached=select_cases()
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/"secret/cases.json",cases)
    rows,plan=measure(args.output,cases,cached)
    write(args.output/"motion_evidence.json",rows)
    write(args.output/"secret/render_plan.json",plan)
    write(args.output/"blind/group1.json",sorted(r["review_id"] for r in plan))
    for group in (2,3):
        write(args.output/f"blind/group{group}.json",[])
    print(json.dumps(dict(cases=dict(Counter(r["category"] for r in cases)),new_visual=len(plan),
                          cached_and_reconstructed_features_agree=True)))


if __name__=="__main__":
    main()

"""Label-free preparation of fixed native candidate images for a pose probe.

CPU decode/hash only. No images are saved and no model is loaded or executed.
Media uses candidate_native_frame directly; raw ball ch1 coordinates use f-1.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "experiments/20261102_research_foundation/cache/native121"
INPUTS = {
    "development_ids": ("experiments/20261102_research_foundation/data/development_videos.json", "9cfc47ae2259a09e45fe62d9891cbbeafdbad6d6fca5eb9d58d8c54b28b32a5f"),
    "protected_ids": ("experiments/20261102_research_foundation/data/protected_videos.json", "891cfe5d8ae10316e0709be46a343b7c0fe4fac7e16984c7dacb06271388c117"),
    "native_index": ("experiments/20261102_research_foundation/cache/native121/native_index.json", "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81"),
    "first_candidates": ("experiments/20261102_p1_time_selection/runs/selection_audit_v001/qualifying_candidates.json", "c3a7c5d3d9a77620db55bd9ecb23b3c5fa4915f1692873502284244e44475b3c"),
    "raw_ball": ("experiments/20261102_research_foundation/cache/server_native121_evidence_v001/S1/probe_raw_ball.jsonl", "24921f813a3b376a937e9d83775fa88798947cd55083f5167caf5bd8e58cad9f"),
}
VIDEO_ID = re.compile(rb'"video_id"\s*:\s*(null|"[^"\\]*")')


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(value, why):
    if not value:
        raise ValueError(why)


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


def candidate_id(video_id, frame):
    require(isinstance(video_id,str) and type(frame) is int and frame >= 0,"candidate identity type")
    return f"{video_id}:{frame}"


def selection_hash(video_id, frame):
    return hashlib.sha256(candidate_id(video_id,frame).encode("utf-8")).hexdigest()


def select_smoke(candidates):
    groups = defaultdict(list)
    for row in candidates:
        groups[row["camera_family"]].append(row)
    return [min(groups[family],key=lambda r:(selection_hash(r["video_id"],r["native_frame_id"]),r["candidate_id"]))["candidate_id"]
            for family in sorted(groups)]


def guarded_raw_id(raw, allowed, protected):
    matches = VIDEO_ID.findall(raw)
    require(len(matches) == 1,"raw video ID must be unique before payload parse")
    if matches[0] == b"null":
        return None
    vid = json.loads(matches[0])
    require(vid in allowed and vid not in protected,"raw protected or unauthorized ID rejected before payload parse")
    return vid


def center_detection(raw_video, candidate, meta):
    frame = candidate["candidate_native_frame"]
    input_frame = candidate["candidate_input_frame"]
    require(type(frame) is int and 0 <= frame < meta["frame_count"],"invalid candidate native frame")
    require(input_frame == frame+1,"candidate observation lag identity")
    require(candidate["candidate_native_pts"] == meta["pts_seconds"][frame],"candidate native PTS")
    require(input_frame in raw_video,"candidate raw observation absent")
    row = raw_video[input_frame]
    require(row["input_frame_id"] == input_frame and (row["width"],row["height"]) == (meta["width"],meta["height"]),"candidate raw metadata")
    det = row["detection"]
    require(isinstance(det,dict) and all(math.isfinite(det[k]) for k in ("x","y","conf")),"candidate center unavailable/nonfinite")
    require(0 <= det["x"] < meta["width"] and 0 <= det["y"] < meta["height"] and 0.75 <= det["conf"] <= 1,"candidate ball range/confidence")
    return {key:det[key] for key in ("x","y","conf")}


def self_test(output):
    require(not output.exists(),"self-test output exists")
    checks=[]
    def passed(name):
        checks.append({"name":name,"passed":True})
    assert candidate_id("00_001",61) == "00_001:61"
    assert selection_hash("00_001",61) == hashlib.sha256(b"00_001:61").hexdigest()
    passed("candidate ID uses unshifted native integer and exact UTF8 selection hash")
    sample=[{"candidate_id":candidate_id(vid,frame),"video_id":vid,"native_frame_id":frame,"camera_family":family}
            for vid,frame,family in [("00_001",4,"family_a"),("00_002",7,"family_a"),("01_001",1,"family_b")]]
    selected=select_smoke(sample)
    assert selected == select_smoke(list(reversed(sample))) and len(selected) == 2
    assert selected[0] == min(sample[:2],key=lambda r:selection_hash(r["video_id"],r["native_frame_id"]))["candidate_id"]
    passed("smoke one per family and input-order invariant")
    assert guarded_raw_id(b'{"video_id":"00_001"}',{"00_001"},{"02_001"}) == "00_001"
    assert guarded_raw_id(b'{"video_id":null}',{"00_001"},{"02_001"}) is None
    for value in [b'{"video_id":"02_001","invalid payload":',b'{"video_id":"99_001"}',b'{"video_id":"00_001","video_id":"00_001"}']:
        try:
            guarded_raw_id(value,{"00_001"},{"02_001"})
        except ValueError:
            pass
        else:
            raise AssertionError("unauthorized/multiple ID accepted")
    passed("protected and unauthorized IDs rejected before payload parse")
    meta={"frame_count":4,"pts_seconds":[0.0,.04,.08,.12],"width":100,"height":50}
    raw={1:{"input_frame_id":1,"width":100,"height":50,"detection":{"x":11.,"y":12.,"conf":.9}},
         2:{"input_frame_id":2,"width":100,"height":50,"detection":{"x":21.,"y":22.,"conf":.95}}}
    can={"candidate_native_frame":1,"candidate_input_frame":2,"candidate_native_pts":.04}
    assert center_detection(raw,can,meta)["x"] == 21.
    passed("center coordinate uses raw[native+1] without shifting image/native frame")
    try:
        center_detection(raw,{**can,"candidate_input_frame":1},meta)
    except ValueError:
        pass
    else:
        raise AssertionError("double/wrong frame correction accepted")
    passed("incorrect lag mapping rejected")
    save(output,{"schema":"pose_input_prepare_selftest.v1","passed":True,"checks":checks,
        "script_sha256":sha(Path(__file__)),"real_media_decoded":0,"labels_read":False,"model_calls":0})
    print(json.dumps({"self_test":"passed","checks":len(checks),"receipt":str(output)},ensure_ascii=False))


def prepare(output, receipt_path, av_root):
    require(not output.exists() and not receipt_path.exists(),"never overwrite prepared input or receipt")
    require(output.resolve().is_relative_to((EXP/"data").resolve()),"manifest must stay under this experiment data")
    require(receipt_path.resolve().is_relative_to(EXP.resolve()),"receipt must stay in this experiment")
    started_utc=datetime.now(timezone.utc).isoformat()
    start=time.perf_counter()
    verified=[]
    paths={}
    for key,(relative,expected) in INPUTS.items():
        path=ROOT/relative
        require(sha(path)==expected,"source SHA mismatch: "+key)
        paths[key]=path
        verified.append({"name":key,"path":relative,"sha256":expected})
    allowed=set(load(paths["development_ids"])["video_ids"])
    protected=set(load(paths["protected_ids"])["video_ids"])
    require(len(allowed)==121 and len(protected)==33 and not allowed & protected,"ID policy")
    index={c["clip_id"]:c for c in load(paths["native_index"])["clips"]}
    first=load(paths["first_candidates"])
    require(set(index)==set(first)==allowed,"121 index/candidate IDs")
    raw=defaultdict(dict)
    warmup=0
    with paths["raw_ball"].open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            vid=guarded_raw_id(line,allowed,protected)
            if vid is None:
                warmup+=1
                continue
            row=json.loads(line)
            require(row["video_id"]==vid and row["input_frame_id"] not in raw[vid],"raw ID/duplicate")
            raw[vid][row["input_frame_id"]]=row
    require(set(raw)==allowed and warmup==1,"raw source set/warmup")
    candidates=[]
    videos=[]
    for vid in sorted(allowed):
        require(vid not in protected,"protected media refused")
        meta=index[vid]
        require(meta["source_video_id"]==vid,"native source ID")
        require(set(raw[vid])==set(range(meta["frame_count"])),"raw input frame coverage")
        media=(NATIVE/meta["path"]).resolve()
        require(media.is_relative_to((NATIVE/"videos").resolve()),"media escaped native121/videos")
        require(media.stem==vid and media.suffix.lower()==".mp4","media ID/path mismatch")
        require(sha(media)==meta["media_sha256"],"media SHA mismatch: "+vid)
        relative=media.relative_to(ROOT).as_posix()
        videos.append({"video_id":vid,"camera_family":meta["camera_family"],"media_path":relative,
            "media_sha256":meta["media_sha256"],"width":meta["width"],"height":meta["height"],
            "frame_count":meta["frame_count"],"pts_seconds":meta["pts_seconds"]})
        seen=set()
        for can in sorted(first[vid],key=lambda c:c["candidate_native_frame"]):
            frame=can["candidate_native_frame"]
            require(frame not in seen,"duplicate candidate native frame")
            seen.add(frame)
            det=center_detection(raw[vid],can,meta)
            candidates.append({"candidate_id":candidate_id(vid,frame),"video_id":vid,
                "camera_family":meta["camera_family"],"media_path":relative,"media_sha256":meta["media_sha256"],
                "width":meta["width"],"height":meta["height"],"native_frame_id":frame,
                "pts_seconds":meta["pts_seconds"][frame],"ball":det,"raw_ball_input_frame_id":frame+1})
    require(len(candidates)==921 and len({r["candidate_id"] for r in candidates})==921,"fixed921 cardinality")
    smoke=select_smoke(candidates)
    smoke_set=set(smoke)
    require(len(smoke)==10 and len(smoke_set)==10,"one smoke per camera family")
    remaining=[r["candidate_id"] for r in candidates if r["candidate_id"] not in smoke_set]
    require(len(remaining)==911,"remaining911 cardinality")
    if av_root:
        require(av_root.is_dir(),"specified existing PyAV dependency directory absent")
        sys.path.insert(0,str(av_root))
    try:
        import av
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("CPU decode dependency unavailable; no package installation attempted") from exc
    row_map=defaultdict(dict)
    for row in candidates:
        row_map[row["video_id"]][row["native_frame_id"]]=row
    decode_rows=[]
    total_rgb_bytes=0
    for number,meta in enumerate(videos,1):
        vid=meta["video_id"]
        media=ROOT/meta["media_path"]
        timestamps=[]
        count_selected=0
        with av.open(str(media)) as container:
            stream=container.streams.video[0]
            stream.thread_count=2
            for frame_index,frame in enumerate(container.decode(stream)):
                require(frame_index<meta["frame_count"],"too many decoded frames: "+vid)
                require((frame.width,frame.height)==(meta["width"],meta["height"]),"decoded dimensions: "+vid)
                require(frame.pts is not None and frame.time_base is not None,"missing decoded PTS: "+vid)
                timestamp=float(frame.pts*frame.time_base)
                require(timestamp==meta["pts_seconds"][frame_index],"decoded native PTS mismatch: "+vid)
                timestamps.append(timestamp)
                if frame_index in row_map[vid]:
                    rgb=frame.to_ndarray(format="rgb24")
                    require(rgb.dtype==np.uint8 and rgb.shape==(meta["height"],meta["width"],3),"RGB shape/dtype")
                    pixels=rgb.tobytes(order="C")
                    require(len(pixels)==meta["width"]*meta["height"]*3,"RGB byte count")
                    row_map[vid][frame_index]["rgb_sha256"]=hashlib.sha256(pixels).hexdigest()
                    total_rgb_bytes+=len(pixels)
                    count_selected+=1
        require(timestamps==meta["pts_seconds"] and len(timestamps)==meta["frame_count"],"decoded count/time sequence: "+vid)
        require(count_selected==len(row_map[vid]),"not every selected image decoded: "+vid)
        require(sha(media)==meta["media_sha256"],"media changed during decode: "+vid)
        decode_rows.append({"video_id":vid,"decoded_frames":len(timestamps),"selected_frames":count_selected,
            "frame_count_exact":True,"all_pts_exact":True,"media_sha256":meta["media_sha256"]})
        if number%10==0 or number==121:
            print(json.dumps({"decoded_videos":number,"total_videos":121,"hashed_candidates":sum(r["selected_frames"] for r in decode_rows)}),flush=True)
    require(all(len(r.get("rgb_sha256",""))==64 for r in candidates),"missing candidate RGB SHA")
    for key,(relative,expected) in INPUTS.items():
        require(sha(ROOT/relative)==expected,"source changed during preparation: "+key)
    manifest={"schema":"native_candidate_pose_inputs.v1","candidate_count":921,"video_count":121,"camera_family_count":10,
        "allowed_video_ids":sorted(allowed),"protected_video_ids":sorted(protected),
        "path_base":"workspace_root","rgb_hash_spec":"SHA256 of decoded rgb24 uint8 HxWx3 C-order raw pixel bytes; not an image file hash",
        "native_frame_policy":"Use candidate_native_frame directly as zero-based decoded frame index; no extra lag correction",
        "ball_source_policy":"BallDetector ch1 in raw input f belongs to native f-1; candidate ball is raw[native_frame_id+1].detection",
        "smoke_selection":"For each camera_family choose smallest hex SHA256(UTF8(video_id + ':' + decimal native_frame_id)); ties candidate_id; family order sorted",
        "smoke_candidate_ids":smoke,"remaining_candidate_ids":remaining,"videos":videos,"candidates":candidates}
    save(output,manifest)
    loaded=load(output)
    require(loaded==manifest,"manifest JSON roundtrip mismatch")
    alignment_sources=[]
    runtime=ROOT/"experiments/20261102_research_foundation/versions/v001/participant/pingpang/participant"
    for name in ("official_reference.py","ball_detector.py"):
        path=runtime/name
        alignment_sources.append({"path":path.relative_to(ROOT).as_posix(),"sha256":sha(path)})
    counts=Counter(r["camera_family"] for r in candidates)
    receipt={"schema":"pose_input_preparation_receipt.v1","status":"completed_cpu_decode_only","started_utc":started_utc,
        "finished_utc":datetime.now(timezone.utc).isoformat(),"executor":"/root/coverage19_a","wall_seconds":time.perf_counter()-start,
        "script_sha256":sha(Path(__file__)),"input_sources":verified,"alignment_source_code":alignment_sources,
        "manifest_path":output.relative_to(ROOT).as_posix(),"manifest_sha256":sha(output),
        "counts":{"videos":121,"native_frames_decoded":sum(v["decoded_frames"] for v in decode_rows),"candidate_images_hashed":921,
            "camera_families":10,"smoke":10,"remaining":911,"candidate_ball_identity_checks":921,
            "rgb_bytes_hashed_not_saved":total_rgb_bytes,"bulk_image_files_saved":0,"warmup_rows_ignored":warmup},
        "family_candidate_counts":dict(sorted(counts.items())),
        "smoke_selection":[{"candidate_id":cid,"camera_family":next(r["camera_family"] for r in candidates if r["candidate_id"]==cid),
                            "selection_sha256":hashlib.sha256(cid.encode("utf-8")).hexdigest()} for cid in smoke],
        "decoder":{"python":sys.version,"pyav_version":av.__version__,"pyav_module_path":av.__file__,
            "numpy_version":np.__version__,"ffmpeg_library_versions":{k:list(v) for k,v in av.library_versions.items()},
            "video_thread_count":2,"pixel_format":"rgb24","hash_byte_order":"C"},
        "schema_examples":{"first":candidates[0],"last":candidates[-1]},
        "decode_validation":{"all121_frame_counts_exact":True,"all19778_native_pts_exact":True,"all_media_hashes_before_and_after_exact":True,
                             "per_video":decode_rows},
        "operations":{"labels_read":False,"protected_content_records_read":0,"training":0,"model_inference":0,"gpu":0,"ssh":0,"packages_installed":0},
        "limits":["Smoke selection is ID-hash based and label/effect blind.","RGB byte identity is decoder-version-specific; consumers must verify RGB hashes and report decoder differences rather than silently changing inputs.","Rawball center identity follows the existing one-frame ch1 mapping; candidate image IDs are already native and are not shifted again."]}
    save(receipt_path,receipt)
    print(json.dumps({"status":receipt["status"],"counts":receipt["counts"],"script_sha256":receipt["script_sha256"],
        "manifest_sha256":receipt["manifest_sha256"],"receipt_sha256":sha(receipt_path),"first":candidates[0],"last":candidates[-1]},ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=EXP/"data/inputs_v001.json")
    parser.add_argument("--receipt",type=Path,default=EXP/"analysis/input_receipt_v001.json")
    parser.add_argument("--av-root",type=Path)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--self-test-output",type=Path,default=EXP/"data/selftest_v001.json")
    args=parser.parse_args()
    if args.self_test:
        self_test(args.self_test_output.resolve())
    else:
        prepare(args.output.resolve(),args.receipt.resolve(),args.av_root.resolve() if args.av_root else None)

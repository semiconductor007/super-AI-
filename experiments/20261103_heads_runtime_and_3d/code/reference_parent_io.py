"""Frozen parent I/O functions; no model construction at import."""
from __future__ import annotations
import hashlib, json, math, os, subprocess, time
from pathlib import Path
from reference_bundle import SMOKE_IDS, load, save, sha, require

def inputs(base, plan):
    videos = {v["clip_id"]: v for v in load(base / "data/videos.json")["clips"]}
    require(len(videos) == 121 and sum(v["frame_count"] for v in videos.values()) == 19778, "121 input scope differs")
    observations = {vid: [] for vid in videos}
    by_input = {}
    for line in (base / "data/observations.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        vid, fid = o["video_id"], o["input_frame"]
        require(vid in videos and fid == len(observations[vid]), "Observation outside121/order/duplicate")
        m = videos[vid]
        require((o["width"], o["height"]) == (m["width"], m["height"]) and o["input_pts_seconds"] == m["pts_seconds"][fid], "Observation dimensions/PTS mismatch")
        expected_native = fid - 1 if fid > 0 else None  # Verification, not another remapping.
        require(o["native_frame"] == expected_native and o["center_is_padding"] == (fid == 0), "Frozen ch1 mapping differs")
        require(o["native_pts_seconds"] == (None if fid == 0 else m["pts_seconds"][fid - 1]), "Frozen source PTS differs")
        observations[vid].append(o)
        by_input[vid, fid] = o
    require(len(by_input) == 19778 and all(len(observations[v]) == videos[v]["frame_count"] for v in videos), "Incomplete observation stream")
    raw_seen, warmups = set(), 0
    with (base / "data/probe_raw_ball.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["video_id"] is None:
                warmups += 1
                require(r == {"detection": None, "height": 288, "input_frame_id": 0, "video_id": None, "width": 512}, "Warmup identity mismatch")
                continue
            key = r["video_id"], r["input_frame_id"]
            require(key in by_input and key not in raw_seen, "Raw ID/duplicate mismatch")
            raw_seen.add(key)
            o = by_input[key]
            require(r["detection"] == o["detection"] and (r["width"], r["height"]) == (o["width"], o["height"]), "Raw cache association differs")
    require(warmups == 1 and raw_seen == set(by_input), "Raw cache coverage incomplete")
    candidates = {vid: [] for vid in videos}
    ids = set()
    with (base / "data/candidates.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            c = json.loads(line)
            vid, fid = c["video_id"], c["native_frame"]
            require(vid in videos and c["candidate_id"] == f"{vid}:{fid}" and c["candidate_id"] not in ids, "Candidate ID mismatch")
            ids.add(c["candidate_id"])
            o = by_input[vid, c["center_observation"]["input_frame"]]
            require(o["native_frame"] == fid and o["native_pts_seconds"] == c["native_pts_seconds"] and
                    o["detection"] == {k: c["center_observation"][k] for k in ("x", "y", "conf")}, "Candidate/raw/native center mismatch")
            candidates[vid].append(c)
    require(len(ids) == 921 and sum(len(candidates[v]) for v in SMOKE_IDS) == 143, "Candidate scope differs")
    for row in plan["videos"]:
        vid = row["video_id"]
        require(row["frame_count"] == videos[vid]["frame_count"] and row["media_sha256"] == videos[vid]["media_sha256"], "Plan/native metadata mismatch")
        if row["selected_for_first_smoke"]:
            media = base / row["bundle_media_path"]
            require(sha(media) == row["media_sha256"] and media.stat().st_size == row["media_bytes"], "Smoke original media mismatch")
    return videos, observations, candidates

def decoded_frames(path, meta, target):
    """Same CPU PyAV/RGB24 policy as official core; preserve native PTS/order."""
    import av
    rows, started = 0, time.perf_counter()
    with target.open("x", encoding="utf-8") as log:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                require(rows < meta["frame_count"], "Decoded excess frames")
                require(frame.pts is not None and frame.time_base is not None and not frame.is_corrupt, "Missing/corrupt native frame")
                pts = float(frame.pts * frame.time_base)
                require(math.isfinite(pts) and abs(pts - meta["pts_seconds"][rows]) <= 1e-9, "Native decoded PTS/order mismatch")
                require((frame.width, frame.height) == (meta["width"], meta["height"]), "Native dimensions differ")
                rgb = frame.to_ndarray(format="rgb24")
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                log.write(json.dumps({"frame_id": rows, "pts_ticks": frame.pts, "time_base": str(frame.time_base),
                                      "pts_seconds": pts, "rgb_sha256": digest}) + "\n")
                log.flush()
                yield {"frame_id": rows, "pts_seconds": pts, "rgb": rgb}
                rows += 1
        require(rows == meta["frame_count"], "Native decoded frame count differs")
    save(target.with_suffix(".receipt.json"), {"completed": True, "frames": rows, "rgb_hash_file_sha256": sha(target),
        "decode_and_hash_generator_seconds": time.perf_counter() - started,
        "scope": "Generator lifetime includes consumer work between yields; not isolated decoder FPS",
        "old_rgb_hash_comparison_available": False})

def check_command(command, output, name):
    started = time.perf_counter()
    # Same process group as this runner: outer timeout kills preflight descendants.
    with (output / f"{name}.log").open("wb") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        save(output / f"{name}.command.json", {"argv": command, "pid": proc.pid})
        try:
            code = proc.wait(timeout=90)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    save(output / f"{name}.receipt.json", {"exit_code": code, "wall_seconds": time.perf_counter() - started})
    require(code == 0, "Environment/integrity preflight failed: " + name)
    return (output / f"{name}.log").read_text(encoding="utf-8", errors="replace")

def observe_resources(output, stop, rows):
    with output.open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            row = {"monotonic_seconds": time.perf_counter(), "physical_gpu_device": 0}
            try:
                for line in Path("/proc/self/status").read_text().splitlines():
                    if line.startswith(("VmRSS:", "VmHWM:")):
                        row[line.split(":")[0] + "_mb"] = int(line.split()[1]) / 1024
                p = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                require(p.returncode == 0, "nvidia-smi resource query failed")
                mem, util = p.stdout.strip().split(",")
                row.update(device_memory_used_mb=float(mem), device_gpu_utilization_percent=float(util))
            except Exception as error:
                row["error"] = str(error)
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            stop.wait(1)

"""Restore the fixed official public15 and decode native timing on local CPU.

Only the 17 files in the frozen public-input allowlist are extracted. GT bytes
are hashed/copied, never parsed. No models, scoring, training or server access.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat
import sys
import time
import traceback
import zipfile


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
ARCHIVE = ROOT / "20261022_相邻事件选择_队友完整交接_v001/data/public15_official.zip"
ARCHIVE_SHA = "0bc7276aa82a25e54b1e40157560643f778a84e93bfc52050bb0109b2af8635d"
ALLOWLIST = ROOT / "experiments/20261021_static_revisit/public_input_manifest.json"
ALLOWLIST_SHA = "fbd77f0a6c4e0bf809f31b371056f574629568b3f71207607a0a03bff70d8e14"
MANIFEST_SHA = "2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4"
GT_SHA = "f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98"
PUBLIC_IDS = ("v000001", "v000010", "v000019", "v000028", "v000037",
              "v000038", "v000047", "v000057", "v000066", "v000075",
              "v000085", "v000094", "v000095", "v000106", "v000117")
OUTPUT = EXP / "cache/public15"
INDEX = EXP / "data/public15_native_index_v001.json"
RECEIPT = EXP / "analysis/input_receipt_v001.json"
RUN = EXP / "runs/input_prepare_v001"
DEFAULT_AV_ROOT = Path(r"C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\event-pilot-deps")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if replace else "x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checked_relative(value):
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value, "Unsafe allowlist path")
    path = PurePosixPath(value)
    require(not path.is_absolute() and ".." not in path.parts, "Allowlist path escapes public input")
    target = (OUTPUT / Path(*path.parts)).resolve()
    require(target.is_relative_to(OUTPUT.resolve()), "Resolved public input path escaped")
    return target


def prepare(av_root):
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    script_sha = sha(Path(__file__))
    require(sha(ARCHIVE) == ARCHIVE_SHA, "Public15 archive SHA mismatch")
    require(sha(ALLOWLIST) == ALLOWLIST_SHA, "Frozen 17-file allowlist SHA mismatch")
    rows = load(ALLOWLIST)["files"]
    require(len(rows) == 17 and len({row["path"] for row in rows}) == 17, "Expected exactly 17 allowlisted files")
    by_path = {row["path"]: row for row in rows}
    require(by_path["manifest.json"]["sha256"] == MANIFEST_SHA and by_path["gt_public.jsonl"]["sha256"] == GT_SHA,
            "Public metadata differs from original official identity")
    require(sum(row["path"].endswith(".mp4") for row in rows) == 15, "Expected 15 public media files")
    targets = {row["path"]: checked_relative(row["path"]) for row in rows}
    extracted = []
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(ARCHIVE) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        expected = {"public_data/" + row["path"] for row in rows}
        require(len(files) == len(expected) and {entry.filename for entry in files} == expected,
                "Archive payload is not exactly the 17-file allowlist")
        for row in rows:
            name = "public_data/" + row["path"]
            entry = archive.getinfo(name)
            require(not stat.S_ISLNK(entry.external_attr >> 16), "Symlink archive member refused")
            require(entry.file_size == row["bytes"], "Archive member byte count mismatch")
            target = targets[row["path"]]
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, count = hashlib.sha256(), 0
            with archive.open(entry, "r") as source, target.open("xb") as dest:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    dest.write(chunk); digest.update(chunk); count += len(chunk)
            require(count == row["bytes"] and digest.hexdigest() == row["sha256"] and sha(target) == row["sha256"],
                    "Restored file identity mismatch: " + row["path"])
            extracted.append({"path": row["path"], "bytes": count, "sha256": row["sha256"]})
    manifest = load(OUTPUT / "manifest.json")
    videos = manifest["videos"]
    require(len(videos) == 15 and tuple(v["video_id"] for v in videos) == PUBLIC_IDS, "Not the frozen official public15")
    require(sum(v["n_frames"] for v in videos) == 2109, "Public15 declared frame count changed")
    require({v["path"] for v in videos} == {r["path"] for r in rows if r["path"].endswith(".mp4")}, "Manifest media differs from allowlist")
    if av_root is not None:
        require(av_root.is_dir(), "Existing PyAV dependency directory is absent")
        sys.path.insert(0, str(av_root))
    try:
        import av
    except ImportError as error:
        raise RuntimeError("Existing CPU decode dependency unavailable; no installation attempted") from error
    clips, decode_summary = [], []
    decode_started = time.perf_counter()
    for number, video in enumerate(videos, 1):
        path = checked_relative(video["path"])
        media_sha = by_path[video["path"]]["sha256"]
        require(sha(path) == media_sha, "Media changed before decoding")
        times, ticks, time_bases = [], [], []
        with av.open(str(path)) as container:
            require(len(container.streams.video) == 1, "Expected one video stream")
            stream = container.streams.video[0]
            stream.thread_count = 2
            average_rate = str(stream.average_rate) if stream.average_rate is not None else None
            stream_time_base = str(stream.time_base) if stream.time_base is not None else None
            codec_name = stream.codec_context.name
            for frame_id, frame in enumerate(container.decode(stream)):
                require(frame_id < video["n_frames"], "Decoded extra frame: " + video["video_id"])
                require((frame.width, frame.height) == (video["width"], video["height"]), "Decoded dimensions differ from public manifest")
                require(frame.pts is not None and frame.time_base is not None, "Missing native frame PTS")
                seconds = float(frame.pts * frame.time_base)
                require(math.isfinite(seconds) and (not times or seconds > times[-1]), "Native PTS must be finite and strictly increasing")
                times.append(seconds); ticks.append(int(frame.pts)); time_bases.append(str(frame.time_base))
        require(len(times) == video["n_frames"], "Decoded public frame count mismatch")
        require(sha(path) == media_sha, "Media changed during decoding")
        deltas = [b - a for a, b in zip(times, times[1:])]
        clip = {"clip_id": video["video_id"], "video_id": video["video_id"], "path": video["path"],
                "angle": video["angle"], "media_sha256": media_sha, "media_bytes": path.stat().st_size,
                "width": video["width"], "height": video["height"], "frame_count": len(times),
                "manifest_fps_informational_only": video["fps"], "native_average_rate": average_rate,
                "stream_time_base": stream_time_base, "codec": codec_name,
                "pts_seconds": times, "pts_ticks": ticks, "time_base_per_frame": time_bases}
        clips.append(clip)
        decode_summary.append({"video_id": video["video_id"], "angle": video["angle"], "frames": len(times),
                               "width": video["width"], "height": video["height"],
                               "first_pts_seconds": times[0], "last_pts_seconds": times[-1],
                               "minimum_pts_step_seconds": min(deltas), "maximum_pts_step_seconds": max(deltas),
                               "native_average_rate": average_rate, "media_sha256": media_sha})
        print(json.dumps({"decoded_videos": number, "total_videos": 15, "video_id": video["video_id"],
                          "native_frames": len(times)}, ensure_ascii=False), flush=True)
    decode_seconds = time.perf_counter() - decode_started
    require(sum(c["frame_count"] for c in clips) == 2109, "Final native frame total mismatch")
    for row in rows:
        require(sha(targets[row["path"]]) == row["sha256"], "Restored input changed before sealing")
    require(sha(ARCHIVE) == ARCHIVE_SHA and sha(ALLOWLIST) == ALLOWLIST_SHA, "Preparation source changed")
    require(sha(Path(__file__)) == script_sha, "Preparation code changed during execution")
    index = {"schema": "official_public15_native_index.v1", "dataset": "official_pingpang_public15",
             "role": "Previously exposed official public development reference, not independent test",
             "not_native15_development_subset": True, "video_count": 15, "frame_count": 2109,
             "media_root_relative_to_experiment": "cache/public15", "manifest_sha256": MANIFEST_SHA,
             "gt_sha256_identity_only": GT_SHA,
             "frame_policy": "Zero-based sequential original decode order; native PTS retained directly with no subtraction, reindexing, FPS synthesis, interpolation or resampling",
             "clips": clips}
    save(INDEX, index)
    require(load(INDEX) == index, "Native index JSON round-trip mismatch")
    receipt = {"schema": "official-public15-input-preparation-v001", "status": "completed_local_cpu_decode",
               "executor": "/root/coverage19_b", "started_utc": started_utc,
               "finished_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": script_sha,
               "archive": {"path": ARCHIVE.relative_to(ROOT).as_posix(), "sha256": ARCHIVE_SHA, "bytes": ARCHIVE.stat().st_size},
               "allowlist": {"path": ALLOWLIST.relative_to(ROOT).as_posix(), "sha256": ALLOWLIST_SHA, "file_count": 17},
               "input_root": OUTPUT.relative_to(ROOT).as_posix(), "restored_files": extracted,
               "manifest_sha256": MANIFEST_SHA, "gt_sha256_identity_only": GT_SHA,
               "native_index": {"path": INDEX.relative_to(ROOT).as_posix(), "sha256": sha(INDEX)},
               "counts": {"videos": 15, "native_frames_decoded": 2109, "restored_files": 17,
                          "media_bytes": sum(c["media_bytes"] for c in clips)},
               "dataset_identity": "Official v000xxx public15; distinct from native15, which is a 15-video subset of the development121 pool",
               "decoder": {"python": sys.version, "pyav_version": av.__version__, "pyav_module_path": av.__file__,
                           "ffmpeg_library_versions": {key: list(value) for key, value in av.library_versions.items()},
                           "requested_video_threads": 2},
               "decode_validation": {"all15_frame_counts_and_dimensions_exact": True,
                                     "all_pts_finite_strictly_increasing": True,
                                     "all_media_hashes_before_and_after_exact": True, "per_video": decode_summary},
               "timing": {"wall_seconds": time.perf_counter() - started, "cpu_decode_seconds": decode_seconds,
                          "scope": "Local archive restoration, SHA checks and CPU native decode only; no inference FPS"},
               "operations": {"gt_events_parsed": False, "gt_bytes_copied_and_hashed": True,
                              "model_calls": 0, "training": 0, "scoring": 0, "parameter_changes": 0,
                              "ssh": 0, "gpu": 0, "packages_installed": 0, "original_participant_modified": False},
               "remaining_work": ["Freeze an independent official-public15 two-arm protocol and launcher for the pure official solution and current p1_pts_parallel using the same input and declared TRT cache state.",
                                  "Verify the restored public15/PTS and runtime identities on the actual target before a separately authorized future GPU run.",
                                  "Preserve complete predictions/status/timing and evaluate with the declared public local scorer; native PTS millisecond diagnostics require a separately specified report."]}
    save(RECEIPT, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--av-root", type=Path, default=DEFAULT_AV_ROOT)
    args = parser.parse_args()
    require(not any(p.exists() for p in (OUTPUT, INDEX, RECEIPT, RUN)), "Never overwrite a prior input preparation")
    RUN.mkdir(parents=True, exist_ok=False)
    save(RUN / "run_status.json", {"completed": False, "state": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    save(RUN / "command.json", {"argv": sys.argv, "cwd": str(Path.cwd()), "executable": sys.executable})
    with (RUN / "console.log").open("x", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            receipt = prepare(args.av_root.resolve())
            status = {"completed": True, "state": "completed", "exit_code": 0,
                      "receipt_sha256": sha(RECEIPT), "native_index_sha256": receipt["native_index"]["sha256"],
                      "counts": receipt["counts"]}
        except BaseException as error:
            traceback.print_exc()
            status = {"completed": False, "state": "failed", "exit_code": 1,
                      "error_type": type(error).__name__, "error": str(error), "partial_inputs_preserved": True}
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save(RUN / "run_status.json", status, replace=True)
        (RUN / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False))
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())

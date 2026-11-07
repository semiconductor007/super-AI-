"""Build development-121 RGB images with unchanged historical four-frame sampling.

The four-frame training pool and three fixed anchors remain separate roles.
This extracts images only; it does not assign folds, train, infer, or score.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import zipfile

import cv2
import numpy as np
from PIL import Image

from extract_table_evidence import ROOT, EXP, WHITELIST, ARCHIVE, OLD_TABLE_CODE
from extract_table_evidence import file_ref, load, relative, require, save, sha


EVIDENCE_RUN = EXP / "runs/table_evidence_v001"
DEFAULT_RUN = EXP / "runs/table_images_v001"
DEFAULT_SUMMARY = EXP / "analysis/table_images_v001.json"


def image_row(video, frame, family, image):
    scale = np.asarray([320 / video["width"], 320 / video["height"],
                        320 / video["width"], 320 / video["height"]], dtype=float)
    boxes_320 = (np.asarray(frame["valid_boxes"], dtype=float).reshape(-1, 4) * scale).clip(0, 320).tolist()
    return dict(video_id=video["video_id"], source_group=video["video_id"].split("_")[0],
                camera_family=family, frame_id=frame["frame_id"], native_frame=frame["frame_id"],
                pts_seconds=frame["pts_seconds"], width=video["width"], height=video["height"],
                boxes_original=frame["valid_boxes"], boxes_320=boxes_320,
                image_width=320, image_height=320, annotation_status=frame["status"],
                image=image)


def extract_video(video, family, source, out):
    vid = video["video_id"]
    # Exact historical rule, including np.round's ties-to-even behavior.
    valid = [f for f in video["frame_boxes"] if f["valid_boxes"]]
    chosen = [valid[i] for i in sorted(set(np.linspace(0, len(valid) - 1, 4).round().astype(int)))] if valid else []
    selected = {f["frame_id"]: f for f in chosen}
    selected.update({f["frame_id"]: f for f in video["samples"]})
    image_dir = out / "images" / vid
    image_dir.mkdir(parents=True, exist_ok=False)
    temp = out / "temporary_media" / (vid + ".mp4")
    require(temp.resolve().is_relative_to((out / "temporary_media").resolve()), "Unsafe temporary media path")
    require(not temp.exists(), "Refuse existing temporary media")
    native_sha = source["native_media_sha256"]
    archive_hash = hashlib.sha256()
    with zipfile.ZipFile(ARCHIVE) as z, z.open(source["video_member"]) as incoming, temp.open("xb") as target:
        for data in iter(lambda: incoming.read(1024 * 1024), b""):
            target.write(data)
            archive_hash.update(data)
    require(archive_hash.hexdigest() == native_sha, f"Archive/native media SHA mismatch: {vid}")
    cap = cv2.VideoCapture(str(temp), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    require(cap.isOpened(), f"Could not open original video: {vid}")
    assets = {}
    decoded = 0
    try:
        require(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == video["frame_count"], f"Decoded media frame count mismatch: {vid}")
        require((round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                == (video["width"], video["height"]), f"Decoded media dimensions mismatch: {vid}")
        for frame in range(max(selected) + 1):
            ok, bgr = cap.read()
            require(ok, f"Sequential decode failure: {vid}/{frame}")
            decoded += 1
            if frame not in selected:
                continue
            require(bgr.shape == (video["height"], video["width"], 3), f"Unexpected frame dimensions: {vid}/{frame}")
            resized_bgr = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            dst = image_dir / f"{frame:05d}.png"
            Image.fromarray(rgb).save(dst, format="PNG", compress_level=1)
            # Verify actual stored pixels, not just encoder success.
            with Image.open(dst) as saved:
                require(saved.mode == "RGB" and saved.size == (320, 320), "PNG shape/mode mismatch")
                require(np.array_equal(np.asarray(saved), rgb), "PNG pixel round trip mismatch")
            assets[frame] = dict(**file_ref(dst), rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                                 format="PNG", mode="RGB", width=320, height=320)
    finally:
        cap.release()
    require(set(assets) == set(selected), f"Missing images: {vid}")
    # Delete only this run's exact temporary file, after successful decode and checks.
    temp.unlink()
    training = [dict(**image_row(video, f, family, assets[f["frame_id"]]),
                     role="historical_uniform4_training_pool") for f in chosen]
    anchors = [dict(**image_row(video, f, family, assets[f["frame_id"]]),
                    role="fixed_anchor_prediction_evaluation", target_relative_seconds=f["target_relative_seconds"])
               for f in video["samples"]]
    manifest = dict(video_id=vid, source_group=vid.split("_")[0], camera_family=family,
                    source_video_member=source["video_member"], verified_media_sha256=archive_hash.hexdigest(),
                    native_frame_count=video["frame_count"], decoded_frames=decoded,
                    source_annotation_member=source["annotation_member"], source_annotation_sha256=source["annotation_sha256"],
                    original_width=video["width"], original_height=video["height"],
                    valid_table_frame_count=len(valid), training_frame_ids=[r["frame_id"] for r in training],
                    anchor_frame_ids=[r["frame_id"] for r in anchors], unique_images=len(assets),
                    excluded_from_training=("No table annotations; excluded, not treated as background" if not valid else None),
                    temporary_media_removed=True)
    return training, anchors, manifest


def execute(out, summary, workers, log):
    start = time.perf_counter()
    source_manifest = load(EVIDENCE_RUN / "input_manifest.json")
    evidence_summary = load(EXP / "analysis/table_evidence_v001.json")
    require(sha(EVIDENCE_RUN / "table_evidence.json") == evidence_summary["outputs"]["table_evidence"]["sha256"],
            "Table evidence identity changed")
    require(sha(WHITELIST) == source_manifest["whitelist"]["sha256"], "Whitelist identity changed")
    require(sha(OLD_TABLE_CODE) == source_manifest["old_table_training_schema_reference"]["sha256"], "Old sampling code changed")
    whitelist = load(WHITELIST)
    ids = whitelist["video_ids"]
    require(whitelist["role"] == "development" and len(ids) == len(set(ids)) == 121, "Require exact development121 whitelist")
    videos = load(EVIDENCE_RUN / "table_evidence.json")["videos"]
    require(len(videos) == len(ids) and {v["video_id"] for v in videos} == set(ids), "Evidence IDs differ from whitelist")
    family_by_video = {}
    for family, meta in whitelist["families"].items():
        for vid in meta["video_ids"]:
            require(vid not in family_by_video, "Duplicate family membership")
            family_by_video[vid] = family
    require(set(family_by_video) == set(ids), "Family map does not cover whitelist exactly")
    sources = {r["video_id"]: r for r in source_manifest["members_read"]}
    require(set(sources) == set(ids), "Source manifest does not cover whitelist exactly")
    require(ARCHIVE.stat().st_size == source_manifest["archive"]["bytes"], "Source archive size changed")
    (out / "temporary_media").mkdir()
    cv2.setNumThreads(1)
    training, anchors, media = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_video, v, family_by_video[v["video_id"]], sources[v["video_id"]], out) for v in videos]
        for number, future in enumerate(as_completed(futures), 1):
            tr, an, m = future.result()
            training.extend(tr)
            anchors.extend(an)
            media.append(m)
            log(dict(completed_videos=number, video_id=m["video_id"], unique_images=m["unique_images"]), visible=number % 20 == 0 or number == len(videos))
    training.sort(key=lambda r: (r["video_id"], r["frame_id"]))
    anchors.sort(key=lambda r: (r["video_id"], r["target_relative_seconds"]))
    media.sort(key=lambda r: r["video_id"])
    require(all(r["boxes_original"] for r in training), "Historical training pool unexpectedly contains background")
    pool_keys = {(r["video_id"], r["frame_id"]) for r in training}
    anchor_keys = {(r["video_id"], r["frame_id"]) for r in anchors}
    require(len(pool_keys) == len(training), "Duplicate training sample")
    require(not list((out / "temporary_media").iterdir()), "Temporary media unexpectedly remains")
    per_family = {}
    for family in sorted(whitelist["families"]):
        family_ids = set(whitelist["families"][family]["video_ids"])
        per_family[family] = dict(videos=len(family_ids),
            training_pool_rows=sum(r["video_id"] in family_ids for r in training),
            anchor_rows=sum(r["video_id"] in family_ids for r in anchors))
    input_manifest = dict(schema="table_image_inputs.v1", whitelist=file_ref(WHITELIST),
        table_evidence=file_ref(EVIDENCE_RUN / "table_evidence.json"),
        table_source_manifest=file_ref(EVIDENCE_RUN / "input_manifest.json"),
        old_training_code=file_ref(OLD_TABLE_CODE), extractor=file_ref(Path(__file__)),
        archive=source_manifest["archive"], source_media=media,
        sampling="valid frames with positive-area table boxes; sorted(set(np.linspace(0,len(valid)-1,4).round().astype(int)))",
        no_table_policy="Exclude from training, never reinterpret missing annotations as background.",
        roles="training_rows are a candidate pool, not an assigned fold; anchor_rows are prediction/evaluation only. Shared file does not merge roles.",
        fold_requirement="Every training consumer must exclude the complete held-out camera_family, including all its source groups, videos and frames.",
        decoding="Original ZIP member, verified against native media SHA; sequential CPU FFmpeg/OpenCV decode from frame0; no seek or FPS conversion.",
        image_storage="320x320 RGB lossless PNG, pixel round-trip checked. Historical JPEG cache is intentionally replaced by PNG without JPEG compression loss.",
        image_resize="Full original frame resized by cv2.resize(...,(320,320),interpolation=cv2.INTER_LINEAR), matching historical resize; no crop or letterbox.",
        coordinate_scaling="boxes_320=(boxes_original*[320/original_width,320/original_height,320/original_width,320/original_height]).clip(0,320); predictions restore via inverse axis scales.",
        versions=dict(python=sys.version, opencv=cv2.__version__, numpy=np.__version__), workers=workers)
    save(out / "input_manifest.json", input_manifest)
    save(out / "samples.json", dict(schema="table_image_samples.v1", training_rows=training, anchor_rows=anchors), pretty=False)
    counts = dict(videos=len(videos), families=len(per_family), training_rows=len(training), anchor_rows=len(anchors),
                  unique_images=len(pool_keys | anchor_keys), shared_training_anchor_images=len(pool_keys & anchor_keys),
                  decoded_frames=sum(r["decoded_frames"] for r in media), anchor_missing_box_rows=sum(not r["boxes_original"] for r in anchors),
                  skipped_training_videos=sum(r["excluded_from_training"] is not None for r in media))
    result = dict(schema="table_image_summary.v1", completed_at=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.perf_counter() - start, counts=counts, per_family=per_family,
                  outputs={"samples": file_ref(out / "samples.json"), "input_manifest": file_ref(out / "input_manifest.json")},
                  whitelist=file_ref(WHITELIST),
                  scope=dict(model_training_runs=0, model_inference_runs=0, scoring_calls=0,
                             protected_or_public_video_members_read=0, server_access=False),
                  fold_assignment="Not performed; root experiment protocol must enforce whole-family isolation.")
    save(summary, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out, summary = args.run_dir.resolve(), args.summary.resolve()
    require(out.is_relative_to(EXP / "runs") and summary.is_relative_to(EXP / "analysis"), "Output outside experiment")
    require(not out.exists() and not summary.exists(), "Refuse overwriting existing outputs")
    require(1 <= args.workers <= 4, "Workers must be between 1 and 4")
    out.mkdir(parents=True)
    def log(value, visible=True):
        text = json.dumps(value, ensure_ascii=False)
        with (out / "console.log").open("a", encoding="utf-8") as f:
            f.write(text + "\n")
        if visible:
            print(text, flush=True)
    status = dict(schema="table_image_run_status.v1", status="running", exit_code=None,
                  started_at=datetime.now(timezone.utc).isoformat(), command=[sys.executable, *sys.argv],
                  cwd=str(Path.cwd()), task_id="table_boxes_extract")
    save(out / "run_status.json", status)
    try:
        result = execute(out, summary, args.workers, log)
        status.update(status="completed", exit_code=0, completed_at=datetime.now(timezone.utc).isoformat(), summary=file_ref(summary))
        log(dict(status="completed", counts=result["counts"], elapsed_seconds=result["elapsed_seconds"]))
    except Exception:
        status.update(status="failed", exit_code=1, completed_at=datetime.now(timezone.utc).isoformat(), traceback=traceback.format_exc())
        log(dict(status="failed", traceback=status["traceback"]))
        raise
    finally:
        save(out / "run_status.json", status)


if __name__ == "__main__":
    main()

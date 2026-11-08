"""One-pass native121 ROI extraction and frozen visual feature caching.

No crop image files are written. Full extraction requires --execute; --smoke
performs only two image forwards from one allowed video and cannot create a
complete cache receipt. Original video SHA and native PTS are checked locally.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(PACKAGE))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def identify(path):
    path = Path(path)
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def plan_asset(info, plan_path):
    # Packet may relocate the three sealed plan files together; hashes bind them.
    alternatives = [plan_path.parent / Path(info["path"]).name, EXP.parents[1] / info["path"]]
    path = next((p for p in alternatives if p.is_file()), alternatives[0])
    if sha(path) != info["sha256"]:
        raise ValueError(f"Plan asset identity differs: {path}")
    return path


def execute(args):
    if args.output.exists():
        raise FileExistsError("Feature output must be a new directory")
    if args.expected_plan_sha256 and sha(args.plan) != args.expected_plan_sha256:
        raise ValueError("Plan SHA256 differs")
    plan = read(args.plan)
    if plan["schema"] != "local_visual_feature_plan.v1":
        raise ValueError("Wrong visual plan schema")
    rows_path, slots_path = plan_asset(plan["rows"], args.plan), plan_asset(plan["slots"], args.plan)
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    count = plan["counts"]["unique_feature_frames"]
    assert count == 17028 and [r["feature_index"] for r in rows] == list(range(count))
    assert [r["row_index"] for r in rows] == list(range(count))
    assert len({(r["video_id"], r["native_frame"]) for r in rows}) == count
    assert len(plan["videos"]) == 121
    assert sha(args.weights) == plan["encoder"]["weights_sha256"]
    selected_videos = plan["videos"][:1] if args.smoke else plan["videos"]
    media = []
    for video in selected_videos:
        path = args.video_root / video["path"]
        if not path.resolve().is_relative_to(args.video_root.resolve()):
            raise ValueError("Media path escapes the fixed input root")
        if sha(path) != video["media_sha256"]:
            raise ValueError(f"Original media SHA256 differs: {video['video_id']}")
        media.append(path)
    args.output.mkdir(parents=True)
    status = dict(schema="local_visual_extraction_status.v1", state="running", started_utc=datetime.now(timezone.utc).isoformat(),
        smoke=args.smoke, model_forward_calls=0, encoded_images=0, completed_videos=0, training_runs=0,
        protected33_used=False, crop_files_written=0, expected_images=2 if args.smoke else count)
    save(args.output / "run_status.json", status)
    started = time.perf_counter()
    try:
        import av
        import torch
        import torchvision
        from local_visual_v001.encoder import FrozenVisualEncoder, preprocess_rois
        torch.set_num_threads(2)
        model = FrozenVisualEncoder(args.weights, device=args.device)
        model.train(True)  # Deliberately exercise the permanent frozen-mode guard.
        assert not model.training and not any(m.training for m in model.modules())
        assert not any(p.requires_grad for p in model.parameters())
        before_buffers = {name: value.detach().cpu().clone() for name, value in model.named_buffers()}
        features = np.zeros((count, 576), dtype=np.float32)
        valid = np.zeros(count, dtype=bool)
        queue_images, queue_rows, video_receipts = [], [], []
        costs = dict(media_verification_before_model_seconds=None, video_loop_seconds_including_encoder=0.0,
                     tensor_preprocessing_seconds=0.0, synchronized_model_seconds=0.0, to_cpu_seconds=0.0)

        def flush():
            if not queue_images:
                return
            tick = time.perf_counter()
            tensor = preprocess_rois(queue_images).to(args.device)
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize()
            costs["tensor_preprocessing_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            values = model(tensor)
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize()
            costs["synchronized_model_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            values = values.cpu().numpy().astype(np.float32, copy=False)
            costs["to_cpu_seconds"] += time.perf_counter() - tick
            assert not valid[queue_rows].any()
            features[queue_rows] = values
            valid[queue_rows] = True
            status["model_forward_calls"] += 1
            status["encoded_images"] += len(queue_rows)
            queue_images.clear(); queue_rows.clear()

        for video, path in zip(selected_videos, media):
            tick = time.perf_counter()
            wanted_rows = video["feature_row_indices"][:2] if args.smoke else video["feature_row_indices"]
            wanted = {rows[i]["native_frame"]: rows[i] for i in wanted_rows}
            seen = set()
            frame_count = 0
            conversion_count = 0
            pixel_seals = []
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                for frame_id, frame in enumerate(container.decode(stream)):
                    frame_count += 1
                    if frame_id >= video["frame_count"] or frame.pts is None or frame.time_base is None or frame.is_corrupt:
                        raise ValueError("Unexpected native decoded frame/clock")
                    pts = float(frame.pts * frame.time_base)
                    if (abs(pts - video["pts_seconds"][frame_id]) > 1e-9 or
                            (frame.width, frame.height) != (video["width"], video["height"])):
                        raise ValueError("Native PTS or dimensions differ from the sealed plan")
                    if frame_id in wanted:
                        row = wanted[frame_id]
                        rgb = frame.to_ndarray(format="rgb24")
                        conversion_count += 1
                        left, top, right, bottom = row["roi_xyxy"]
                        crop = rgb[top:bottom, left:right].copy()
                        if crop.shape != (bottom - top, right - left, 3):
                            raise ValueError("ROI is outside the original image")
                        queue_images.append(crop); queue_rows.append(row["feature_index"])
                        seen.add(row["feature_index"])
                        if args.smoke:
                            pixel_seals.append(dict(feature_index=row["feature_index"], frame_id=frame_id,
                                pts=pts, crop_shape=list(crop.shape), crop_rgb_sha256=hashlib.sha256(crop.tobytes()).hexdigest()))
                        if len(queue_rows) >= args.batch_size:
                            flush()
            if frame_count != video["frame_count"] or seen != set(wanted_rows):
                raise ValueError("Incomplete native video or selected frame extraction")
            costs["video_loop_seconds_including_encoder"] += time.perf_counter() - tick
            video_receipts.append(dict(video_id=video["video_id"], media_sha256=video["media_sha256"],
                decoded_frames=frame_count, rgb_conversions=conversion_count, unique_encoded_frames=len(seen),
                native_pts_checked=True, smoke_crop_pixel_seals=pixel_seals))
            status["completed_videos"] += 1
            save(args.output / "run_status.json", status)
        flush()
        assert status["encoded_images"] == (2 if args.smoke else count)
        assert all(torch.equal(before_buffers[name], value.detach().cpu()) for name, value in model.named_buffers())
        assert np.isfinite(features[valid]).all() and np.any(features[valid] != 0)
        common = dict(schema="local_visual_feature_cache.v1", complete=not args.smoke,
            plan=identify(args.plan), rows=identify(rows_path), slots=identify(slots_path), weights=identify(args.weights),
            encoder=plan["encoder"], counts=dict(total_feature_rows=count, valid_feature_rows=int(valid.sum()),
                model_forward_calls=status["model_forward_calls"], videos=len(video_receipts)),
            model=dict(trainable_parameters=0, frozen_parameters=sum(p.numel() for p in model.parameters()),
                all_modules_eval=True, batchnorm_buffers_unchanged=True),
            environment=dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=np.__version__, av=av.__version__, device=args.device), videos=video_receipts,
            timing=dict(**costs, total_seconds=time.perf_counter() - started),
            cost_scope="Standalone original-video CPU extraction and frozen encoder, not full competition inference FPS",
            actual_source_sha256={str(p.relative_to(EXP)): sha(p) for p in [Path(__file__)] + sorted((PACKAGE / "local_visual_v001").glob("*.py"))},
            preprocessing_difference=plan["encoder"]["difference_from_official_transform"],
            row_order="Fixed dense row_index = feature_index; frame_id and pts are native", training_runs=0,
            crop_files_written=0, protected33_used=False)
        if args.smoke:
            common["feature_checks"] = dict(shape=list(features[valid].shape), dtype=str(features.dtype),
                maximum_abs=float(np.abs(features[valid]).max()), features_sha256=hashlib.sha256(features[valid].tobytes()).hexdigest())
            save(args.output / "smoke_receipt.json", common)
        else:
            if not valid.all():
                raise ValueError("Full extraction requires every fixed candidate image")
            feature_path = args.output / "features.npz"
            np.savez_compressed(feature_path, features=features, valid=valid,
                video_index=np.asarray([r["video_index"] for r in rows], dtype=np.int32),
                frame_id=np.asarray([r["native_frame"] for r in rows], dtype=np.int64),
                pts=np.asarray([r["native_pts_seconds"] for r in rows], dtype=np.float64))
            common["features"] = identify(feature_path)
            save(args.output / "feature_manifest.json", common)
        status.update(state="complete", finished_utc=datetime.now(timezone.utc).isoformat(), exit_code=0,
            wall_seconds=time.perf_counter() - started)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text("0\n", encoding="utf-8")
        return status
    except Exception:
        status.update(state="failed", finished_utc=datetime.now(timezone.utc).isoformat(), exit_code=1,
            traceback=traceback.format_exc(), wall_seconds=time.perf_counter() - started)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text("1\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    print(json.dumps(execute(args), ensure_ascii=False, indent=2))

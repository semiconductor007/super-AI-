"""Capture official ch1 heatmaps for P1 diagnostics.

This is an auxiliary script. It does not import or alter Solution, does not
write predictions.jsonl, and uses a separate output directory/cache. It must
be run only after the official server checks pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from shape_diagnostics import analyze_heatmap


def _load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_hash(path: Path, expected: str) -> dict:
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: {path}; expected {expected}, got {actual}")
    return {"path": str(path.resolve()), "sha256": actual}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _gt_nearby(gt_rows: list[dict], video_id: str, frame_id: int) -> tuple[bool, bool]:
    valid = any(r["video_id"] == video_id and r["valid"] and abs(int(r["frame_id"]) - frame_id) <= 1 for r in gt_rows)
    ignored = any(r["video_id"] == video_id and not r["valid"] and abs(int(r["frame_id"]) - frame_id) <= 1 for r in gt_rows)
    return valid, ignored


def capture_video(video: dict, input_root: Path, output_root: Path, detector, gt_rows: list[dict], raw_every: int,
                  decode_fn, meta_factory, decoder: str = "gpu") -> dict:
    """Inject decoder/type only for CPU harness checks; production uses official core."""
    video_id = video["video_id"]
    video_dir = output_root / video_id
    video_dir.mkdir(exist_ok=False)
    records = video_dir / "diagnostics.jsonl"
    raw_dir = video_dir / "heatmaps"
    if raw_every:
        raw_dir.mkdir()
    detector.reset()
    rows = 0
    max_components = 0
    detections_missing = 0
    raw_saved = 0
    started = time.monotonic()

    # The wrapper captures the exact heat passed to BallDetector.decode.
    original_infer = detector._infer
    pending = {"heat": None, "calls": 0}

    def capture_infer(inp: np.ndarray) -> np.ndarray:
        if inp.shape != (1, 9, 288, 512):
            raise RuntimeError(f"unexpected detector input shape: {inp.shape}")
        result = original_infer(inp)
        heat = np.asarray(result[0, 1])
        if heat.shape != (288, 512) or heat.dtype != np.float32:
            raise RuntimeError(f"unexpected ch1 shape/dtype: {heat.shape}/{heat.dtype}")
        pending["heat"] = heat.copy()
        pending["calls"] += 1
        return result

    detector._infer = capture_infer
    frames = None
    try:
        frames = decode_fn(meta_factory(video), input_root, decoder)
        with records.open("x", encoding="utf-8") as stream:
            for frame_id, rgb in frames:
                if frame_id != rows or rows >= int(video["n_frames"]):
                    raise RuntimeError(f"frame sequence/count mismatch at {video_id}:{frame_id}; expected {rows}")
                if rgb.shape != (int(video["height"]), int(video["width"]), 3) or rgb.dtype != np.uint8:
                    raise RuntimeError(f"invalid decoded RGB frame at {video_id}:{frame_id}")
                pending["heat"] = None
                pending["calls"] = 0
                detection = detector.detect(rgb, int(video["width"]), int(video["height"]))
                heat = pending["heat"]
                if heat is None or pending["calls"] != 1:
                    raise RuntimeError(f"expected one ch1 inference at {video_id}:{frame_id}")
                stats = analyze_heatmap(heat, threshold=0.7, orig_width=video["width"], orig_height=video["height"])
                # Recombine ALL thresholded pixels, exactly as the official
                # decoder; selecting a component would be a separate change.
                ys, xs = np.nonzero(heat > 0.7)
                decoded = None
                if len(xs):
                    weights = heat[ys, xs].astype(np.float64)
                    decoded = dict(x=float((xs*weights).sum()/weights.sum())*video['width']/512,
                                   y=float((ys*weights).sum()/weights.sum())*video['height']/288,
                                   conf=float(heat[ys,xs].max()))
                if decoded != detection:
                    raise RuntimeError(f'captured heat differs from official decode at {video_id}:{frame_id}')
                target_frame_id = max(0, frame_id - 1)
                # At input frame 0, ch1 belongs to a prefilled blank, not video frame 0.
                valid_nearby, ignored_nearby = (_gt_nearby(gt_rows, video_id, target_frame_id)
                                              if frame_id > 0 else (False, False))
                row = {
                    "video_id": video_id,
                    "angle": video["angle"],
                    "input_frame_id": frame_id,
                    "heat_target_frame_id": target_frame_id,
                    "center_frame_is_padding": frame_id == 0,
                    "gt_valid_nearby_pm1": valid_nearby,
                    "gt_ignored_nearby_pm1": ignored_nearby,
                    "detector_conf": detection["conf"] if detection else None,
                    "official_detection": detection,
                    "all_pixel_center_redecoded_equal": True,
                    "official_center_rule": "weighted center of ALL pixels > 0.7; no component selection",
                    "component_count": stats["component_count"],
                    "components": stats["components"],
                    "selected_by_peak": stats["selected_by_peak"],
                    "selected_by_score_sum": stats["selected_by_score_sum"],
                    "selection_is_diagnostic_only": True,
                }
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                if raw_every and frame_id % raw_every == 0:
                    with (raw_dir / f"input_{frame_id:06d}.npy").open("xb") as raw:
                        np.save(raw, heat, allow_pickle=False)
                    raw_saved += 1
                rows += 1
                detections_missing += detection is None
                max_components = max(max_components, stats["component_count"])
        if rows != int(video["n_frames"]):
            raise RuntimeError(f"{video_id}: decoded {rows} != manifest {video['n_frames']}")
    finally:
        detector._infer = original_infer
        if frames is not None:
            frames.close()
    summary = {
        "video_id": video_id,
        "angle": video["angle"],
        "frames_read": rows,
        "manifest_frames": int(video["n_frames"]),
        "frame_count_verified": True,
        "frames_without_detection": detections_missing,
        "raw_heatmaps_saved": raw_saved,
        "raw_heatmap_dtype": "float32",
        "diagnostics_sec": time.monotonic() - started,
        "timing_is_official_fps": False,
        "max_components": max_components,
        "threshold": 0.7,
        "heat_channel": 1,
        "heat_target_frame_rule": "max(0,input_frame_id-1)",
        "padded_center_input_frame_ids": [0] if rows else [],
        "last_real_frame_heatmap_available": False,
        "tail_flush_added": False,
        "formal_predictions_written": False,
        "all_pixel_decode_verified_frames": rows,
    }
    _write_json(video_dir / "summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root',type=Path,required=True)
    ap.add_argument('--input-root',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--onnx',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seed-cache',type=Path)
    args=ap.parse_args()
    if args.output.exists():ap.error(f'refusing to reuse existing output: {args.output}')
    exp=Path(__file__).resolve().parents[1]
    protocol_path=exp/'protocol.json';protocol=_load_manifest(protocol_path)
    parent=exp.parent/protocol['parent_experiment']
    source_path=parent/'versions/v001/source_manifest.json'
    input_path=parent/'server_input_manifest.json'
    _check_hash(source_path,protocol['source_manifest_sha256'])
    _check_hash(input_path,protocol['input_lock_sha256'])
    source=_load_manifest(source_path)['sources'];inputs=_load_manifest(input_path)['files']
    args.project_root=args.project_root.resolve();args.input_root=args.input_root.resolve();args.output=args.output.resolve()
    if args.project_root in args.output.parents or args.input_root in args.output.parents:
        ap.error('output must be outside the frozen project and input')
    manifest=_load_manifest(args.manifest)
    wanted=protocol['capture_video_ids']
    videos=[v for v in manifest['videos'] if v['video_id'] in wanted]
    if len(videos)!=len(wanted) or len({v['video_id'] for v in videos})!=len(wanted):
        ap.error('fixed capture IDs not uniquely covered')
    if sum(v['n_frames'] for v in videos)!=protocol['capture_total_frames']:
        ap.error('capture frame count differs from protocol')
    required=('core/__init__.py','core/decoder.py','core/trt.py','core/types.py',
              'participant/__init__.py','participant/ball_detector.py')
    checked=[_check_hash(args.project_root/name,source['participant/pingpang/'+name]) for name in required]
    checked += [_check_hash(args.manifest,inputs['manifest.json']),_check_hash(args.onnx,protocol['ball_sha256'])]
    for v in videos:
        if Path(v['video_id']).name!=v['video_id'] or v['video_id'] in ('','.','..'):
            ap.error('unsafe video ID')
        path=(args.input_root/v['path']).resolve()
        if not path.is_relative_to(args.input_root):ap.error('input path leaves input directory')
        checked.append(_check_hash(path,inputs[v['path']]))
    sys.path.insert(0,str(args.project_root))
    from core.decoder import decode_video
    from core.types import VideoMeta
    import core.trt as trt_module
    from participant.ball_detector import BallDetector
    import core.decoder as decoder_module
    import core.types as types_module
    import participant.ball_detector as detector_module
    for module,relative in [(decoder_module,'core/decoder.py'),(trt_module,'core/trt.py'),
                            (types_module,'core/types.py'),(detector_module,'participant/ball_detector.py')]:
        if Path(module.__file__).resolve()!=args.project_root/relative:raise RuntimeError('unexpected import '+module.__name__)
    args.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(status='running',started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                 command_argv=sys.argv,parent_commit=protocol['parent_commit'],
                 protocol_sha256=_sha256(protocol_path),source_lock_sha256=_sha256(source_path),
                 input_lock_sha256=_sha256(input_path),verified_files=checked,
                 capture_sources={p.name:_sha256(p) for p in [Path(__file__),exp/'code/shape_diagnostics.py']},
                 gt_loaded=False,decoder='gpu',cpu_fallback=False,summaries=[],
                 formal_predictions_written=False,timing_is_official_fps=False)
    started=time.monotonic();_write_json(args.output/'capture_receipt.json',receipt)
    try:
        cache=args.output/'trt_cache';seed=None
        if args.seed_cache and args.seed_cache.exists():
            engines=list(args.seed_cache.rglob('*.engine'))
            if len(engines)==1 and _sha256(engines[0])==protocol['seed_engine_sha256']:
                seed=engines[0];target=cache/seed.relative_to(args.seed_cache)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(seed,target)
                _check_hash(target,protocol['seed_engine_sha256'])
        receipt['seed_engine']=str(seed) if seed else None
        model,backend=trt_module.load_or_build(args.onnx,cache,input_name='input',shape=(1,9,288,512),log=print)
        detector=BallDetector(model.infer,args.onnx)
        detector.detect(np.zeros((288,512,3),np.uint8),512,288)
        engine_path=trt_module.expected_engine_path(cache,args.onnx)
        receipt.update(backend=backend,engine_sha256=_sha256(engine_path),
                       same_engine_as_parent=_sha256(engine_path)==protocol['seed_engine_sha256'],
                       engine_build_sec=trt_module.BUILD_SECONDS_TOTAL,prepare_sec=time.monotonic()-started)
        for v in videos:
            receipt['active_video_id']=v['video_id'];_write_json(args.output/'capture_receipt.json',receipt)
            summary=capture_video(v,args.input_root,args.output,detector,[],1,decode_video,VideoMeta.from_entry,'gpu')
            receipt['summaries'].append(summary)
            print(f"{v['video_id']}: captured {summary['frames_read']} frames",flush=True)
        for item in checked:_check_hash(Path(item['path']),item['sha256'])
        receipt['raw_files']={p.relative_to(args.output).as_posix():_sha256(p) for p in args.output.glob('*/heatmaps/*.npy')}
        if len(receipt['raw_files'])!=protocol['capture_total_frames']:raise RuntimeError('raw heatmap coverage differs')
        receipt.update(status='ok',frozen_files_unchanged=True)
        receipt.pop('active_video_id',None)
    except BaseException as error:
        receipt.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                       total_diagnostics_sec=time.monotonic()-started,
                       formal_predictions_absent=not any(args.output.rglob('predictions.jsonl')))
        _write_json(args.output/'capture_receipt.json',receipt)

if __name__=='__main__':main()

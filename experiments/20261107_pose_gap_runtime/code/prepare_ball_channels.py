"""Prepare small no-GT metadata and a callable diagnostic plan; no GPU or SSH."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DATA = EXP / "data"
PREVIOUS = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
OFFICIAL = ROOT / "experiments/20261102_research_foundation/versions/v001/participant/pingpang"
SERVER_BASE = "/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    allowed_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = read(allowed_path)["video_ids"]
    videos = read(PREVIOUS / "videos.json")
    assert len(allowed) == len(videos["clips"]) == 121
    assert [c["clip_id"] for c in videos["clips"]] == allowed
    assert sum(c["frame_count"] for c in videos["clips"]) == 19778
    indexed = {v:[] for v in allowed}
    with (PREVIOUS / "observations.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            assert row["video_id"] in indexed
            if row["center_is_padding"]:
                continue
            dest = indexed[row["video_id"]]
            assert row["native_frame"] == len(dest)
            dest.append(row["detection"])
    DATA.mkdir(parents=True, exist_ok=True)
    videos_path = DATA / "ball_channels_videos.json"
    save(videos_path, videos)
    history_path = DATA / "ball_channels_historical.jsonl"
    with history_path.open("x", encoding="utf-8", newline="\n") as stream:
        for v in videos["clips"]:
            vid = v["clip_id"]
            assert len(indexed[vid]) == v["frame_count"] - 1
            line = dict(video_id=vid, detections_by_native_frame=indexed[vid],
                last_native_frame_has_no_historical_ch1=True)
            stream.write(json.dumps(line, separators=(",", ":"), ensure_ascii=False) + "\n")
    own = EXP / "versions/v001/participant/pingpang/participant/ball_channel_probe_v001"
    component = ROOT / "experiments/20261107_gap_coordinate_frontend/versions/v001/participant/pingpang/participant/ball_components_v001/decoder.py"
    sources = {
        "participant/ball_channel_probe_v001/__init__.py": own / "__init__.py",
        "participant/ball_channel_probe_v001/stream.py": own / "stream.py",
        "participant/ball_components_v001/decoder.py": component}
    for path in [*sources.values(), EXP / "code/probe_ball_channels.py", EXP / "tests/check_ball_channels.py"]:
        ast.parse(path.read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("ball_channels_checks", EXP / "tests/check_ball_channels.py")
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    result = checks.check()
    parent_plan = read(ROOT / "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/data/full_runtime_plan.json")
    onnx = OFFICIAL / "participant/weights/ball.onnx"
    assert sha(onnx) == "a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543"
    plan = dict(schema="native121_ball_channels_probe_v001", created_at=datetime.now(timezone.utc).isoformat(),
        scope="121 development originals, no labels or33 material", videos=121, frames=19778,
        decoder="PyAV CPU RGB, same to_ndarray rgb24 operation as official iter_frames_cpu, plus native PTS checks",
        input_root=SERVER_BASE + "/research_foundation/input/native121",
        engine=parent_plan["engine"],
        onnx=dict(server_path=SERVER_BASE + "/research_foundation/versions/v001/participant/pingpang/participant/weights/ball.onnx",
                  sha256=sha(onnx)),
        local_inputs=dict(videos=dict(path=videos_path.name, sha256=sha(videos_path)),
            historical_observations=dict(path=history_path.name, sha256=sha(history_path))),
        source_inputs_sha256={str(p.relative_to(ROOT)).replace("\\", "/"):sha(p)
            for p in [allowed_path, PREVIOUS / "videos.json", PREVIOUS / "observations.jsonl"]},
        official_runtime_sha256={rel:sha(OFFICIAL/rel) for rel in ["participant/ball_detector.py", "core/trt.py"]},
        probe_runtime_sha256={rel:sha(p) for rel,p in sources.items()},
        required_runtime_additions=[dict(destination=rel, workspace_source=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=sha(p)) for rel,p in sources.items()],
        runner=dict(script="code/probe_ball_channels.py", arguments=["--plan", "data/ball_channels_plan.json", "--project", "version/participant/pingpang", "--output", "runs/ball_channels_v001"],
            environment={"CUDA_VISIBLE_DEVICES":"0"}, timeout_seconds=900,
            need_existing_outer_background_launcher=True, no_internal_ssh_or_preflight=True),
        fixed_hypothesis=dict(threshold=.7, connectivity=8, per_window_channel_targets=["i-2", "i-1", "i"],
            per_native_frame="equal-weight mean of all available already-computed channel heatmaps",
            mean_precision="float64 accumulation and division", normalized_time_inputs=False,
            padding_target_frames="excluded", windows_with_padded_context="retained and explicitly marked",
            final_two_frames="2 and1 available windows, no extra model forward or synthetic frame",
            max_pending_heatmap_targets=3, raw_heatmap_files_saved=0),
        checks=result, execution_completed=False,
        boundaries=["No GT, event scoring, training, threshold sweep or main-chain changes.",
            "Existing weights/engine and native videos are external same-hash references; no videos or weights repackaged.",
            "Mean heatmap is a diagnostic arm; higher detection counts are not proof of accuracy.",
            "Cross-run ch1 differences versus existing121 observations must be reported.",
            "Official runtime resource/integrity/environment checks belong to the existing outer batch."])
    save(DATA / "ball_channels_plan.json", plan)
    report = dict(prepared=True, actual_model_forwards=0, ssh_calls=0, training_runs=0,
        plan_sha256=sha(DATA / "ball_channels_plan.json"), checks=result,
        metadata_bytes=videos_path.stat().st_size + history_path.stat().st_size,
        prepared_files=[str(p.relative_to(EXP)).replace("\\", "/") for p in
            [DATA / "ball_channels_plan.json", videos_path, history_path]],
        runtime_additions=plan["required_runtime_additions"], external_models=plan["onnx"],
        engine=plan["engine"], runner=plan["runner"],
        source_sha256={str(p.relative_to(ROOT)).replace("\\", "/"):sha(p) for p in
            [Path(__file__), EXP / "code/probe_ball_channels.py", EXP / "tests/check_ball_channels.py", *sources.values()]})
    save(EXP / "analysis/ball_channels_preparation_v001.json", report)
    print(json.dumps(dict(prepared=True, videos=121, frames=19778, checks=result,
        metadata_bytes=report["metadata_bytes"], neural_forwards=0), ensure_ascii=False))


if __name__ == "__main__":
    main()

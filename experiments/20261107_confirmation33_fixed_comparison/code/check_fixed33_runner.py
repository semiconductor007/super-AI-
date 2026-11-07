"""Small synthetic checks; no33 media/labels/predictions, SSH, CUDA or models."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import run_fixed33_batch as runner

EXP = Path(__file__).resolve().parents[1]


def rejected(action):
    try:
        action()
    except (ValueError, KeyError):
        return
    raise AssertionError("Invalid synthetic case unexpectedly accepted")


def metadata():
    clips = [dict(video_id=f"synthetic_{i:02}", path=f"videos/{i:02}.mp4",
        width=12, height=9, frame_count=3, pts_seconds=[0.013, 0.047, 0.094],
        media_sha256="0" * 64) for i in range(33)]
    data = dict(schema="confirmation33_data.v1", input_directory="input/native33",
        expected_video_count=33, expected_frame_count=99,
        video_ids=[c["video_id"] for c in clips], clips=clips)
    manifest = dict(videos=[dict(video_id=c["video_id"],path=c["path"],
        width=12,height=9,n_frames=3,fps=30,angle="unknown") for c in clips])
    return data, manifest


def output_fixture(folder, data, prediction=None):
    folder.mkdir(parents=True, exist_ok=True)
    lines = [] if prediction is None else [prediction]
    rows = [dict(video_id=c["video_id"], status="ok", frames=c["frame_count"],
        predictions=sum(p["video_id"] == c["video_id"] for p in lines)) for c in data["clips"]]
    status = dict(status="ok",videos=rows,
        totals=dict(videos=33,ok=33,failed=0,skipped=0,cpu_fallback=0,frames=99,predictions=len(lines)),
        solution_info=dict(backend="tensorrt_cached"),
        timing=dict(engine_build_sec=0,prepare_sec=.5,infer_sec=2.,total_sec=2.5),
        performance=dict(total_frames=99,infer_fps=49.5),
        validation=dict(n_errors=0,n_lines=len(lines)))
    runner.save(folder / "run_status.json", status)
    (folder / "predictions.jsonl").write_text("".join(json.dumps(p)+"\n" for p in lines),encoding="utf-8")
    return status


def main():
    checks=[]
    candidates=runner.read(EXP / "candidates_v001.json")
    assert runner.sha(EXP / "candidates_v001.json") == runner.CANDIDATES_SHA
    helper=runner.load_helper()
    assert callable(helper.command)
    data,manifest=metadata()
    runner.validate_data_metadata(data,manifest)
    for mutation in ("reorder", "frame_count", "pts"):
        wrong=deepcopy(data)
        if mutation == "reorder": wrong["video_ids"]=list(reversed(wrong["video_ids"]))
        elif mutation == "frame_count": wrong["expected_frame_count"] += 1
        else: wrong["clips"][0]["pts_seconds"]=[0.013,.013,.094]
        rejected(lambda: runner.validate_data_metadata(wrong,manifest))
    checks.append("native_VFR_metadata_accepts_actual_times_rejects_order_count_duplicatePTS")

    inherited=dict(SOLUTION="bad",DECODER="gpu",PYTHONPATH="bad",CUDA_VISIBLE_DEVICES="3",
        PINGPANG_BACKEND="onnxruntime",PINGPANG_BALL_ONNX="bad",STREAM3D_WORKERS="999",KEEP="yes")
    for arm in candidates["arms"]:
        env=runner.environment_for(arm,inherited)
        assert all(env[k] == v for k,v in arm["environment_set"].items())
        assert not {"SOLUTION","DECODER","PYTHONPATH","PINGPANG_BALL_ONNX"} & env.keys()
        assert env["KEEP"] == "yes"
        if arm["name"] != "STREAM3D_TABLE_FAST": assert "STREAM3D_WORKERS" not in env
        cmd=runner.arm_command(Path("bundle"),Path("out"),arm,1800)
        assert cmd[cmd.index("--solution")+1] == arm["entrypoint"]
        assert cmd[cmd.index("--decoder")+1] == "cpu"
        assert ("-c" in cmd) == bool(arm["prelude"])
        if arm["prelude"]: assert cmd[cmd.index("-c")+1].startswith(arm["prelude"]+";")
    checks.append("seven_frozen_entries_env_clear_then_set_and_exact_table_thread_prelude")

    with tempfile.TemporaryDirectory(prefix="fixed33_runner_check_") as tmp:
        base=Path(tmp)
        folder=base/"valid"
        status=output_fixture(folder,data)
        assert runner.validate_arm_output(folder,data)["predictions"] == 0
        pred=dict(video_id=data["video_ids"][0],frame_id=2,x=11.5,y=8.)
        output_fixture(folder,data,pred)
        assert runner.validate_arm_output(folder,data)["predictions"] == 1
        for key,value in (("frame_id",3),("frame_id",True),("x",12),("x",float("nan")),("video_id","outside")):
            wrong=dict(pred); wrong[key]=value
            output_fixture(folder,data,wrong)
            rejected(lambda:runner.validate_arm_output(folder,data))
        for mutation in ("missing_video","actual_frames","backend","line_count","failed_video"):
            status=output_fixture(folder,data,pred)
            if mutation == "missing_video": status["videos"].pop()
            elif mutation == "actual_frames": status["videos"][2]["frames"]=4
            elif mutation == "backend": status["solution_info"]["backend"]="tensorrt_built"
            elif mutation == "line_count": status["validation"]["n_lines"]=2
            else: status["videos"][1]["status"]="failed"
            runner.save(folder/"run_status.json",status)
            rejected(lambda:runner.validate_arm_output(folder,data))
        checks.append("complete_zero_event_videos_valid_prediction_schema_actual_frame_and_status_checks")

        packet=base/"packet";packet.mkdir()
        rejected(lambda:runner.contained(packet,"../outside"))
        (packet/"candidates_v001.json").write_text("{}",encoding="utf-8")
        rejected(lambda:runner.load_contract(packet))
        checks.append("changed_candidate_hash_and_packet_path_escape_rejected")

        hashes=base/"hashes"
        original=hashes/"versions/SYNTHETIC/participant/pingpang/run.py"
        original.parent.mkdir(parents=True);original.write_bytes(b"original")
        small_contract=dict(arms=[dict(name="SYNTHETIC",files=[dict(
            path="pingpang/run.py",bytes=8,sha256=runner.sha(original))])])
        small_data=deepcopy(data)
        inputs=hashes/"input/native33";inputs.mkdir(parents=True)
        (inputs/"manifest.json").write_text("{}",encoding="utf-8")
        for clip in small_data["clips"]:
            media=inputs/clip["path"];media.parent.mkdir(exist_ok=True)
            media.write_bytes(b"synthetic media")
            clip["media_sha256"]=runner.sha(media)
        runner.verify_bundle(hashes,small_contract,small_data)
        (original.parent/"unpacked_dependency.py").write_bytes(b"generated")
        rejected(lambda:runner.verify_bundle(hashes,small_contract,small_data))
        runner.verify_bundle(hashes,small_contract,small_data,reject_additional_files=False)
        original.write_bytes(b"modified")
        rejected(lambda:runner.verify_bundle(hashes,small_contract,small_data,reject_additional_files=False))
        original.write_bytes(b"original")
        (inputs/small_data["clips"][0]["path"]).write_bytes(b"changed media")
        rejected(lambda:runner.verify_bundle(hashes,small_contract,small_data,reject_additional_files=False))
        checks.append("postcheck_all_original_hashes_media_preserved_but_legacy_unpacked_files_allowed")

        # A mocked child process exercises the real batch loop and stop behavior.
        # Every frame/output is synthetic; no subprocess or GPU call is made.
        frozen=deepcopy(candidates)
        engine=base/"engine";engine.write_bytes(b"synthetic engine")
        frozen["engine"]=dict(server_path=str(engine),relative_cache_path="fake/ball.engine",sha256=runner.sha(engine))
        synthetic=deepcopy(data);synthetic["manifest_sha256"]="0"*64
        runner.save(packet/"data_manifest.json",synthetic)
        for arm in frozen["arms"]:
            runtime=packet/"versions"/arm["name"]/"participant"
            for task in ("pingpang","basketball"):
                check=runtime/task/"scripts/check_env.py"
                check.parent.mkdir(parents=True,exist_ok=True);check.write_text("# synthetic",encoding="utf-8")
        started=[]
        def fake_command(cmd,log,timeout,env,**kwargs):
            log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);log.write_text("",encoding="utf-8")
            rc=0
            if "--solution" in cmd:
                entry=cmd[cmd.index("--solution")+1];started.append(entry)
                if len(started)==1: output_fixture(Path(cmd[cmd.index("--output")+1]),synthetic)
                else: rc=9
            return dict(exit_code=rc,stop_reason=None,pid=999,process_wall_seconds=.01,resource_observed_peaks={})
        fake_helper=SimpleNamespace(command=fake_command)
        with patch.object(runner,"load_helper",return_value=fake_helper), \
             patch.object(runner,"load_contract",return_value=(frozen,synthetic)), \
             patch.object(runner,"verify_bundle",return_value={"synthetic":True}), \
             patch.object(runner.sys,"platform","linux"), patch.object(runner.signal,"signal"):
            planned=base/"plan_only"
            assert runner.main(["--bundle-root",str(packet),"--output",str(planned)]) == 0
            p=runner.read(planned/"batch_receipt.json")
            assert p["plan_validated"] and p["model_runs_started"]==0 and not started
            executed=base/"execute_fake"
            assert runner.main(["--bundle-root",str(packet),"--output",str(executed),"--execute"]) == 1
            receipt=runner.read(executed/"batch_receipt.json")
            assert started == [a["entrypoint"] for a in frozen["arms"][:2]]
            assert receipt["model_runs_started"]==2 and not receipt["completed"]
            assert receipt["arms"][0]["validation"]["complete"] and receipt["arms"][1]["exit_code"]==9
            assert (executed/"OFFICIAL/predictions.jsonl").is_file()
            assert not (executed/"DENSE_UNION").exists()
        checks.append("plan_only_no_process_and_second_arm_failure_retains_first_stops_without_retry")

    target=EXP/"analysis/runner_checks_v001.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    report=dict(schema="fixed33_runner_checks.v1",passed=True,checks=checks,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={"run_fixed33_batch.py":runner.sha(Path(runner.__file__)),
                       "check_fixed33_runner.py":runner.sha(Path(__file__))},
        candidates_sha256=runner.CANDIDATES_SHA,helper_sha256=runner.HELPER_SHA,
        synthetic_only=True,protected33_media_labels_predictions_read=False,
        actual_model_calls=0,actual_subprocess_calls=0,ssh=False)
    runner.save(target,report)
    print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(target)),ensure_ascii=False))


if __name__=="__main__":
    main()

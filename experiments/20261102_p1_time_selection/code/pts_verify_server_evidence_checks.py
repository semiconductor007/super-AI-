"""Synthetic verifier fault fixtures; these are NOT a new model experiment.

Uses frozen development-only stage1 files as structural fixtures, explicitly
fabricating four-arm metadata solely to test acceptance and corruption guards.
No fixture result may be reported as an actual AUTO2 inference result.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import pts_verify_server_evidence as v


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def fixture(root):
    root.mkdir()
    source = v.FOUNDATION/"cache/server_native121_evidence_v001"
    protocol = v.load(v.HERE/"data/pts_server_protocol_v002.json")
    index = v.load(v.FOUNDATION/"cache/native121/native_index.json")["clips"]
    runtime = v.load(v.HERE/"versions/pts_v001/runtime_manifest.json")
    fakebase = "/synthetic_fixture_never_run"
    project = fakebase+"/runtime/participant/pingpang"
    code = fakebase+"/code"
    py = "/synthetic/python"
    engine_source = fakebase+"/existing/trt_cache/"+v.ENGINE_REL
    commands = {arm:[py,"-B",code+"/pts_inference_probe.py","--project",project,"--probe-output",fakebase+"/"+arm,
                     "--input",fakebase+"/native121","--output",fakebase+"/"+arm,"--solution",
                     "participant.p1_entry:Solution" if arm.startswith("A") else "participant.p1_pts_parallel:Solution",
                     "--decoder","cpu","--timeout-sec","900"] for arm in v.ORDER}
    plan = {"commands":commands,"protocol":protocol,"engine_source":engine_source,"engine_sha256":v.ENGINE_SHA,
            "cold_engine_build_permitted":False,"model_work_requires_execute":True}
    write(root/"plan.json",plan)
    batch = {"SYNTHETIC_TEST_FIXTURE_NOT_A_MODEL_RUN":True,"exit_code":0,"status":"diagnostic_abba_complete",
             "completed":True,"execute_requested":True,"model_runs":4,"training_runs":0,"labels_read":False,
             "arm_order":v.ORDER,"protocol_sha256":v.PROTOCOL_SHA,"runner_sha256":v.RUNNER_SHA,
             "official_gpu_decode_acceptance":False,"decoder":"unchanged official CPU/PyAV",
             "raw_ball_stream_identical":True,"predictions_identical":True,"arms":[],"preflight":[],
             "whole_batch_wall_seconds":1100.0}
    for arm in v.ORDER:
        folder = root/arm
        folder.mkdir()
        for name in ("predictions.jsonl","probe_raw_ball.jsonl","run_status.json"):
            shutil.copyfile(source/"S1"/name,folder/name)
        (folder/"exit_code.txt").write_text("0\n")
        (folder/"console.log").write_text(json.dumps({"command":commands[arm]})+"\n",encoding="utf-8")
        status = v.load(folder/"run_status.json")
        probe = v.load(source/"S1/probe_summary.json")
        if arm.startswith("B"):
            for receipt in probe["native_time_receipts"].values():
                receipt.update(pts_parallel_used=True,pts_parallel_threads_requested=2,
                               pts_parallel_fallback=None,pts_parallel_attempt_seconds=receipt["pts_index_seconds"])
        write(folder/"probe_summary.json",probe)
        rows = status["videos"]
        verified = {"timing":status["timing"],"performance":status["performance"],
                    "sum_decode_sec":sum(r["decode_sec"] for r in rows),"sum_solution_sec":sum(r["solution_sec"] for r in rows),
                    "sum_write_sec":sum(r["write_sec"] for r in rows),"model_backend":"tensorrt_cached","frames":19778,"predictions":799}
        batch["arms"].append({"name":arm,"status":"finished","exit_code":0,"command":commands[arm],
                              "wall_seconds":260.0,"verified":verified,"probe":probe,"predictions_sha256":v.sha(folder/"predictions.jsonl")})
    check_commands = [["nvidia-smi","-L"],["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader"]]
    runtime_parent = str(Path(project).parent).replace("\\","/")
    # PurePosixPath is required on Windows for these deliberate Linux fixtures.
    from pathlib import PurePosixPath
    runtime_parent = str(PurePosixPath(project).parent)
    for task in ("pingpang","basketball"):
        check_commands += [[py,"-B",runtime_parent+"/"+task+"/integrity.py","--verify"],
                           [py,"-B",runtime_parent+"/"+task+"/scripts/check_env.py"]]
    check_commands.append([py,"-B",code+"/pts_engine_preflight.py","--project",project,"--cache",fakebase+"/existing/trt_cache"])
    for i, command in enumerate(check_commands):
        log = f"preflight_{i:02d}.log"
        body = json.dumps({"command":command})+"\n"
        if i == 6:
            body += json.dumps({"load_successful":True,"input_shape":[1,9,288,512],"model_inference_calls":0,"engine_builds":0})+"\n"
        (root/log).write_text(body,encoding="utf-8")
        batch["preflight"].append({"command":command,"exit_code":0,"log":log})
    shutil.copyfile(source/"native_media_preflight.json",root/"native_media_preflight.json")
    cp = {"model_runs":0,"frames":19778,"videos":[]}
    for clip in index:
        cp["videos"].append({"video_id":clip["clip_id"],"all_pts_exact":True,"frame_count":clip["frame_count"],
                            "receipt":{"native_pts_count":1,"video_pts_index_count":clip["frame_count"],
                                       "sources":["actual_video_pts_pyav"],"fps_estimation_used":False,"pts_index_seconds":0.01,
                                       "pts_parallel_used":True,"pts_parallel_threads_requested":2,"pts_parallel_fallback":None,
                                       "pts_parallel_attempt_seconds":0.01}})
    write(root/"candidate_pts_preflight.json",cp)
    mean = batch["arms"][0]["verified"]["timing"]["infer_sec"]
    batch.update(infer_mean_seconds={"A":mean,"B":mean},measured_infer_reduction_fraction=0.0)
    write(root/"batch_status.json",batch)
    (root/"exit_code.txt").write_text("0\n")
    final = {"SYNTHETIC_TEST_FIXTURE_NOT_A_MODEL_RUN":True,"checked_after_batch":True,
             "batch_status_sha256":v.sha(root/"batch_status.json"),"runtime_manifest_sha256":v.RUNTIME_SHA,
             "runtime_files":57,"files":runtime["files"],"actual_runtime_paths":[r["path"] for r in runtime["files"]],
             "engines":[{"arm":arm,"path":v.ENGINE_REL,"bytes":v.ENGINE_BYTES,"sha256":v.ENGINE_SHA} for arm in v.ORDER]}
    write(root/"final_assets.json",final)
    return root


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    folder=fixture(args.output/"synthetic_fixture_not_real_run")
    checks=[]
    def batch_verify():
        return v.verify_completed_batch(folder,v.FOUNDATION/"cache/native121/native_index.json",
                    v.HERE/"versions/pts_v001/runtime_manifest.json",v.HERE/"data/pts_server_protocol_v002.json",
                    folder/"final_assets.json",v.sha(folder/"final_assets.json"))
    good=batch_verify()
    assert good["batch_accepted"] and good["infer_reduction_percent"] == 0
    checks.append("synthetic_four_arm_structure_accepted_only_as_fixture")
    def fault(label,filename,mutation,rebind=False):
        path=folder/filename
        before=path.read_bytes()
        final_before=(folder/"final_assets.json").read_bytes()
        try:
            content=v.load(path);mutation(content);write(path,content)
            if rebind:
                final=v.load(folder/"final_assets.json");final["batch_status_sha256"]=v.sha(folder/"batch_status.json");write(folder/"final_assets.json",final)
            try:batch_verify()
            except (ValueError,KeyError):checks.append(label)
            else:raise AssertionError("Corruption accepted: "+label)
        finally:
            path.write_bytes(before);(folder/"final_assets.json").write_bytes(final_before)
    fault("missing_fourth_model_run","batch_status.json",lambda d:d.__setitem__("model_runs",3),True)
    fault("wrong_arm_order","batch_status.json",lambda d:d.__setitem__("arm_order",["A1","A2","B1","B2"]),True)
    fault("wrong_preflight_command","batch_status.json",lambda d:d["preflight"][2].__setitem__("command",["true"]),True)
    fault("candidate_pts_mismatch","candidate_pts_preflight.json",lambda d:d["videos"][0].__setitem__("all_pts_exact",False))
    fault("candidate_fallback","candidate_pts_preflight.json",lambda d:d["videos"][0]["receipt"].__setitem__("pts_parallel_fallback","synthetic"))
    fault("missing_native_video","native_media_preflight.json",lambda d:d["rows"].pop())
    fault("run_frame_count_wrong","A1/run_status.json",lambda d:d["videos"][0].__setitem__("frames",1))
    fault("raw_probe_embedded_disagreement","B1/probe_summary.json",lambda d:d.__setitem__("calls",{}))
    fault("post_run_engine_changed","final_assets.json",lambda d:d["engines"][0].__setitem__("sha256","0"*64))
    fault("post_run_runtime_extra_file","final_assets.json",lambda d:d["actual_runtime_paths"].append("unexpected.py"))
    fault("inference_mean_summary_wrong","batch_status.json",lambda d:d["infer_mean_seconds"].__setitem__("A",1.0),True)
    fault("inference_gain_summary_wrong","batch_status.json",lambda d:d.__setitem__("measured_infer_reduction_fraction",.9),True)
    fault("duration_sum_real_discrepancy","batch_status.json",lambda d:d["arms"][0]["verified"].__setitem__("sum_solution_sec",d["arms"][0]["verified"]["sum_solution_sec"]+.001),True)
    before=(folder/"batch_status.json").read_bytes()
    final_before=(folder/"final_assets.json").read_bytes()
    try:
        changed=v.load(folder/"batch_status.json")
        changed["arms"][0]["verified"]["sum_solution_sec"] += 1e-13
        write(folder/"batch_status.json",changed)
        final=v.load(folder/"final_assets.json");final["batch_status_sha256"]=v.sha(folder/"batch_status.json");write(folder/"final_assets.json",final)
        assert batch_verify()["batch_accepted"]
        checks.append("cross_python_duration_sum_roundoff_accepted")
    finally:
        (folder/"batch_status.json").write_bytes(before)
        (folder/"final_assets.json").write_bytes(final_before)
    # Remove an actual detector row while making all enclosing SHA receipts agree;
    # validation must inspect the stream's frame identities/counts, not only SHA.
    raw=folder/"A1/probe_raw_ball.jsonl";raw_before=raw.read_bytes()
    batch_before=(folder/"batch_status.json").read_bytes();probe_before=(folder/"A1/probe_summary.json").read_bytes()
    final_before=(folder/"final_assets.json").read_bytes()
    try:
        raw.write_bytes(b"\n".join(raw_before.splitlines()[:-1])+b"\n")
        probe=v.load(folder/"A1/probe_summary.json");probe["raw_ball_sha256"]=v.sha(raw);write(folder/"A1/probe_summary.json",probe)
        batch=v.load(folder/"batch_status.json");batch["arms"][0]["probe"]=probe;write(folder/"batch_status.json",batch)
        final=v.load(folder/"final_assets.json");final["batch_status_sha256"]=v.sha(folder/"batch_status.json");write(folder/"final_assets.json",final)
        try:batch_verify()
        except ValueError:checks.append("raw_detector_row_missing_despite_matching_hashes")
        else:raise AssertionError("Missing raw row accepted")
    finally:
        raw.write_bytes(raw_before);(folder/"batch_status.json").write_bytes(batch_before)
        (folder/"A1/probe_summary.json").write_bytes(probe_before);(folder/"final_assets.json").write_bytes(final_before)
    # A tiny transport fixture exercises the new receipt schema independently.
    def archive_fixture(name, members):
        archive=args.output/(name+".zip")
        rows=[{"path":key,"bytes":len(content),"sha256":hashlib.sha256(content).hexdigest()} for key,content in members]
        with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
            for key,content in members:z.writestr(key,content)
            z.writestr("EVIDENCE_MANIFEST.json",json.dumps({"files":rows}))
        receipt=args.output/(name+"_receipt.json")
        write(receipt,{"sha256":v.sha(archive),"files":rows,"members":len(rows)+1})
        return archive,receipt
    archive,receipt=archive_fixture("tiny_good",[("arm/receipt.json",b'{"fixture":true}\n')])
    assert v.verify_archive(archive,receipt,args.output/"tiny_good_extracted",v.sha(archive))["all_member_crcs_and_sha256_verified"]
    checks.append("new_external_receipt_transport_verified")
    try:v.verify_archive(archive,receipt,args.output/"must_not_exist","0"*64)
    except ValueError:checks.append("out_of_band_archive_sha_rejected")
    else:raise AssertionError("Wrong out-of-band SHA accepted")
    for name,members in (("path_traversal",[("../escape",b"x")]),("case_collision",[("Case",b"x"),("case",b"y")])):
        archive,receipt=archive_fixture(name,members)
        try:v.verify_archive(archive,receipt,args.output/(name+"_must_not_extract"),v.sha(archive))
        except ValueError:checks.append(name+"_rejected_before_extraction")
        else:raise AssertionError(name)
    report={"completed":True,"exit_code":0,"checks":checks,"count":len(checks),
            "synthetic_fixture_only":True,"real_model_calls":0,"ssh_connections":0,
            "verifier_sha256":v.sha(v.__file__),"checks_sha256":v.sha(__file__),
            "actual_server_evidence_validated":False}
    v.save(args.output/"run_status.json",report)
    print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    main()

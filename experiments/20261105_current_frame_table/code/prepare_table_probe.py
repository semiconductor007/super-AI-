"""Prepare the fixed label-free ten-video table probe; never connect or infer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
PARENT=ROOT/"experiments/20261105_coverage_aware_events"
PRIOR=PARENT/"runs/packet_v001/bundle"
VERSION=EXP/"versions/v001/participant"
HELPERS=ROOT/"experiments/20261103_heads_runtime_and_3d/code"
FIXED_PLAN=ROOT/"experiments/20261103_native_dual_evidence/runs/plan_packet_v001/fresh_unpack/data/evidence_plan_v001.json"
FIXED_PLAN_SHA="a5f96b17ae6919c6efaba1fb5643ff876a69e484258a53b03625f55a9243ea08"
PRIOR_MANIFEST_SHA="af9a6a0d474d7352409c50a13901575fb38248a254571fb5c01a59b0bcb573bb"
PRIOR_PLAN_SHA="bde375e60fba9208c6d6f81baf47f0d3c2861f85628ad85be604280c565eb2b7"
SERVER_BASE="/mnt/storage/experiments/20261105_current_frame_table/server_batches/probe10_v001"
sys.path.append(str(HELPERS))
from public_heads_batch import ENGINE_REL,ENGINE_SHA,sha,exact,save
from server_table_probe import IDS,ARMS,TABLE_SHA,verify_assets


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=EXP/"runs/packet_v003")
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous packet")
    protocol=read(EXP/"protocol_v001.json")
    if protocol["fixed_videos"]!=IDS or protocol["arms_in_order"]!=list(ARMS) or protocol["public_table_sha256"]!=TABLE_SHA:
        raise ValueError("Fixed scope differs")
    exact(FIXED_PLAN,FIXED_PLAN_SHA)
    fixed=read(FIXED_PLAN)
    exact(PRIOR/"PAYLOAD_MANIFEST.json",PRIOR_MANIFEST_SHA)
    exact(PRIOR/"data/full_runtime_plan.json",PRIOR_PLAN_SHA)
    inventory,previous=read(PRIOR/"PAYLOAD_MANIFEST.json"),read(PRIOR/"data/full_runtime_plan.json")
    files={}
    # Retain the measured control's exact source/framework snapshot.
    prior_rows=inventory["files"]+inventory["external_assets"]
    prior_by_name={r["path"]:r for r in prior_rows}
    for row in prior_rows:
        name=row["path"]
        if not name.startswith("version/participant/") or "/weights/" in name:
            continue
        source=PRIOR/name
        exact(source,row["sha256"])
        files[name]=source
    for source in sorted(VERSION.rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix==".pyc" or "weights" in source.parts:
            continue
        name="version/participant/"+source.relative_to(VERSION).as_posix()
        if name in files and sha(source)!=sha(files[name]):
            raise ValueError("Frozen control source changed: "+name)
        files[name]=source
    if "version/participant/pingpang/participant/current_frame_table_v001/solution.py" not in files:
        raise ValueError("Probe implementation not ready")
    head_assets=previous["head_assets"]["DENSE_UNION"]
    for name,digest in head_assets.items():
        path="version/participant/pingpang/participant/weights/"+name
        exact(PRIOR/path,digest)
        files[path]=PRIOR/path
    external=[]
    # External assets have known local identities; existence on the server is
    # checked only after user-authorized startup, before either arm is launched.
    for name in ("version/participant/pingpang/participant/weights/ball.onnx",
                 "version/participant/basketball/participant/weights/player.onnx"):
        row=prior_by_name[name]
        exact(PRIOR/name,row["sha256"])
        external.append(dict(path=name,bytes=row["bytes"],sha256=row["sha256"],
            server_source=row["server_source"],local_identity_source=(PRIOR/name).relative_to(ROOT).as_posix(),
            current_server_exists_verified=False))
    table=next(r for r in fixed["public_weights"] if r["sha256"]==TABLE_SHA)
    table_source=ROOT/table["local_path"]
    exact(table_source,TABLE_SHA)
    if table_source.stat().st_size!=table["bytes"]:
        raise ValueError("Table model size differs")
    external.append(dict(path=table["bundle_path"],bytes=table["bytes"],sha256=TABLE_SHA,
        server_source="/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/reference_v001/bundle/"+table["bundle_path"],
        local_identity_source=table["local_path"],current_server_exists_verified=False))
    allowed_path=ROOT/"experiments/20261102_research_foundation/data/development_videos.json"
    allowed=set(read(allowed_path)["video_ids"])
    if len(allowed)!=121 or not set(IDS)<=allowed or fixed["smoke_video_ids"]!=IDS:
        raise ValueError("Fixed ten not the original allowed source selection")
    selected={r["video_id"]:r for r in fixed["videos"] if r["selected_for_first_smoke"]}
    if list(selected)!=IDS:
        raise ValueError("Fixed source-first order differs")
    index_path=ROOT/fixed["source_data"]["videos"]["local_path"]
    exact(index_path,fixed["source_data"]["videos"]["sha256"])
    native={r["clip_id"]:r for r in read(index_path)["clips"] if r["clip_id"] in IDS}
    source_manifest=ROOT/"experiments/20261102_research_foundation/cache/native121/manifest.json"
    source_videos={r["video_id"]:r for r in read(source_manifest)["videos"] if r["video_id"] in IDS}
    clips=[]
    for vid in IDS:
        row=selected[vid];source=ROOT/row["local_media_path"]
        exact(source,row["media_sha256"])
        if source.stat().st_size!=row["media_bytes"] or native[vid]["media_sha256"]!=row["media_sha256"]:
            raise ValueError("Original media identity differs")
        files[row["bundle_media_path"]]=source
        clips.append(dict(native[vid],video_id=vid,camera_family=row["camera_family"],media_bytes=row["media_bytes"]))
    if sum(r["frame_count"] for r in clips)!=3080:
        raise ValueError("Fixed native frame coverage differs")
    files.update({"code/public_heads_batch.py":HELPERS/"public_heads_batch.py",
        "code/server_table_probe.py":EXP/"code/server_table_probe.py",
        "rules/AGENTS.md":ROOT/"AGENTS.md","data/protocol.json":EXP/"protocol_v001.json",
        "data/development_videos.json":allowed_path})
    mechanism=EXP/"analysis/mechanisms_v001.json"
    check=read(mechanism)
    if not check["passed"]:
        raise ValueError("Probe finite local mechanism checks incomplete")
    files["data/local_mechanisms.json"]=mechanism
    args.output.mkdir(parents=True)
    bundle=args.output/"bundle"
    for name,source in files.items():
        target=bundle/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    save(bundle/"input/manifest.json",dict(videos=[source_videos[vid] for vid in IDS]))
    save(bundle/"data/native_index.json",dict(schema="fixed_source10_native_index.v1",video_count=10,frame_count=3080,clips=clips,
        source_path=index_path.relative_to(ROOT).as_posix(),source_sha256=sha(index_path),native_pts_preserved=True))
    save(bundle/"data/selection_provenance.json",dict(original_plan=FIXED_PLAN.relative_to(ROOT).as_posix(),
        original_plan_sha256=FIXED_PLAN_SHA,selection=fixed["selection"],video_ids=IDS,
        media_sha256={vid:selected[vid]["media_sha256"] for vid in IDS},source_manifest_sha256=sha(source_manifest),labels_read=False))
    plan=dict(schema="current_frame_table_probe10.v1",created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS,arm_order=list(ARMS),decoder="gpu",runs_per_arm=1,video_ids=IDS,expected=dict(videos=10,frames=3080),
        head_assets=head_assets,table_asset=dict(path=table["bundle_path"],sha256=TABLE_SHA,bytes=table["bytes"]),
        engine=previous["engine"],per_arm_seconds=1200,launcher_seconds=1200,estimated_open_minutes=[10,15],
        estimate_basis="Two 3080-frame runs plus transfer/preflight/collection; table costs unknown, estimate not guarantee",
        model_runs=2,training_runs=0,scoring_runs=0,GT_read=False,public15_used=False,protected33_used=False,
        lifting_model_loaded=False,registration=False,spatial_redecode=False,
        resources=protocol["resources"],protocol_sha256=sha(EXP/"protocol_v001.json"),
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA,frozen_control_runtime_plan_sha256=PRIOR_PLAN_SHA,
        local_mechanism_sha256=sha(mechanism),original_selection_plan_sha256=FIXED_PLAN_SHA,
        timing=dict(primary="Original official inference FPS, prepare/infer/total, and child process wall separately",
            stages="Per-video table prepare/transfer, CUDA-synchronized forward, CPU heatmap decode, geometry and cache resize/copy",
            resources="Process-tree RSS/GPU0 device-wide samples plus owned resized RGB cache bytes",
            comparison="One fixed-order pair with identical 2/1/1 resource prelude; no stability or accuracy-gain claim"),
        failure="Stop actual source/exit/integrity/output divergence; preserve evidence; no automatic retry")
    if plan["engine"]["sha256"]!=ENGINE_SHA or plan["engine"]["relative_cache_path"]!=ENGINE_REL:
        raise ValueError("Measured detector engine differs")
    save(bundle/"data/full_runtime_plan.json",plan)
    rows=[dict(path=p.relative_to(bundle).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(bundle.rglob("*")) if p.is_file()]
    save(bundle/"PAYLOAD_MANIFEST.json",dict(schema="current_frame_table_probe_packet.v1",files=rows,external_assets=external,
        labels_included=False,public_videos=0,development_videos=10,protected33_used=False))
    verify_assets(bundle,allow_missing_external=True)
    archive=args.output/"table_probe10_v001.zip"
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as target:
        for row in rows:target.write(bundle/row["path"],row["path"])
        target.write(bundle/"PAYLOAD_MANIFEST.json","PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None or set(stream.namelist())!={r["path"] for r in rows}|{"PAYLOAD_MANIFEST.json"}:
            raise ValueError("ZIP CRC or inventory mismatch")
        for row in rows:
            if hashlib.sha256(stream.read(row["path"])).hexdigest()!=row["sha256"]:
                raise ValueError("Archived member differs")
    result=subprocess.run([sys.executable,"-B",str(bundle/"code/server_table_probe.py"),"--bundle-root",str(bundle),
        "--output",str(args.output/"plan_only")],capture_output=True,text=True,encoding="utf-8")
    (args.output/"plan_only.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Fixed local plan-only failed; preserve outputs")
    execute=["python","-u","-B","bundle/code/server_table_probe.py","--bundle-root","bundle","--output","runs/probe10_v001","--execute"]
    receipt=dict(completed=True,archive=str(archive.resolve()),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
        payload_manifest_sha256=sha(bundle/"PAYLOAD_MANIFEST.json"),plan_sha256=sha(bundle/"data/full_runtime_plan.json"),
        files=len(rows),external_assets=external,server_base=SERVER_BASE,execute_command=execute,
        local_plan_only_exit_code=result.returncode,server_connections=0,model_calls=0,scoring_runs=0,training_runs=0,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),EXP/"code/server_table_probe.py",
            EXP/"code/table_probe_transport.py",HELPERS/"public_heads_batch.py",HELPERS/"round_server_transport.py",EXP/"protocol_v001.json"]},
        media_sha256={vid:selected[vid]["media_sha256"] for vid in IDS},head_assets=head_assets,
        external_server_presence="Unverified this round; verify exact paths and SHA after authorized startup")
    save(args.output/"receipt.json",receipt);save(EXP/"analysis/packet_preparation_v001.json",receipt)
    save(args.output/"job.json",dict(server_base=SERVER_BASE,archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
        verify_command=["python","-B","code/server_table_probe.py","--bundle-root",".","--output","../deploy_plan_only"],
        execute_command=execute,status_paths=["runs/probe10_v001/batch_receipt.json"],timeout_seconds=1200))
    print(json.dumps(dict(completed=True,files=len(rows),external_assets=len(external),archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive),plan_only_exit_code=0,model_calls=0,server_connections=0)))


if __name__=="__main__":
    main()

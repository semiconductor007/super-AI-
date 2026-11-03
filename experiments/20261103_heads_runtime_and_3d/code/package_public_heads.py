"""Freeze and package one public15 three-arm runtime; no SSH, labels or inference."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
VERSION = EXP / "versions/heads_runtime_v001"
OLD = WORK / "experiments/20261103_public15_baseline"
PREP = WORK / "experiments/20261103_public15_baseline_prepare"
CODE = ("public_heads_batch.py", "public_decode_preflight.py", "check_public_payload.py")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_once(p, doc):
    payload = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    if p.exists():
        if p.read_bytes() != payload:
            raise ValueError("Refuse to overwrite different frozen metadata: " + str(p))
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f: f.write(payload)


def copy_once(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target): raise ValueError("Deployment copy differs: " + str(target))
    else: shutil.copyfile(source,target)


def prepare(weights):
    from public_heads_batch import RUNTIME_SHA, MANIFEST_SHA, INDEX_SHA, ARMS, exact
    parent = VERSION / "parent_runtime_manifest.json"
    exact(parent,RUNTIME_SHA)
    rows = json.loads(parent.read_text(encoding="utf-8"))["files"]
    for row in rows: exact(VERSION/"participant"/row["path"],row["sha256"])
    manifest = json.loads((weights/"manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != "heads_final_runtime_weights.v1" or manifest["completed"] is not True or manifest["model_fits"] != 2:
        raise ValueError("Two final fits are not completed")
    final_protocol = EXP/"data/final_fit_protocol_v001.json"
    if (manifest["training_protocol_sha256"] != sha(final_protocol) or
            manifest["source_training_protocol_sha256"] != "3d5ca284176a1c9f652e09da9aeeaf3f1f08bfc4ea4cd5bff29faa908153b033"):
        raise ValueError("Final/source training protocol identity differs")
    target = VERSION/"participant/pingpang/participant/weights/heads_final_v001"
    copy_once(weights/"manifest.json",target/"manifest.json")
    for kind in ("tcn","mlp"):
        spec = manifest["models"][kind]
        for part,name in (("model","model.pt"),("normalization","normalization.json")):
            relative = kind+"/"+name
            if spec[part+"_path"] != relative: raise ValueError("Unexpected final weight layout")
            exact(weights/relative,spec[part+"_sha256"])
            copy_once(weights/relative,target/relative)
    runtime = VERSION/"participant"
    frozen_source = WORK/"experiments/20261103_robust_table_and_heads/versions/heads_2d_v001/participant/pingpang/participant/candidate_heads_2d_v001"
    for name in ("__init__.py","models.py","normalization.py","inference.py","features.py"):
        exact(runtime/"pingpang/participant/candidate_heads_2d_v001"/name,sha(frozen_source/name))
    files = [dict(path=p.relative_to(runtime).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted(runtime.rglob("*")) if p.is_file()]
    if any("__pycache__" in r["path"] or r["path"].endswith(".pyc") for r in files):
        raise ValueError("Unexpected generated runtime file; never silently remove it")
    if len(files) != 73:
        raise ValueError("Expected 57 parent + 5 frozen helpers + 6 runtime modules + 5 weight assets")
    save_once(VERSION/"runtime_manifest.json",dict(schema="heads_runtime_assets.v1",parent_files_unchanged=57,
        parent_manifest_sha256=RUNTIME_SHA,files=files))
    policy = json.loads((OLD/"data/protocol_v001.json").read_text(encoding="utf-8"))
    policy.update(schema="heads_runtime_protocol.v1",
        purpose="Exposed public15 full inference regression: unchanged P1/AUTO2 vs joint primary and TCN control; no public fitting",
        arms=ARMS,arm_order=list(ARMS),runtime_manifest_sha256=sha(VERSION/"runtime_manifest.json"),
        parent_runtime_manifest_sha256=RUNTIME_SHA,runtime_file_count=len(files),
        head_weights_manifest_sha256=sha(target/"manifest.json"),
        final_fit_protocol_sha256=sha(final_protocol),
        helper_source_sha256={"code/"+name:sha(EXP/"code"/name) for name in CODE[:2]},
        rules_sha256=sha(WORK/"AGENTS.md"))
    policy["heads"] = dict(prepare="Load final CPU weights once per arm; exact manifest/state/normalization identities; no warmup/fit",
        mode_rules=dict(tcn="p_hit > p_table",mlp="p_hit > p_table AND p_hit > p_background",joint="tcn_delete AND mlp_delete",ties="keep"),
        candidate_population="Only unchanged P1 emitted events; never add/reorder/move XY/frame or recompute cooldown",
        features="Exact frozen training helper: 15x23 native observation slots and 27 summary; no label/source/parent membership inputs",
        input_mapping="Existing ch1 detect call at input f observes native f-1 exactly once; input0 padding discarded",
        readiness="Latest completed raw observed-native frame time strictly > center PTS +0.30+1e-12; EOF flush with actual missing slots",
        threads="Temporary torch intraop=2 only while CPU loading/inference, finally restored; never change interop",
        failure="Clock/count/raw center XY/schema/model failure aborts video and rejects entire arm; no alternate weights/decoder/rerun",
        postcheck="Reconstruct features from full actual video raw observations, require feature hashes equal; entire decisions equal original parent identity; outputs exactly deletion subset",
        receipt_overhead_in_timed_run=True)
    policy["timing"]["batch_wall_seconds"] = "Includes source hashes/preflights/copies, three direct arm processes and postchecks"
    policy["timing"]["limitations"] = "P1 then JOINT then TCN once each; no statistical speed claim. Heads native clock/raw/decision receipts are written within timed process; parent is unchanged. OS/cache/thermal order not controlled."
    policy["execution_limits"]["outer_launcher_timeout_seconds"] = 1800
    save_once(EXP/"data/heads_runtime_protocol_v001.json",policy)
    return policy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-root",type=Path,default=EXP/"weights/final_v001")
    ap.add_argument("--output",type=Path,required=True)
    a = ap.parse_args()
    if a.output.exists(): raise FileExistsError("Preserve existing package output")
    policy = prepare(a.weights_root)
    files = {"version/participant/"+r["path"]:VERSION/"participant"/r["path"]
             for r in json.loads((VERSION/"runtime_manifest.json").read_text(encoding="utf-8"))["files"]}
    for name in ("runtime_manifest.json","parent_runtime_manifest.json"):
        files["version/"+name]=VERSION/name
    files["input/manifest.json"]=PREP/"cache/public15/manifest.json"
    files["data/native_index.json"]=PREP/"data/public15_native_index_v001.json"
    index=json.loads(files["data/native_index.json"].read_text(encoding="utf-8"))
    for clip in index["clips"]: files["input/"+clip["path"]]=PREP/"cache/public15"/clip["path"]
    files["data/heads_runtime_protocol_v001.json"]=EXP/"data/heads_runtime_protocol_v001.json"
    files["rules/AGENTS.md"]=WORK/"AGENTS.md"
    files.update({"code/"+name:EXP/"code"/name for name in CODE})
    rows=[dict(path=name,bytes=p.stat().st_size,sha256=sha(p)) for name,p in sorted(files.items())]
    manifest=dict(schema="public15-heads-runtime-payload-v001",files=rows,contains_gt_event_file=False,
                  contains_engine=False,public_videos=15,native_frames=2109,parent_assets=57,
                  protocol_sha256=sha(EXP/"data/heads_runtime_protocol_v001.json"))
    a.output.mkdir(parents=True)
    archive=a.output/"public_heads_payload_v001.zip"
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(files.items()): z.write(p,name)
        z.writestr("PAYLOAD_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    fresh=a.output/"fresh_unpack"
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)|{"PAYLOAD_MANIFEST.json"}
        for row in rows:
            blob=z.read(row["path"])
            assert len(blob)==row["bytes"] and hashlib.sha256(blob).hexdigest()==row["sha256"]
            assert sha(files[row["path"]])==row["sha256"]
        z.extractall(fresh) # Names come only from our explicit, just-verified local whitelist.
    from check_public_payload import verify
    validated=verify(fresh)
    save_once(a.output/"receipt.json",dict(completed=True,archive=str(archive.resolve()),archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive),created_utc=datetime.now(timezone.utc).isoformat(),validation=validated,
        source_files=[dict(row,source=str(files[row["path"]])) for row in rows],
        server_connections=0,model_calls=0,scoring_runs=0))
    print(json.dumps(dict(archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,fresh_unpack=str(fresh)),indent=2))


if __name__=="__main__": main()

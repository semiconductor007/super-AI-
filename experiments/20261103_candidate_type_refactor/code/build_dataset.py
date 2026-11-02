"""Seal 921 candidate rows using the shared feature API; never fit or train."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CLASSES = {"table_contact": 0, "racket_hit": 1, "background_provisional": 2}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, why):
    if not value:
        raise ValueError(why)


def count_labels(labels):
    return {name: int(np.sum(labels == number)) for name,number in
            [("table_contact",0),("racket_hit",1),("background",2),("excluded",-1)]}


def main(protocol_path, run_name):
    start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    require(run_name.startswith("dataset_") and "/" not in run_name and "\\" not in run_name, "unsafe run name")
    out = EXP / "runs" / run_name
    require(not out.exists(), "run exists; never overwrite a sealed dataset")
    protocol = load(protocol_path)
    protocol_hash = sha(protocol_path)
    verified = []
    source_paths = {}
    for name, row in protocol["sources"].items():
        path = (ROOT / row["path"]).resolve()
        require(path.is_relative_to(ROOT), "source outside workspace")
        actual = sha(path)
        require(actual == row["sha256"], f"source SHA mismatch: {name}")
        verified.append({"name":name,"path":row["path"],"sha256":actual})
        source_paths[name] = path
    method = load(source_paths["method_protocol"])
    require(method["features"]["dimensions"] == 45, "method dimensionality")
    require(method["labels"]["classes"] == ["table_contact","racket_hit","background"], "class order")
    require(protocol["classes"] == {"table_contact":0,"racket_hit":1,"background":2,"excluded":-1}, "dataset class order")
    require(protocol["build_code_sha256"] == sha(Path(__file__)), "build source changed after dataset protocol freeze")

    allowed = set(load(source_paths["development_ids"])["video_ids"])
    protected = set(load(source_paths["protected_ids"])["video_ids"])
    require(len(allowed) == 121 and len(protected) == 33 and not allowed & protected, "allowed/protected IDs")
    native = {c["clip_id"]:c for c in load(source_paths["native_index"])["clips"]}
    first = load(source_paths["first_candidates"])
    qualification_list = load(source_paths["center_qualification"])
    qualification = {(r["clip_id"],r["native_frame"]):r for r in qualification_list}
    require(set(native) == set(first) == allowed, "native/candidate video set differs from allowed121")
    require(len(qualification) == len(qualification_list) == 921, "qualification cardinality/duplicates")
    require({cid for cid,_ in qualification} <= allowed, "qualification outside allowed IDs")
    expected_qualification = {"table_contact":472,"racket_hit":169,"background_provisional":117,
                              "reserved_boundary":84,"excluded_unknown_center":68,"excluded_table_racket_overlap":11}
    require(dict(Counter(r["qualification"] for r in qualification_list)) == expected_qualification, "center qualifications changed")
    prior_status = load(source_paths["center_qualification_receipt"])
    require(prior_status["output_sha256"]["candidate_qualification.json"] == sha(source_paths["center_qualification"]), "prior qualification receipt link")
    require(prior_status["output_sha256"]["summary.json"] == sha(source_paths["center_qualification_summary"]), "prior qualification summary receipt link")

    raw = defaultdict(dict)
    warmup = 0
    with source_paths["raw_ball"].open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["video_id"] is None:
                warmup += 1
                continue
            require(r["video_id"] in allowed, "raw video outside allowed121")
            fid = r["input_frame_id"]
            require(fid not in raw[r["video_id"]], "duplicate raw input")
            raw[r["video_id"]][fid] = r
    require(set(raw) == allowed and warmup == 1, "raw video set/warmup")
    observations = {}
    raw_center_by_native = {}
    raw_stats = Counter()
    for cid in sorted(allowed):
        meta = native[cid]
        pts = meta["pts_seconds"]
        require(set(raw[cid]) == set(range(meta["frame_count"])), "raw native sequence coverage")
        require(len(pts) == meta["frame_count"] and all(a < b for a,b in zip(pts,pts[1:])), "native time validity")
        obs = []
        by_native = {}
        for fid,r in sorted(raw[cid].items()):
            require((r["width"],r["height"]) == (meta["width"],meta["height"]), "raw dimensions mismatch")
            raw_stats["input_records"] += 1
            if fid == 0:
                raw_stats["padding_records_discarded"] += 1
                continue
            source_frame = fid-1
            raw_stats["mapped_source_frame_records"] += 1
            det = r["detection"]
            by_native[source_frame] = det
            if det is None:
                raw_stats["null_observations"] += 1
                continue
            require(all(math.isfinite(det[k]) for k in ("x","y","conf")), "nonfinite raw detection")
            require(0 <= det["x"] < meta["width"] and 0 <= det["y"] < meta["height"] and 0 <= det["conf"] <= 1, "invalid raw observation")
            obs.append({"frame_id":source_frame,"pts":pts[source_frame],"x":det["x"],"y":det["y"],"conf":det["conf"]})
            raw_stats["finite_nonnull_observations"] += 1
        observations[cid],raw_center_by_native[cid] = obs,by_native

    # Memberships are metadata, never passed to the feature API.
    evaluation_report = load(source_paths["sealed_evaluation_report"])
    memberships = {}
    coordinate_checks = {}
    for name, arm, expected in [("p1_predictions","P1",799),("release_predictions","conditional_release",855)]:
        require(evaluation_report["output_sha256"][f"{arm}/native_predictions.json"] == sha(source_paths[name]), "prediction seal link")
        preds = load(source_paths[name])
        mapping = {(p["clip_id"],p["native_frame_id"]):p for p in preds}
        require(len(mapping) == len(preds) == expected, "membership count/duplicates")
        for (cid,frame),p in mapping.items():
            require(cid in allowed and (cid,frame) in qualification, "backbone event outside fixed candidates")
            require(p["pts_seconds"] == native[cid]["pts_seconds"][frame], "backbone native PTS")
            det = raw_center_by_native[cid][frame]
            require(det is not None and p["x"] == det["x"] and p["y"] == det["y"], "backbone coordinate/raw center identity")
        memberships[arm] = mapping
        coordinate_checks[arm] = len(mapping)
    require(all(memberships["conditional_release"].get(k) == v for k,v in memberships["P1"].items()), "original799 changed in release")

    # The shared module owns all feature calculations and the context decision.
    feature_path = source_paths["feature_module"]
    spec = importlib.util.spec_from_file_location("dataset_shared_candidate_features",feature_path)
    require(spec is not None and spec.loader is not None, "cannot import shared features")
    feature_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = feature_module
    spec.loader.exec_module(feature_module)
    extract = getattr(feature_module, protocol["feature_api"]["callable"])
    require(list(feature_module.TARGET_OFFSETS_SECONDS) == method["features"]["target_offsets_seconds"], "shared target slots differ from frozen method")
    require(list(feature_module.PER_SLOT_CHANNELS) == method["features"]["per_slot_channels"], "shared channel order differs from frozen method")
    require(feature_module.FEATURE_DIM == method["features"]["dimensions"], "shared dimension differs from frozen method")
    require(feature_module.MAXIMUM_SLOT_DISTANCE_SECONDS == method["features"]["maximum_slot_distance_seconds"], "shared slot distance differs from frozen method")
    require(feature_module.OBSERVATION_CONFIDENCE_MINIMUM == method["features"]["observation_confidence_minimum"], "shared confidence differs from frozen method")
    feature_names = protocol["feature_names"]
    require(len(feature_names) == 45 and len(set(feature_names)) == 45, "feature names")
    if hasattr(feature_module,"FEATURE_NAMES"):
        require(list(feature_module.FEATURE_NAMES) == feature_names, "shared feature names mismatch")

    rows = []
    feature_rows = []
    actual_keys = []
    for cid in sorted(allowed):
        meta = native[cid]
        for candidate in sorted(first[cid],key=lambda c:c["candidate_native_frame"]):
            frame = candidate["candidate_native_frame"]
            key = cid,frame
            require(key in qualification, "candidate missing from sealed qualification")
            q = qualification[key]
            pts = meta["pts_seconds"][frame]
            require(candidate["candidate_input_frame"] == frame+1 and candidate["candidate_native_pts"] == pts, "candidate raw/native identity")
            require(q["raw_input_frame"] == frame+1 and q["raw_detection_source_frame"] == frame and q["native_pts_seconds"] == pts, "qualification source identity")
            det = raw[cid][candidate["candidate_input_frame"]]["detection"]
            require(det == q["raw_center_detection"] == raw_center_by_native[cid][frame], "candidate center coordinate identity")
            require((q["width"],q["height"]) == (meta["width"],meta["height"]) and q["camera_family"] == meta["camera_family"], "candidate metadata identity")
            result = extract(observations[cid],frame,meta["pts_seconds"],meta["width"],meta["height"])
            vector = np.asarray(result["features"],dtype=np.float64)
            slots = result["slots"]
            require(vector.shape == (45,) and bool(np.isfinite(vector).all()), "feature shape/finiteness")
            require(len(slots) == 9, "feature slot count")
            require(bool(slots[4]["valid"]) and slots[4]["native_frame"] == frame, "feature exact center missing")
            valid_frames = [s["native_frame"] for s in slots if s["valid"]]
            require(len(valid_frames) == len(set(valid_frames)), "repeated observation across slots")
            for index,slot in enumerate(slots):
                require(slot["slot_index"] == index, "slot order")
                channels = vector[index*5:(index+1)*5]
                require(channels[0] == float(bool(slot["valid"])), "slot validity mask")
                if not slot["valid"]:
                    require(bool((channels == 0).all()), "missing slot not all zeros")
                else:
                    require(slot["pts"] == meta["pts_seconds"][slot["native_frame"]], "slot native PTS identity")
            contract_context = any(s["valid"] and s["pts"] < pts for s in slots) and any(s["valid"] and s["pts"] > pts for s in slots)
            require(bool(result["eligible"]) == contract_context, "shared context contract differs from metadata")
            context = bool(result["eligible"])
            center_eligible = q["qualification"] in CLASSES
            eligible = center_eligible and context
            label = CLASSES[q["qualification"]] if eligible else -1
            reasons = []
            if not center_eligible:
                reasons.append(q["qualification"])
            if not context:
                reasons.append("insufficient_shared_feature_context")
            rows.append({"row_index":len(rows),"video_id":cid,"native_frame":frame,"native_pts":pts,
                "camera_family":meta["camera_family"],"p1_member":key in memberships["P1"],
                "release_member":key in memberships["conditional_release"],"center_qualification":q["qualification"],
                "center_eligible":center_eligible,"context_sufficient":context,"eligible":eligible,"label":label,
                "exclusion_reasons":reasons,"feature_reason":result["reason"],"features":vector.tolist(),
                "slots":slots,"feature_evidence":result.get("evidence",{})})
            feature_rows.append(vector)
            actual_keys.append(key)
    require(len(rows) == len(set(actual_keys)) == 921 and set(actual_keys) == set(qualification), "921 row identity")
    arrays = {"X":np.asarray(feature_rows,dtype=np.float64),
              "y":np.asarray([r["label"] for r in rows],dtype=np.int64),
              "eligible":np.asarray([r["eligible"] for r in rows],dtype=np.bool_),
              "context_sufficient":np.asarray([r["context_sufficient"] for r in rows],dtype=np.bool_),
              "camera_family":np.asarray([r["camera_family"] for r in rows],dtype=np.str_),
              "video_id":np.asarray([r["video_id"] for r in rows],dtype=np.str_),
              "native_frame":np.asarray([r["native_frame"] for r in rows],dtype=np.int64),
              "native_pts":np.asarray([r["native_pts"] for r in rows],dtype=np.float64),
              "p1_member":np.asarray([r["p1_member"] for r in rows],dtype=np.bool_),
              "release_member":np.asarray([r["release_member"] for r in rows],dtype=np.bool_),
              "feature_names":np.asarray(feature_names,dtype=np.str_)}
    require(bool(np.array_equal(arrays["eligible"],arrays["y"] >= 0)), "eligible/label mismatch")
    require(int(arrays["p1_member"].sum()) == 799 and int(arrays["release_member"].sum()) == 855, "membership totals")
    families = sorted(set(arrays["camera_family"].tolist()))
    require(len(families) == 10, "family cardinality")
    family_summary = []
    for family in families:
        mask = arrays["camera_family"] == family
        rfamily = [r for r in rows if r["camera_family"] == family]
        family_summary.append({"camera_family":family,"rows":int(mask.sum()),"labels":count_labels(arrays["y"][mask]),
            "context_insufficient":int((~arrays["context_sufficient"][mask]).sum()),
            "original_eligible_lost_to_context":sum(r["center_eligible"] and not r["context_sufficient"] for r in rfamily),
            "p1_members":int(arrays["p1_member"][mask].sum()),"release_members":int(arrays["release_member"][mask].sum())})
    lofo = [{"held_out_family":f,"train_labels":count_labels(arrays["y"][arrays["camera_family"] != f]),
             "held_out_labels":count_labels(arrays["y"][arrays["camera_family"] == f])} for f in families]
    require(all(all(f["train_labels"][k] > 0 for k in ("table_contact","racket_hit","background")) for f in lofo), "LOFO training class missing")
    summary = {"schema":"sealed_candidate_type_dataset.v1","status":"frozen_before_training","rows":921,"feature_dimensions":45,
        "dataset_protocol_sha256":protocol_hash,"method_protocol_sha256":sha(source_paths["method_protocol"]),
        "features_sha256":sha(feature_path),"build_code_sha256":sha(Path(__file__)),"classes":protocol["classes"],
        "labels":count_labels(arrays["y"]),"original_qualified_centers":758,
        "context_sufficient_all_centers":int(arrays["context_sufficient"].sum()),
        "original_eligible_lost_to_context":sum(r["center_eligible"] and not r["context_sufficient"] for r in rows),
        "context_loss_by_original_qualification":dict(Counter(r["center_qualification"] for r in rows if r["center_eligible"] and not r["context_sufficient"])),
        "all_center_context_reasons":dict(Counter(r["feature_reason"] for r in rows)),
        "by_camera_family":family_summary,"lofo_support":lofo,"raw_stats":dict(raw_stats),
        "identity_checks":{"candidate_raw_center":921,"backbone_raw_coordinates":coordinate_checks,"parent799_preserved":True,"protected_payload_records_read":0},
        "metadata_not_features":["video_id","camera_family","native_frame","native_pts","p1_member","release_member","eligible","context_sufficient","y"],
        "limitations":["Provisional labels based on source completion claims, not expert-complete ground truth.",
            "Fixed candidate selection remains a legacy P1 selection condition; not arbitrary-time contact classification.",
            "Only prior center qualification and the frozen shared feature-context contract determine eligibility; no new label or temporal exclusion rules.",
            "All921 rows retained for later inference; excluded targets are -1 and must never enter fitting.",
            "NPZ and per-candidate JSONL stay local; this aggregate summary is shareable."],
        "operations":{"training":0,"fitted_normalizers":0,"inference":0,"scoring":0,"ssh":0,"labels_modified":False,"new_features_implemented_here":False}}
    # Freeze writes only after all source/identity/contract checks have passed.
    require(sha(protocol_path) == protocol_hash, "dataset protocol changed during build")
    for source in verified:
        require(sha(ROOT/source["path"]) == source["sha256"], "input changed during build")
    out.mkdir(parents=True)
    np.savez_compressed(out/"dataset.npz",**arrays)
    with np.load(out/"dataset.npz",allow_pickle=False) as stored:
        require(set(stored.files) == set(arrays), "NPZ array keys")
        for key,value in arrays.items():
            require(stored[key].dtype == value.dtype and bool(np.array_equal(stored[key],value)), f"NPZ roundtrip {key}")
    with (out/"candidate_records.jsonl").open("x",encoding="utf-8",newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    def save(path,value):
        with path.open("x",encoding="utf-8",newline="\n") as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    save(out/"summary.json",summary)
    save(EXP/"analysis"/f"{run_name}_summary.json",summary)
    source_dir = out/"source"
    source_dir.mkdir()
    for name,path in [("build_dataset.py",Path(__file__)),("features.py",feature_path),
                      ("dataset_protocol_v001.json",protocol_path),("type_protocol_v001.json",source_paths["method_protocol"])]:
        with (source_dir/name).open("xb") as stream:
            stream.write(path.read_bytes())
    receipt = {"schema":"candidate_type_dataset_receipt.v1","status":"frozen_before_training", "created_utc":datetime.now(timezone.utc).isoformat(),
        "started_utc":started_utc,"executor":"/root/coverage19_a","python_version":sys.version,"numpy_version":np.__version__,
        "method_protocol_sha256":sha(source_paths["method_protocol"]),"dataset_protocol_sha256":protocol_hash,
        "features_sha256":sha(feature_path),"build_code_sha256":sha(Path(__file__)),"verified_inputs":verified,
        "array_contract":{key:{"shape":list(value.shape),"dtype":str(value.dtype)} for key,value in arrays.items()},
        "output_sha256":{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
        "analysis_summary_path":(EXP/"analysis"/f"{run_name}_summary.json").relative_to(ROOT).as_posix(),
        "analysis_summary_sha256":sha(EXP/"analysis"/f"{run_name}_summary.json"),"npz_roundtrip":"passed; allow_pickle=False",
        "wall_seconds":time.perf_counter()-start,"command":f"C:/Users/user/AppData/Local/Programs/Python/Python313/python.exe -B {Path(__file__).relative_to(ROOT).as_posix()} --protocol {protocol_path.relative_to(ROOT).as_posix()} --run-name {run_name}",
        "dataset_is_training_ready":True,"no_training_executed":True}
    save(out/"receipt.json",receipt)
    print(json.dumps({"run":out.relative_to(ROOT).as_posix(),"labels":summary["labels"],"original_eligible_lost_to_context":summary["original_eligible_lost_to_context"],"context_sufficient_all_centers":summary["context_sufficient_all_centers"],"dataset_sha256":sha(out/"dataset.npz"),"receipt_sha256":sha(out/"receipt.json")},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=EXP/"data/dataset_protocol_v001.json")
    parser.add_argument("--run-name",default="dataset_v001")
    args = parser.parse_args()
    main(args.protocol.resolve(),args.run_name)

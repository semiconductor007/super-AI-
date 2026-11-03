"""Synthetic producer/consumer check of public three-arm deletion receipts."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

EXP=Path(__file__).resolve().parents[1]
WORK=EXP.parents[1]
sys.path.insert(0,str(EXP/"versions/heads_runtime_v001/participant/pingpang"))
from participant.heads_runtime_v001.stream import feature_sha
from participant.candidate_heads_2d_v001.features import extract_candidate
import public_heads_batch as batch


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(passed=False,model_calls=0,server_connections=0,tests=[])
    old_file=batch.__file__
    try:
        bundle=a.output/"synthetic_bundle"
        source=EXP/"versions/heads_runtime_v001/participant/pingpang/participant/candidate_heads_2d_v001/features.py"
        target=bundle/"version/participant/pingpang/participant/candidate_heads_2d_v001/features.py"
        target.parent.mkdir(parents=True);shutil.copyfile(source,target)
        batch.__file__=str(bundle/"code/public_heads_batch.py")
        index=json.loads((WORK/"experiments/20261103_public15_baseline_prepare/data/public15_native_index_v001.json").read_text(encoding="utf-8"))
        parent=bundle/"run/P1";folder=bundle/"run/JOINT"
        parent.mkdir(parents=True);(folder/"heads_runtime").mkdir(parents=True)
        parents=[];docs={};protocol=dict(head_weights_manifest_sha256="synthetic")
        for clip in index["clips"]:
            vid=clip["video_id"];n=clip["frame_count"];pts=clip["pts_seconds"]
            obs=[dict(frame_id=0,pts=pts[0],x=10.,y=20.,conf=.9)]
            f=extract_candidate(obs,0,pts,clip["width"],clip["height"])
            d=dict(native_frame=0,x=10.,y=20.,center_pts=pts[0],parent_emitted_at_input_frame=1,
                   released_at_input_frame=n-1,released_at_eof=True,added_wait_seconds=pts[-1]-pts[1],
                   deleted=True,feature_sha256=feature_sha(f),slot_native_frames=[s["native_frame"] for s in f["slots"]],
                   scores=dict(tcn_scores=[.2,.8],mlp_scores=[.2,.6,.2],tcn_delete=True,mlp_delete=True,joint_delete=True))
            docs[vid]=dict(video_id=vid,mode="joint",frames=n,detector_calls=n,padding_calls=1,pending=0,closed=True,
                native_pts=pts,native_clock=dict(native_pts_count=n,fps_estimation_used=False,pts_parallel_used=True,pts_parallel_fallback=None),
                observations=obs,raw_observations=1,parent_events=1,deleted=1,kept=0,decisions=[d])
            parents.append(dict(video_id=vid,frame_id=0,x=10.,y=20.))
            batch.save(folder/"heads_runtime"/(vid+".json"),docs[vid])
        (parent/"predictions.jsonl").write_text("".join(json.dumps(p)+"\n" for p in parents))
        (folder/"predictions.jsonl").write_text("")
        batch.save(folder/"run_status.json",dict(solution_info=dict(heads_runtime=dict(manifest_sha256="synthetic",device="cpu",mode="joint"))))
        assert batch.validate_heads(folder,parent,index,"JOINT",protocol)["deleted"]==15
        receipt["tests"].append("complete_15_video_synthetic_producer_consumer")
        vid=index["clips"][0]["video_id"];path=folder/"heads_runtime"/(vid+".json")
        changes=[("raw_center_xy",lambda d:d["decisions"][0].update(x=11.)),
                 ("score_boolean_disagreement",lambda d:d["decisions"][0]["scores"].update(joint_delete=False)),
                 ("feature_hash_changed",lambda d:d["decisions"][0].update(feature_sha256="bad")),
                 ("native_clock_shift",lambda d:d["native_pts"].__setitem__(0,d["native_pts"][0]+.0001)),
                 ("early_watermark",lambda d:d["decisions"][0].update(released_at_input_frame=1,released_at_eof=False))]
        for name,mutate in changes:
            value=copy.deepcopy(docs[vid]);mutate(value);batch.save(path,value)
            try: batch.validate_heads(folder,parent,index,"JOINT",protocol)
            except ValueError: pass
            else: raise AssertionError("Accepted "+name)
            receipt["tests"].append("reject_"+name)
            batch.save(path,docs[vid])
        receipt.update(passed=True,tests_run=len(receipt["tests"]))
    except BaseException as error:
        receipt.update(error=str(error),traceback=traceback.format_exc())
    finally:
        batch.__file__=old_file
    receipt["source_sha256"]={name:batch.sha(EXP/"code"/name) for name in ("public_heads_batch.py","public_decode_preflight.py","check_public_runtime.py")}
    batch.save(a.output/"receipt.json",receipt)
    print(json.dumps(receipt,indent=2));return 0 if receipt["passed"] else 1


if __name__=="__main__":raise SystemExit(main())

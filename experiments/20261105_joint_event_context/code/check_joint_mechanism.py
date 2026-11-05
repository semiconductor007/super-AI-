"""Finite synthetic checks for the fixed joint mechanism; no fit or GT."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang"
sys.path.insert(0, str(PACKAGE))
from participant.event_joint_v001.model import JointEventModel
from participant.event_joint_v001 import runtime
from participant.event_window_v001.selection import select_window_events


def check():
    torch.set_num_threads(2)
    torch.manual_seed(20261103)
    model = JointEventModel()
    sequence, summary = torch.randn(7, 15, 23), torch.randn(7, 44)
    embeddings = model.encode(sequence, summary)
    local = model.local_logits(embeddings)
    members = [[0], [1,2,3], [3,4,5,6]]
    logits = model.window_logits(embeddings, local, members)
    local_prob = torch.softmax(local, dim=-1)
    manual = torch.stack([torch.cat((embeddings[m].mean(0), embeddings[m].amax(0),
        local_prob[m].mean(0), local_prob[m].amax(0))) for m in members])
    assert embeddings.shape == (7,96) and local.shape == (7,3)
    assert torch.allclose(local, .5*(model.temporal(embeddings[:,:32])+model.trajectory(embeddings[:,32:])), atol=0, rtol=0)
    assert manual.shape == (3,198) and torch.allclose(logits, model.presence(manual), atol=1e-6, rtol=0)
    assert model.window_logits(embeddings, local, []).shape == (0,3)
    # The joint classification loss alone must train both explicit local heads.
    joint_ce = -torch.log_softmax(logits,-1)[1,0]
    joint_ce.backward(retain_graph=True)
    for layer in (model.temporal, model.trajectory):
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    location = model.location(embeddings)[members[1],0]
    loc_nll = torch.logsumexp(location,0)-torch.logsumexp(location[:2],0)
    (joint_ce+loc_nll).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    candidates = [dict(candidate_id=f"synthetic:{i}",native_frame=i,native_pts_seconds=t,
        center_observation=dict(x=100.125+i,y=50.0625),sources=["synthetic"])
        for i,t in ((10,.123),(11,.161),(12,.208))]
    windows = [dict(window_index=0,window_id="synthetic:w11",center_frame=11,member_rows=[2,0,1])]
    presence = np.array([[.8,.1,.1]])
    flat, sharp = np.zeros((3,2)), np.array([[-100.,0.],[-100.,0.],[100.,0.]])
    first = select_window_events(candidates,windows,presence,flat)
    second = select_window_events(candidates,windows,presence,sharp)
    assert len(first)==len(second)==1 and first[0]["frame_id"]==10 and second[0]["frame_id"]==12
    assert first[0]["reward"]==second[0]["reward"]==math.log(.8)-math.log(.1)
    assert first[0]["probabilities"]==second[0]["probabilities"]==presence[0].tolist()

    # Local background votes must not remove members before joint existence.
    # Only this finite wiring fixture is substituted; no data/model artifact is created.
    obj = object.__new__(runtime.Runtime)
    obj.minimum_separation_seconds = .08
    obj.scores = lambda seq,z,ws: (presence,sharp,np.tile([.001,.001,.998],(3,1)))
    original_inputs, original_windows = runtime.build_inputs,runtime.build_windows
    runtime.build_inputs = lambda *args: (candidates,np.zeros((3,15,23)),np.zeros((3,44)),{})
    runtime.build_windows = lambda *args: windows
    try:
        result = obj.predict({},[],[])
    finally:
        runtime.build_inputs,runtime.build_windows = original_inputs,original_windows
    assert len(result["candidates"])==3 and result["windows"]==windows
    assert len(result["events"])==1 and result["events"][0]["frame_id"]==12
    assert result["events"][0]["pts_seconds"]==candidates[2]["native_pts_seconds"]
    assert (result["events"][0]["x"],result["events"][0]["y"])==(candidates[2]["center_observation"]["x"],candidates[2]["center_observation"]["y"])
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 26379
    return dict(passed=True,parameters=parameters,checks=[
        "explicit_temporal_trajectory_local_logits", "padding_uses_only_actual_members_198_dimensions",
        "joint_presence_gradient_reaches_both_local_heads_without_aux_loss", "finite_encoder_and_location_gradient",
        "uniform_location_does_not_reduce_existence_or_reward", "local_background_does_not_gate_candidates",
        "selected_original_native_frame_pts_xy"],
        training_runs=0,scoring_runs=0,real_video_runs=0,ssh_connections=0,deployment_weights_created=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    started=time.perf_counter()
    result=check()
    result["wall_seconds"]=time.perf_counter()-started
    result["source_sha256"]={p.relative_to(EXP).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__)]+list((PACKAGE/"participant/event_joint_v001").glob("*.py"))}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))

"""Fixed source-held-out joint local/window event training, one candidate.

Original features and labels feed each outer-source fit from scratch. Existing
OOF predictions are read only after training, as fixed evaluation controls.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = EXP / "versions/v001/participant/pingpang/participant"
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
WINDOW = ROOT / "experiments/20261104_event_presence_location"
UNION = ROOT / "experiments/20261105_union_event_decision"
ALLOWED = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def membership_sha(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def configuration():
    cfg = read(EXP / "protocol.json")
    assert cfg["training"] == dict(fits=10, epochs=80, seed=20261103, event_batch_size=64,
        optimizer="AdamW", learning_rate=.001, weight_decay=.0001, threads=2, interop_threads=1,
        checkpoint="Fixed final80; one candidate, no sweep/early stop")
    assert cfg["data"] == dict(development=121, source_folds=10, public15_used=False, protected33_used=False)
    assert cfg["supervision"]["total_loss"] == "joint_loss +0.5*local_loss"
    return cfg


def load_dataset(dataset):
    manifest = read(dataset / "manifest.json")
    for name, digest in manifest["output_sha256"].items():
        assert sha(dataset / name) == digest, name
    sources = {name: ROOT / manifest[name]["path"] for name in ("features", "index")}
    for name, path in sources.items():
        assert sha(path) == manifest[name]["sha256"], name
    index = [json.loads(s) for s in sources["index"].read_text(encoding="utf-8").splitlines() if s.strip()]
    windows, events = read(dataset / "windows.json"), read(dataset / "events.json")
    local, joint = read(dataset / "local_supervision.json"), read(dataset / "window_supervision.json")
    folds = read(dataset / "folds.json")["folds"]
    allowed = set(read(ALLOWED)["video_ids"])
    assert len(allowed) == 121 and len(index) == len(windows) == 8466 and len(events) == 1076
    assert len(folds) == 10 and {r["video_id"] for r in index} <= allowed
    assert [r["row_index"] for r in index] == list(range(len(index)))
    assert [w["window_index"] for w in windows] == list(range(len(windows)))
    assert len(local["background_indices"]) == 5306 and len(joint["background_windows"]) == 1748
    assert sum(bool(e["window_positive_indices"]) for e in events) == 886
    for e in events:
        bag = local["bags"][e["local_bag_index"]]
        assert e["event_id"] == bag["event_id"] and e["class_id"] == bag["class_id"]
        assert e["local_rows"] == bag["indices"] and e["local_rows"]
        for pi in e["window_positive_indices"]:
            p = joint["positive_windows"][pi]
            assert p["event_id"] == e["event_id"] and p["class_id"] == e["class_id"]
    for fold in folds:
        assert set(fold["train_video_ids"]).isdisjoint(fold["held_out_video_ids"])
        assert set(fold["train_video_ids"]) | set(fold["held_out_video_ids"]) == allowed
        assert all(index[i]["camera_family"] != fold["held_out_family"] for i in fold["train_rows"])
        assert all(index[i]["camera_family"] == fold["held_out_family"] for i in fold["held_out_rows"])
        membership(events, windows, joint, fold)
    return manifest, sources, index, windows, events, local, joint, folds


def membership(events, windows, joint, fold):
    event_rows = [events[i] for i in fold["train_joint_event_indices"]]
    local_rows = {i for e in event_rows for i in e["local_rows"]} | set(fold["train_background_indices"])
    positive = [pi for e in event_rows for pi in e["window_positive_indices"]]
    window_indices = {joint["positive_windows"][pi]["window_index"] for pi in positive} | set(fold["train_background_windows"])
    legal = sorted(local_rows | {i for wi in window_indices for i in windows[wi]["member_rows"]})
    assert legal == fold["normalization_rows"] and set(legal) <= set(fold["train_rows"])
    assert not set(legal) & set(fold["held_out_rows"])
    assert not window_indices & set(fold["held_out_window_indices"])
    assert len(positive) == len(set(positive)) and event_rows
    return dict(fold=fold, normalization_rows=legal, normalization_membership_sha256=membership_sha(legal),
        training_local_events=len(event_rows), training_window_events=sum(bool(e["window_positive_indices"]) for e in event_rows),
        training_positive_window_indices=positive, training_window_indices=sorted(window_indices))


def prepare_plan(dataset):
    cfg = configuration()
    _, sources, index, windows, events, local, joint, folds = load_dataset(dataset)
    planned = []
    for fold in folds:
        member = membership(events, windows, joint, fold)
        planned.append(dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
            train_video_ids=fold["train_video_ids"], held_out_video_ids=fold["held_out_video_ids"],
            local_events=member["training_local_events"], window_events=member["training_window_events"],
            positive_windows=len(member["training_positive_window_indices"]),
            local_background_rows=len(fold["train_background_indices"]), background_windows=len(fold["train_background_windows"]),
            normalization_rows=len(member["normalization_rows"]), normalization_membership_sha256=member["normalization_membership_sha256"],
            held_out_rows=len(fold["held_out_rows"]), held_out_windows=len(fold["held_out_window_indices"])))
    return dict(prepared=True, protocol_sha256=sha(EXP / "protocol.json"), configuration=cfg,
        dataset_manifest_sha256=sha(dataset / "manifest.json"), folds=planned,
        candidate_sources={k: dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for k, p in sources.items()},
        candidates=len(index), windows=len(windows), physical_events=len(events),
        total_window_events=sum(bool(e["window_positive_indices"]) for e in events),
        normalization="Outer training legal local and window supervision union; no OOF features",
        training_fits=0, optimizer_steps=0, evaluation_runs=0, public15_used=False, protected33_used=False)


def batch_losses(model, x, z, events, local_background, window_background, windows, joint):
    import numpy as np
    import torch
    positive = [joint["positive_windows"][pi] for e in events for pi in e["window_positive_indices"]]
    active_windows = [p["window_index"] for p in positive] + window_background
    selected = sorted({i for e in events for i in e["local_rows"]} | set(local_background) |
        {i for wi in active_windows for i in windows[wi]["member_rows"]})
    remap = {i: j for j, i in enumerate(selected)}
    embeddings = model.encode(x[selected], z[selected])
    local_logits = model.local_logits(embeddings)
    local_logp = torch.log_softmax(local_logits, dim=-1)
    bag_width = max(len(e["local_rows"]) for e in events)
    bag_rows = np.zeros((len(events), bag_width), dtype=np.int64)
    bag_mask = np.zeros((len(events), bag_width), dtype=bool)
    for i, event in enumerate(events):
        count = len(event["local_rows"])
        bag_rows[i, :count] = [remap[j] for j in event["local_rows"]]
        bag_mask[i, :count] = True
    classes = torch.tensor([e["class_id"] for e in events], dtype=torch.long)
    bag_logp = local_logp[torch.from_numpy(bag_rows), classes[:, None]].masked_fill(~torch.from_numpy(bag_mask), -torch.inf)
    local_event_loss = -bag_logp.max(dim=1).values.mean()
    local_background_loss = -local_logp[[remap[i] for i in local_background], 2].mean() if local_background else local_logits.sum()*0
    local_loss = .5*(local_event_loss + local_background_loss)
    members = [[remap[i] for i in windows[wi]["member_rows"]] for wi in active_windows]
    window_logp = torch.log_softmax(model.window_logits(embeddings, local_logits, members), dim=-1)
    represented = [e for e in events if e["window_positive_indices"]]
    if positive:
        width = max(len(m) for m in members[:len(positive)])
        padded = np.zeros((len(positive), width), dtype=np.int64)
        member_mask = np.zeros_like(padded, dtype=bool)
        target_mask = np.zeros_like(padded, dtype=bool)
        for i, p in enumerate(positive):
            count = len(members[i])
            padded[i, :count] = members[i]
            member_mask[i, :count] = True
            targets = set(p["positive_rows"])
            target_mask[i, :count] = [r in targets for r in windows[p["window_index"]]["member_rows"]]
        kinds = torch.tensor([p["class_id"] for p in positive], dtype=torch.long)
        event_ids = torch.tensor([i for i,e in enumerate(represented) for _ in e["window_positive_indices"]], dtype=torch.long)
        location = model.location(embeddings)
        gathered = location[torch.from_numpy(padded)].gather(2, kinds[:,None,None].expand(-1,width,1)).squeeze(-1)
        location_nll = torch.logsumexp(gathered.masked_fill(~torch.from_numpy(member_mask), -torch.inf), dim=1) - \
            torch.logsumexp(gathered.masked_fill(~torch.from_numpy(target_mask), -torch.inf), dim=1)
        presence_ce = -window_logp[torch.arange(len(positive)), kinds]
        event_counts = torch.bincount(event_ids, minlength=len(represented)).to(window_logp.dtype)
        presence_loss = (window_logp.new_zeros(len(represented)).index_add(0,event_ids,presence_ce)/event_counts).mean()
        location_loss = (window_logp.new_zeros(len(represented)).index_add(0,event_ids,location_nll)/event_counts).mean()
        joint_event_loss = presence_loss + location_loss
    else:
        presence_loss = location_loss = joint_event_loss = local_logits.sum()*0
    window_background_loss = -window_logp[len(positive):,2].mean() if window_background else local_logits.sum()*0
    joint_loss = .5*(joint_event_loss + window_background_loss)
    loss = joint_loss + .5*local_loss
    return loss, dict(local_event=float(local_event_loss.detach()), local_background=float(local_background_loss.detach()),
        joint_presence=float(presence_loss.detach()), joint_location=float(location_loss.detach()),
        joint_background=float(window_background_loss.detach()), local_events=len(events),
        represented_events=len(represented), local_background_rows=len(local_background),
        background_windows=len(window_background), encoded_rows=len(selected), total=float(loss.detach()))


def fit_fold(sequence, summary, windows, events, joint, fold, cfg, out, base):
    import numpy as np
    import torch
    from event_joint_v001.model import JointEventModel
    out.mkdir(parents=True, exist_ok=False)
    member = membership(events, windows, joint, fold)
    save(out / "membership.json", member)
    legal = member["normalization_rows"]
    norm = dict(sequence=base.normalization.fit_statistics(sequence[legal], "tcn"),
        summary=base.trajectory_features.fit_statistics(summary[legal]))
    save(out / "normalization.json", norm)
    x = torch.from_numpy(base.normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(base.trajectory_features.transform(summary, norm["summary"]))
    train = cfg["training"]
    torch.manual_seed(train["seed"])
    rng = np.random.default_rng(train["seed"])
    model = JointEventModel().cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"], weight_decay=train["weight_decay"])
    train_events = [events[i] for i in fold["train_joint_event_indices"]]
    local_bg = np.asarray(fold["train_background_indices"], dtype=np.int64)
    window_bg = np.asarray(fold["train_background_windows"], dtype=np.int64)
    batches = math.ceil(len(train_events)/train["event_batch_size"])
    encoded_rows, start = 0, time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, train["epochs"]+1):
            tick = time.perf_counter()
            order = rng.permutation(len(train_events))
            local_background_batches = np.array_split(rng.permutation(local_bg), batches)
            window_background_batches = np.array_split(rng.permutation(window_bg), batches)
            sums, counts = defaultdict(float), Counter()
            for batch, offset in enumerate(range(0,len(train_events),train["event_batch_size"])):
                chosen = [train_events[i] for i in order[offset:offset+train["event_batch_size"]]]
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = batch_losses(model,x,z,chosen,local_background_batches[batch].tolist(),
                    window_background_batches[batch].tolist(),windows,joint)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite joint event loss")
                loss.backward()
                optimizer.step()
                for name, count in (("local_event","local_events"),("local_background","local_background_rows"),
                    ("joint_presence","represented_events"),("joint_location","represented_events"),("joint_background","background_windows")):
                    sums[name] += metrics[name]*metrics[count]
                    counts[name] += metrics[count]
                sums["total"] += metrics["total"]
                encoded_rows += metrics["encoded_rows"]
            result = dict(epoch=epoch,**{k:sums[k]/counts[k] if counts[k] else 0. for k in counts},
                total_loss_batch_mean=sums["total"]/batches,epoch_seconds=time.perf_counter()-tick)
            log.write(json.dumps(result)+"\n")
            log.flush()
            if epoch%20 == 0:
                print(f"fold {fold['fold_id']} epoch {epoch}/{train['epochs']}, elapsed {time.perf_counter()-start:.1f}s",flush=True)
    fit_seconds = time.perf_counter()-start
    model.eval()
    held = np.asarray(fold["held_out_rows"],dtype=np.int64)
    held_windows = np.asarray(fold["held_out_window_indices"],dtype=np.int64)
    held_local = {int(i):j for j,i in enumerate(held)}
    with torch.inference_mode():
        tick = time.perf_counter()
        embeddings = torch.cat([model.encode(x[chunk],z[chunk]) for chunk in np.array_split(held,max(1,math.ceil(len(held)/512)))])
        encode_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        local_logits = model.local_logits(embeddings)
        locations = model.location(embeddings).numpy()
        local_and_location_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        presence_logits = torch.cat([model.window_logits(embeddings,local_logits,
            [[held_local[i] for i in windows[wi]["member_rows"]] for wi in chunk])
            for chunk in np.array_split(held_windows,max(1,math.ceil(len(held_windows)/512)))])
        probabilities = torch.softmax(presence_logits,-1).numpy()
        presence_seconds = time.perf_counter()-tick
        local_logits, presence_logits = local_logits.numpy(),presence_logits.numpy()
    torch.save(dict(model_state_dict=model.state_dict(),seed=train["seed"],epoch=epoch,
        architecture="JointEventModel",classes=["table_contact","racket_hit","background"],
        location_classes=["table_contact","racket_hit"],held_out_family=fold["held_out_family"]),out/"model.pt")
    for name,value in (("local_logits",local_logits),("location_logits",locations),
        ("presence_logits",presence_logits),("presence_probabilities",probabilities)):
        np.save(out/("held_out_"+name+".npy"),value)
    receipt = dict(fold_id=fold["fold_id"],held_out_family=fold["held_out_family"],epochs=epoch,
        training_local_events=len(train_events),training_window_events=member["training_window_events"],
        training_positive_windows=len(member["training_positive_window_indices"]),
        local_background_rows=len(local_bg),background_windows=len(window_bg),normalization_rows=len(legal),
        normalization_membership_sha256=member["normalization_membership_sha256"],
        optimizer_steps=epoch*batches,encoded_training_rows_across_batches=encoded_rows,fit_seconds=fit_seconds,
        held_out_rows=len(held),held_out_windows=len(held_windows),held_out_encode_seconds=encode_seconds,
        held_out_local_and_location_seconds=local_and_location_seconds,held_out_presence_seconds=presence_seconds,
        held_out_model_seconds=encode_seconds+local_and_location_seconds+presence_seconds,
        model_sha256=sha(out/"model.pt"),normalization_sha256=sha(out/"normalization.json"),
        membership_sha256=sha(out/"membership.json"),parameters=sum(p.numel() for p in model.parameters()))
    save(out/"fit_result.json",receipt)
    return held,held_windows,local_logits,locations,presence_logits,probabilities,receipt


def event_changes(after,before):
    missed_after,missed_before = set(after["missed_event_ids"]),set(before["missed_event_ids"])
    return dict(recovered_event_ids=sorted(missed_before-missed_after),lost_event_ids=sorted(missed_after-missed_before))


def evaluate(out,index,windows,presence,locations,base):
    from event_window_v001.selection import select_window_events
    allowed = sorted(read(ALLOWED)["video_ids"])
    timeline_path = base.RESERVOIR / "training/timeline.json"
    timeline = read(timeline_path)
    assert {r["clip_id"] for r in timeline["clips"]} == set(allowed)
    scorer = module("joint_event_evaluator",base.SCORER)
    previous = read(WINDOW/"runs/lofo_v001/report.json")["evaluation"]
    assert sha(base.SCORER) == previous["evaluator_sha256"] and sha(timeline_path) == previous["timeline_sha256"]
    candidates_by_video,windows_by_video = defaultdict(list),defaultdict(list)
    for r in index: candidates_by_video[r["video_id"]].append(r)
    for w in windows: windows_by_video[w["video_id"]].append(w)
    predictions,decoding = [],[]
    tick = time.perf_counter()
    for vid in allowed:
        begin = time.perf_counter()
        rows,vid_windows = candidates_by_video[vid],windows_by_video[vid]
        if rows:
            remap = {r["row_index"]:i for i,r in enumerate(rows)}
            local_rows = [dict(r,row_index=i) for i,r in enumerate(rows)]
            local_windows = [dict(w,center_row_index=remap[w["center_row_index"]],
                member_rows=[remap[i] for i in w["member_rows"]]) for w in vid_windows]
            chosen = select_window_events(local_rows,local_windows,
                presence[[w["window_index"] for w in vid_windows]],locations[[r["row_index"] for r in rows]],minimum_separation_seconds=.08)
            predictions.extend(dict(clip_id=vid,native_frame_id=p["frame_id"],**p) for p in chosen)
        else:
            chosen=[]
        decoding.append(dict(video_id=vid,candidates=len(rows),windows=len(vid_windows),selected=len(chosen),seconds=time.perf_counter()-begin))
    selection_seconds = time.perf_counter()-tick
    controls = dict(p1=base.PREVIOUS/"parent",previous_complete_2d=OLD/"runs/lofo_v001/evaluation/full_pool",
        window=WINDOW/"runs/lofo_v001/evaluation/window_events",union=WINDOW/"runs/complete_union_v001")
    arms = {name:read(path/"predictions.json") for name,path in controls.items()}
    arms["joint_events"] = predictions
    reports,details = {},{}
    for arm,rows in arms.items():
        save(out/arm/"predictions.json",rows)
        reports[arm],details[arm] = {},{}
        for label,tol in (("strict",0.),("tolerance40ms",.04)):
            result = scorer.evaluate(timeline,rows,tol)
            assert result["eligible_positive_events"] == 680
            save(out/arm/(label+".json"),result)
            reports[arm][label] = base.compact(result)
            details[arm][label] = result
            if arm in controls:
                original=read(controls[arm]/(label+".json"))
                assert result["metrics_on_evaluable_regions"] == original["metrics_on_evaluable_regions"]
                assert result["matching"] == original["matching"]
    changes = {label:{name:event_changes(details["joint_events"][label],details[name][label])
        for name in controls} for label in ("strict","tolerance40ms")}
    save(out/"matched_event_changes.json",changes)
    recovered = set(details["window"]["strict"]["missed_event_ids"])-set(details["union"]["strict"]["missed_event_ids"])
    assert len(recovered)==51
    retained = sorted(recovered-set(details["joint_events"]["strict"]["missed_event_ids"]))
    old_keys = {(p["clip_id"],p["native_frame_id"]) for p in details["window"]["strict"]["event_outcomes"]}
    introduced_fp = [p for p in details["union"]["strict"]["event_outcomes"]
        if p["assessment"]=="fp_in_evaluable_range" and (p["clip_id"],p["native_frame_id"]) not in old_keys]
    assert len(introduced_fp)==47
    new_by_key = {(p["clip_id"],p["native_frame_id"]):p for p in details["joint_events"]["strict"]["event_outcomes"]}
    accepted_fp = [dict(clip_id=p["clip_id"],native_frame_id=p["native_frame_id"],
        new_assessment=new_by_key[(p["clip_id"],p["native_frame_id"])]["assessment"])
        for p in introduced_fp if (p["clip_id"],p["native_frame_id"]) in new_by_key]
    targeted = dict(union_recovered_events=51,retained_recovered_events=len(retained),retained_event_ids=retained,
        lost_recovered_event_ids=sorted(recovered-set(retained)),union_introduced_fp_frames=47,
        accepted_introduced_fp_frames=len(accepted_fp),accepted_frame_assessments=dict(Counter(p["new_assessment"] for p in accepted_fp)),
        accepted_frames=accepted_fp,identity_caveat="Exact previous frame and deterministic matching identities only; shifting an FP frame does not prove the erroneous event was removed")
    save(out/"targeted_union_changes.json",targeted)
    save(out/"decoding_cost.json",dict(seconds=selection_seconds,per_video=decoding,scope="Cached OOF selection; excludes video/detector and feature extraction"))
    return dict(arms=reports,controls_metric_and_matching_exact=True,
        matched_changes={label:{name:{k:len(v) for k,v in row.items()} for name,row in byname.items()} for label,byname in changes.items()},
        targeted_union_changes={k:v for k,v in targeted.items() if k not in ("retained_event_ids","lost_recovered_event_ids","accepted_frames")},
        selection_seconds=selection_seconds,zero_candidate_videos=sorted(vid for vid in allowed if not candidates_by_video[vid]),
        evaluator_sha256=sha(base.SCORER),timeline_sha256=sha(timeline_path),full_video_inference_fps=None,
        official_score=None,independent_generalization=False)


class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,value):
        for stream in self.streams: stream.write(value)
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-plan",action="store_true")
    action.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.output.exists(): raise ValueError("Preserve existing evidence; use a new output path")
    if args.prepare_plan:
        plan=prepare_plan(args.dataset)
        save(args.output,plan)
        print(json.dumps(dict(prepared=True,folds=len(plan["folds"]),events=plan["physical_events"],fits=0)),flush=True)
        return
    out=args.output
    out.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1,fits_completed=0)
    save(out/"run_status.json",status)
    (out/"pid.txt").write_text(str(os.getpid())+"\n",encoding="ascii")
    tick=time.perf_counter()
    with (out/"console.log").open("x",encoding="utf-8") as log:
      with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            import numpy as np
            import torch
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            base=module("joint_training_feature_helpers",OLD/"code/train_event_decisions.py")
            sys.path.insert(0,str(RUNTIME))
            cfg=configuration()
            manifest,sources,index,windows,events,local,joint,folds=load_dataset(args.dataset)
            save(out/"training_plan.json",prepare_plan(args.dataset))
            source_paths=[Path(__file__),EXP/"protocol.json",OLD/"code/train_event_decisions.py",ALLOWED,
                *sorted((RUNTIME/"event_joint_v001").glob("*.py")),RUNTIME/"event_window_v001/selection.py",
                *[OLD/"versions/v001/participant/pingpang/participant/event_decision_v001"/n for n in ("normalization.py","trajectory_features.py")]]
            save(out/"source_seal.json",dict(sources_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in source_paths},
                dataset_manifest_sha256=sha(args.dataset/"manifest.json"),torch_version=torch.__version__,python=sys.version))
            save(out/"effective_configuration.json",cfg)
            with np.load(sources["features"],allow_pickle=False) as archive:
                sequence,summary=archive["sequence"],archive["summary"]
            assert sequence.shape==(8466,15,23) and summary.shape==(8466,44)
            presence=np.full((8466,3),np.nan,dtype=np.float32)
            presence_logits=np.full_like(presence,np.nan)
            local_logits=np.full_like(presence,np.nan)
            locations=np.full((8466,2),np.nan,dtype=np.float32)
            seen_rows,seen_windows=np.zeros(8466,dtype=np.int32),np.zeros(8466,dtype=np.int32)
            receipts=[]
            for fold in folds:
                held,held_windows,loc_logits,loc,win_logits,probs,receipt=fit_fold(sequence,summary,windows,events,joint,fold,cfg,out/"folds"/f"{fold['fold_id']:02d}",base)
                local_logits[held],locations[held]=loc_logits,loc
                presence_logits[held_windows],presence[held_windows]=win_logits,probs
                seen_rows[held]+=1
                seen_windows[held_windows]+=1
                receipts.append(receipt)
                status["fits_completed"]+=1
                save(out/"run_status.json",status)
                print(f"fold {fold['fold_id']} complete: {receipt['fit_seconds']:.1f}s",flush=True)
            assert np.all(seen_rows==1) and np.all(seen_windows==1)
            for name,array in (("local_logits",local_logits),("location_logits",locations),("presence_logits",presence_logits),("presence_probabilities",presence)):
                assert np.isfinite(array).all()
                np.save(out/("oof_"+name+".npy"),array)
            evaluation=evaluate(out/"evaluation",index,windows,presence,locations,base)
            report=dict(protocol_sha256=sha(EXP/"protocol.json"),dataset_manifest_sha256=sha(args.dataset/"manifest.json"),
                source_seal_sha256=sha(out/"source_seal.json"),fits=receipts,evaluation=evaluation,
                training_fits=len(receipts),final_full121_fit=False,public15_used=False,protected33_used=False,network_calls=0)
            save(out/"report.json",report)
            save(EXP/"analysis/comparison_v001.json",report)
            status.update(completed=True,exit_code=0)
            print(json.dumps({a:r["strict"]["metrics"] for a,r in evaluation["arms"].items()}),flush=True)
        except BaseException:
            status["error"]=traceback.format_exc()
            traceback.print_exc()
            raise
        finally:
            status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
            save(out/"run_status.json",status)
            (out/"exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")


if __name__=="__main__":
    main()

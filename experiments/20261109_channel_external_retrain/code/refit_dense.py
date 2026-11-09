"""Refit the existing dense event head with matched 121 training steps.

The original trainer owns initialization, order, optimization, normalization and
loss. Only the touch-event members of a fixed share of batches are substituted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np


EXP = Path(__file__).resolve().parents[1]
EXPS = EXP.parent
PRIOR = EXPS / "20261108_channel_event_adaptation"
REFERENCE = PRIOR / "runs/deployment_v001/dense"
PACKED = EXPS / "20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang"
PACKED_DENSE = PACKED / "participant/weights/channel_adaptation_v001/dense"
MIX_SEED = 20261104
TOUCH_SLOTS_PER_REPLACEMENT = 4


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_inputs():
    deployment = import_file("prior_channel_deployment", PRIOR / "code/fit_deployment.py")
    trainer = deployment.trainer()
    plan = trainer.read(deployment.PLAN)
    assert trainer.TRAINING == plan["configuration"]
    for name, expected in plan["source_sha256"].items():
        assert trainer.sha(trainer.ROOT / name) == expected, name
    _, manifest, index, windows, supervision, _, sequence, summary = trainer.load_dataset(
        deployment.DATASET, "dense")
    fold = deployment.full_fold(trainer, "dense", index, supervision)
    assert fold == plan["fits"]["dense"]["fold"]
    groups, background, _ = trainer.membership("dense", index, windows, supervision, fold)
    norm, membership, _ = deployment.old_assets(trainer, "dense")
    reference = trainer.read(REFERENCE / "fit_result.json")
    assert reference["plan_sha256"] == trainer.sha(deployment.PLAN)
    assert trainer.sha(norm) == reference["normalization_sha256"]
    assert trainer.sha(REFERENCE / "normalization.json") == trainer.sha(PACKED_DENSE / "normalization.json") == trainer.sha(norm)
    assert trainer.sha(REFERENCE / "model.pt") == trainer.sha(PACKED_DENSE / "model.pt") == reference["model_sha256"]
    assert reference["optimizer_steps"] == plan["fits"]["dense"]["planned_optimizer_steps"] == 1520
    frozen = dict(plan_sha256=trainer.sha(deployment.PLAN), dataset_sha256=manifest["output_sha256"],
                  model_sha256=reference["model_sha256"], normalization_sha256=trainer.sha(norm),
                  events=len(groups), event_classes=dict(Counter(str(g["class_id"]) for g in groups)),
                  background={key: len(value) for key, value in background.items()},
                  steps=reference["optimizer_steps"], training=trainer.TRAINING)
    return trainer, frozen, (index, windows, supervision, fold, sequence, summary), (norm, membership), groups


class SourceMixer:
    def __init__(self, external):
        self.rng = np.random.default_rng(MIX_SEED)
        self.by_source = defaultdict(list)
        for event in external:
            self.by_source[event["source"]].append(event)
        if not self.by_source:
            raise ValueError("No external events available for the fixed blend")
        self.sources = sorted(self.by_source)
        self.source_queue = deque()
        self.event_queues = {source: deque() for source in self.sources}
        self.carry = self.original_touch_slots = self.batch_count = 0
        self.visited_121 = set()
        self.source_visits = Counter()
        self.event_visits = Counter()
        self.schedule = hashlib.sha256()

    def draw(self):
        if not self.source_queue:
            self.source_queue.extend(self.rng.permutation(self.sources).tolist())
        source = self.source_queue.popleft()
        queue = self.event_queues[source]
        if not queue:
            queue.extend(self.rng.permutation(len(self.by_source[source])).tolist())
        return self.by_source[source][queue.popleft()]

    def blend(self, events):
        touch = [i for i, event in enumerate(events) if event["class_id"] == 0]
        self.original_touch_slots += len(touch)
        count, self.carry = divmod(self.carry + len(touch), TOUCH_SLOTS_PER_REPLACEMENT)
        selected = list(events)
        changes = []
        positions = sorted(self.rng.choice(touch, size=count, replace=False).tolist()) if count else []
        for pos in positions:
            event = self.draw()
            selected[pos] = event
            self.source_visits[event["source"]] += 1
            key = (event["video_id"], event["physical_event_id"])
            self.event_visits[key] += 1
            changes.append([pos, *key])
        self.visited_121.update((event["video_id"], event["physical_event_id"])
                                for pos, event in enumerate(events) if pos not in positions)
        self.schedule.update((json.dumps(changes, separators=(",", ":")) + "\n").encode())
        self.batch_count += 1
        return selected


def captured_inputs(path, member, build_dual_inputs, replace_observations):
    clip = json.loads(path.read_text(encoding="utf-8-sig"))
    video = clip["video"]
    assert video["clip_id"] == member["video_id"]
    assert all(video[k] == member[k] for k in ("width", "height", "frame_count", "media_sha256"))
    pts = np.asarray(video["pts_seconds"])
    assert len(pts) == video["frame_count"] and np.isfinite(pts).all() and (np.diff(pts) > 0).all()
    original = clip["observations"]
    augmented, _ = replace_observations(video, original, clip["channels"])
    return video, build_dual_inputs(video, original, augmented, clip["candidates"])


def prepare(split_path, capture, output):
    trainer, frozen, (base_index, *_), _, _ = base_inputs()
    split = trainer.read(split_path)
    members = {row["video_id"]: row for row in split["videos"]}
    assert len(split["videos"]) == len(members) == 130
    assert not set(members).intersection(trainer.read(trainer.ALLOW)["video_ids"])
    groups_by_role = defaultdict(set)
    for row in members.values():
        assert row["role"] in ("train", "heldout")
        groups_by_role[row["role"]].add(row["group"])
    assert groups_by_role["train"] and groups_by_role["heldout"]
    assert not groups_by_role["train"] & groups_by_role["heldout"]
    captures = {p.stem: p for p in (capture / "captures").glob("*.json")}
    required = {vid for vid, row in members.items() if row["role"] == "train" and row["events"]}
    if set(captures) - members.keys() or required - captures.keys():
        raise ValueError("Missing training captures or unexpected external video IDs")

    sys.path.insert(0, str(PACKED))
    from participant.channel_adaptation_v001.inputs import build_dual_inputs
    from participant.channel_adaptation_v001.selector import replace_observations

    builder = import_file("prior_paired_builder", PRIOR / "code/build_dataset.py")
    feature_packages = ("channel_adaptation_v001", "dense_context_v001", "event_decision_v001", "event_window_v001")
    feature_sources = [Path(builder.__file__)]
    for package in feature_packages:
        feature_sources.extend(sorted((PACKED / "participant" / package).glob("*.py")))
    target = dict(index=[], sequence=[], summary=[], windows=[])
    external, uncovered = [], []
    hashes = {}
    requested = 0
    for vid, member in sorted(members.items()):
        if member["role"] != "train" or not member["events"]:
            continue
        path = captures[vid]
        hashes[vid] = trainer.sha(path)
        video, inputs = captured_inputs(path, member, build_dual_inputs, replace_observations)
        rows = {}
        for view in trainer.VIEWS:
            rows[view] = builder.append_view(target, view, *inputs[view][:4], video, member["group"])
        event_ids, used = set(), set()
        for event in member["events"]:
            requested += 1
            event_id = event["event_id"]
            lo, hi = event["frame_interval"]
            assert event_id not in event_ids and 0 <= lo <= hi < video["frame_count"]
            event_ids.add(event_id)
            variants = []
            for view, view_rows in rows.items():
                indices = [row["row_index"] for row in view_rows if lo <= row["native_frame"] <= hi]
                if not indices:
                    continue
                if used.intersection(indices):
                    raise ValueError(f"{vid}: external training event intervals share a candidate")
                used.update(indices)
                variants.append(dict(view=view, indices=indices, class_id=0))
            if variants:
                external.append(dict(source=member["group"], video_id=vid, physical_event_id=event_id,
                                     class_id=0, frame_interval=[lo, hi], variants=variants))
            else:
                uncovered.append(dict(video_id=vid, group=member["group"], event_id=event_id,
                                      frame_interval=[lo, hi]))
    if not external:
        raise ValueError("No permitted external event contains an actual candidate")
    offset = len(base_index)
    for event in external:
        for variant in event["variants"]:
            variant["indices"] = [offset + i for i in variant["indices"]]
    windows = [dict(member_rows=[offset + i for i in w["member_rows"]]) for w in target["windows"]]
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "external_features.npz", sequence=np.concatenate(target["sequence"]),
                        summary=np.concatenate(target["summary"]))
    trainer.save(output / "external_membership.json", dict(events=external, windows=windows, uncovered=uncovered))
    result = dict(base=frozen, source_sha256=trainer.sha(Path(__file__)), split_sha256=trainer.sha(split_path),
                  feature_sources_sha256={trainer.relative(p): trainer.sha(p) for p in feature_sources},
                  capture_sha256=hashes, missing_nontraining_captures=sorted(members.keys() - captures.keys()),
                  requested_external_events=requested,
                  represented_external_events=len(external), unavailable_external_events=len(uncovered),
                  sources={k: n for k, n in sorted(Counter(e["source"] for e in external).items())},
                  external_feature_rows=len(windows), mix_seed=MIX_SEED, touch_slots_per_replacement=TOUCH_SLOTS_PER_REPLACEMENT,
                  feature_sha256=trainer.sha(output / "external_features.npz"),
                  membership_sha256=trainer.sha(output / "external_membership.json"))
    trainer.save(output / "prepare_receipt.json", result)
    print({k: result[k] for k in ("requested_external_events", "represented_external_events", "unavailable_external_events", "external_feature_rows")})


def execute(prepared, output):
    import torch

    trainer, frozen, (index, windows, supervision, fold, sequence, summary), (norm, member), original_groups = base_inputs()
    receipt = trainer.read(prepared / "prepare_receipt.json")
    assert receipt["base"] == frozen and receipt["source_sha256"] == trainer.sha(Path(__file__))
    assert receipt["mix_seed"] == MIX_SEED and receipt["touch_slots_per_replacement"] == TOUCH_SLOTS_PER_REPLACEMENT
    assert receipt["feature_sha256"] == trainer.sha(prepared / "external_features.npz")
    assert receipt["membership_sha256"] == trainer.sha(prepared / "external_membership.json")
    external = trainer.read(prepared / "external_membership.json")
    with np.load(prepared / "external_features.npz", allow_pickle=False) as features:
        sequence = np.concatenate((sequence, features["sequence"]))
        summary = np.concatenate((summary, features["summary"]))
    windows += external["windows"]
    assert len(windows) == len(sequence) == len(summary)
    mixer = SourceMixer(external["events"])
    original_batch = trainer.dense_batch

    def mixed_batch(model, x, z, inputs, groups, bg, loss_module):
        return original_batch(model, x, z, inputs, mixer.blend(groups), bg, loss_module)

    def no_held_forward(model, kind, x, z, windows, selected_fold, directory):
        assert not selected_fold["held_out_rows"]
        trainer.save(directory / "held_out.npz", dict(evaluation_performed=False))
        return {}

    trainer.dense_batch = mixed_batch
    trainer.old_normalization = lambda kind, selected_fold: (norm, member)
    trainer.predict_held = no_held_forward
    torch.set_num_threads(trainer.TRAINING["threads"])
    torch.set_num_interop_threads(trainer.TRAINING["interop_threads"])
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(state="running", pid=os.getpid(), command=sys.argv,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  prepared_sha256=trainer.sha(prepared / "prepare_receipt.json"))
    trainer.save(output / "run_status.json", status)
    try:
        _, result = trainer.fit_fold("dense", sequence, summary, index, windows, supervision, fold,
                                     output / "fit", trainer.runtime_modules())
        (output / "fit/held_out.npz").rename(output / "fit/no_evaluation.json")
        assert mixer.batch_count == result["optimizer_steps"] == frozen["steps"]
        assert mixer.visited_121 == {(g["video_id"], g["physical_event_id"]) for g in original_groups}
        assert sum(mixer.event_visits.values()) == mixer.original_touch_slots // TOUCH_SLOTS_PER_REPLACEMENT
        assert result["normalization_sha256"] == frozen["normalization_sha256"]
        result.update(control=frozen, prepare_receipt_sha256=status["prepared_sha256"],
                      training_environment=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
                      original_touch_slots=mixer.original_touch_slots,
                      external_touch_slots=sum(mixer.event_visits.values()),
                      used_external_events=len(mixer.event_visits), external_source_visits=dict(mixer.source_visits),
                      external_event_visits=[dict(video_id=v, event_id=e, visits=n)
                                             for (v, e), n in sorted(mixer.event_visits.items())],
                      mixture_schedule_sha256=mixer.schedule.hexdigest(), original_events_seen=len(mixer.visited_121),
                      checkpoint_selection="fixed epoch 80", public15_used=False, protected33_used=False)
        trainer.save(output / "training_receipt.json", result)
        status.update(state="completed", exit_code=0)
    except Exception:
        status.update(state="failed", exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        trainer.save(output / "run_status.json", status)
        (output / "exit_code.txt").write_text(f'{status["exit_code"]}\n', encoding="ascii")


def check():
    trainer, frozen, (index, windows, supervision, fold, *_), _, original = base_inputs()
    _, background, _ = trainer.membership("dense", index, windows, supervision, fold)
    synthetic = [dict(video_id=f"fixture_{i}", physical_event_id=str(i), source=f"group_{i % 3}", class_id=0)
                 for i in range(9)]
    mixer = SourceMixer(synthetic)
    rng = np.random.default_rng(trainer.TRAINING["seed"])
    for _ in range(trainer.TRAINING["epochs"]):
        order = rng.permutation(len(original))
        for view in trainer.VIEWS:
            rng.permutation(background[view])
        for start in range(0, len(original), trainer.TRAINING["event_batch_size"]):
            batch = [original[i] for i in order[start:start + trainer.TRAINING["event_batch_size"]]]
            assert [e["class_id"] for e in batch] == [e["class_id"] for e in mixer.blend(batch)]
    assert mixer.batch_count == frozen["steps"] and len(mixer.visited_121) == frozen["events"]
    assert max(mixer.source_visits.values()) - min(mixer.source_visits.values()) <= 1
    assert sum(mixer.event_visits.values()) == mixer.original_touch_slots // TOUCH_SLOTS_PER_REPLACEMENT
    print(json.dumps(dict(ok=True, training_runs=0, verified_control=frozen, simulated_mix_slots=sum(mixer.event_visits.values()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--split", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.prepare and args.split and args.capture and args.output:
        prepare(args.split, args.capture, args.output)
    elif args.execute and args.prepared and args.output:
        execute(args.prepared, args.output)
    else:
        parser.error("--prepare requires --split, --capture, --output; --execute requires --prepared, --output")

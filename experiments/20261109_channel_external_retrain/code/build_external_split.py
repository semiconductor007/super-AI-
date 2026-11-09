"""Seal source membership and event supervision before the external comparison."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile


EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[1]
PRIOR = ROOT / "experiments/20261109_external130_fixed_comparison"
LABELS = PRIOR / "runs/labels_v006"
DEV_ALLOW = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
DEV_MEDIA = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/videos.json"
SPLIT_ID = "channel_external_source_holdout_v001"
OVERLAP_GROUP = "match50"
OVERLAP_CLIPS = ("EXT_RV2_007", "EXT_RV2_055")
OVERLAP_EVENTS = ("EXT_RV2_007_B07", "EXT_RV2_055_B01")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def source_holdout(groups, screened):
    strata = defaultdict(list)
    for group, clips in groups.items():
        if group == OVERLAP_GROUP:
            continue
        count_screened = sum(clip in screened for clip in clips)
        quality = ("screened" if count_screened == len(clips)
                   else "flagged" if not count_screened else "mixed")
        strata[quality, len(clips)].append(group)

    pool_size = sum(map(len, strata.values()))
    quotas = {key: len(values) * 12 // pool_size for key, values in strata.items()}
    remainder = 12 - sum(quotas.values())
    remainder_order = sorted(strata, key=lambda key: (-(len(strata[key]) * 12 % pool_size), key))
    for key in remainder_order[:remainder]:
        quotas[key] += 1

    heldout = set()
    for key, values in strata.items():
        order = sorted(values, key=lambda group: sha256(f"{SPLIT_ID}:{group}".encode()).hexdigest())
        heldout.update(order[:quotas[key]])
    check(len(heldout) == 12, "expected 12 held-out source groups")
    return heldout


def main(output):
    receipt_path = PRIOR / "analysis/labels_v006_receipt.json"
    receipt = read_json(receipt_path)
    verify = {}

    def label_bytes(relative):
        data = (LABELS / relative).read_bytes()
        digest = sha256(data).hexdigest()
        check(digest == receipt["files"][relative]["sha256"], f"v006 receipt hash mismatch: {relative}")
        verify[relative] = digest
        return data

    manifest = json.loads(label_bytes("manifest.json").decode("utf-8-sig"))
    policy = json.loads(label_bytes("selection_policy.json").decode("utf-8-sig"))
    version = json.loads(label_bytes("VERSION.json").decode("utf-8-sig"))
    check(verify["manifest.json"] == version["manifest_sha256"] == policy["manifest_sha256"]
          and verify["selection_policy.json"] == version["selection_policy_sha256"],
          "v006 manifests disagree")

    source = manifest["videos"]
    annotations = {}
    for row in source:
        clip = row["video_id"]
        name = f"annotations/{clip}.json"
        annotations[clip] = json.loads(label_bytes(name).decode("utf-8-sig"))
        check(verify[name] == version["annotation_sha256"][clip] == policy["annotation_sha256"][clip],
              f"v006 annotation manifests disagree: {clip}")

    engine_name = "evaluation_tools/engine_v1.py"
    label_bytes(engine_name)
    spec = importlib.util.spec_from_file_location("external_safe_contract", LABELS / engine_name)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.validate_data(manifest, annotations, [])
    type_flags = {(clip, e["event_id"]) for clip, a in annotations.items()
                  for e in a["events"] if e.get("event_type_review_required")}
    check(type_flags == {(r["video_id"], r["event_id"]) for r in policy["type_review_event_keys"]},
          "v006 safe type flags disagree")

    dev_ids = set(read_json(DEV_ALLOW)["video_ids"])
    dev_index = read_json(DEV_MEDIA)["clips"]
    check(len(dev_ids) == len(dev_index) == 121 and dev_ids == {r["clip_id"] for r in dev_index},
          "expected exact development 121 index")
    dev_hashes = {r["media_sha256"] for r in dev_index}
    delivered = {r["sha256"] for r in source}
    source_hashes = {r["source"]["sha256"] for r in source}
    check(len(delivered) == len(source_hashes) == len(source) == 130, "duplicate external media identity")
    check(not dev_hashes.intersection(delivered | source_hashes), "external and development media SHA overlap")

    original_archive = ROOT / Path(receipt["archive"]).name
    check(file_sha(original_archive) == receipt["archive_sha256"], "v006 source archive hash mismatch")
    overlap_path = receipt["archive_root"] + "provenance/source_records/已发现片段重叠.json"
    with ZipFile(original_archive) as archive:
        overlap_bytes = archive.read(overlap_path)
    findings = json.loads(overlap_bytes.decode("utf-8-sig"))["findings"]
    check(len(findings) == 1 and findings[0]["same_underlying_continuous_footage"]
          and (findings[0]["a"], findings[0]["b"]) == OVERLAP_CLIPS
          and findings[0]["source_group"] == OVERLAP_GROUP,
          "expected one known match50 duplicate interval")

    screened = set(policy["scopes"]["camera_screened89_provisional"]["video_ids"])
    check(len(screened) == 89 and screened == {clip for clip, state in policy["video_status"].items()
                                               if state == "not_flagged_not_certified"},
          "camera screening metadata disagrees")
    groups = defaultdict(list)
    for row in source:
        clip, group = row["video_id"], row["source"]["source_group"]
        check(group == annotations[clip]["source_group"], f"source group mismatch: {clip}")
        groups[group].append(clip)
    check(len(groups) == 48 and set(groups) == set(manifest["all_source_groups"]), "expected 48 sources")
    check(set(OVERLAP_CLIPS) <= set(groups[OVERLAP_GROUP]), "known overlap split across source groups")
    heldout_groups = source_holdout(groups, screened)

    rows, counts = [], Counter()
    for original in source:
        clip = original["video_id"]
        group = original["source"]["source_group"]
        role = "heldout" if group in heldout_groups else "train"
        annotation = annotations[clip]
        unknown = [[u["start_frame"], u["end_frame_inclusive"]] for u in annotation["unknown_ranges"]]
        permitted = clip in screened and role == "train"
        n_frames = original["n_frames"]
        ignores = list(unknown) if permitted else [[0, n_frames - 1]]
        raw_positive = [e for e in annotation["events"] if e["event_type"] in engine.ORDINARY_TYPES
                        and (clip, e["event_id"]) not in type_flags]
        events = []
        if permitted:
            positives = [e for e in raw_positive if e["event_id"] != OVERLAP_EVENTS[1]]
            ignored_ids = {e["event_id"] for e in annotation["events"]} - {e["event_id"] for e in positives}
            ignores.extend(e["frame_interval"] for e in annotation["events"] if e["event_id"] in ignored_ids)
            if clip == OVERLAP_CLIPS[1]:
                ignores.append(findings[0]["approx_b_range"])
            for e in positives:
                lo, hi = e["frame_interval"]
                if any(lo <= end and start <= hi for start, end in ignores):
                    ignores.append([lo, hi])
                    continue
                events.append(dict(event_id=e["event_id"], frame_interval=[lo, hi],
                                   confidence="human_selected" if e.get("human_review") else e["confidence"]))
        if role == "heldout":
            counts["heldout_safe_events"] += len(raw_positive)
        counts["train_safe_events"] += len(events)
        counts["train_supervised_clips"] += permitted
        rows.append(dict(video_id=clip, group=group, role=role, media_sha256=original["sha256"],
                         source_sha256=original["source"]["sha256"], source_path=original["source"]["path"],
                         frame_count=n_frames, width=original["width"], height=original["height"],
                         camera_status=policy["video_status"][clip], allow_training=permitted,
                         events=events, unknown_intervals=unknown,
                         ignore_intervals=[list(p) for p in sorted(set(map(tuple, ignores)))]))

    trained_events = {e["event_id"] for row in rows for e in row["events"]}
    check(OVERLAP_EVENTS[0] in trained_events and OVERLAP_EVENTS[1] not in trained_events,
          "known duplicate must contribute exactly one train positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    plan = dict(schema=SPLIT_ID, train_groups=sorted(set(groups) - heldout_groups),
                heldout_groups=sorted(heldout_groups),
                train_clip_ids=[r["video_id"] for r in rows if r["role"] == "train"],
                heldout_clip_ids=[r["video_id"] for r in rows if r["role"] == "heldout"],
                supervision_clip_ids=[r["video_id"] for r in rows if r["allow_training"]],
                counts=dict(counts), videos=rows,
                input_sha256={"label_receipt": file_sha(receipt_path), "source_archive": receipt["archive_sha256"],
                              "overlap_note": sha256(overlap_bytes).hexdigest(),
                              "development_allowlist": file_sha(DEV_ALLOW), "development_media_index": file_sha(DEV_MEDIA),
                              **{k: verify[k] for k in ("manifest.json", "selection_policy.json", "VERSION.json", engine_name)}},
                limits=["Source groups derive from the original match manifest. Exact SHA checks cannot rule out reencoded/cropped overlap with the development sources.",
                        "Camera screening is provisional. Only screened train clips receive supervision. Heldout labels are used from the original v006 evaluator and are absent here.",
                        "Ignore intervals are closed delivered-frame intervals and exclude supervision. External data provides no racket-hit or background distinction."])
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(plan, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "sha256": file_sha(output), **counts}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "data/external_split_v001.json")
    main(parser.parse_args().output)

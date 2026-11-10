"""Freeze one no-label, half-frame ROI probe from the existing development121 cache.

This preparation performs no decode, inference, fit, label read, score read or SSH.
The bilateral line is a crop-placement device, never a contact/ball truth label.
All thresholds and sampling rules are fixed; existing output is never replaced.
"""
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
import traceback

sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/plan_v001"
SUMMARY = EXP / "analysis/plan_summary_v001.json"
PREVIOUS = ROOT / "experiments/20261107_pose_decode_channels/code/channel_fallback_replay.py"
SELECTOR = ROOT / "experiments/20261107_pose_decode_channels/versions/v001/participant/pingpang/participant/ball_channel_fallback_v001/selector.py"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
CHANNELS = ROOT / "experiments/20261107_pose_gap_runtime/runs/server_full_runtime_v001/collection_20261107T130024049993Z/extracted/runs/runtime_and_channels_v001/ball_channels/native_frame_channels.jsonl"
ALLOW = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
MEDIA_ROOT = ROOT / "experiments/20261102_research_foundation/cache/native121"
CATEGORIES = ("weak", "suspect", "control")
CONFIDENCE = .75
SUPPORT_SECONDS = .160
DISAGREEMENT_HEIGHT = .04
PER_SOURCE_CATEGORY = 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def point(value):
    if value is None:
        return None
    result = {key: float(value[key]) for key in ("x", "y", "conf")}
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError("Nonfinite detector observation")
    return result


def reliable(value):
    return value is not None and value["conf"] >= CONFIDENCE


def grouped(path, allowed):
    result = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["video_id"] not in allowed:
                raise ValueError("Input contains a video outside development121")
            result[row["video_id"]].append(row)
    if set(result) != allowed:
        raise ValueError("Input does not cover exactly development121")
    return result


def interpolate(left, right, at, pts, detections):
    fraction = (pts[at] - pts[left]) / (pts[right] - pts[left])
    return {key: detections[left][key] + fraction * (detections[right][key] - detections[left][key])
            for key in ("x", "y")}


def crop_for(reference, width, height):
    crop_w, crop_h = width // 2, height // 2
    # Round to nearest integer (ties upward), then translate without resizing.
    left = min(max(int(math.floor(reference["x"] - crop_w / 2 + .5)), 0), width - crop_w)
    top = min(max(int(math.floor(reference["y"] - crop_h / 2 + .5)), 0), height - crop_h)
    return [left, top, left + crop_w, top + crop_h]


def inside(value, crop):
    return crop[0] <= value["x"] < crop[2] and crop[1] <= value["y"] < crop[3]


def count_table(counts, families):
    return {family: {category: counts[family, category] for category in CATEGORIES} for family in families}


def protocol():
    return dict(
        scope=dict(data="development121 only; original ten source-held-out families", videos=121,
            current_deployment="CHANNEL154", original33_used=False, external130_used=False,
            public15_used=False, new_training_runs=0, labels_read=False, scores_read=False,
            preparation="local JSON/cache metadata only; selected media SHA verification, no decoding"),
        confidence_threshold=CONFIDENCE, bilateral_max_seconds_each_side=SUPPORT_SECONDS,
        disagreement_threshold_over_height=DISAGREEMENT_HEIGHT,
        observations="exact existing channel fallback selector; reliable ch1 preserved, otherwise qualified ch0/ch2 maximum peak",
        categories=dict(
            weak="augmented center None or peak < .75; needs nearest reliable left and right each within 160 ms",
            suspect="reliable augmented center differs from any other reliable same-native-frame channel by > .04H, or from nearest bilateral reliable PTS interpolation by > .04H; this is a suspicion, not an error label",
            control="reliable augmented center without either suspicious trigger; diagnostic control only"),
        center_support="native centers 1 through N-3 inclusive; all triplet frames retain original ch1 row support",
        roi=dict(size="floor(W/2) by floor(H/2); approximately 2x enlargement, no size sweep", same_triplet_crop=True,
            coordinates="integer xyxy; right/bottom exclusive; nearest-integer top-left then translated inside image",
            center="weak/suspicious: bilateral reliable PTS interpolation; control: augmented center",
            weak_suspicious_support="both nearest reliable endpoints and their linearly estimated positions at all three input PTS must be inside ROI; suspect original center is not required inside",
            control_support="all actually reliable observations in the three input frames must be inside ROI",
            exclusions="missing/too-distant bilateral support for triggered cases, or support outside fixed ROI; never widen or scan",
            interpretation="bilateral linear positions place the crop only; they are not GT, event labels or contact decisions"),
        selection=dict(per_source_per_category_maximum=PER_SOURCE_CATEGORY, overall_maximum=90,
            hash="SHA256(f'{video_id}:{center_frame}:{category}') ascending within preference tier",
            order="sorted camera families; three rounds; each round weak, suspect, control",
            diversity="prefer video not yet selected in that family; then video unused in this category; then any eligible video",
            spacing="selected center +/-3 native-frame closed intervals cannot overlap within a video; center distance >=7",
            shortage="leave unfilled; do not replace a missing category"),
        forwards=dict(fixed_arms=["same original three frames, full frame", "same original three frames, fixed ROI"],
            original_official_model=True, center_output="channel 1 only; original coordinate mapping", candidate_minimum_peak=.75),
        downstream_arms=dict(CHANNEL_CONTROL="unchanged cached CHANNEL source-held-out chain",
            FULL_WEAK="update selected weak centers only when same-batch full-frame center peak >= .75",
            ROI_WEAK="update selected weak centers only when ROI center peak >= .75",
            FULL_TRIGGERED="update selected weak and suspect centers only when same-batch full-frame center peak >= .75",
            ROI_TRIGGERED="update selected weak and suspect centers only when ROI center peak >= .75",
            full_frame_role="same-batch decoder/engine/preprocessing drift control, not another algorithm",
            controls="never change control outputs or use controls to adjust strategy",
            boundary="observations must be replayed through the same source-held-out event chain; no final accuracy/FPS claim from probe"),
        no_threshold_sweep=True, no_source_specific_rules=True,
        limitations=["Network peaks are not calibrated probabilities of correct ball localization.",
            "Selection is blind to labels, but development121 has prior development exposure.",
            "Bilateral crop placement uses future observations; online arrival/latency is not established.",
            "Changed reliable observations are an intentional analysis input intervention, not an existing reliable-preservation claim.",
            "Selected centers are a capped diagnostic sample, not exhaustive trigger coverage."])


def prepare():
    started = time.perf_counter()
    artifacts = ("plan.json", "population_by_video.json", "exclusions.jsonl", "run_status.json", "exit_code.txt")
    if any((RUN / name).exists() for name in artifacts) or SUMMARY.exists():
        raise FileExistsError("Frozen plan output already exists; refusing overwrite")
    # An archived, pre-publication metadata correction may coexist with a new seal.
    RUN.mkdir(parents=True, exist_ok=True)
    try:
        allow = read(ALLOW)["video_ids"]
        allowed = set(allow)
        assert len(allow) == len(allowed) == 121
        videos_path = RESERVOIR / "runtime/videos.json"
        observations_path = RESERVOIR / "runtime/observations.jsonl"
        folds_path = RESERVOIR / "splits/lofo_by_video.json"
        videos = {v["clip_id"]: v for v in read(videos_path)["clips"]}
        assert set(videos) == allowed
        folds = read(folds_path)["folds"]
        family_for = {}
        for fold in folds:
            for vid in fold["held_out_video_ids"]:
                assert vid not in family_for
                family_for[vid] = fold["held_out_family"]
        assert set(family_for) == allowed and len(folds) == 10
        families = sorted(set(family_for.values()))
        observations = grouped(observations_path, allowed)
        channels = grouped(CHANNELS, allowed)
        spec = importlib.util.spec_from_file_location("fixed_roi_probe_existing_channel_selector", SELECTOR)
        selector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(selector)
        assert selector.RELIABLE_THRESHOLD == CONFIDENCE
        eligible = defaultdict(list)
        raw_counts, eligible_counts = Counter(), Counter()
        excludes, diagnostics = [], []
        subtype_counts, exclusion_reasons = Counter(), Counter()
        total_frames = total_augmented_reliable = total_augmented_weak = 0
        for vid in sorted(allowed):
            video = videos[vid]
            n, pts = video["frame_count"], video["pts_seconds"]
            assert n >= 4 and len(pts) == n and all(b > a for a, b in zip(pts, pts[1:]))
            assert video["path"] == f"videos/{vid}.mp4"
            total_frames += n
            augmented, receipt = selector.replace_observations(video, observations[vid], channels[vid])
            rows = {r["native_frame"]: r for r in augmented if not r["center_is_padding"]}
            base = {r["native_frame"]: r for r in observations[vid] if not r["center_is_padding"]}
            native = {r["native_frame"]: r for r in channels[vid]}
            assert set(rows) == set(base) == set(range(n - 1)) and set(native) == set(range(n))
            detections = [point(rows[i]["detection"]) for i in range(n - 1)]
            total_augmented_reliable += sum(reliable(p) for p in detections)
            total_augmented_weak += sum(not reliable(p) for p in detections)
            lefts, rights = [None] * (n - 1), [None] * (n - 1)
            last = None
            for frame in range(n - 1):
                lefts[frame] = last
                if reliable(detections[frame]):
                    last = frame
            last = None
            for frame in reversed(range(n - 1)):
                rights[frame] = last
                if reliable(detections[frame]):
                    last = frame
            diagnostics.append(dict(video_id=vid, camera_family=family_for[vid], frame_count=n,
                eligible_center_domain=n-3, channel_replacements=receipt["replaced"],
                augmented_reliable=sum(reliable(p) for p in detections)))
            for center in range(1, n - 2):
                original = detections[center]
                left, right = lefts[center], rights[center]
                supported = left is not None and right is not None
                if supported:
                    supported = pts[center] - pts[left] <= SUPPORT_SECONDS + 1e-9 and pts[right] - pts[center] <= SUPPORT_SECONDS + 1e-9
                interpolation = interpolate(left, right, center, pts, detections) if supported else None
                disagreements = []
                if reliable(original):
                    for sample in native[center]["samples"]:
                        alternate = point(sample["all_pixel"])
                        if reliable(alternate):
                            distance = math.hypot(original["x"]-alternate["x"], original["y"]-alternate["y"])
                            if distance > DISAGREEMENT_HEIGHT * video["height"]:
                                disagreements.append(dict(channel=sample["channel"], point=alternate,
                                    distance_px=distance, distance_over_height=distance/video["height"]))
                deviation = (math.hypot(original["x"]-interpolation["x"], original["y"]-interpolation["y"])
                    if reliable(original) and interpolation is not None else None)
                temporal_trigger = deviation is not None and deviation > DISAGREEMENT_HEIGHT * video["height"]
                category = ("weak" if not reliable(original) else
                    "suspect" if disagreements or temporal_trigger else "control")
                family = family_for[vid]
                raw_counts[family, category] += 1
                subtype_counts["same_native_channel_disagreement"] += bool(disagreements)
                subtype_counts["bilateral_interpolation_deviation"] += temporal_trigger
                reason = None
                details = dict(same_native_reliable_channel_disagreements=disagreements,
                    bilateral_interpolation_deviation_px=deviation,
                    bilateral_interpolation_deviation_over_height=deviation/video["height"] if deviation is not None else None,
                    weak_original=not reliable(original), same_native_channel_trigger=bool(disagreements),
                    bilateral_deviation_trigger=temporal_trigger, bilateral_support_available=supported,
                    nearest_left_frame=left, nearest_right_frame=right,
                    left_seconds=pts[center]-pts[left] if left is not None else None,
                    right_seconds=pts[right]-pts[center] if right is not None else None)
                if category != "control" and not supported:
                    reason = "no_bilateral_reliable_support_within_160ms"
                reference = interpolation if category != "control" else {k: original[k] for k in ("x", "y")}
                crop = crop_for(reference, video["width"], video["height"]) if reference is not None else None
                frames = [center-1, center, center+1]
                support_points = []
                if reason is None:
                    if category == "control":
                        support_points = [dict(frame=f, kind="actual_reliable_triplet", point=detections[f])
                            for f in frames if reliable(detections[f])]
                    else:
                        support_points = [dict(frame=f, kind="actual_bilateral_endpoint", point=detections[f]) for f in (left, right)]
                        support_points += [dict(frame=f, kind="linear_crop_support_not_truth", point=interpolate(left, right, f, pts, detections)) for f in frames]
                    if any(not inside(row["point"], crop) for row in support_points):
                        reason = "support_outside_fixed_half_frame_roi"
                details["crop_support_points"] = support_points
                key = f"{vid}:{center}:{category}"
                rank = hashlib.sha256(key.encode("utf-8")).hexdigest()
                if reason:
                    exclusion_reasons[reason] += 1
                    excludes.append(dict(video_id=vid, camera_family=family, center_frame=center,
                        category=category, reason=reason, selection_sha256=rank))
                    continue
                case = dict(case_id=f"{vid}_{center:06d}_{category}", video_id=vid, camera_family=family,
                    category=category, center_frame=center, frames=frames, crop_xyxy=crop,
                    original_detection=original, base_ch1=point(base[center]["detection"]),
                    reference_point=reference, trigger_details=details, selection_sha256=rank)
                eligible[family, category].append(case)
                eligible_counts[family, category] += 1
        for values in eligible.values():
            values.sort(key=lambda row: row["selection_sha256"])
        chosen, selected_frames, family_videos, bucket_videos = [], defaultdict(list), defaultdict(set), defaultdict(set)
        selected_counts = Counter()
        for family in families:
            for round_id in range(PER_SOURCE_CATEGORY):
                for category in CATEGORIES:
                    candidates = [r for r in eligible[family, category]
                        if all(abs(r["center_frame"] - old) >= 7 for old in selected_frames.get(r["video_id"], []))]
                    if not candidates:
                        continue
                    preferred = [r for r in candidates if r["video_id"] not in family_videos[family]]
                    if not preferred:
                        preferred = [r for r in candidates if r["video_id"] not in bucket_videos[family, category]]
                    picked = dict((preferred or candidates)[0], selection_round=round_id + 1)
                    chosen.append(picked)
                    selected_frames[picked["video_id"]].append(picked["center_frame"])
                    family_videos[family].add(picked["video_id"])
                    bucket_videos[family, category].add(picked["video_id"])
                    selected_counts[family, category] += 1
        assert len(chosen) <= 90 and len({c["case_id"] for c in chosen}) == len(chosen)
        selected_videos = []
        selected_ids = {case["video_id"] for case in chosen}
        assert set(selected_frames) == selected_ids
        for vid in sorted(selected_ids):
            v = videos[vid]
            media = MEDIA_ROOT / v["path"]
            assert media.is_file() and sha(media) == v["media_sha256"], (vid, "media identity mismatch")
            selected_videos.append(dict(**{key:v[key] for key in ("clip_id", "path", "width", "height", "frame_count", "pts_seconds", "media_sha256")},
                local_path=str(media), camera_family=family_for[vid]))
        files = [Path(__file__), EXP / "protocol_v001.json", PREVIOUS, SELECTOR, ALLOW, videos_path, observations_path, folds_path, CHANNELS]
        inputs_sha = {relative(p): sha(p) for p in files}
        center_count = total_frames - 3 * len(videos)
        assert sum(raw_counts.values()) == center_count
        assert sum(eligible_counts.values()) + len(excludes) == center_count
        category_totals = lambda counts: {cat:sum(counts[f, cat] for f in families) for cat in CATEGORIES}
        selected_triggered = sum(c["category"] != "control" for c in chosen)
        population = dict(native_videos=121, source_families=len(families), native_frames=total_frames,
            original_ch1_native_rows=total_frames-len(videos), center_domain=center_count,
            augmented_reliable_native_rows=total_augmented_reliable, augmented_weak_native_rows=total_augmented_weak,
            raw_by_category=category_totals(raw_counts), raw_by_source_category=count_table(raw_counts, families),
            raw_suspicion_subtypes=dict(subtype_counts), eligible_by_category=category_totals(eligible_counts),
            eligible_by_source_category=count_table(eligible_counts, families), excluded_count=len(excludes),
            excluded_reasons=dict(exclusion_reasons))
        selection = dict(cases=len(chosen), videos=len(selected_videos), source_families=len({r["camera_family"] for r in chosen}),
            by_category=category_totals(selected_counts), by_source_category=count_table(selected_counts, families),
            different_video_counts_by_source_category={f: {c:len(bucket_videos[f,c]) for c in CATEGORIES} for f in families},
            missing_slots={f:{c:PER_SOURCE_CATEGORY-selected_counts[f,c] for c in CATEGORIES} for f in families},
            center_intervals_nonoverlap=True, all_selected_media_hashes_verified=True)
        costcoverage = dict(probe_center_triplets=len(chosen), model_forwards_expected=2*len(chosen),
            additional_roi_forwards_for_sample=len(chosen), triggered_updates_at_most=selected_triggered,
            roi_pixel_area_fraction=.25, actual_roi_area_fraction_range=[min((c["crop_xyxy"][2]-c["crop_xyxy"][0])*(c["crop_xyxy"][3]-c["crop_xyxy"][1])/(videos[c["video_id"]]["width"]*videos[c["video_id"]]["height"]) for c in chosen),
                max((c["crop_xyxy"][2]-c["crop_xyxy"][0])*(c["crop_xyxy"][3]-c["crop_xyxy"][1])/(videos[c["video_id"]]["width"]*videos[c["video_id"]]["height"]) for c in chosen)],
            eligible_triggered_centers=sum(eligible_counts[f,c] for f in families for c in ("weak", "suspect")),
            sampled_triggered_fraction_of_eligible=selected_triggered/max(1,sum(eligible_counts[f,c] for f in families for c in ("weak", "suspect"))),
            eligible_trigger_rate_per_native_frame=sum(eligible_counts[f,c] for f in families for c in ("weak", "suspect"))/total_frames,
            selected_decode_frame_upper_bound=sum(v["frame_count"] for v in selected_videos),
            note="Rates describe this fixed cache and policy, not GPU FPS. Full-frame and crop both use the original model input size.")
        frozen = dict(schema="selective_roi_probe.v1", created_utc=datetime.now(timezone.utc).isoformat(),
            protocol=protocol(), input_root_local=str(MEDIA_ROOT), videos=selected_videos, cases=chosen,
            population=population, selection=selection, costcoverage=costcoverage, input_sha256=inputs_sha)
        write(RUN / "plan.json", frozen)
        write(RUN / "population_by_video.json", diagnostics)
        with (RUN / "exclusions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in excludes:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary = dict(schema="selective_roi_probe_plan_summary.v1", completed=True, exit_code=0,
            plan_path=relative(RUN / "plan.json"), plan_sha256=sha(RUN / "plan.json"),
            protocol=frozen["protocol"], population=population, selection=selection, costcoverage=costcoverage,
            input_sha256=inputs_sha, wall_seconds=time.perf_counter()-started,
            artifact_sha256={relative(p):sha(p) for p in (RUN/"population_by_video.json", RUN/"exclusions.jsonl")})
        write(SUMMARY, summary)
        write(RUN / "run_status.json", dict(state="completed", exit_code=0, completed_utc=datetime.now(timezone.utc).isoformat(),
            plan_sha256=summary["plan_sha256"], summary=relative(SUMMARY), wall_seconds=summary["wall_seconds"],
            labels_read=False, scores_read=False, media_decodes=0, model_forwards=0, training_runs=0, ssh_connections=0))
        (RUN / "exit_code.txt").write_text("0\n", encoding="utf-8")
        print(json.dumps({"plan_sha256":summary["plan_sha256"], "population":population, "selection":selection,
            "wall_seconds":summary["wall_seconds"]}, ensure_ascii=False, indent=2), flush=True)
    except Exception:
        failure = traceback.format_exc()
        write(RUN / "run_status.json", dict(state="failed", exit_code=1, traceback=failure))
        (RUN / "exit_code.txt").write_text("1\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()

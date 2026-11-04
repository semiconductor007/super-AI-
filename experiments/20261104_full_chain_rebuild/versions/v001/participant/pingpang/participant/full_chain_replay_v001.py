"""Label-free postprocessing replay over one caller-authorized diagnostic stream.

Cached ball/E03/table/3D evidence is an input, never an independent full inference.
All downstream stages are rebuilt. Legacy head/gap/static FPS arithmetic remains
unchanged; callers must supply actual observations for the E05 native time clock.
This module reads no datasets, labels or paths and writes no files.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import math

from .e03_e06_v001.supplement import supplement
from .e06_v001.prior import Config, build_prior, select
from .e05_gap_v001.release import release
from .z_joint_v001.fusion import baseline_fuse, supported_fuse
from .z_plane_v001.evidence_filter import filter_events as plane_filter
from .z_gap_v001.strategies import filter_events as short_filter
from .z_gap_v001.one_sided import filter_events as one_filter
from .contact_pair_v001.features import make_features, NAMES
from .static_revisit_v001.filter import apply_filter as static_filter

ARMS = ("full", "no_heads", "no_e06", "no_3d")


def _metadata(meta):
    values = {k: meta[k] if isinstance(meta, dict) else getattr(meta, k)
              for k in ("width", "height", "n_frames", "fps")}
    if (any(type(values[k]) is not int or values[k] <= 0 for k in ("width", "height", "n_frames")) or
            not isinstance(values["fps"], (int, float)) or not math.isfinite(values["fps"]) or values["fps"] <= 0):
        raise ValueError("Positive finite metadata required")
    return values


def _observations(rows, raw, frames):
    """Validate caller's explicit clock; never reconstruct timestamps from FPS."""
    copied = deepcopy(list(rows))
    lookup = {}
    for row in raw:
        if row["center_is_padding"]:
            continue
        frame = row["observed_frame_id"]
        if type(frame) is not int or not 0 <= frame < frames or frame in lookup:
            raise ValueError("Invalid/repeated raw native frame")
        lookup[frame] = row["detection"]
    previous_frame, previous_time = -1, -math.inf
    for row in copied:
        frame, timestamp = row["frame_id"], row["timestamp_sec"]
        if (type(frame) is not int or frame <= previous_frame or frame not in lookup or
                not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp <= previous_time):
            raise ValueError("E05 requires ordered explicit observation times and original native IDs")
        previous_frame, previous_time = frame, timestamp
        detection = lookup[frame]
        if row.get("visible", True):
            if detection is None or any(row[k] != detection[v] for k, v in
                                        (("x", "x"), ("y", "y"), ("confidence", "conf"))):
                raise ValueError("E05 observation differs from the original detector row")
        elif detection is not None and detection.get("conf", 0.) >= .75:
            raise ValueError("Confident detector observation was hidden from E05")
    if {row["frame_id"] for row in copied} != set(lookup):
        raise ValueError("E05 observations must cover all recorded nonpadding frames")
    return copied


def replay(diagnostic, meta, observations, *, arm="full", head=None, gate=None):
    """Return fresh stages, final_events and downstream diagnostic state.

    ``head`` and ``gate`` may be preloaded frozen Head()/Gate('threeclass')
    instances. If omitted they load their own participant-local frozen weights.
    ``no_e06`` removes both its veto and table-box features throughout the chain.
    ``no_3d`` removes all 3D context and its dependent fusion/geometric filters;
    the unchanged heads are really evaluated with z_* features identically zero.
    Neither counterfactual retrains weights or claims independent generalization.
    """
    if arm not in ARMS:
        raise ValueError("Unknown replay arm")
    m = _metadata(meta)
    raw = deepcopy(diagnostic["raw_detections"])
    observed = _observations(observations, raw, m["n_frames"])
    config = Config(**diagnostic["e06_config"]) if diagnostic.get("e06_config") else Config()
    prior = deepcopy(diagnostic["e06"]["prior"])
    auto = deepcopy(diagnostic["automatic_z"])
    fps = auto.get("actual_container_fps") or m["fps"]
    if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frozen feature/static FPS")
    if arm == "no_e06":
        config = replace(config, enabled=False)
        prior = build_prior([], m["width"], m["height"], m["fps"], m["n_frames"], config)
    if arm == "no_3d":
        auto = dict(events=[], candidates=[], windows=[], registration=[], reference_review=[],
                    reference_frame=None, actual_container_fps=fps, disabled_for_replay=True)
    # Whitelist inputs: stale head/fusion/filter decisions cannot leak downstream.
    d = dict(baseline_events=deepcopy(diagnostic["baseline_events"]), e03=deepcopy(diagnostic["e03"]),
             raw_detections=raw, automatic_z=auto, e06_config=asdict(config))
    stages = {"01_b0": deepcopy(d["baseline_events"])}
    combined, additions = supplement(d["baseline_events"], d["e03"]["candidates"])
    d.update(combined_before_filter=combined, additions=additions)
    stages["02_e03"] = deepcopy(combined)
    selected, d["e06"] = select(combined, prior, config)
    d["combo_final_original"] = selected
    stages["03_e06"] = deepcopy(selected)
    def spatial_keep(candidate):
        return bool(select([candidate], prior, config)[0])
    two_d, release_report = release(selected, d["e03"]["candidates"], observed, spatial_keep)
    d.update(local_release=release_report, final_release_output=two_d)
    auto["current_2d"] = deepcopy(two_d)
    stages["04_e05"] = deepcopy(two_d)
    stages["05_z_only"] = deepcopy(auto["events"])
    if arm == "no_3d":
        fused, fusion_additions, joint, joint_additions, joint_decisions = deepcopy(two_d), [], deepcopy(two_d), [], []
    else:
        fused, fusion_additions = baseline_fuse(auto["events"], two_d)
        joint, joint_additions, joint_decisions = supported_fuse(
            auto["events"], two_d, auto["candidates"], m["width"], m["height"])
    auto.update(fused=fused, fusion_additions=fusion_additions, output_mode="fusion")
    d["z_joint_v001"] = dict(old_fusion=fused, additions=joint_additions, decisions=joint_decisions,
                             final_output=joint, disabled_for_replay=arm == "no_3d")
    stages.update({"06_fusion": deepcopy(fused), "07_joint": deepcopy(joint)})
    if arm == "no_3d":
        planar, plane_decisions = deepcopy(joint), []
    else:
        planar, plane_decisions = plane_filter(joint, d, "plane3")
    d["z_plane_v001"] = dict(original_output=joint, final_output=planar, decisions=plane_decisions,
                             disabled_for_replay=arm == "no_3d")
    if arm == "no_3d":
        short, short_decisions, gap, one_decisions = deepcopy(planar), [], deepcopy(planar), []
    else:
        short, short_decisions = short_filter(planar, d, m, "short_gap_plane")
        gap, one_decisions = one_filter(short, d, m)
    d["z_gap_v001"] = dict(original_output=planar, after_short_gap=short, final_output=gap,
                           short_gap_decisions=short_decisions, one_sided_decisions=one_decisions,
                           disabled_for_replay=arm == "no_3d")
    stages.update({"08_plane": deepcopy(planar), "09_short_gap": deepcopy(short), "10_gap_no_heads": deepcopy(gap)})
    if arm == "no_heads":
        paired, pair_report = deepcopy(gap), dict(disabled_for_replay=True, changes=[], model_forwards=0)
        filtered, gate_report = deepcopy(gap), dict(disabled_for_replay=True, deleted=[], cpu_mlp_calls=0)
        features = None
    else:
        if head is None:
            from .contact_pair_v001.runtime import Head
            head = Head()
        if gate is None:
            from .ds_unified_v001.gate import Gate
            gate = Gate("threeclass")
        if getattr(gate, "policy", None) != "threeclass":
            raise ValueError("Replay requires the frozen three-class terminal gate")
        paired, pair_report = head.apply(d, m["n_frames"], m["width"], m["height"], fps, gap)
        features = make_features(d, m["n_frames"], width=m["width"], height=m["height"], fps=fps)
        if arm == "no_3d" and (features[:, [i for i, name in enumerate(NAMES) if name.startswith("z_")]] != 0).any():
            raise AssertionError("3D evidence leaked into no_3d features")
        if arm == "no_e06" and (features[:, [NAMES.index(k) for k in
                                             ("box_relative_x", "box_relative_y", "box_known", "box_reliability")]] != 0).any():
            raise AssertionError("E06 evidence leaked into no_e06 features")
        filtered, gate_report = gate.apply(features, paired)
    d["contact_pair_v001"] = dict(pair_report, original_output=gap, final_output=paired)
    d["ds_unified_v001"] = dict(gate_report, original_output=paired, final_output=filtered, policy="threeclass")
    final, static_report = static_filter(filtered, raw, width=m["width"], height=m["height"], fps=fps)
    d["static_revisit_v001"] = static_report
    stages.update({"11_tcn": deepcopy(paired), "12_mlp": deepcopy(filtered), "13_static_final": deepcopy(final)})
    return dict(arm=arm, stages=stages, final_events=final, diagnostic=d,
                feature_names=list(NAMES), features=features,
                scope="Cached-evidence downstream replay; not full detector/table/3D inference or FPS",
                e05_clock="Explicit caller-supplied observation timestamps, no FPS reconstruction",
                legacy_feature_gap_static_fps=fps, frames=m["n_frames"],
                training_runs=0, gt_used=False, new_ball_table_3d_forwards=0)

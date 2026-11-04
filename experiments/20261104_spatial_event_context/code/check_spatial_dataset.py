"""Synthetic check of the new union -> context -> interval-bag interface."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError("Preserve prior check result")
    builder = module(EXP / "code/build_spatial_dataset.py", "spatial_dataset_builder_check")
    ast.parse((EXP / "code/build_spatial_dataset.py").read_text(encoding="utf-8"))
    fixtures = module(EXP / "code/check_spatial_features.py", "spatial_dataset_fixture")
    for path in (builder.OLD_PACKAGE, builder.NEW_PACKAGE):
        sys.path.insert(0, str(path))
    from event_decision_v001.candidates import build_pool
    from event_decision_v001.native_features import extract_candidate
    from spatial_event_context_v001 import SpatialEvidence, nominate_3d, source_features
    from spatial_event_context_v001.features import FEATURE_NAMES, SOURCE_NAMES
    _, evidence, video, nonpadding = fixtures.fixture()
    observations = [dict(video_id=video["clip_id"], input_frame=0, input_pts_seconds=0.,
        width=video["width"], height=video["height"], center_is_padding=True,
        native_frame=None, native_pts_seconds=None, detection=None)]
    for row in nonpadding:
        observations.append(dict(row, video_id=video["clip_id"], width=video["width"], height=video["height"],
                                 input_pts_seconds=video["pts_seconds"][row["input_frame"]]))
    base, _ = build_pool(video, observations, [])
    spatial = SpatialEvidence(evidence)
    proposals, _ = nominate_3d(video, observations, spatial)
    pool, _ = build_pool(video, observations, [], proposals)
    assert not base and len(proposals) == 1 and len(pool) == 4
    index = []
    for i, candidate in enumerate(pool):
        geometry = spatial.extract(candidate)
        source = source_features(candidate, p1_emitted=False)
        context, masks = geometry["values"] + source["values"], geometry["masks"] + source["masks"]
        assert tuple(geometry["names"] + source["names"]) == tuple(FEATURE_NAMES) + tuple(SOURCE_NAMES)
        assert len(context) == len(masks) == 28 and all(value == 0 for value, mask in zip(context, masks) if not mask)
        native = candidate["native_frame"]
        raw = observations[native + 1]
        assert candidate["center_observation"] == dict(input_frame=native + 1, **raw["detection"])
        feature = extract_candidate([dict(frame_id=r["native_frame"], pts=r["native_pts_seconds"], **r["detection"])
            for r in observations if r["detection"] is not None], native, video["pts_seconds"], video["width"], video["height"])
        assert feature["slots"][7]["native_frame"] == native
        index.append(dict(candidate, row_index=i))
    clip = dict(clip_id="synthetic", states=["evaluable"] * 6, events=[dict(
        event_id="synthetic_event", kind="table_contact", frame_interval=[1, 3], pts_interval_seconds=[.03, .12])])
    bags, background, excluded, unrepresented, _ = builder.previous.supervision_for_video(clip, index)
    assert len(bags) == 1 and bags[0]["indices"] == [1, 2, 3] and background == [0] and not excluded and not unrepresented
    report = dict(completed=True, finished_utc=datetime.now(timezone.utc).isoformat(),
        syntax_and_import_valid=True, independent3d_expands_empty2d_pool=True,
        raw_center_and_native_feature_identity=True, context28_order_and_missing_masks=True,
        complete_interval_bag_rebuilt=True, synthetic_candidates=len(pool),
        real_dataset_built=False, real_GT_read=False, model_calls=0, training_runs=0, ssh_calls=0)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

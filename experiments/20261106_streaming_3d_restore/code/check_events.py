"""Synthetic native-event/fusion contracts; no media, labels or model execution."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

INNER = Path(__file__).resolve().parents[1] / "versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(INNER))

from streaming_3d_v001.events import nominate_events
from streaming_3d_v001.fusion import fuse_result


def evidence(windows=(), *, width=640, height=360, available=True):
    return dict(meta=dict(width=width, height=height, frame_count=1000),
        reference=dict(status="available" if available else "unavailable",
            reason="geometry_supported_not_calibrated" if available else "no_usable_table_reference",
            selected_frame_id=0 if available else None,
            attempts=[dict(frame_id=0, geometry=dict(usable=True))] if available else []),
        windows=list(windows))


def window(frame=30, time=1., *, z=0., x=320., y=180., world_x=.7, world_y=1.3,
           times=None, frames=None, width=640, height=360):
    frames = list(frames) if frames is not None else list(range(frame-2, frame+3))
    times = list(times) if times is not None else [time-.08, time-.04, time, time+.04, time+.08]
    bottom = [z+.1, z+.04, z, z+.04, z+.1]
    native_xy = [[x, y] for _ in frames]
    return dict(candidate_id=f"synthetic:{frame}", center_frame_id=frame,
        center_pts_seconds=time, center_xy=[x,y], status="inferred", model_available=True,
        native_frames=frames, actual_times_seconds=times, native_xy=native_xy,
        center_token_index=2, legacy_world_xyz_m=[[world_x,world_y,v+.02] for v in bottom],
        legacy_z_bottom_m=bottom)


def event(frame=30, time=1., *, x=320., y=180., p=(.8,.1,.1), tag=None):
    return dict(frame_id=frame, pts_seconds=time, x=x, y=y,
        candidate_id=f"synthetic:{frame}", probabilities=list(p),
        sources=["synthetic_2d"], user_marker=tag)


def parent(final=(), dense=None, sparse=()):
    return dict(events=list(final), dense_events=list(final if dense is None else dense),
        window_events=list(sparse), preserved_parent_field=dict(marker="unchanged"))


def expect_error(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise AssertionError("Expected malformed inferred evidence to raise")


def run():
    checks = []

    def check(name, fn):
        fn()
        checks.append(dict(name=name, passed=True))

    def fallback():
        before = parent([event(tag="retain_every_field")])
        saved = deepcopy(before)
        for item in (evidence(available=False), evidence([]),
                     evidence([dict(center_frame_id=30,status="unavailable",reason="missing_support")]),
                     evidence([window(z=.1)])):
            after = fuse_result(before, item)
            assert after["events"] is before["events"]
            assert after["events"] == saved["events"]
            assert after["preserved_parent_field"] is before["preserved_parent_field"]
            assert after["fusion_diagnostics"]["exact_2d_fallback"]
        assert before == saved
    check("unavailable_and_no_valid_nomination_preserve_exact_2d", fallback)

    def native_clock():
        row = window(frame=60, time=5., frames=[10,11,60,90,99],
                     times=[4.86,4.997,5.,5.025,5.159])
        result = nominate_events(evidence([row]))
        assert len(result["events"]) == 1
        out = result["events"][0]
        assert (out["frame_id"],out["pts_seconds"],out["x"],out["y"]) == (60,5.,320.,180.)
        assert out["support_frame_ids"] == [10,11,60,90,99]
    check("irregular_pts_and_nonadjacent_real_frames_without_fps", native_clock)

    def independent_and_scale():
        for scale in (.5,1.,3.):
            item = evidence([window(frame=60,time=2.,x=320*scale,y=180*scale)],
                            width=int(640*scale),height=int(360*scale))
            after = fuse_result(parent(),item)
            assert len(after["events"]) == 1
            out = after["events"][0]
            assert (out["frame_id"],out["pts_seconds"],out["x"],out["y"]) == (60,2.,320*scale,180*scale)
            assert after["fusion_diagnostics"]["decisions"][0]["tier"] == 1
    check("3d_independent_nomination_preserves_native_xy_at_multiple_sizes", independent_and_scale)

    def no_cooldown():
        item = evidence([window(frame=30,time=1.,z=.01),window(frame=31,time=1.02,z=.005)])
        assert [e["frame_id"] for e in nominate_events(item)["events"]] == [30,31]
        after = fuse_result(parent(),item)
        assert [e["frame_id"] for e in after["events"]] == [31]
    check("3d_nominations_have_no_early_cooldown_final_selects_by_height", no_cooldown)

    def original_gates():
        for row in (window(z=.0501),window(world_x=-.001),window(world_y=2.741)):
            assert not nominate_events(evidence([row]))["events"]
        row = window()
        row["legacy_z_bottom_m"][3] = -.01
        row["legacy_world_xyz_m"][3][2] = .01
        assert not nominate_events(evidence([row]))["events"]
        assert len(nominate_events(evidence([window(z=.05)]))["events"]) == 1
    check("inherited_valley_height_and_table_xy_gates", original_gates)

    def pts_conflict():
        before = parent([event(frame=10,time=1.)])
        after = fuse_result(before,evidence([window(frame=90,time=1.04)]))
        assert [e["frame_id"] for e in after["events"]] == [90]
        before = parent([event(frame=30,time=1.)])
        after = fuse_result(before,evidence([window(frame=31,time=1.2)]))
        assert [e["frame_id"] for e in after["events"]] == [30,31]
        after = fuse_result(before,evidence([window(frame=31,time=1.08)]))
        assert [e["frame_id"] for e in after["events"]] == [30,31]
    check("conflicts_use_true_80ms_pts_and_accept_exact_boundary", pts_conflict)

    def tier_support():
        branch = event(frame=30,time=1.)
        before = parent([],dense=[branch])
        after = fuse_result(before,evidence([window(frame=30,time=1.,z=.04),
                                            window(frame=31,time=1.02,z=0.)]))
        assert [e["frame_id"] for e in after["events"]] == [30]
        decision = after["fusion_diagnostics"]["decisions"][0]
        assert decision["tier"] == 0 and decision["same_frame_selected_branch_support"] == ["dense_events"]
        # Nearby selected 2D frames are not support.  They may still lose the
        # final physical-time conflict to an independent reliable 3D proposal.
        before = parent([event(frame=29,time=.98)])
        after = fuse_result(before,evidence([window(frame=30,time=1.)]))
        assert after["fusion_diagnostics"]["decisions"][0]["tier"] == 1
    check("support_requires_exact_selected_branch_frame", tier_support)

    def shared_identity():
        before = parent([event(frame=30,time=1.,tag="keep_original")])
        after = fuse_result(before,evidence([window(frame=30,time=1.)]))
        assert after["events"][0] is before["events"][0]
        assert after["events"][0]["user_marker"] == "keep_original"
        expect_error(lambda: fuse_result(before,evidence([window(frame=30,time=1.,x=321.)])))
    check("shared_final_frame_keeps_parent_fields_and_checks_original_xy", shared_identity)

    def no_pure_release():
        before = parent([event(frame=30,time=1.)],dense=[event(frame=30,time=1.),event(frame=80,time=3.)])
        before["candidates"] = [dict(native_frame=90)]
        before["probabilities"] = [[.999,.0005,.0005]]
        after = fuse_result(before,evidence([window(frame=60,time=2.)]))
        assert [e["frame_id"] for e in after["events"]] == [30,60]
        assert not after["fusion_diagnostics"]["pure_2d_unselected_rows_reintroduced"]
    check("unselected_pure_2d_candidates_never_reenter", no_pure_release)

    def no_geometry_delete():
        before = parent([event(frame=30,time=1.),event(frame=70,time=3.)])
        after = fuse_result(before,evidence([window(frame=30,time=1.,z=.1),window(frame=60,time=2.)]))
        assert [e["frame_id"] for e in after["events"]] == [30,60,70]
    check("failed_z_gate_does_not_delete_2d_event", no_geometry_delete)

    def faults():
        for key, replacement in (("legacy_z_bottom_m",[.1,.04,float("nan"),.04,.1]),
                                 ("native_xy",[[320.,180.],[320.,180.],[321.,180.],[320.,180.],[320.,180.]]),
                                 ("actual_times_seconds",[.92,.96,1.,1.,1.08]),
                                 ("native_frames",[28,29,30,31,31]),
                                 ("model_available",False)):
            row = window()
            row[key] = replacement
            expect_error(lambda: fuse_result(parent(),evidence([row])))
        row = window()
        row["legacy_world_xyz_m"][2][2] += .01
        expect_error(lambda: nominate_events(evidence([row])))
        expect_error(lambda: nominate_events(evidence([window(),window()])))
    check("nonfinite_malformed_and_duplicate_inferred_evidence_raise", faults)

    def reproducible():
        item = evidence([window(frame=60,time=2.),window(frame=90,time=3.)])
        before = parent([event(frame=30,time=1.)])
        frozen_input = deepcopy((before,item))
        first = fuse_result(before,item)
        second = fuse_result(before,item)
        assert first == second
        assert (before,item) == frozen_input
        json.dumps(first,allow_nan=False)
    check("deterministic_json_safe_and_inputs_immutable", reproducible)

    return dict(schema="streaming_3d.events_contract.v1",passed=True,
        kind="synthetic local contract checks; no inference speed or event accuracy claim",
        checks=checks,check_count=len(checks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    result = run()
    text = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n",encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

"""Bounded synthetic CPU checks; no media, labels, or model loading."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dependency-root", type=Path)
    args = parser.parse_args()
    exp = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=False)
    package_parent = exp / "versions/reference_v001/participant/pingpang"
    package = package_parent / "participant/robust_table_reference_v001"
    files = [*sorted(package.glob("*.py")), Path(__file__),
             exp / "data/reference_repair_protocol_v001.json"]
    snapshots = args.output / "source"
    snapshots.mkdir()
    for path in files:
        shutil.copyfile(path, snapshots / path.name)
    start = time.perf_counter()
    receipt = dict(schema="reference_repair.synthetic_checks.v1", passed=False,
                   started_utc=datetime.now(timezone.utc).isoformat(), tests=[],
                   source_sha256={str(p.relative_to(exp)).replace("\\", "/"):digest(p) for p in files},
                   python=sys.version, model_loads=0, model_calls=0, GT_reads=0,
                   cached_reference_reads=0, ssh=0)
    try:
        if args.dependency_root:
            sys.path.insert(0, str(args.dependency_root.resolve()))
        sys.path.insert(0, str(package_parent))
        import numpy as np
        import cv2
        from participant.robust_table_reference_v001 import geometry as g
        receipt.update(numpy=np.__version__, opencv=cv2.__version__)
        assert digest(package / "_legacy_quality.py") == g.LEGACY_SHA256
        assert digest(exp / "data/reference_repair_protocol_v001.json") == g.PROTOCOL_SHA256

        def case(name, fn):
            fn()
            receipt["tests"].append({"name":name,"passed":True})

        def fail(fn):
            try:
                fn()
            except (ValueError, TypeError, RuntimeError):
                return
            raise AssertionError("Expected execution/input error")

        plane = np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],
                          [1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],
                          [0,.915],[0,-.915],[-1.37,0],[1.37,0]], float)
        xy = plane * [160., 180.] + [640., 360.]
        vis = np.ones(13, dtype=int)
        call = lambda p=xy,v=vis,w=1280,h=720:g.evaluate_reference(p,v,width=w,height=h)

        def strict_equivalence():
            for scale in (0.5,1.,1.5):
                p=xy*scale; r=call(p,w=int(1280*scale),h=int(720*scale))
                assert r["usable"] and r["branch"]=="strict"
                assert r["strict_geometry"]==g.strict_quality(p,vis.astype(bool),int(1280*scale),int(720*scale))
                assert r["raw_keypoints_xy"]==p.tolist()
                assert r["effective_visibility"]==vis.tolist()
        case("strict_acceptance_and_visibility_exactly_preserved",strict_equivalence)

        def strict_sparse():
            v=vis.copy();v[[3,7,8,12]]=0
            r=call(v=v)
            assert r["usable"] and r["branch"]=="strict"
            assert not all(x["satisfied"] for x in r["support_groups"])
            assert r["effective_visibility"]==v.tolist()
        case("legacy_acceptance_not_retroactively_subject_to_new_groups",strict_sparse)

        def outlier_mask():
            p=xy.copy();p[8]+=[0,40]
            r=call(p)
            assert r["usable"] and r["branch"]=="repair" and r["outlier_ids"]==[8]
            assert r["effective_visibility"][8]==0 and r["raw_visibility"][8]==1
            assert r["raw_keypoints_xy"]==p.tolist() and np.array_equal(p[8],xy[8]+[0,40])
        case("one_local_outlier_masked_without_coordinate_imputation",outlier_mask)

        def same_line():
            p=xy.copy();p[[11,12]]+=[0,50]
            r=call(p)
            assert len(r["inlier_ids"])==5 and not r["usable"]
        case("five_collinear_inliers_cannot_supply_two_axis_support",same_line)

        def endpoints_required():
            for end in (11,12):
                p=xy.copy();p[[end,8]]+=[0,40]
                assert not call(p)["usable"]
        case("either_long_axis_endpoint_missing_rejects",endpoints_required)

        def side_required():
            for side in ([2,6],[3,7]):
                p=xy.copy();p[side]+=[35,0]
                assert not call(p)["usable"]
        case("either_short_axis_side_missing_rejects",side_required)

        def alternatives():
            p=xy.copy();p[[2,3,8]]+=[35,0]
            r=call(p)
            assert r["usable"] and set(r["inlier_ids"])=={6,7,11,12}
        case("four_distributed_heldout_groups_suffice_without_count_sweep",alternatives)

        def invalid_corner():
            p=xy.copy();p[1]=p[0]
            r=call(p);assert not r["usable"] and r["branch"]=="strict"
            p=xy.copy();p[[0,1]]=p[[1,0]]
            r=call(p);assert not r["usable"] and r["reason"]=="degenerate_or_crossed_corners"
            v=vis.copy();v[0]=0;assert not call(v=v)["usable"]
            p=xy.copy();p[0]=[-1,1];assert not call(p)["usable"]
        case("collapsed_crossed_invisible_or_offimage_corners_never_repaired",invalid_corner)

        def scale_equivalence():
            p=xy.copy();p[[2,8]]+=[20,0];base=call(p)
            for scale in (.5,1.5):
                r=call(p*scale,w=int(1280*scale),h=int(720*scale))
                assert r["usable"]==base["usable"]
                assert r["inlier_ids"]==base["inlier_ids"]
                assert r["effective_visibility"]==base["effective_visibility"]
                assert np.isclose(r["strict_geometry"]["limit_px"],scale*base["strict_geometry"]["limit_px"])
        case("uniform_native_scale_preserves_inliers_and_masks",scale_equivalence)

        def invalid_inputs():
            for number in (float('nan'),float('inf'),float('-inf')):
                p=xy.copy();p[8,0]=number;fail(lambda:call(p))
            fail(lambda:call(v=[1]*12));fail(lambda:call(v=[2]*13))
            fail(lambda:call(w=0));fail(lambda:call(w=True));fail(lambda:call(h=720.1))
        case("nonfinite_shape_visibility_and_size_are_execution_errors",invalid_inputs)

        def notobserved_mask():
            p=xy.copy();p[8]+=[0,40];p[2]=[-1,200]
            r=call(p)
            assert r["usable"] and r["excluded_planar_ids"]==[2,8]
            assert r["effective_visibility"][2]==0
        case("out_of_image_extra_cannot_remain_effectively_visible_in_repair",notobserved_mask)

        def model_mask_contract():
            p=xy.copy();p[8]+=[0,40];before=p.copy();v=vis.copy();r=call(p,v)
            # Fake lifting consumes only visible tokens. Hidden XY changes must
            # have no effect; raw visibility would incorrectly leak the outlier.
            def fake_lifting(points, visibility):
                return float(np.asarray(points)[np.asarray(visibility)==1].sum())
            effective=r["effective_visibility"]
            pred=fake_lifting(r["raw_keypoints_xy"],effective)
            changed=p.copy();changed[8]+=[100,100]
            assert pred==fake_lifting(changed,effective)
            assert pred!=fake_lifting(p,v)
            assert effective[9:11]==v[9:11].tolist()
            assert np.array_equal(before,p) and np.array_equal(v,vis)
            json.dumps(r,allow_nan=False)
        case("effective_mask_reaches_fake_lifting_nonplanar_raw_and_inputs_preserved",model_mask_contract)
        receipt.update(passed=True,exit_code=0)
    except BaseException as exc:
        receipt.update(error=f"{type(exc).__name__}: {exc}",exit_code=1)
        (args.output/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
    receipt.update(tests_run=len(receipt['tests']),finished_utc=datetime.now(timezone.utc).isoformat(),
                   wall_seconds=time.perf_counter()-start)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:receipt.get(k) for k in ('passed','tests_run','wall_seconds','error')}))
    return receipt['exit_code']


if __name__=='__main__':
    raise SystemExit(main())

"""Synthetic native evidence checks. No public-weight loading, inference or data."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import types


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dependency-root", type=Path)
    a = ap.parse_args()
    exp = Path(__file__).resolve().parents[1]
    if a.dependency_root:
        sys.path.insert(0, str(a.dependency_root.resolve()))
    parent = exp / "versions/evidence_v001/participant/pingpang"
    sys.path.insert(0, str(parent))
    import numpy as np
    import cv2
    from participant.native_dual_evidence_v001 import evidence as e, geometry as g, models as m

    a.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    checks = []
    state = dict(schema="native_dual_evidence.synthetic_checks.v1", passed=False,
                 started_utc=datetime.now(timezone.utc).isoformat(),
                 model_loads=0, public_model_forwards=0, training_runs=0, server_connections=0,
                 real_video_reads=0, real_label_reads=0, checks=checks,
                 python=sys.version, numpy=np.__version__, opencv=cv2.__version__)

    def record(name, fn):
        t = time.perf_counter()
        fn()
        checks.append(dict(name=name, passed=True, wall_seconds=time.perf_counter()-t))

    def fail(fn, exception=ValueError):
        try:
            fn()
        except exception:
            return
        raise AssertionError("Expected exception did not occur")

    def points(w, h):
        plane = np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],
                          [1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],
                          [0,.915],[0,-.915],[-1.37,0],[1.37,0]], float)
        return plane * [w*.22, h*.25] + [w*.5, h*.5]

    class FakeModels:
        def __init__(self, w=320, h=180, rejects=0, output_fault=None):
            self.w, self.h, self.rejects, self.output_fault = w, h, rejects, output_fault
            self.table_calls = self.lift_calls = 0
            self.windows = []

        def infer_table(self, rgb):
            self.table_calls += 1
            xy = np.zeros((13, 2)) if self.table_calls <= self.rejects else points(self.w, self.h)
            return dict(keypoints_xy=xy.tolist(), visibility=[1]*13, raw_peak=[.9]*13)

        def predict_positions(self, windows, table_xy, visibility, width, height):
            self.lift_calls += 1
            self.windows.extend(windows)
            if self.output_fault == "throw":
                raise RuntimeError("synthetic model fault")
            out = [np.column_stack([np.asarray(w["xy"]) / [width, height], w["times"]]) for w in windows]
            if self.output_fault == "nan":
                out[0][0, 0] = np.nan
            if self.output_fault == "shape":
                out[0] = out[0][:-1]
            return out

    def fixture(pts=None, centers=(4,), missing=(), low=(), w=320, h=180):
        pts = list(pts if pts is not None else [2. + i*.04 for i in range(9)])
        meta = dict(video_id="synthetic", width=w, height=h, frame_count=len(pts), media_sha256="0"*64)
        obs = [dict(frame_id=i, x=w*(.3+i*.01), y=h*.4, conf=.74 if i in low else .9)
               for i in range(len(pts)) if i not in missing]
        by = {x["frame_id"]: x for x in obs}
        candidates = [dict(candidate_id=f"synthetic:{i}", frame_id=i,
                           x=by[i]["x"] if i in by else w*(.3+i*.01), y=h*.4) for i in centers]
        return meta, pts, obs, candidates

    def frames(meta, pts, *, bad=None, closed=None):
        try:
            for i, t in enumerate(pts):
                row = dict(frame_id=i, pts_seconds=t,
                           rgb=np.full((meta["height"], meta["width"], 3), i % 255, np.uint8))
                if bad and i == len(pts)-1:
                    row.update(bad)
                yield row
        finally:
            if closed is not None:
                closed.append(True)

    @contextmanager
    def identity_registration(reject=()):
        original = g.register_frames
        def fake(grays, reference, table_xy, width, height, frame_ids):
            return [dict(frame_id=f, status="unknown" if f in reject else "accepted",
                         reason="synthetic_rejection" if f in reject else "synthetic_identity",
                         H_source_to_reference=np.eye(3).tolist(),
                         coordinate_contract=dict(native_size=[width,height], matrix_space="native_pixels"))
                    for f in sorted(set(frame_ids) | {reference})]
        g.register_frames = fake
        try:
            yield
        finally:
            g.register_frames = original

    def extract(data, model=None, **frame_options):
        meta, pts, obs, candidates = data
        model = model or FakeModels(meta["width"], meta["height"])
        result = e.extract_video(meta=meta, native_pts=pts, observations=obs, candidates=candidates,
                                 frames=frames(meta, pts, **frame_options), models=model)
        return result, model

    try:
        def identities():
            assert m.verify_copied_sources()["files_verified"] == 53
            assert "torch" not in sys.modules
            root = parent / "participant/native_dual_evidence_v001"
            for path in root.rglob("*.py"):
                ast.parse(path.read_text(encoding="utf-8"))
        record("copied_sources_and_syntax_without_torch_or_model_import", identities)

        def invalid_identity():
            data = fixture()
            meta, pts, obs, cand = data
            changed = [dict(cand[0], x=cand[0]["x"]+1e-8)]
            fail(lambda: e.validate_inputs(meta, pts, obs, changed))
            fail(lambda: e.validate_inputs(meta, pts, obs+obs[:1], cand))
            fail(lambda: e.validate_inputs(meta, pts, obs, cand+cand))
            fail(lambda: e.validate_inputs(meta, pts, obs, [dict(cand[0], frame_id=5)]))
            fail(lambda: e.validate_inputs(meta, pts, [dict(obs[0], x=meta["width"])]+obs[1:], cand))
        record("exact_center_native_xy_duplicates_and_dimension_identity", invalid_identity)

        def invalid_times():
            meta, pts, obs, cand = fixture()
            for bad in [pts[:-1], [pts[0]]*len(pts), pts[:4]+[float("nan")]+pts[5:]]:
                fail(lambda bad=bad: e.validate_inputs(meta, bad, obs, cand))
            fail(lambda: e.validate_inputs(meta, pts, [dict(obs[0], pts_seconds=100.)]+obs[1:], cand))
        record("missing_nonfinite_nonincreasing_and_wrong_observation_pts_rejected", invalid_times)

        def prior_to_forward():
            for bad in [dict(frame_id=7), dict(pts_seconds=999.), dict(rgb=np.zeros((2,2,3),np.uint8))]:
                model = FakeModels()
                closed = []
                fail(lambda: extract(fixture(), model, bad=bad, closed=closed))
                assert model.table_calls == model.lift_calls == 0 and closed == [True]
        record("all_frames_validated_before_any_fake_forward_and_generator_closed", prior_to_forward)

        with identity_registration():
            def regular():
                result, model = extract(fixture(centers=(4,5)))
                assert [w["center_frame_id"] for w in result["windows"]] == [4,5]
                assert all(w["status"] == "inferred" for w in result["windows"])
                assert result["counts"]["inferred_windows"] == 2
                assert model.table_calls == model.lift_calls == 1
                assert result["reference"]["selected_frame_id"] == 4
                assert result["resource_policy"]["per_video_caches_released"]
                assert not any(k in result for k in ["events","predictions","trusted"])
                assert result["windows"][0]["center_xy"] == [fixture()[2][4]["x"],72.]
                json.dumps(result, allow_nan=False)
            record("constant_25hz_native_identity_two_adjacent_candidates_no_cooldown", regular)

            def irregular():
                pts = [3.,3.03,3.07,3.11,3.15,3.20,3.24,3.28,3.33]
                result, model = extract(fixture(pts=pts))
                row = result["windows"][0]
                assert row["native_frames"] == list(range(8))
                assert row["actual_times_seconds"] == pts[:8]
                assert model.windows[0]["times"] == pts[:8]
                assert np.allclose(np.asarray(row["raw_xyz_m"])[:,2],pts[:8])
            record("irregular_absolute_native_pts_not_average_fps", irregular)

            def long_gap():
                pts = [10.,10.01,10.16,10.31,10.32]
                result, model = extract(fixture(pts=pts,centers=(2,)))
                row = result["windows"][0]
                assert row["status"] == "inferred" and row["quality"]["left_count"] == row["quality"]["right_count"] == 2
                assert abs(row["quality"]["max_gap_seconds"]-.15)<1e-9
                assert row["quality"]["gap_rejection_applied"] is False
                assert "trusted" not in row
            record("long_real_gaps_diagnosed_without_new_gate_or_interpolation", long_gap)

            def missing():
                result, model = extract(fixture(missing=(1,2,3), low=(5,6)))
                row = result["windows"][0]
                assert row["observed_mask"][2:4] == [False,False]
                assert row["confidence_mask"][5:7] == [False,False]
                assert row["status"] == "unavailable" and model.lift_calls == 0
                assert row["raw_xyz_m"] is None
                result, _ = extract(fixture(missing=(4,)))
                assert result["windows"][0]["reason"] == "center_unobserved"
            record("missing_low_confidence_and_missing_center_keep_unknown_masks", missing)

            def references():
                result, model = extract(fixture(), FakeModels(rejects=1))
                assert model.table_calls == 2 and result["reference"]["selected_frame_id"] == 2
                assert [r["frame_id"] for r in result["reference"]["requests"]] == [4,2,6,0,8]
                assert [r["status"] for r in result["reference"]["requests"]] == ["unavailable","available","not_attempted","not_attempted","not_attempted"]
                assert e.reference_frames(1) == [0]
            record("fixed_reference_order_dedup_and_unattempted_distinction", references)

            def absent_reference():
                result, model = extract(fixture(), FakeModels(rejects=5))
                assert model.table_calls == 5 and model.lift_calls == 0
                assert result["reference"]["status"] == "unavailable"
                assert all(r["status"] == "not_attempted" for r in result["registration"])
                assert result["windows"][0]["status"] == "unavailable"
                assert all(v is None for v in result["windows"][0]["registration_mask"])
            record("no_reference_is_normal_unavailable_not_retry_or_negative", absent_reference)

            def no_candidates():
                result, model = extract(fixture(centers=()))
                assert result["reference"]["status"] == "not_attempted"
                assert model.table_calls == model.lift_calls == 0
                assert result["image_identity"]["frame_count"] == 9
            record("empty_candidate_video_validates_without_model_calls", no_candidates)

            def model_faults():
                for fault in ("throw", "nan", "shape"):
                    closed = []
                    fail(lambda fault=fault: extract(fixture(), FakeModels(output_fault=fault), closed=closed), RuntimeError)
                    assert closed == [True]
            record("execution_and_nonfinite_model_faults_abort_not_unknown", model_faults)

        with identity_registration(reject=(4,)):
            def bad_registration():
                result, model = extract(fixture())
                assert result["windows"][0]["reason"] == "center_registration_unavailable"
                assert result["windows"][0]["registration_mask"][4] is False
                assert model.lift_calls == 0
            record("registration_failure_keeps_center_unknown", bad_registration)

        def pack_masks():
            times = [3.,3.03,3.07,3.12,3.16]
            xy = np.array([[20.+i,30.+i] for i in range(5)])
            packed = m.pack_windows([dict(xy=xy,times=times)], points(320,180), [1]*13,320,180)
            ball, table, mask, actual = packed
            assert ball.shape == (1,50,2) and mask[0,:5].tolist() == [1]*5
            assert not mask[0,5:].any() and not ball[0,5:].any() and not actual[0,5:].any()
            assert np.allclose(actual[0,:5],np.asarray(times)-times[0])
            scaled = m.pack_windows([dict(xy=xy*2,times=times)],points(640,360),[1]*13,640,360)
            for a,b in zip(packed,scaled): assert np.array_equal(a,b)
        record("public_pack_real_seconds_zero_padding_and_resolution_scale_equivalence", pack_masks)

        def attempt_accounting():
            obj = object.__new__(m.PublicModels)
            obj.device = "fake"
            obj.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda device: None))
            obj._counts = dict(table_model_attempts=0,table_model_completed=0,lifting_model_attempts=0,
                               lifting_model_completed=0,lifting_windows_attempted=0,lifting_windows_completed=0)
            obj._seconds = dict(table_forward_cuda_sync=0.,lifting_forward_cuda_sync=0.)
            def broken(): raise RuntimeError("synthetic OOM")
            fail(lambda: obj._model_forward("lifting",broken,window_count=3), RuntimeError)
            assert obj._counts["lifting_model_attempts"]==1 and obj._counts["lifting_windows_attempted"]==3
            assert obj._counts["lifting_model_completed"]==obj._counts["lifting_windows_completed"]==0
            assert obj._model_forward("table",lambda: 42)==42
            assert obj._counts["table_model_attempts"]==1 and obj._counts["table_model_completed"]==0
        record("failed_forward_attempts_and_submitted_windows_count_before_call", attempt_accounting)

        def real_g1():
            cv2.setNumThreads(1)
            rng = np.random.default_rng(17)
            reference = rng.integers(0,256,(540,960),dtype=np.uint8)
            reference = cv2.GaussianBlur(reference,(3,3),.5)
            current = cv2.warpAffine(reference,np.array([[1.,0.,12.],[0.,1.,6.]]),(960,540))
            rows = g.register_frames({0:reference,1:current},0,points(1280,720),1280,720,[1])
            assert rows[0]["status"] == rows[1]["status"] == "accepted"
            assert np.allclose(np.asarray(rows[1]["H_source_to_reference"])[:2,2],[-16.,-8.],atol=.2)
            assert rows[1]["coordinate_contract"]["native_size"] == [1280,720]
            coords = g.RegistrationCoordinates(1000,1000)
            matrix = np.array([[1.,0.,30.],[0.,1.,20.],[0.,0.,1.]])
            actual = coords.native_matrix(matrix)
            assert np.allclose(actual[:2,2],[30*1000/1920,20*1000/1080])
            fail(lambda: coords.native_record(coords.native_record(dict(H_source_to_reference=matrix.tolist()))))
        record("real_cpu_g1_lk_sift_native_scale_and_double_conversion_guard", real_g1)

        def featureless():
            gray = np.zeros((540,960),np.uint8)
            rows = g.register_frames({0:gray,1:gray.copy()},0,points(320,180),320,180,[1])
            assert rows[0]["status"] == "accepted" and rows[1]["status"] == "unknown"
            assert rows[1]["registration_method"] == "sift_fallback"
        record("featureless_real_registration_unknown_with_sift_fallback", featureless)

        def lk_execution_fault():
            original_attempt = g.LKRegistrationKernel._attempt
            original_sift = g.RegistrationKernel.one
            def broken(self, frame_id, image):
                raise cv2.error("synthetic OpenCV allocation/assertion failure")
            # Both an otherwise successful and an ordinary-unknown SIFT
            # fallback must remain a batch execution failure after LK threw.
            try:
                g.LKRegistrationKernel._attempt = broken
                for fallback_status in ("accepted", "unknown"):
                    def fallback(self, frame_id, image, status=fallback_status):
                        return dict(frame_id=frame_id,
                                    status="accepted" if frame_id == self.reference else status,
                                    reason="synthetic_sift_fallback",
                                    H_source_to_reference=np.eye(3).tolist(),
                                    coordinate_contract=dict(native_size=[320,180], matrix_space="native_pixels"))
                    g.RegistrationKernel.one = fallback
                    gray = np.zeros((540,960),np.uint8)
                    fail(lambda: g.register_frames({0:gray,1:gray.copy()},0,
                                                    points(320,180),320,180,[1]), RuntimeError)
            finally:
                g.LKRegistrationKernel._attempt = original_attempt
                g.RegistrationKernel.one = original_sift
        record("lk_opencv_execution_error_aborts_despite_successful_or_unknown_sift", lk_execution_fault)
        state.update(passed=True, exit_code=0)
    except BaseException as exc:
        state.update(error=f"{type(exc).__name__}: {exc}", exit_code=1)
    root = parent / "participant/native_dual_evidence_v001"
    state["source_sha256"] = {str(p.relative_to(root)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    state.update(tests_run=len(checks), finished_utc=datetime.now(timezone.utc).isoformat(),
                 wall_seconds=time.perf_counter()-started,
                 checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output / "receipt.json").write_text(json.dumps(state,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:state.get(k) for k in ["passed","tests_run","wall_seconds","error"]}))
    return state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())

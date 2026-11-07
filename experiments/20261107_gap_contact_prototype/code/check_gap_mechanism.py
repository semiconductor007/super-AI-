"""Bounded, synthetic-only checks for missing-frame contact proposals."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
SOURCE = EXP / "versions/v001/participant/pingpang/participant/gap_contact_v001/proposal.py"


def main():
    spec = importlib.util.spec_from_file_location("synthetic_gap_proposal", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    started = time.perf_counter()
    cases = []

    def sample(clock, *, change=True, tau=1., factor=1., sparse=False, source_gap=False):
        height, width = int(720 * factor), int(1280 * factor)
        relative = clock - tau
        # Independent smooth coordinates plus a known velocity kink in y.
        x = .75 + .15 * relative + .015 * relative ** 2
        y = .68 + .55 * relative + .03 * relative ** 2
        if change:
            y -= 1.10 * np.maximum(relative, 0.)
        xy = np.column_stack([x, y])
        xy += np.random.default_rng(20261107).normal(0., .0005, xy.shape)
        missing = np.abs(relative) < .070
        observed = np.flatnonzero(~missing)
        if sparse:
            observed = np.concatenate([observed[observed < np.flatnonzero(missing)[0]][-3:],
                                       observed[observed > np.flatnonzero(missing)[-1]][:3]])
        video = dict(clip_id="synthetic", width=width, height=height,
                     frame_count=len(clock), pts_seconds=clock.tolist(), source_pts_gaps=[])
        if source_gap:
            absent = np.flatnonzero(missing)
            video["source_pts_gaps"] = [dict(before_frame_id=int(absent[0] - 1),
                                              after_frame_id=int(absent[-1] + 1))]
        observations = [dict(video_id="synthetic", native_frame=int(i), native_pts_seconds=float(clock[i]),
            center_is_padding=False,
            detection=dict(x=float(xy[i, 0] * height), y=float(xy[i, 1] * height), conf=.90))
            for i in observed]
        return video, observations, xy, missing

    def check(name, function):
        try:
            details = function()
            cases.append(dict(name=name, passed=True, details=details))
        except Exception as error:
            cases.append(dict(name=name, passed=False, error=repr(error), traceback=traceback.format_exc()))

    regular = np.arange(90, dtype=float) / 40.

    def smooth_case():
        video, observations, _, _ = sample(regular, change=False)
        result = module.propose(video, observations)
        assert not result["candidates"], result
        assert result["counts"]["gaps"] == 1
        return result["counts"]

    def turn_case(clock, tau=1.):
        video, observations, _, missing = sample(clock, tau=tau)
        result = module.propose(video, observations)
        assert len(result["candidates"]) == 1, result
        candidate = result["candidates"][0]
        assert missing[candidate["frame_id"]]
        assert abs(candidate["tau_seconds"] - tau) < .020, candidate
        assert abs(clock[candidate["frame_id"]] - tau) <= np.max(np.diff(clock)), candidate
        assert np.linalg.norm(np.array([candidate["x"], candidate["y"]]) / video["height"] - [.75, .68]) < .006
        return dict(frame_id=candidate["frame_id"], tau_seconds=candidate["tau_seconds"],
                    true_tau=tau, score=candidate["score"], counts=result["counts"])

    def scale_case():
        video, observations, _, _ = sample(regular)
        large, scaled, _, _ = sample(regular, factor=2.)
        first = module.propose(video, observations)["candidates"][0]
        second = module.propose(large, scaled)["candidates"][0]
        assert first["frame_id"] == second["frame_id"]
        assert first["tau_seconds"] == second["tau_seconds"]
        assert first["score"] == second["score"]
        assert second["x"] == first["x"] * 2 and second["y"] == first["y"] * 2
        return dict(frame_and_time_exact=True, relative_coordinates_exact=True)

    def empty_case():
        video, _, _, _ = sample(regular)
        result = module.propose(video, [])
        assert result["counts"]["reliable_observations"] == 0 and result["candidates"] == []
        return result["counts"]

    def sparse_case():
        video, observations, _, _ = sample(regular, sparse=True)
        result = module.propose(video, observations)
        assert not result["candidates"]
        assert result["counts"]["reasons"] == {"insufficient_local_support": 1}, result
        return result["counts"]

    def discontinuity_case():
        video, observations, _, _ = sample(regular, source_gap=True)
        result = module.propose(video, observations)
        assert not result["candidates"]
        assert result["counts"]["reasons"] == {"source_time_discontinuity": 1}, result
        return result["counts"]

    check("noisy_smooth_arc_missing_frames", smooth_case)
    check("noisy_known_velocity_change_40fps", lambda: turn_case(regular))
    irregular = np.concatenate([[0.], np.cumsum(.024 + .004 * np.sin(np.arange(89) * .37))])
    check("noisy_velocity_change_irregular_native_pts", lambda: turn_case(irregular, tau=.99))
    check("uniform_double_image_scale", scale_case)
    check("empty_observations", empty_case)
    check("insufficient_bilateral_support", sparse_case)
    check("do_not_cross_source_pts_gap", discontinuity_case)
    report = dict(passed=all(case["passed"] for case in cases), scope="synthetic_only",
                  cases=cases, seconds=time.perf_counter() - started,
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  config=module.CONFIG, seed=20261107,
                  real_data_read=False, gt_read=False, model_calls=0, ssh_calls=0)
    out = EXP / "analysis/mechanism_checks_v001.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

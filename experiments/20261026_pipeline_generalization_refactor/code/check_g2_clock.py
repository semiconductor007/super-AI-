"""Standard-library, synthetic-only checks of G2's native timestamp contract.

The fake ``av`` module yields timestamp records from memory. Its input paths
point to empty synthetic placeholders, never competition videos. No detector,
auxiliary model, checkpoint, external dataset, or network client is imported.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import traceback
from types import ModuleType, SimpleNamespace


EXPERIMENT = Path("experiments/20261026_pipeline_generalization_refactor")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeAV(ModuleType):
    def __init__(self, path, frames):
        super().__init__("av")
        self.expected_path = str(path)
        self.frames = list(frames)
        self.opened = []
        self.closed = 0

    def open(self, path):
        require(path == self.expected_path, "Indexer opened an undeclared source")
        self.opened.append(path)
        owner = self
        stream = object()

        class Container:
            streams = SimpleNamespace(video=[stream])

            def __enter__(self):
                return self

            def __exit__(self, *unused):
                owner.closed += 1

            def decode(self, chosen):
                require(chosen is stream, "Indexer did not use the selected video stream")
                yield from owner.frames

        return Container()


@contextmanager
def fake_av(path, frames):
    missing = object()
    previous = sys.modules.get("av", missing)
    module = FakeAV(path, frames)
    sys.modules["av"] = module
    try:
        yield module
    finally:
        if previous is missing:
            sys.modules.pop("av", None)
        else:
            sys.modules["av"] = previous


def frames(ticks, base=Fraction(1, 1000)):
    return [SimpleNamespace(pts=tick, time_base=base) for tick in ticks]


def metadata(path, count, fps=25):
    return SimpleNamespace(path=str(path), n_frames=count, fps=fps)


def expected_error(action, error_type=ValueError, contains=None):
    try:
        action()
    except error_type as error:
        require(contains is None or contains in str(error),
                f"Unexpected error text: {error}")
        return {"exception": type(error).__name__, "message": str(error)}
    raise AssertionError(f"Expected {error_type.__name__}")


def check_clock(NativeTime, scratch, checks):
    relative = Path("videos") / "synthetic.mp4"
    source = scratch / relative
    source.parent.mkdir(parents=True)
    source.write_bytes(b"")
    context = SimpleNamespace(input_dir=str(scratch))
    ticks = [1250, 1267, 1341, 1510]
    expected = [1.25, 1.267, 1.341, 1.51]

    def check(name, action):
        try:
            detail = action()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as error:
            checks.append({"name": name, "passed": False,
                           "error": f"{type(error).__name__}: {error}",
                           "traceback": traceback.format_exc(limit=3)})

    def index_nonzero_irregular():
        clock = NativeTime(context, metadata(relative, 4, fps=999))
        with fake_av(source, frames(ticks)) as av:
            actual = [clock.resolve({"frame_id": i, "pts": None}) for i in range(4)]
            require(actual == expected, "Native PTS were shifted, rounded, or guessed from FPS")
            require(av.opened == [str(source)] and av.closed == 1,
                    "Native source must be opened once and closed")
        receipt = clock.receipt()
        require(receipt["sources"] == ["actual_video_pts_pyav"], "Wrong source receipt")
        require(receipt["native_pts_count"] == receipt["video_pts_index_count"] == 4,
                "Wrong indexed/consumed counts")
        require(receipt["fps_estimation_used"] is False, "Unexpected FPS estimation")
        return {"values": actual, "index_open_count": 1, "receipt": receipt}

    check("none_indexes_actual_path_once_preserves_nonzero_irregular_pts", index_nonzero_irregular)

    def rational_time_base():
        clock = NativeTime(context, metadata(relative, 3))
        with fake_av(source, frames([90, 92, 97], Fraction(1001, 30000))):
            actual = [clock.resolve({"frame_id": i}) for i in range(3)]
        expected_rational = [float(t * Fraction(1001, 30000)) for t in [90, 92, 97]]
        require(actual == expected_rational, "Rational native time base was not retained")
        return {"values": actual, "absent_pts_key_uses_native_index": True}

    check("native_fractional_time_base_and_absent_pts_key", rational_time_base)

    def explicit_only():
        clock = NativeTime()
        actual = [clock.resolve({"frame_id": i, "pts": t}) for i, t in enumerate(expected)]
        require(actual == expected and clock.file_pts is None,
                "Explicit PTS unexpectedly indexed a file")
        require(clock.receipt()["sources"] == ["explicit_frame_pts"], "Wrong explicit source")
        return clock.receipt()

    check("explicit_pts_needs_no_input_file_or_fps", explicit_only)

    def mixed(explicit_first):
        clock = NativeTime(context, metadata(relative, 4))
        with fake_av(source, frames(ticks)) as av:
            actual = []
            for i, t in enumerate(expected):
                supplied = t if (i < 2 if explicit_first else i == 1) else None
                actual.append(clock.resolve({"frame_id": i, "pts": supplied}))
            require(actual == expected and len(av.opened) == 1, "Mixed PTS mismatch")
        require(clock.sources == {"explicit_frame_pts", "actual_video_pts_pyav"},
                "Mixed provenance was not retained")
        return {"values": actual, "sources": sorted(clock.sources)}

    check("explicit_then_none_matching", lambda: mixed(True))
    check("none_then_explicit_matching", lambda: mixed(False))

    def wrong_explicit_before_index():
        clock = NativeTime(context, metadata(relative, 4))
        clock.resolve({"frame_id": 0, "pts": 12.})
        with fake_av(source, frames(ticks)):
            detail = expected_error(lambda: clock.resolve({"frame_id": 1, "pts": None}),
                                    contains="disagree")
        require(len(clock.values) == 1, "Rejected mixed PTS advanced consumed state")
        return detail

    check("explicit_then_none_wrong_time_origin_rejected", wrong_explicit_before_index)

    def wrong_explicit_after_index():
        clock = NativeTime(context, metadata(relative, 4))
        with fake_av(source, frames(ticks)):
            clock.resolve({"frame_id": 0, "pts": None})
            detail = expected_error(lambda: clock.resolve({"frame_id": 1, "pts": 1.268}),
                                    contains="disagree")
        require(len(clock.values) == 1, "Rejected explicit PTS advanced consumed state")
        return detail

    check("none_then_explicit_mismatch_rejected", wrong_explicit_after_index)
    check("none_requires_context_and_video_metadata",
          lambda: expected_error(lambda: NativeTime().resolve({"frame_id": 0, "pts": None}),
                                 contains="Missing PTS"))
    check("none_requires_video_metadata",
          lambda: expected_error(lambda: NativeTime(context).resolve({"frame_id": 0}),
                                 contains="Missing PTS"))

    def missing_file():
        clock = NativeTime(context, metadata("absent.mp4", 1))
        with fake_av(source, frames(ticks)) as av:
            detail = expected_error(lambda: clock.resolve({"frame_id": 0}),
                                    FileNotFoundError, "Native PTS source")
            require(not av.opened, "Missing source reached decoder")
        return detail

    check("missing_file_is_explicit_failure_no_fps_fallback", missing_file)

    def invalid_native(records, count=4, message="native PTS"):
        clock = NativeTime(context, metadata(relative, count))
        with fake_av(source, records) as av:
            detail = expected_error(lambda: clock.resolve({"frame_id": 0}), contains=message)
            require(av.closed == 1 and clock.values == [],
                    "Failed indexing leaked its container or consumed values")
        return detail

    check("missing_native_pts_rejected",
          lambda: invalid_native(frames([None, 1267, 1341, 1510]), message="no native timestamp"))
    check("missing_native_time_base_rejected",
          lambda: invalid_native([SimpleNamespace(pts=1, time_base=None)], 1,
                                 "no native timestamp"))
    check("duplicate_native_pts_rejected", lambda: invalid_native(frames([1250, 1267, 1267, 1510])))
    check("backward_native_pts_rejected", lambda: invalid_native(frames([1250, 1267, 1200, 1510])))
    for label, value in [("nan", float("nan")), ("positive_infinity", float("inf")),
                         ("negative_infinity", -float("inf"))]:
        check(f"nonfinite_native_{label}_rejected",
              lambda value=value: invalid_native(frames([value, 1267, 1341, 1510])))
    check("native_frame_count_mismatch_rejected",
          lambda: invalid_native(frames(ticks[:-1]), message="PTS frame count"))

    def native_exhausted(explicit):
        clock = NativeTime(context, metadata(relative, 4))
        with fake_av(source, frames(ticks)):
            for i in range(4):
                clock.resolve({"frame_id": i})
            detail = expected_error(lambda: clock.resolve({"frame_id": 4, "pts": 2. if explicit else None}),
                                    contains="disagree" if explicit else "exceeds")
        require(len(clock.values) == 4, "Out-of-range call advanced consumed state")
        return detail

    check("none_cannot_exceed_indexed_video", lambda: native_exhausted(False))
    check("explicit_cannot_exceed_existing_index", lambda: native_exhausted(True))

    for label, fid in [("nonzero_start", 1), ("negative", -1), ("boolean", False),
                       ("floating_point", 0.)]:
        check(f"invalid_frame_id_{label}_rejected",
              lambda fid=fid: expected_error(lambda: NativeTime().resolve({"frame_id": fid, "pts": 0.}),
                                            contains="Contiguous"))

    def skipped_frame():
        clock = NativeTime()
        clock.resolve({"frame_id": 0, "pts": 5.})
        return expected_error(lambda: clock.resolve({"frame_id": 2, "pts": 5.08}),
                              contains="Contiguous")

    check("noncontiguous_frame_sequence_rejected", skipped_frame)
    for label, value in [("boolean", True), ("nan", float("nan")),
                         ("positive_infinity", float("inf")),
                         ("negative_infinity", -float("inf"))]:
        check(f"invalid_explicit_pts_{label}_rejected",
              lambda value=value: expected_error(lambda: NativeTime().resolve({"frame_id": 0, "pts": value})))
    for label, value in [("duplicate", 5.), ("backward", 4.9)]:
        def explicit_nonincreasing(value=value):
            clock = NativeTime()
            clock.resolve({"frame_id": 0, "pts": 5.})
            return expected_error(lambda: clock.resolve({"frame_id": 1, "pts": value}),
                                  contains="strictly increasing")
        check(f"explicit_pts_{label}_rejected", explicit_nonincreasing)

    def state_isolation():
        first = NativeTime(context, metadata(relative, 4))
        with fake_av(source, frames(ticks)):
            first.resolve({"frame_id": 0})
        second = NativeTime(context, metadata(relative, 2))
        require(second.values == [] and second.file_pts is None and not second.sources,
                "New per-video clock inherited old state")
        with fake_av(source, frames([9000, 9100])):
            require([second.resolve({"frame_id": i}) for i in range(2)] == [9., 9.1],
                    "Second video retained first video's timestamps")
        require(first.values == [1.25] and first.file_pts == expected,
                "Second video mutated previous clock")
        return {"first_consumed": first.values, "second_consumed": second.values}

    check("per_video_clock_state_isolation", state_isolation)


def check_old_functions(e03, e05, checks):
    cfg = e03.EventConfig(variant="R", change_threshold=12.)

    def observations(times, ys):
        return [dict(frame_id=i, timestamp_sec=t, x=300.+4*i, y=y,
                     confidence=.9, visible=True)
                for i, (t, y) in enumerate(zip(times, ys))]

    def temporal_counterexample():
        uniform = observations([0., .06, .12, .18, .24], [200., 212., 224., 212., 200.])
        irregular = observations([0., .04, .08, .20, .24], [200., 212., 224., 212., 200.])
        a, da = e03.generate_events(uniform, cfg)
        b, db = e03.generate_events(irregular, cfg)
        require([p["frame_id"] for p in a] == [2] and not b,
                "Original R/12 no longer reproduces the time-gap counterexample")
        ea = e05.upward_continuous({"frame_id": 2}, uniform)
        eb = e05.upward_continuous({"frame_id": 2}, irregular)
        require(ea["passed"] and not eb["passed"] and eb["reason"] == "support_gap",
                "Original E05 no longer reproduces native-time support-gap behavior")
        return {"same_duration_seconds": .24, "uniform_e03_selected": [2],
                "irregular_e03_selected": [], "irregular_e03_gap_unavailable": db["gap_support_unavailable"],
                "uniform_e05_passed": ea["passed"], "irregular_e05_reason": eb["reason"],
                "thresholds_changed": False, "event_truth_claimed": False}

    def cfr25_origin():
        rows = observations([i/25 for i in range(5)], [200., 208., 216., 208., 200.])
        shifted = [{**p, "timestamp_sec": p["timestamp_sec"]+7.125} for p in rows]
        a, da = e03.generate_events(rows, cfg)
        b, db = e03.generate_events(shifted, cfg)
        require([p["frame_id"] for p in a] == [p["frame_id"] for p in b] == [2],
                "CFR25 source origin changed selected frame")
        require(all(math.isclose(x["score"], y["score"], rel_tol=1e-12, abs_tol=1e-12)
                    for x, y in zip(da["centers"], db["centers"])),
                "CFR25 translation changed score beyond subtraction roundoff")
        require(e05.upward_continuous({"frame_id": 2}, rows)["passed"] and
                e05.upward_continuous({"frame_id": 2}, shifted)["passed"],
                "CFR25 source origin changed E05 support decision")
        return {"selected_frames": [2], "origin_shift_seconds": 7.125,
                "score_comparison": "relative/absolute 1e-12, diagnostic only; runtime unchanged"}

    for name, action in [("unchanged_e03_e05_same_duration_native_gap_counterexample", temporal_counterexample),
                         ("unchanged_e03_e05_cfr25_time_origin_invariance", cfr25_origin)]:
        try:
            checks.append({"name": name, "passed": True, "detail": action()})
        except Exception as error:
            checks.append({"name": name, "passed": False,
                           "error": f"{type(error).__name__}: {error}",
                           "traceback": traceback.format_exc(limit=3)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Output exists; choose a new path")
    base = workspace / EXPERIMENT
    participant = base / "versions/v002/participant/pingpang/participant"
    paths = {"native_time": participant / "generalization_time_v001/native_time.py",
             "e03": participant / "e03_events.py",
             "e05": participant / "e05_gap_v001/release.py"}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit("G2 runtime not ready: " + ", ".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    checks = []
    native = load_source(paths["native_time"], "g2_clock_check_native_time")
    e03 = load_source(paths["e03"], "g2_clock_check_e03")
    e05 = load_source(paths["e05"], "g2_clock_check_e05")
    av_before = sys.modules.get("av")
    with tempfile.TemporaryDirectory(prefix="g2-clock-synthetic-", dir=output.parent) as directory:
        fixture_root = Path(directory).resolve()
        require(fixture_root.is_relative_to(output.parent), "Synthetic fixture escaped its output directory")
        check_clock(native.NativeTime, fixture_root, checks)
    require(sys.modules.get("av") is av_before, "Fake av module leaked outside the checks")
    check_old_functions(e03, e05, checks)
    report = {"schema": "g2_native_clock_synthetic_checks.v1", "passed": all(c["passed"] for c in checks),
              "checks_passed": sum(c["passed"] for c in checks), "checks_total": len(checks),
              "mode": "standard_library_fake_av_and_original_pure_functions",
              "source_sha256": {name: digest(path) for name, path in paths.items()},
              "helper_sha256": digest(Path(__file__)), "checks": checks,
              "real_video_decodes": 0, "real_video_payload_reads": 0,
              "labels_read": 0, "weights_loaded": 0, "model_forwards": 0,
              "gpu_used": False, "network_used": False,
              "limitations": ["Fake timestamp stream proves lifecycle and validation behavior, not PyAV codec compatibility.",
                              "This is not full-pipeline equivalence, real-video accuracy, FPS, or GPU frame-order acceptance.",
                              "G2 timestamp injection changes only E03/E05; other pipeline clocks remain legacy."]}
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(output), "passed": report["passed"],
                      "checks_passed": report["checks_passed"], "checks_total": report["checks_total"],
                      "real_model_forwards": 0}, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

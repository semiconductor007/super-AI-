"""CPU synthetic lifecycle and read-only allowed121 feature-equivalence checks."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import traceback

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
VERSION = EXP / "versions/heads_runtime_v001"
sys.path.insert(0, str(VERSION / "participant/pingpang"))
import numpy as np
from core.types import Landing, VideoMeta, RunContext
from participant.heads_runtime_v001.stream import StreamFilter, feature_sha
from participant.candidate_heads_2d_v001.features import extract_candidate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rejected(call):
    try:
        call()
    except (ValueError, RuntimeError, FileNotFoundError):
        return
    raise AssertionError("Expected rejection")


def keep(feature):
    return dict(joint_delete=False, tcn_delete=False)


def populated(times, detections=None, predictor=keep):
    stream = StreamFilter(200, 100, len(times), "joint", predictor)
    for f, pts in enumerate(times):
        stream.observe(f, pts, detections[f] if detections is not None else dict(x=50., y=40., conf=.9))
    return stream


def synthetic(output):
    tests = []
    def passed(name):
        tests.append(name)
    # Include an observation exactly +.30, which may win the last +.28 slot.
    times = [7., 7.04, 7.08, 7.12, 7.18, 7.22, 7.28, 7.32, 7.38, 7.42, 7.45]
    full = populated(times)
    partial = StreamFilter(200, 100, len(times), "joint", keep)
    event = Landing(2, 50., 40.)
    for f in range(9):
        partial.observe(f, times[f], dict(x=50., y=40., conf=.9))
    partial.enqueue([event])
    assert partial.release() == []  # Input at 7.38 observes only native7=7.32.
    partial.observe(9, times[9], dict(x=50., y=40., conf=.9))
    assert partial.release() == []  # Native8=7.38 exactly center+.30 is not a completed watermark.
    partial.observe(10, times[10], dict(x=50., y=40., conf=.9))
    assert partial.release() == [event]
    expected = extract_candidate(list(full.observations.values()), 2, times, 200, 100)
    assert partial.decisions[0]["feature_sha256"] == feature_sha(expected)
    assert expected["slots"][-1]["native_frame"] == 8
    passed("nonzero_irregular_clock_and_exact_plus_030_boundary_observation")
    assert partial.release(eof=True) == []
    rejected(lambda: partial.release(eof=True))
    passed("finish_once_and_no_duplicate_release")
    s = populated([5., 5.04, 5.09])
    tail = Landing(1, 50., 40.); s.enqueue([tail]); assert s.release() == []
    assert s.release(eof=True)[0] is tail
    assert s.decisions[0]["slot_native_frames"][7] == 1
    assert 2 not in s.decisions[0]["slot_native_frames"]
    passed("eof_partial_context_preserves_missing_last_native_observation_and_event_object")
    s = StreamFilter(200, 100, 4, "joint", keep)
    s.observe(0, 3., dict(x=float("nan"), y=0., conf=0.))
    assert s.observations == {} and s.padding_calls == 1
    s.observe(1, 3.04, dict(x=2., y=3., conf=.72))
    s.observe(2, 3.08, None)
    assert s.observations[0]["conf"] == .72 and 1 not in s.observations
    passed("padding_discard_low_confidence_retained_missing_detection_not_synthesized")
    rejected(lambda: s.enqueue([Landing(0, 2.0001, 3.)]))
    rejected(lambda: s.enqueue([Landing(1, 2., 3.)]))
    rejected(lambda: s.observe(3, 3.08, None))
    passed("center_xy_missing_center_and_nonincreasing_clock_rejected")
    rejected(lambda: s.release(eof=True))
    passed("incomplete_native_frame_count_rejected")
    s = populated([float(f)/25 for f in range(20)], predictor=lambda feature: dict(joint_delete=True))
    s.enqueue([Landing(5, 50., 40.)]); assert s.release(eof=True) == []
    assert s.receipt()["deleted"] == 1 and s.receipt()["parent_events"] == 1
    passed("deletion_only_and_accounting")
    # Real frozen head arithmetic on random synthetic heads, never final weights.
    import torch
    from participant.heads_runtime_v001.loader import cpu_threads
    from participant.candidate_heads_2d_v001.inference import deletion_flags
    flags = deletion_flags(np.array([[.5,.5],[.1,.9],[.1,.9]]), np.array([[.3,.4,.3],[.2,.4,.4],[.2,.5,.3]]))
    assert flags["joint_delete"].tolist() == [False, False, True]
    passed("strict_comparisons_and_ties_keep")
    before = torch.get_num_threads()
    try:
        with cpu_threads(torch):
            assert torch.get_num_threads() == 2
            raise RuntimeError("injected head error")
    except RuntimeError:
        pass
    assert torch.get_num_threads() == before
    start = time.perf_counter()
    for _ in range(20):
        with cpu_threads(torch):
            pass
    switch_seconds = time.perf_counter() - start
    passed("torch_thread_restored_even_on_exception")
    # Real parent _emit/reset/process/finish with only detector and heads faked.
    import participant.p1_entry as parent_module
    import participant.heads_runtime_v001.solution as new_module
    from participant.p1_pts_parallel import Solution as Parent
    y = [20., 22., 25., 31., 37., 45., 50., 46., 40., 34., 29., 25., 21., 22., 25., 31., 40., 47., 52., 46., 40., 30., 24., 20.]
    class Detector:
        def __init__(self): self.reset()
        def reset(self): self.i = 0
        def detect(self, frame, width, height):
            i = self.i; self.i += 1
            return dict(x=50., y=y[max(0, i-1)], conf=.9)
    def fake_prepare(obj, context):
        obj.det = Detector()
    class Heads:
        def __init__(self, path, mode): self.info = dict(synthetic=True)
        __call__ = staticmethod(keep)
    old_prepare, old_heads = parent_module.prepare_detector, new_module.CPUHeads
    parent_module.prepare_detector, new_module.CPUHeads = fake_prepare, Heads
    try:
        parent, new = Parent(), new_module.JointSolution()
        parent.prepare(RunContext("unused", str(output / "parent_fake"), "cpu"))
        new.prepare(RunContext("unused", str(output / "new_fake"), "cpu"))
        totals = 0
        for vid in ("synthetic_a", "synthetic_b"):
            meta = VideoMeta(vid, "unused", "unused", 25, 200, 100, len(y))
            parent.reset(meta); new.reset(meta)
            p, q = [], []
            for f in range(len(y)):
                fm = dict(frame_id=f, pts=9.+f*.04, width=200, height=100, video_id=vid)
                p.extend(parent.process_frame(None, fm)); q.extend(new.process_frame(None, fm))
            p.extend(parent.finish_video(meta)); q.extend(new.finish_video(meta))
            assert [v.to_dict() for v in p] == [v.to_dict() for v in q]
            assert parent.last_emit == new.last_emit and parent.emission_history == new.emission_history
            assert new.head_stream.detect_calls == len(y) and not new.head_stream.observations
            totals += len(p)
        assert totals > 0
    finally:
        parent_module.prepare_detector, new_module.CPUHeads = old_prepare, old_heads
    passed("actual_parent_selection_cooldown_lifecycle_two_videos_unchanged_with_fake_detector_heads")
    # Final fitted CPU heads are loaded by sealed SHA and receive only one
    # explicitly synthetic feature window. This is not a candidate evaluation.
    from participant.heads_runtime_v001.loader import CPUHeads
    weight_root = EXP/"weights/final_v001"
    start = time.perf_counter()
    joint = CPUHeads(weight_root,"joint")
    result = joint(expected)
    tcn = CPUHeads(weight_root,"tcn")
    single = tcn(expected)
    assert single["tcn_scores"] == result["tcn_scores"]
    assert single["tcn_delete"] == result["tcn_delete"]
    assert result["joint_delete"] == (result["tcn_delete"] and result["mlp_delete"])
    assert torch.get_num_threads() == before
    load_contract_seconds = time.perf_counter()-start
    passed("final_checkpoint_strict_sha_norm_classes_cpu_load_and_single_synthetic_window_per_entry")
    return tests, dict(torch_version=torch.__version__, original_threads=before,
                      twenty_thread_contexts_seconds=switch_seconds, synthetic_parent_events=totals,
                      final_cpu_load_and_synthetic_contract_seconds=load_contract_seconds,
                      final_weight_manifest_sha256=sha(weight_root/"manifest.json"), final_cpu_head_forwards=3)


def cache_equivalence():
    root = WORK / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
    if sha(root / "manifest.json") != "18c7105452349dda0cf2400f75b98e8bc625b73055fbdb9874a31c4be15494a2":
        raise ValueError("Allowed-only reservoir seal differs")
    features = WORK / "experiments/20261103_native_dual_evidence/runs/features_2d_v001/features_2d.npz"
    assert sha(features) == "cf46a903bcedfc9ba508930fae9a4a30070899fd0353fd15fa73b39ee44534d3"
    manifest = json.loads((root / "manifest.json").read_text())
    tracked = {r["path"]: r["sha256"] for r in manifest["files"]}
    def load(name, lines=False):
        assert sha(root/name) == tracked[name]
        text = (root/name).read_text(encoding="utf-8")
        return [json.loads(x) for x in text.splitlines()] if lines else json.loads(text)
    videos = load("runtime/videos.json")["clips"]
    ids = {x["clip_id"] for x in videos}; assert len(ids) == 121
    observations = load("runtime/observations.jsonl", True)
    candidates = load("runtime/candidates.jsonl", True)
    membership = load("metadata/candidate_membership.jsonl", True)
    assert all(r["video_id"] in ids for r in observations+candidates+membership)
    parents = {r["candidate_id"] for r in membership if r["p1_parent_member"]}
    assert len(parents) == 799 and len(candidates) == 921
    arrays = np.load(features, allow_pickle=False)
    candidates_by_video, raw = {v: [] for v in ids}, {v: [] for v in ids}
    for row in observations: raw[row["video_id"]].append(row)
    for i, row in enumerate(candidates):
        if row["candidate_id"] in parents: candidates_by_video[row["video_id"]].append((i, row))
    checked = 0
    for video in videos:
        vid = video["clip_id"]; expected = {}; releases = {}
        for i, row in candidates_by_video[vid]:
            expected[row["native_frame"]] = i
            availability = row["availability"]
            f = availability["recorded_at_input_frame"]
            if availability["phase"] == "finish_video": f = video["frame_count"]
            releases.setdefault(f, []).append(row)
        def compare(feature):
            nonlocal checked
            center = feature["slots"][7]["native_frame"]
            index = expected[center]
            assert np.array_equal(feature["sequence_2d"], arrays["sequence_2d"][index])
            assert np.array_equal(feature["summary_2d"], arrays["summary_2d"][index])
            checked += 1
            return keep(feature)
        s = StreamFilter(video["width"], video["height"], video["frame_count"], "joint", compare)
        out = []
        def enqueue(f):
            s.enqueue([Landing(r["native_frame"], r["center_observation"]["x"], r["center_observation"]["y"])
                       for r in releases.get(f, [])])
        for row in raw[vid]:
            f = row["input_frame"]
            assert row["native_frame"] == (f-1 if f else None)
            assert row["center_is_padding"] is (f == 0)
            assert row["input_pts_seconds"] == video["pts_seconds"][f]
            s.observe(f, row["input_pts_seconds"], row["detection"])
            enqueue(f); out.extend(s.release())
        enqueue(video["frame_count"]); out.extend(s.release(eof=True))
        assert len(out) == len(expected) and s.closed
    assert checked == 799
    return dict(videos=121, detector_rows=len(observations), parent_feature_rows=checked,
                exact_sequence_and_summary_arrays=True, heads_called=False, labels_read=False,
                reservoir_manifest_sha256=sha(root/"manifest.json"), feature_npz_sha256=sha(features))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    doc = dict(passed=False, started_utc=datetime.now(timezone.utc).isoformat(), ball_model_calls=0,
               gpu_model_calls=0, real_candidate_head_calls=0, training_runs=0, scoring_runs=0, server_connections=0)
    try:
        tests, cost = synthetic(args.output)
        doc.update(tests=tests, synthetic_cost=cost, cache_equivalence=cache_equivalence())
        doc["tests"].append("all_799_allowed121_parent_stream_features_exact_equal_frozen_offline_arrays")
        doc.update(passed=True, tests_run=len(doc["tests"]))
    except BaseException as error:
        doc.update(error=str(error), traceback=traceback.format_exc())
    doc.update(elapsed_seconds=time.perf_counter()-start, source_sha256={
        p.relative_to(EXP).as_posix(): sha(p) for p in sorted((VERSION/"participant/pingpang/participant/heads_runtime_v001").glob("*.py"))},
        checker_sha256=sha(__file__))
    import shutil
    (args.output/"source").mkdir()
    for relative in doc["source_sha256"]:
        shutil.copyfile(EXP/relative,args.output/"source"/Path(relative).name)
    shutil.copyfile(__file__,args.output/"source"/Path(__file__).name)
    (args.output/"receipt.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

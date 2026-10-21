"""Reproduce frozen choices with the runnable adapter; no upstream inference."""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch

read = lambda p: json.loads(Path(p).read_text(encoding="utf-8-sig"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def function(path, name):
    nodes = [n for n in ast.parse(path.read_text(encoding="utf-8-sig")).body
             if isinstance(n, ast.FunctionDef) and n.name == name]
    env = dict(Counter=Counter, itertools=itertools, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env[name]


def lines(path):
    result = defaultdict(list)
    for s in path.read_text(encoding="utf-8-sig").splitlines():
        if s.strip():
            row = json.loads(s)
            result[row["video_id"]].append(row)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--run", default="replay_v001")
    args = ap.parse_args()
    root, exp = args.project.resolve(), args.experiment.resolve()
    out = exp / "runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    save = lambda n, x: (out / n).write_text(json.dumps(x, indent=2, ensure_ascii=False) + "\n")
    state = dict(started_at=datetime.now().astimezone().isoformat(), status="running",
                 training_runs=0, upstream_forwards=0, complete_video_runs=0)
    save("run_status.json", state)
    try:
        torch.set_num_threads(1)
        runtime = exp / "versions/v001/participant/pingpang"
        sys.path.insert(0, str(runtime))
        from participant.ds_unified_v001.gate import Gate
        from participant.contact_pair_v001.features import make_features
        from participant.contact_pair_v001.runtime import Head
        head = Head()
        gates = {p: Gate(p) for p in ("binary", "and", "threeclass")}
        ds = root / "deepseek_audit"
        old3 = module("old3", ds / "experiments/20261020_3d_fallback_gate/candidate/participant/pingpang/participant/contact_fallback_v001/gate.py").Gate()
        old2 = module("old2", ds / "20261020_pingpang_idea_review/candidate/participant/pingpang/participant/existence_gate_v001/gate.py").Gate()
        integration = root / "experiments/20261018_event_selector_integration"
        fs = module("frozen_scorer", integration / "code/frozen_scorer.py")
        ver = root / "experiments/20261016_event_verifier"
        coverage = function(ver / "code/run_pair_selection.py", "coverage")
        clusters = function(ver / "versions/v001/participant/pingpang/participant/event_verifier_v001/interval_loss.py", "clusters")
        counts, inputs = Counter(), []

        def tcn(x):
            with torch.backends.mkldnn.flags(enabled=False), torch.inference_mode():
                return torch.softmax(head.model((torch.from_numpy(x)-head.mean)/head.std), -1).numpy()[:, 1]

        def verify(x, hs=None):
            m3, p = gates["threeclass"].evaluate(x)
            m2, v = gates["binary"].evaluate(x)
            assert np.array_equal(p, old3.probabilities(x))
            assert np.array_equal(m3, old3.delete_mask(x))
            assert np.array_equal(v, old2.score(x))
            assert np.array_equal(m2, v < -0.764)
            if hs is not None:
                ma, va = gates["and"].evaluate(x, hs)
                assert np.array_equal(va, v)
                assert np.array_equal(ma, (v < -0.764) & (hs <= .1))
            counts.update(timelines=1, frames=len(x))

        pub = root / "participant/pingpang/public_data"
        manifest = read(pub / "manifest.json")["videos"]
        gt = lines(pub / "gt_public.jsonl")
        parents = lines(integration / "runs/full_v001/candidate/predictions.jsonl")
        public_rows, score_by = [], defaultdict(dict)
        predictions = defaultdict(list)
        matrices = []
        for v in manifest:
            vid = v["video_id"]
            path = integration / f"runs/full_v001/candidate/diagnostics/{vid}_events.json"
            d = read(path)
            x = make_features(d, v["n_frames"], width=v["width"], height=v["height"],
                              fps=d["automatic_z"].get("actual_container_fps") or v["fps"])
            hs = tcn(x)
            verify(x, hs)
            matrices.append((x, parents[vid]))
            inputs.append(dict(path=str(path.relative_to(root)), sha256=sha(path)))
            arms = {"baseline": parents[vid]}
            reports = {}
            for policy, gate in gates.items():
                arms[policy], reports[policy] = gate.apply(x, parents[vid], hs)
            for policy, ps in arms.items():
                score_by[policy][vid] = fs.score_events(ps, gt[vid])
                predictions[policy].extend(ps)
            public_rows.append(dict(video_id=vid, angle=v["angle"], decisions=reports,
                                    scores={p: score_by[p][vid] for p in arms}))
        public = {}
        for policy, scores in score_by.items():
            angles = {}
            for angle in fs.ANGLES:
                q = {k: sum(scores[v["video_id"]][k] for v in manifest if v["angle"] == angle)
                     for k in ("tp", "fp", "fn", "predictions", "ignored_predictions")}
                q["points"] = 25 * fs.prf(q["tp"], q["fp"], q["fn"])["f1"]
                angles[angle] = q
            public[policy] = dict(per_angle=angles, accuracy_points=sum(q["points"] for q in angles.values()),
                                  **{k: sum(q[k] for q in angles.values()) for k in ("tp", "fp", "fn")})
        expected = {"baseline": (80,25,12,61.490217099973194), "binary": (75,9,17,63.400037),
                    "and": (79,21,13,61.826923), "threeclass": (78,16,14,62.86674759108702)}
        for policy, (tp, fp, fn, points) in expected.items():
            assert tuple(public[policy][k] for k in ("tp","fp","fn")) == (tp,fp,fn)
            assert abs(public[policy]["accuracy_points"] - points) < 1e-6
        for policy, ps in predictions.items():
            (out / f"{policy}_predictions.jsonl").write_text("".join(json.dumps(p)+"\n" for p in ps))
        save("public.json", dict(summary=public, videos=public_rows))
        cache = ver / "runs/pilot_v001_features"
        idx = read(cache / "index.json")
        arrays = {}
        # All230: exact engineering parity, not a pooled generalization score.
        for seg in idx["segments"]:
            path = cache / seg["path"]
            assert sha(path) == seg["sha256"]
            x = np.load(path, allow_pickle=False)["features"]
            verify(x)
            arrays[seg["segment_id"]] = (seg, x)
            inputs.append(dict(path=str(path.relative_to(root)), sha256=sha(path)))
        internal = {}
        oldaudit = read(root / "experiments/20261020_pipeline_combination_audit/runs/audit_v001/internal_head_combinations.json")
        and_audit = read(root / "experiments/20261020_pipeline_combination_audit/runs/conjunction_v001/conjunction_check.json")
        for role, dirname, evaluation in (
            ("development", "pair_selection_v003", "development_evaluation.json"),
            ("confirmation", "confirmation_selection_v001", "confirmation_evaluation.json"),
        ):
            source = ver / "runs" / dirname
            old = lines(source / "predictions.jsonl")
            totals, details = defaultdict(Counter), []
            for rec in read(source / evaluation)["segments"]:
                sid = rec["segment_id"]
                seg, x = arrays[sid]
                groups, _ = clusters(seg["events"], seg["unknown_frames"])
                labels = [e for g in groups for e in g["events"]]
                hs = tcn(x)
                ma, values = gates["and"].evaluate(x, hs)
                assert np.array_equal(ma, (old2.score(x) < -.764) & (hs <= .1))
                arms = {"baseline": old[sid]}
                reports, metrics = {}, {}
                for policy, gate in gates.items():
                    arms[policy], reports[policy] = gate.apply(x, old[sid], hs)
                for policy, ps in arms.items():
                    q = coverage(labels, ps)
                    metrics[policy] = q
                    totals[policy].update(outputs=len(ps), eligible_landings=q["eligible_landings"],
                                          covered_landings=q["one_to_one_covered_landings"])
                    totals[policy].update(q["categories"])
                lost = {p: sorted(set(metrics["baseline"]["individually_covered_ids"]) -
                                  set(metrics[p]["individually_covered_ids"])) for p in gates}
                details.append(dict(segment_id=sid, video_id=seg["video_id"], metrics=metrics,
                                    lost=lost, decisions=reports))
            assert dict(totals["baseline"]) == oldaudit[role]["totals"]["old_head"]
            assert dict(totals["binary"]) == oldaudit[role]["totals"]["both_heads"]
            assert dict(totals["and"]) == and_audit["results"][role]["totals"]["old_head_then_conjunction"]
            assert totals["threeclass"]["covered_landings"] == (130 if role == "development" else 91)
            internal[role] = dict(totals=totals, segments=details)
        save("internal.json", internal)
        timing = []
        # Local components only, fixed one warm-up + seven repeats.
        for repeat in range(8):
            row = {}
            for policy, gate in gates.items():
                t = time.perf_counter()
                for x, ps in matrices:
                    hs = tcn(x) if policy == "and" else None
                    gate.apply(x, ps, hs)
                row[policy] = time.perf_counter() - t
            if repeat:
                timing.append(row)
        save("summary.json", dict(public=public,
             internal={r: v["totals"] for r,v in internal.items()},
             exact_old_gate_parity=dict(counts), timings_seconds_15_cached_videos=timing,
             timing_scope="CPU gate only; AND includes extra TCN; excludes feature rebuild, upstream, I/O and prepare",
             full_fps=None, torch=torch.__version__, numpy=np.__version__))
        save("inputs.json", inputs)
        state.update(status="passed", exit_code=0)
        print(json.dumps(dict(public=public, internal={r:v["totals"] for r,v in internal.items()},
                              parity=counts), ensure_ascii=False))
    except Exception as e:
        state.update(status="failed", exit_code=1, error=repr(e))
        raise
    finally:
        state["finished_at"] = datetime.now().astimezone().isoformat()
        save("run_status.json", state)
        (out / "exit_code.txt").write_text(str(state["exit_code"])+"\n")


if __name__ == "__main__":
    main()

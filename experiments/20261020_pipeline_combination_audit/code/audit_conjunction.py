"""One fixed conservative combination, with existing thresholds and no training.

Run AFTER audit_cached_pipeline.py. Internal interval coverage is not contest F1.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import itertools
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
from audit_cached_pipeline import read, sha, events, load_function


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("D:/mCloudDownload"))
    ap.add_argument("--run", default="conjunction_v001")
    args = ap.parse_args()
    root = args.root
    assert Path(args.run).name == args.run
    exp = root / "experiments/20261020_pipeline_combination_audit"
    out = exp / "runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    status = dict(started_at=datetime.now().astimezone().isoformat(), status="running",
                  training_runs=0, full_video_inference_runs=0, gpu_forwards=0, ssh_calls=0)

    def save(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")

    save("run_status.json", status)
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)
        runtime = root / "experiments/20261018_p3_compact_diagnostics/versions/v001/participant/pingpang"
        verifier = root / "experiments/20261016_event_verifier"
        cache = verifier / "runs/pilot_v001_features"
        sys.path.insert(0, str(runtime))
        from participant.contact_pair_v001.runtime import Head
        head = Head()
        weights_path = root / "deepseek_audit/20261020_pingpang_idea_review/candidate/model/existence_gate_v001.npz"
        w = np.load(weights_path, allow_pickle=False)
        assert float(w["threshold"]) == -.764
        files = [weights_path, cache / "index.json",
                 runtime / "participant/weights/contact_pair_v001/temporal_best.pth",
                 verifier / "code/run_pair_selection.py",
                 verifier / "versions/v001/participant/pingpang/participant/event_verifier_v001/interval_loss.py"]
        ns = dict(itertools=itertools, math=math, Counter=Counter)
        coverage = load_function(files[3], "coverage", ns)
        clusters = load_function(files[4], "clusters", ns)
        lookup = {s["segment_id"]: s for s in read(cache / "index.json")["segments"]}
        previous_audit = read(exp / "runs/audit_v001/internal_head_combinations.json")
        result, batches = {}, 0
        for role, name, evaluation in (
            ("development", "pair_selection_v003", "development_evaluation.json"),
            ("confirmation", "confirmation_selection_v001", "confirmation_evaluation.json"),
        ):
            path = verifier / "runs" / name
            files += [path / evaluation, path / "predictions.jsonl"]
            old = events(path / "predictions.jsonl")
            totals, details = defaultdict(Counter), []
            for rec in read(path / evaluation)["segments"]:
                sid = rec["segment_id"]
                seg = lookup[sid]
                groups, _ = clusters(seg["events"], seg["unknown_frames"])
                labels = [e for group in groups for e in group["events"]]
                feature = cache / seg["path"]
                files.append(feature)
                assert sha(feature) == seg["sha256"]
                x = np.load(feature, allow_pickle=False)["features"]
                with torch.backends.mkldnn.flags(enabled=False), torch.inference_mode():
                    hs = torch.softmax(head.model((torch.from_numpy(x)-head.mean)/head.std), -1).numpy()[:, 1]
                a = (x.astype(np.float64)-w["mu"])/w["sd"]
                a = np.maximum(a @ w["W1"].T+w["b1"], 0)
                a = np.maximum(a @ w["W2"].T+w["b2"], 0)
                es = (a @ w["W3"].T+w["b3"])[:, 0]
                batches += 1
                kept = [p for p in old[sid] if not (
                    es[p["frame_id"]] < -.764 and hs[p["frame_id"]] <= .1)]
                measures = {}
                for arm, ps in (("old_head", old[sid]), ("old_head_then_conjunction", kept)):
                    q = coverage(labels, ps)
                    measures[arm] = q
                    totals[arm].update(outputs=len(ps), eligible_landings=q["eligible_landings"],
                                       covered_landings=q["one_to_one_covered_landings"])
                    totals[arm].update(q["categories"])
                lost = sorted(set(measures["old_head"]["individually_covered_ids"]) -
                              set(measures["old_head_then_conjunction"]["individually_covered_ids"]))
                details.append(dict(segment_id=sid, metrics=measures, lost_covered_ids=lost))
            assert dict(totals["old_head"]) == previous_audit[role]["totals"]["old_head"]
            result[role] = dict(totals=totals, segments=details)
        report = dict(policy="after old one-to-one head, delete iff exist < -0.764 AND old conditional landing <= 0.10",
                      scope="one fixed rule, no threshold search; already-opened internal groups; no all-video FP/F1",
                      results=result,
                      inputs=[dict(path=str(p.relative_to(root)), sha256=sha(p)) for p in files],
                      script_sha256=sha(__file__))
        save("conjunction_check.json", report)
        summary = {r: data["totals"] for r, data in result.items()}
        log = json.dumps(summary, ensure_ascii=True, indent=2)
        (out / "run.log").write_text(log + "\n", "utf8")
        print(log)
        status.update(status="ok", exit_code=0, old_head_cpu_batches=batches, existence_numpy_batches=batches)
    except Exception as e:
        status.update(status="failed", exit_code=1, error=repr(e))
        raise
    finally:
        status["finished_at"] = datetime.now().astimezone().isoformat()
        save("run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", "ascii")


if __name__ == "__main__":
    main()

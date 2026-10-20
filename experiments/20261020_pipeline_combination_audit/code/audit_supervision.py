"""Inspect frozen assets and the actual DeepSeek sample builder without training."""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/mCloudDownload"))
    parser.add_argument("--run", default="supervision_v001")
    args = parser.parse_args()
    root = args.root
    exp = root / "experiments/20261020_pipeline_combination_audit"
    if Path(args.run).name != args.run:
        raise ValueError("Run must be one new directory name")
    out = exp / "runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    source = root / "deepseek_audit/20261020_pingpang_idea_review/code/d1_transfer_fix.py"
    verifier = root / "experiments/20261016_event_verifier"
    cache = verifier / "runs/pilot_v001_features"
    labels_path = root / "04_训练集事件标注_154段.json"
    prepared_path = verifier / "prepared/dataset.json"
    split_path = verifier / "analysis/split.json"
    raw = read(labels_path)
    prepared = read(prepared_path)
    assert sha(labels_path) == prepared["labels_sha256"]
    complete = {v["video_id"]: v.get("annotation_provenance", {}).get("complete_video_pass_done") is True
                for v in raw["videos"]}
    roles = {v: role for role, families in read(split_path)["families"].items()
             for family in families for v in family["video_ids"]}
    index = read(cache / "index.json")
    tracked = [source, labels_path, prepared_path, split_path, cache / "index.json"]
    for seg in index["segments"]:
        p = cache / seg["path"]
        assert sha(p) == seg["sha256"]
        tracked.append(p)
    # Only the reviewed build() function, never module-level training code.
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build")
    ns = dict(np=np, idx=index, vids={v["video_id"]:v for v in prepared["videos"]},
              FB=cache, OBS=index["features"].index("observed"), GUARD=3)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), ns)
    built = ns["build"]()
    counters = defaultdict(Counter)
    per_video = []
    for vid, segs in built.items():
        counts = Counter()
        for seg in segs:
            k, f = seg["kind"], seg["f"]
            counts.update(background=int((k==0).sum()), landing=int((k==1).sum()),
                          hit=int((k==2).sum()), masked=int((k<0).sum()),
                          background_on_v002_output=int(((k==0)&(f[:,index["features"].index("parent_selected")]>0)).sum()))
        role = roles[vid]
        counters[role].update(counts)
        counters[role]["videos"] += 1
        if not complete[vid]:
            counters[role]["videos_without_complete_pass_declaration"] += 1
            counters[role]["background_without_complete_pass_declaration"] += counts["background"]
        per_video.append(dict(video_id=vid, role=role, complete_pass_declared=complete[vid], counts=counts))
    excluded = [(v,e) for v in prepared["videos"] for e in v["events"] if not e["label_eligible"]]
    excluded_unmasked = sum(len(set(e["canonical_frames"])-set(v["unknown_frames"])) for v,e in excluded)

    runtime_manifest_path = root / "experiments/20261018_p3_compact_diagnostics/analysis/runtime_manifest.json"
    runtime = root / "experiments/20261018_p3_compact_diagnostics/versions/v001"
    manifest = read(runtime_manifest_path)
    failures = []
    for rel, expected in manifest["files"].items():
        path = runtime / rel
        if not path.exists() or sha(path) != expected:
            failures.append(rel)
    assert not failures, failures
    tracked.append(runtime_manifest_path)
    result = dict(
        checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        runtime_manifest_files_verified=len(manifest["files"]),
        raw_annotation_complete_pass_declarations=sum(complete.values()),
        videos_with_explicit_reviewed_non_event_intervals=sum(bool(v.get("reviewed_non_event_intervals")) for v in raw["videos"]),
        prepared_background_supervision=Counter(v["background_supervision"] for v in prepared["videos"]),
        excluded_events=len(excluded), excluded_event_frames_not_masked=excluded_unmasked,
        actual_ds_builder_counts=counters, per_video=per_video,
        interpretation="Complete-pass declarations are weak coverage evidence, not expert verification. Absence is unknown, not proof of missed labels.",
        training_runs=0, model_forwards=0,
        inputs=[dict(path=str(p.relative_to(root)), sha256=sha(p)) for p in tracked],
        audit_script_sha256=sha(__file__))
    (out / "supervision_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",encoding="utf8")
    (out / "run_status.json").write_text(json.dumps(dict(status="ok",exit_code=0,checked_at=result["checked_at"],
        training_runs=0,model_forwards=0),indent=2)+"\n",encoding="utf8")
    (out / "exit_code.txt").write_text("0\n",encoding="ascii")
    summary = {k:v for k,v in result.items() if k not in ("inputs","per_video")}
    log = json.dumps(summary, ensure_ascii=True)
    (out / "run.log").write_text(log+"\n",encoding="utf8")
    print(log)


if __name__ == "__main__":
    main()

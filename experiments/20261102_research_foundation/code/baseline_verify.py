"""Local runtime identity/import checks and sealed-cache replay (never GPU inference)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import unittest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_manifest(version):
    manifest = json.loads((version / "runtime_manifest.json").read_text(encoding="utf-8"))
    root = version / manifest["root"]
    actual = {str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()}
    expected = {r["path"] for r in manifest["files"]}
    if actual != expected:
        raise ValueError(f"Runtime file set differs: {actual ^ expected}")
    for r in manifest["files"]:
        path = root / r["path"]
        if sha(path) != r["sha256"] or path.stat().st_size != r["bytes"]:
            raise ValueError(f"Runtime hash mismatch: {r['path']}")
    return root, len(expected)


def infrastructure(a, root):
    reports = []
    for task in ("pingpang", "basketball"):
        cmd = [sys.executable, "-B", str(root / task / "integrity.py"), "--verify"]
        p = subprocess.run(cmd, text=True, encoding="utf-8", capture_output=True)
        (a.output / (task + "_integrity.log")).write_text(p.stdout + p.stderr, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"{task} official integrity exit {p.returncode}")
        program = "import sys,json,importlib; sys.path.extend(" + repr([str(x) for x in a.deps]) + ");sys.path.insert(0," + repr(str(root / task)) + ");" + "mods={x:importlib.import_module('participant.'+x) for x in ['solution','official_entry','p1_entry']};" + ("assert mods['solution'].Solution is mods['official_entry'].Solution is mods['p1_entry'].Solution;" if task == "basketball" else "") + "print(json.dumps({k:v.__file__ for k,v in mods.items()}))"
        p = subprocess.run([sys.executable, "-B", "-c", program], text=True, encoding="utf-8", capture_output=True)
        (a.output / (task + "_imports.log")).write_text(p.stdout + p.stderr, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"{task} real imports exit {p.returncode}")
        reports.append({"task": task, "official_integrity_exit": 0, "real_import_exit": 0, "module_paths": json.loads(p.stdout)})
    return {"tasks": reports, "model_calls": 0, "gpu_runs": 0}


def replay(a, root):
    sys.path.insert(0, str(root / "pingpang"))
    from core.types import VideoMeta, RunContext
    from participant.official_entry import Solution as S0
    from participant.p1_entry import Solution as S1
    if sha(a.source / "PACKAGE_MANIFEST.json") != "269bacbcb5554542f12e1f3007d0ac877c342624004d80aa43ee97ea3e57a032":
        raise ValueError("Source package manifest differs from verified delivery ZIP01")
    package = json.loads((a.source / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    expected = {row["path"]: row for row in package["files"]}
    checked = []

    def sealed(rel):
        path = a.source / rel
        info = expected[rel]
        if sha(path) != info["sha256"] or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Source seal mismatch: {rel}")
        checked.append({"path": rel, "sha256": info["sha256"]})
        return path

    manifest = json.loads(sealed("data/manifest.json").read_text(encoding="utf-8"))
    if len(manifest["videos"]) != 15 or sum(x["n_frames"] for x in manifest["videos"]) != 3133:
        raise ValueError("This bounded replay only permits the published 15-clip/3133-frame manifest")
    if a.pts_mode == "none":
        for item in manifest["videos"]:
            rel = "data/" + item["path"]
            path = a.input / item["path"]
            if sha(path) != expected[rel]["sha256"]:
                raise ValueError(f"Runtime input hash mismatch: {path}")
            checked.append({"runtime_input": str(path), "sha256": sha(path)})
    cache = "evidence/official_p1/shared_native_run/native_outputs/"
    reports = []
    predictions = {"S0": [], "S1": []}

    class Detector:
        def __init__(self, rows):
            self.rows = rows
            self.pos = 0
        def reset(self):
            self.pos = 0
        def detect(self, *unused):
            row = self.rows[self.pos]
            assert row["input_frame_id"] == self.pos
            self.pos += 1
            return row["detection"]

    for entry in manifest["videos"]:
        meta = VideoMeta.from_entry(entry)
        prefix = cache + "shared/" + meta.video_id + "/"
        completion = json.loads(sealed(prefix + "completion.json").read_text(encoding="utf-8"))
        assert completion["completed"] and completion["native_frames"] == meta.n_frames
        rows = [json.loads(line) for line in sealed(prefix + "raw_calls.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == meta.n_frames
        for name, old_name, klass in (("S0", "C0", S0), ("S1", "C1", S1)):
            sol = klass()
            sol.det = Detector(rows)
            sol.context = RunContext(str(a.input), str(a.output), "sealed_cache_only")
            sol.reset(meta)
            events = []
            for row in rows:
                pts = row["input_pts_seconds"] if a.pts_mode == "explicit" else None
                actual = [v.to_dict() for v in sol.process_frame(None, {"video_id": meta.video_id, "frame_id": row["input_frame_id"], "pts": pts, "width": meta.width, "height": meta.height})]
                assert actual == row[old_name + "_raw_events"], (name, meta.video_id, row["input_frame_id"])
                events.extend(actual)
            events.extend(v.to_dict() for v in sol.finish_video(meta))
            saved = json.loads(sealed(cache + old_name + "/" + meta.video_id + "/events.json").read_text(encoding="utf-8"))
            assert events == [{k: v[k] for k in ("frame_id", "x", "y")} for v in saved]
            predictions[name].extend({"video_id": meta.video_id, **v} for v in events)
            reports.append({"entry": name, "video_id": meta.video_id, "exact_calls": len(rows), "exact_events": len(events), "pts_mode": a.pts_mode})
    for name, rows in predictions.items():
        folder = a.output / name
        folder.mkdir()
        (folder / "predictions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    # Reuse the shipped behavioral tests with imports pointed at the assembled runtime.
    # Its source-comparison test still reads the sealed source, whose bytes match runtime.
    test_path = sealed("official_p1/test_native_time.py")
    sealed("official_p1/reference/p1_original.py")
    sealed("official_p1/project/participant/p1_entry.py")
    code = test_path.read_text(encoding="utf-8").replace("sys.path[:0]=[str(HERE/'project'),str(HERE/'deps')]", "# Runtime import location already set by baseline_verify.py")
    ns = {"__name__": "baseline_source_contract", "__file__": str(test_path)}
    previous = os.environ.get("PINGPANG_TEST_INPUT")
    os.environ["PINGPANG_TEST_INPUT"] = str(a.input if a.pts_mode == "none" else a.output / "no_video_in_explicit_mode")
    exec(compile(code, str(test_path), "exec"), ns)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ns["NativeTimeTest"]))
    (a.output / "native_time_contract.log").write_text(stream.getvalue(), encoding="utf-8")
    if previous is None:
        os.environ.pop("PINGPANG_TEST_INPUT", None)
    else:
        os.environ["PINGPANG_TEST_INPUT"] = previous
    if not result.wasSuccessful():
        raise AssertionError("Native time contract failed")
    return {"mode": "sealed_cache_replay", "pts_mode": a.pts_mode, "videos": 15, "frames_each_arm": 3133, "exact_calls_both_arms": sum(x["exact_calls"] for x in reports), "event_counts": {k: len(v) for k, v in predictions.items()}, "rows": reports, "source_files_checked": checked, "contract_tests_run": result.testsRun, "contract_tests_skipped": len(result.skipped), "contract_tests_passed": result.testsRun - len(result.skipped), "model_calls": 0, "gpu_runs": 0, "labels_read": False, "speed_claim": None, "modules": {k: importlib.import_module("participant." + k).__file__ for k in ("official_entry", "p1_entry", "native_time")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=("infrastructure", "replay"), required=True)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--pts-mode", choices=("explicit", "none"), default="explicit")
    ap.add_argument("--deps", type=Path, action="append", default=[])
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path.extend(str(p) for p in a.deps)
    report = {"argv": sys.argv, "verifier_sha256": sha(Path(__file__)), "python": sys.executable, "python_version": sys.version, "dependency_paths_appended": [str(x) for x in a.deps], "installed_or_upgraded_packages": False}
    try:
        root, count = verify_manifest(a.version)
        report["runtime_files_verified"] = count
        report.update(infrastructure(a, root) if a.mode == "infrastructure" else replay(a, root))
        report["actual_imported_versions"] = {name: getattr(sys.modules[name], "__version__", None) for name in ("numpy", "cv2", "av", "scipy", "onnxruntime") if name in sys.modules}
        report["completed"] = True
        code = 0
    except Exception:
        report.update({"completed": False, "error": traceback.format_exc()})
        code = 1
    dump(a.output / "run_status.json", report)
    (a.output / "exit_code.txt").write_text(str(code) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "source_files_checked", "argv")}, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

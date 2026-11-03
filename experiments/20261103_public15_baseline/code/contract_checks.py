"""Small synthetic admission checks; no real media, model, GPU or network."""
import copy
import hashlib
import json
from pathlib import Path
import sys

from public15_server_batch import IDS, validate_arm, contained
from decode_preflight import parse_showinfo, require_identical_sequence


def main():
    base = Path(__file__).resolve().parents[1]
    target = base / "analysis/contract_checks_v001.json"
    if target.exists():
        raise FileExistsError("Preserve prior check receipt")
    rows = []
    def check(name, fn):
        try:
            fn()
            rows.append({"name": name, "passed": True})
        except Exception as e:
            rows.append({"name": name, "passed": False, "error": str(e)})
    def rejects(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Invalid input unexpectedly accepted")
    source = "[Parsed_showinfo_0] config in time_base: 1/1000, frame_rate: 25/1\n" + "\n".join(
        f"[Parsed_showinfo_0] n: {n} pts: {p} pts_time: {p/1000} pos: 0 fmt:yuv420p s:2x2 i:P"
        for n, p in enumerate((39, 79)))
    clip = {"width": 2, "height": 2, "frame_count": 2, "pts_seconds": [.039, .079]}
    def correct_pts():
        result = parse_showinfo(source, clip)
        assert result["pts_seconds"] == [.039, .079]
    check("showinfo retains nonzero native start PTS", correct_pts)
    check("reject origin-shifted PTS", lambda: rejects(lambda: parse_showinfo(source, {**clip, "pts_seconds": [0, .04]})))
    check("reject duplicate/noncontiguous frame order", lambda: rejects(lambda: parse_showinfo(source.replace("n: 1", "n: 0"), clip)))
    check("reject missing showinfo frames", lambda: rejects(lambda: parse_showinfo(source.splitlines()[0], clip)))
    check("equal counts do not accept swapped RGB sequence", lambda: rejects(lambda: require_identical_sequence(["a", "b"], ["b", "a"], 2)))
    check("reject count drift", lambda: rejects(lambda: require_identical_sequence(["a", "b"], ["a"], 2)))
    check("reject input path traversal", lambda: rejects(lambda: contained(base, "../outside.mp4")))
    lengths = [140] * 14 + [149]
    index = {"clips": [{"frame_count": n} for n in lengths]}
    status = {"status": "ok", "videos": [{"video_id": vid, "frames": n, "status": "ok"} for vid, n in zip(IDS, lengths)],
        "totals": {"videos": 15, "ok": 15, "failed": 0, "skipped": 0, "cpu_fallback": 0, "frames": 2109},
        "solution_info": {"backend": "tensorrt_cached"}, "timing": {"engine_build_sec": 0},
        "validation": {"n_errors": 0}, "performance": {"total_frames": 2109}}
    bad = copy.deepcopy(status)
    bad["videos"][0]["cpu_fallback"] = True
    check("reject hidden per-video CPU fallback even if totals say zero", lambda: rejects(lambda: validate_arm(bad, index)))
    built = copy.deepcopy(status)
    built["solution_info"]["backend"] = "tensorrt_built"
    check("reject built backend even if rounded build time is zero", lambda: rejects(lambda: validate_arm(built, index)))
    def syntax():
        for name in ("decode_preflight.py", "public15_server_batch.py", "contract_checks.py"):
            compile((base / "code" / name).read_text(encoding="utf-8"), name, "exec")
    check("three source files compile", syntax)
    receipt = {"schema": "public15_contract_checks.v1", "passed": all(r["passed"] for r in rows),
               "checks": rows, "python": sys.version, "real_data_read": False,
               "model_runs": 0, "GPU_or_network": False,
               "source_sha256": {n: hashlib.sha256((base / "code" / n).read_bytes()).hexdigest()
                   for n in ("public15_server_batch.py", "decode_preflight.py", "contract_checks.py")}}
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": receipt["passed"], "checks": len(rows), "receipt": str(target)}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

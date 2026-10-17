"""Frozen V002 cache replay and one preregistered plane-coordinate ablation.

Offline research helper, NOT a participant inference dependency. Standard library
only; all original model, runtime and archived result files are read-only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
import tarfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/20261017_angle45_audit"
SNAP = ROOT / "experiments/20261016_gap_speed/versions/v002"
PART = SNAP / "participant/pingpang/participant"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def modules():
    paths = dict(e03=PART/"e03_events.py", prior=PART/"e06_v001/prior.py",
                 supplement=PART/"e03_e06_v001/supplement.py", release=PART/"e05_gap_v001/release.py",
                 fusion=PART/"z_joint_v001/fusion.py", plane=PART/"z_plane_v001/evidence_filter.py",
                 strategies=PART/"z_gap_v001/strategies.py", one=PART/"z_gap_v001/one_sided.py",
                 scorer=ROOT/"experiments/20261016_gap_speed/code/frozen_scorer.py")
    result = {}
    for name, path in paths.items():
        # one_sided's original plain-import fallback resolves the exact frozen file.
        result[name] = load("strategies" if name == "strategies" else "p1_"+name, path)
    return result, {str(p.relative_to(ROOT)): sha(p) for p in paths.values()}


def project(H, xy, positive=False):
    q = [sum(a*b for a, b in zip(row, (*xy, 1.))) for row in H]
    if not all(math.isfinite(x) for x in q) or (q[2] <= 1e-9 if positive else abs(q[2]) <= 1e-9):
        return None
    return q[0]/q[2], q[1]/q[2]


def inverse(H):
    a, b, c = H[0]; d, e, f = H[1]; g, h, i = H[2]
    cof = [[e*i-f*h, c*h-b*i, b*f-c*e],
           [f*g-d*i, a*i-c*g, c*d-a*f],
           [d*h-e*g, b*g-a*h, a*e-b*d]]
    det = a*cof[0][0]+b*cof[1][0]+c*cof[2][0]
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("Degenerate plane homography")
    return [[v/det for v in row] for row in cof]


def observations(d, meta):
    if d["timestamp_source"] != "manifest_frame_clock":
        raise ValueError("This replay requires the frozen manifest clock")
    out = []
    for row in d["raw_detections"]:
        if row["center_is_padding"]:
            continue
        f = row["observed_frame_id"]
        assert f == row["input_frame_id"]-1
        p = dict(frame_id=f, timestamp_sec=f/meta["fps"], visible=False)
        raw = row["detection"]
        if raw is not None and raw["conf"] >= .75:
            p.update(visible=True, x=raw["x"], y=raw["y"], confidence=raw["conf"])
        out.append(p)
    return out


def rectifier(d, obs):
    auto = d["automatic_z"]
    ref = next((r for r in auto["reference_review"] if r["frame_id"] == auto.get("reference_frame")
                and r["geometry"]["usable"]), None)
    if ref is None:
        return {}, dict(status="geometry_unknown_fallback", mapped_points=0)
    H = ref["geometry"]["H_plane_to_image"]
    H = [[x/H[2][2] for x in row] for row in H]
    cx, cy = H[0][2], H[1][2]
    J = [[H[0][0]-cx*H[2][0], H[0][1]-cx*H[2][1]],
         [H[1][0]-cy*H[2][0], H[1][1]-cy*H[2][1]]]
    det = J[0][0]*J[1][1]-J[0][1]*J[1][0]
    if abs(det) < 1e-9 or abs(J[0][0]) < 1e-9 or abs(J[1][1]) < 1e-9:
        raise ValueError("Canonical scale or orientation undefined")
    scale = math.sqrt(abs(det))
    sx, sy = (1 if J[0][0] > 0 else -1), (1 if J[1][1] > 0 else -1)
    inv = inverse(H)
    regs = {r["frame_id"]: r for r in auto["registration"]}
    mapped = {}; rows = []
    for p in obs:
        f = p["frame_id"]; reg = regs.get(f)
        reason = "observation_unavailable"; q = None
        if p["visible"]:
            reason = "registration_unavailable"
            if reg is not None and reg.get("status") == "accepted":
                residual = reg.get("stats", {}).get("holdout_p75_px")
                if residual is None and reg.get("reason") == "reference_identity":
                    residual = 0.
                reason = "registration_uncertainty_unavailable"
                if residual is not None and math.isfinite(residual) and residual >= 0:
                    pref = project(reg["H_source_to_reference"], (p["x"], p["y"]))
                    q = project(inv, pref, positive=True) if pref is not None else None
                    reason = "mapped" if q is not None else "projection_unavailable"
        if q is not None:
            mapped[f] = (sx*scale*q[0], sy*scale*q[1])
        rows.append(dict(frame_id=f, raw_x=p.get("x"), raw_y=p.get("y"), reason=reason,
                         decision_xy=mapped.get(f), plane_xy_m=q))
    return mapped, dict(status="usable", reference_frame=ref["frame_id"], jacobian=J,
                        scale_pixels_per_meter=scale, axis_signs=[sx, sy],
                        mapped_points=len(mapped), rows=rows)


def baseline_events(d, mapped):
    """Exactly reproduce original streaming rescans, including finish/padding."""
    traj = []; out = []; decisions = {}; last = -10000
    def emit(future):
        nonlocal last
        for j in range(1, len(traj)-future):
            fid, raw = traj[j]
            if fid-last < 10:
                continue
            seq = traj[j-1:j+2]
            use = all(f-1 in mapped for f, _ in seq)
            ys = [mapped[f-1][1] if use else p["y"] for f, p in seq]
            passed = ys[1] > ys[0] and ys[1] >= ys[2] and ys[1]-ys[0] >= 2. and ys[1]-ys[2] >= 1.
            decisions[fid-1] = dict(frame_id=fid-1, mode="rectified" if use else "raw",
                                    support_frames=[f-1 for f, _ in seq], y=ys, passed=passed)
            if passed:
                out.append(dict(frame_id=max(0, fid-1), x=raw["x"], y=raw["y"]))
                last = fid
    for r in d["raw_detections"]:
        raw = r["detection"]
        if raw is not None and raw["conf"] >= .75:
            traj.append((r["input_frame_id"], raw))
        emit(2)
    emit(1)
    return out, list(decisions.values())


def replay(d, meta, m, normalize=False, check=False):
    obs = observations(d, meta)
    mapped, mapping_diag = rectifier(d, obs) if normalize else ({}, dict(status="raw"))
    b0, b0_diag = baseline_events(d, mapped)
    cfg = m["e03"].EventConfig(**d["e03"]["config"])
    _, e03 = m["e03"].generate_events(obs, cfg)
    if check:
        assert b0 == d["baseline_events"], (meta["video_id"], "B0 replay mismatch")
        assert e03 == d["e03"], (meta["video_id"], "E03 replay mismatch")
    norm_obs = [dict(p, x=mapped[p["frame_id"]][0], y=mapped[p["frame_id"]][1])
                if p["frame_id"] in mapped else dict(p) for p in obs]
    e03_modes = []
    if normalize:
        _, rect_e03 = m["e03"].generate_events(norm_obs, cfg)
        points = m["release"].valid_points(obs)
        raw_candidates = {p["frame_id"]: p for p in e03["candidates"]}
        rect_candidates = {p["frame_id"]: p for p in rect_e03["candidates"]}
        candidates = []
        for j, p in enumerate(points):
            # Neighbor center scores use +/-2 extra points: union is +/-3.
            support = points[max(0,j-3):j+4]
            use = all(q["frame_id"] in mapped for q in support)
            source = rect_candidates if use else raw_candidates
            c = source.get(p["frame_id"])
            e03_modes.append(dict(frame_id=p["frame_id"], mode="rectified" if use else "raw",
                                  candidate=c is not None, support_frames=[q["frame_id"] for q in support]))
            if c is not None:
                candidates.append(dict(c, x=p["x"], y=p["y"]))
    else:
        candidates = e03["candidates"]
    combined, additions = m["supplement"].supplement(b0, candidates)
    spatial, _ = m["prior"].select(combined, d["e06"]["prior"], m["prior"].Config())
    keep = lambda c: bool(m["prior"].select([c], d["e06"]["prior"], m["prior"].Config())[0])
    if normalize:
        current = spatial; release_decisions = []
        points = m["release"].valid_points(obs)
        by_frame = {p["frame_id"]: j for j, p in enumerate(points)}
        for c in candidates:
            j = by_frame[c["frame_id"]]
            support = points[max(0,j-2):j+3]
            use = len(support) == 5 and j >= 2 and all(p["frame_id"] in mapped for p in support)
            current, rd = m["release"].release(current, [c], norm_obs if use else obs, keep)
            release_decisions.extend([dict(r, mode="rectified" if use else "raw") for r in rd["decisions"]])
    else:
        current, rd = m["release"].release(spatial, candidates, obs, keep)
        release_decisions = rd["decisions"]
    a = d["automatic_z"]
    joint, _, _ = m["fusion"].supported_fuse(a["events"], current, a["candidates"], meta["width"], meta["height"])
    # Kinematic candidates changed; geometry/raw observations and z are frozen.
    changed = dict(d, baseline_events=b0)
    plane, _ = m["plane"].filter_events(joint, changed, "plane3")
    short, _ = m["strategies"].filter_events(plane, changed, meta, "short_gap_plane")
    final, _ = m["one"].filter_events(short, changed, meta)
    stages = dict(b0=b0, candidates=candidates, additions=additions, combined=combined,
                  spatial=spatial, current_2d=current, joint=joint, plane=plane, short=short, final=final)
    if check:
        expected = dict(combined=d["combined_before_filter"], additions=d["additions"],
                        spatial=d["combo_final_original"], current_2d=d["final_release_output"],
                        joint=d["z_joint_v001"]["final_output"], plane=d["z_plane_v001"]["final_output"],
                        short=d["z_gap_v001"]["after_short_gap"], final=d["z_gap_v001"]["final_output"])
        for key, value in expected.items():
            assert stages[key] == value, (meta["video_id"], key, "stage replay mismatch")
    return final, dict(stages=stages, mapping=mapping_diag, b0_decisions=b0_diag,
                       e03_modes=e03_modes, release_decisions=release_decisions)


def percentile(values, fraction):
    if not values:
        return None
    a = sorted(values); j = (len(a)-1)*fraction; lo = int(j); hi = math.ceil(j)
    return a[lo]+(a[hi]-a[lo])*(j-lo)


def score(arm, manifest, gt, scorer):
    rows = []
    for meta in manifest:
        vid = meta["video_id"]
        rows.append(dict(video_id=vid, angle=meta["angle"],
                         near_duplicate_predictions=scorer.near_duplicate_count(arm[vid]),
                         **scorer.score_events(arm[vid], gt[vid])))
    angles = []
    for angle in scorer.ANGLES:
        subset = [v for v in rows if v["angle"] == angle]
        tp, fp, fn = (sum(v[k] for v in subset) for k in ("tp", "fp", "fn"))
        angles.append(dict(angle=angle, **scorer.prf(tp,fp,fn), accuracy_points=25*scorer.prf(tp,fp,fn)["f1"]))
    aggregate = {k:sum(v[k] for v in rows) for k in ("tp","fp","fn","ignored_predictions","predictions","near_duplicate_predictions")}
    aggregate.update(scorer.prf(aggregate["tp"],aggregate["fp"],aggregate["fn"]))
    matches = [p for r in rows for p in r["matches"]]
    errors = {}
    for key in ("frame_error", "position_error_px"):
        values = [p[key] for p in matches]
        errors[key] = dict(mean=sum(values)/len(values) if values else None, p95=percentile(values,.95),
                           n=len(values), p95_method="linear interpolation at (n-1)*0.95")
    return dict(aggregate=aggregate, per_angle=angles, per_video=rows, matched_errors=errors,
                accuracy_out_of_75=sum(r["accuracy_points"] for r in angles),
                full_inference_fps=None, end_to_end_inference_seconds=None,
                performance_out_of_25=None, total_out_of_100=None,
                scope="public development set local reproduction; frozen scorer ignore policy is an assumption")


def write_predictions(path, manifest, arm):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for meta in manifest:
            for p in arm[meta["video_id"]]:
                f.write(json.dumps(dict(video_id=meta["video_id"], **p), ensure_ascii=False)+"\n")


def execute(output):
    started = datetime.now(timezone.utc).isoformat(); clock = time.perf_counter()
    protocol = read(EXP/"P1_frozen_protocol.json")
    intake = EXP/"cache/p1_server_intake_20261017"
    archive = intake/"full_v001_results.tar.gz"
    assert sha(archive) == protocol["input_archive_sha256"]
    receipt = read(EXP/"analysis/P1_server_intake_receipt.json")
    assert sha(SNAP/"source_manifest.json") == receipt["source_identity"]["manifest_sha256"]
    checked = 0; missing = []
    for rel, digest in read(SNAP/"source_manifest.json")["sources"].items():
        path = SNAP/rel
        if not path.exists():
            missing.append(rel); continue
        assert sha(path) == digest, (rel, "source hash mismatch")
        checked += 1
    assert sorted(missing) == sorted(receipt["source_identity"]["missing_local_files"])
    assert sha(intake/"manifest.json") == "2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4"
    assert sha(intake/"gt_public.jsonl") == "f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98"
    manifest = read(intake/"manifest.json")["videos"]
    m, helpers = modules()
    gt = m["scorer"].load_events(intake/"gt_public.jsonl", {v["video_id"]:v for v in manifest}, ground_truth=True)
    with tarfile.open(archive) as t:
        diagnostics = {v["video_id"]:json.load(t.extractfile("runs/full_v001/V2_A/diagnostics/"+v["video_id"]+"_events.json")) for v in manifest}
        historic_predictions = [json.loads(s) for s in t.extractfile("runs/full_v001/V2_A/predictions.jsonl").read().splitlines() if s]
    baseline = {}; replay_seconds = {}; traces = {}
    for meta in manifest:
        vid=meta["video_id"]; t0=time.perf_counter()
        baseline[vid], traces[vid] = replay(diagnostics[vid],meta,m,check=True)
        replay_seconds[vid]=time.perf_counter()-t0
        archived=[{k:p[k] for k in ("frame_id","x","y")} for p in historic_predictions if p["video_id"] == vid]
        assert baseline[vid] == archived, (vid,"archived final prediction mismatch")
    base_score=score(baseline,manifest,gt,m["scorer"])
    assert [base_score["aggregate"][k] for k in ("tp","fp","fn","ignored_predictions")] == [78,27,14,5]
    assert abs(base_score["accuracy_out_of_75"]-60.17153578129188) < 1e-12
    write(output/"baseline_reproduction.json", dict(passed=True,videos=15,
          checked_layers=["B0","E03 full diagnostics","supplement","E06","release","joint","plane","short","one-sided","archived predictions"],
          source_files_verified=checked,missing_source_assets=missing,seconds_per_video=replay_seconds))
    write(output/"baseline_score.json",base_score)
    write_predictions(output/"baseline_predictions.jsonl",manifest,baseline)
    # Only after exact reproduction is established do we execute the registered arm.
    candidate=copy.deepcopy(baseline); timings={}; arm_trace={}
    for meta in manifest:
        vid=meta["video_id"]
        if vid not in protocol["targets"]:
            continue
        t0=time.perf_counter()
        candidate[vid],arm_trace[vid]=replay(diagnostics[vid],meta,m,normalize=True)
        timings[vid]=time.perf_counter()-t0
        write(output/"diagnostics"/(vid+"_raw.json"),traces[vid])
        write(output/"diagnostics"/(vid+"_rectified.json"),arm_trace[vid])
    candidate_score=score(candidate,manifest,gt,m["scorer"])
    z={v["video_id"]:diagnostics[v["video_id"]]["automatic_z"]["events"] for v in manifest}
    write(output/"candidate_score.json",candidate_score)
    write(output/"existing_z_only_score.json",score(z,manifest,gt,m["scorer"]))
    write_predictions(output/"rectified_predictions.jsonl",manifest,candidate)
    write_predictions(output/"existing_z_predictions.jsonl",manifest,z)
    changes=[]; lost=[]; gained=[]; stages={}
    for b,c in zip(base_score["per_video"],candidate_score["per_video"]):
        vid=b["video_id"]
        bm={p["gt_line"] for p in b["matches"]}; cm={p["gt_line"] for p in c["matches"]}
        for g in gt[vid]:
            if g["_line"] in bm-cm: lost.append(dict(video_id=vid,gt=g))
            if g["_line"] in cm-bm: gained.append(dict(video_id=vid,gt=g))
        def label(index,row):
            line=index+1
            return "TP" if any(p["prediction_line"] == line for p in row["matches"]) else "FP" if line in row["fp_prediction_lines"] else "ignored"
        for event,kind,stream,row,other in [(p,"removed",baseline[vid],b,candidate[vid]) for p in baseline[vid]]+[(p,"added",candidate[vid],c,baseline[vid]) for p in candidate[vid]]:
            if event not in other:
                changes.append(dict(video_id=vid,change=kind,event=event,classification=label(stream.index(event),row)))
        if vid in protocol["targets"]:
            stages[vid]={k:dict(baseline_frames=[p["frame_id"] for p in traces[vid]["stages"][k]],
                                candidate_frames=[p["frame_id"] for p in arm_trace[vid]["stages"][k]]) for k in traces[vid]["stages"]}
    passed=not lost and candidate_score["aggregate"]["fn"] <= base_score["aggregate"]["fn"] and candidate_score["aggregate"]["fp"] < base_score["aggregate"]["fp"]
    result=dict(stage="P1",status="passed" if passed else "failed_acceptance_stop_before_P2",
                lost_baseline_matched_gt=lost,gained_gt=gained,event_changes=changes,stage_frames=stages,
                baseline_summary={k:base_score[k] for k in ("aggregate","accuracy_out_of_75","matched_errors")},
                candidate_summary={k:candidate_score[k] for k in ("aggregate","accuracy_out_of_75","matched_errors")},
                replay_seconds_per_target=timings,full_inference_fps=None, gpu_runs=0, training_runs=0,
                output_coordinates="original image detection coordinate unchanged for every 2D output; existing z outputs frozen",
                p2="authorized conditionally but not entered" if not passed else "eligible for separately recorded P2")
    write(output/"comparison.json",result)
    write(output/"input_identity.json",dict(protocol_sha256=sha(EXP/"P1_frozen_protocol.json"),
          script_sha256=sha(__file__), helper_sha256=helpers,
          archive_sha256=sha(archive), manifest_sha256=sha(intake/"manifest.json"),gt_sha256=sha(intake/"gt_public.jsonl"),
          source_manifest_sha256=sha(SNAP/"source_manifest.json"),source_files_verified=checked))
    write(output/"run_status.json",dict(status="ok",scope="offline cache replay; not official run.py inference",
          started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
          replay_wall_seconds=time.perf_counter()-clock,baseline_seconds_per_video=replay_seconds,
          candidate_seconds_per_target=timings,gpu_runs=0,training_runs=0,
          inference_fps=None,end_to_end_inference_seconds=None,total_score=None,
          output_bytes_before_log=sum(p.stat().st_size for p in output.rglob("*") if p.is_file())))
    print(json.dumps(dict(status=result["status"],baseline=base_score["aggregate"],candidate=candidate_score["aggregate"],
                         lost_gt=len(lost),gained_gt=len(gained),accuracy_delta=candidate_score["accuracy_out_of_75"]-base_score["accuracy_out_of_75"]),ensure_ascii=True,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(EXP/"runs"):
        raise ValueError("Outputs must stay in this experiment's runs directory")
    output.mkdir(parents=True,exist_ok=False)
    write(output/"command.json",dict(argv=sys.argv,cwd=str(Path.cwd()),python=sys.executable,python_version=sys.version))
    try:
        execute(output)
    except Exception:
        write(output/"run_status.json",dict(status="failed",scope="offline cache replay",traceback=traceback.format_exc(),gpu_runs=0))
        raise


if __name__ == "__main__":
    main()

"""Create an isolated native reference comparison runtime; no models or media read."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import shutil

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261103_native_dual_evidence'
REPAIR = ROOT / 'experiments/20261103_robust_table_and_heads'
SOURCE = OLD / 'versions/evidence_v001/participant/pingpang/participant/native_dual_evidence_v001'
TARGET = EXP / 'versions/reference_runtime_v001/participant/pingpang/participant/reference_native_evidence_v001'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    expected = {
        SOURCE / 'evidence.py': 'ffe19ebc03e1b3a27829ca2ae1f91626ede9d3bcc593438fb412e15a87b1d8cc',
        SOURCE / 'models.py': '60f8402fdc1343ea60c9111fa99096bd61baabef88381a4c16d48f83e97d9104',
        SOURCE / 'geometry.py': 'df88339208bcd0cce5549fe9811529c4bfc1963b6971d405a266c15394f5ad67',
        OLD / 'code/server_evidence_batch.py': '2a40b0cba4617b91d27f3226a3a84cf371015a2035a2605e80e228219921d97b',
        REPAIR / 'versions/reference_v001/participant/pingpang/participant/robust_table_reference_v001/geometry.py': '3493505c25901ab15bf021f91279a9698f3e2eeb9f6381b3ee6821977e9b7424',
    }
    assert all(sha(p) == digest for p, digest in expected.items()), 'Changed frozen source'
    assert not TARGET.exists(), 'Preserve existing prepared runtime'
    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (TARGET.parent / '__init__.py').write_text('', encoding='utf-8')
    robust = REPAIR / 'versions/reference_v001/participant/pingpang/participant/robust_table_reference_v001'
    shutil.copytree(robust, TARGET / 'reference_repair', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    path = TARGET / 'evidence.py'
    source = path.read_text(encoding='utf-8')
    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    replace('from . import geometry', 'from . import geometry\nfrom .reference_repair.geometry import evaluate_reference')
    replace('def _table_output(row, width, height):', 'def _table_output(row, width, height, reference_policy="strict"):')
    replace('    return dict(keypoints_xy=xy.tolist(), visibility=visibility.astype(int).tolist(),\n                raw_peak=peak.tolist(), geometry=quality)', '''    if reference_policy not in ("strict", "repair"):
        raise ValueError("Unknown frozen reference policy")
    repair = evaluate_reference(xy, visibility, width=width, height=height) if reference_policy == "repair" else None
    if repair is not None and repair["strict_geometry"] != quality:
        raise RuntimeError("Copied strict geometry disagrees")
    effective = repair["effective_visibility"] if repair is not None else visibility.astype(int).tolist()
    selected_quality = quality if repair is None or repair["branch"] == "strict" else {
        **quality, "usable": repair["usable"], "reason": repair["reason"]}
    return dict(keypoints_xy=xy.tolist(), visibility=visibility.astype(int).tolist(),
                raw_peak=peak.tolist(), geometry=selected_quality,
                strict_geometry=quality, reference_policy=reference_policy,
                branch=repair["branch"] if repair else "strict",
                effective_visibility=effective, repair_diagnostics=repair)''')
    replace('def extract_video(*, meta, native_pts, observations, candidates, frames, models):', 'def extract_video(*, meta, native_pts, observations, candidates, frames, models, reference_policy="strict"):')
    replace('    start = time.perf_counter()\n    meta, pts, obs, candidates = validate_inputs', '    if reference_policy not in ("strict", "repair"):\n        raise ValueError("Unknown frozen reference policy")\n    start = time.perf_counter()\n    meta, pts, obs, candidates = validate_inputs')
    replace('result = dict(schema="native_dual_evidence.video.v1", video_id=meta["video_id"], meta=meta,', 'result = dict(schema="reference_native_evidence.video.v1", reference_policy=reference_policy, video_id=meta["video_id"], meta=meta,')
    replace('_table_output(models.infer_table(references[f]), width, height)', '_table_output(models.infer_table(references[f]), width, height, reference_policy)')
    replace('            outputs = models.predict_positions(ready, chosen["keypoints_xy"], chosen["visibility"], width, height) if ready else []', '''            # Explicitly wire the selected effective mask into the real public
            # pack_windows -> table-token third column -> dynamic attention mask.
            # Raw coordinates and raw visibility remain intact in the attempt.
            effective = chosen["effective_visibility"]
            result["reference"]["lifting_input"] = dict(
                selected_frame_id=reference, keypoints_xy=chosen["keypoints_xy"],
                raw_visibility=chosen["visibility"], effective_visibility=effective,
                branch=chosen["branch"], policy=reference_policy,
                windows_submitted=len(ready), consumer="PublicModels.predict_positions/pack_windows")
            outputs = models.predict_positions(ready, chosen["keypoints_xy"], effective, width, height) if ready else []''')
    path.write_text(source, encoding='utf-8')
    copied = json.loads((TARGET / 'source_assets.json').read_text(encoding='utf-8'))
    for p in sorted((TARGET / 'reference_repair').glob('*.py')):
        copied['files'].append(dict(path=p.relative_to(TARGET).as_posix(),
            source_path=(robust / p.name).relative_to(ROOT).as_posix(), sha256=sha(p), bytes=p.stat().st_size))
    (TARGET / 'source_assets.json').write_text(json.dumps(copied, indent=2)+'\n', encoding='utf-8')
    # Reuse the exact previous validated input/decode/preflight/resource functions.
    runner = (OLD / 'code/server_evidence_batch.py').read_text(encoding='utf-8')
    names = {'inputs', 'decoded_frames', 'check_command', 'observe_resources'}
    functions = [ast.get_source_segment(runner, n) for n in ast.parse(runner).body
                 if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == len(names)
    header = '''"""Frozen parent I/O functions; no model construction at import."""
from __future__ import annotations
import hashlib, json, math, os, subprocess, time
from pathlib import Path
from reference_bundle import SMOKE_IDS, load, save, sha, require

'''
    (EXP / 'code/reference_parent_io.py').write_text(header+'\n\n'.join(functions)+'\n', encoding='utf-8')
    files = [p for p in TARGET.rglob('*') if p.is_file()]
    receipt = dict(schema='reference_runtime_preparation.v1', source_sha256={p.relative_to(ROOT).as_posix(): h for p,h in expected.items()},
        output_sources=[dict(path=p.relative_to(EXP).as_posix(), sha256=sha(p), bytes=p.stat().st_size) for p in sorted(files)],
        public_models_byte_identical=sha(TARGET/'models.py')==sha(SOURCE/'models.py'),
        registration_byte_identical=sha(TARGET/'geometry.py')==sha(SOURCE/'geometry.py'),
        models_loaded=0, real_inference_calls=0, ssh=0)
    dest=EXP/'analysis/reference_preparation_v001.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'runtime_files':len(files),'models_unchanged':receipt['public_models_byte_identical']}))

if __name__ == '__main__':
    main()

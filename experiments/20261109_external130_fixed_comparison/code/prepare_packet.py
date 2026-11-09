"""Freeze local runtime identities and package only original external130 media.

No server connection, decoder/model invocation, annotation access, or scoring.
Existing runtime bytes are referenced by exact SHA for server-side copy.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREPARATION_SOURCES = ('prepare_packet.py', 'run_external130_batch.py', 'external130_transport.py')
import run_external130_batch as batch
from external130_transport import FIXED
sha, exact, read, save, contained = batch.sha, batch.exact, batch.read, batch.save, batch.contained


def source_rows(manifest, prefix):
    return [dict(path=r['path'][len(prefix):], bytes=r['bytes'], sha256=r['sha256'])
            for r in manifest['files'] if r['path'].startswith(prefix)
            and '/public_data/' not in r['path'] and '/input/' not in r['path']]


def source_closure(runtime, arm):
    """Follow only internal Python imports without executing any runtime code."""
    root = runtime/'pingpang'
    entry = arm['entrypoint'].split(':')[0]
    pending, seen, missing = [entry], set(), []
    def module_path(name):
        path = root/Path(*name.split('.'))
        if path.with_suffix('.py').is_file():
            return path.with_suffix('.py'), False
        if (path/'__init__.py').is_file():
            return path/'__init__.py', True
        return None, False
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path, package = module_path(name)
        if path is None:
            missing.append(name)
            continue
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        context = name.split('.') if package else name.split('.')[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending += [a.name for a in node.names if a.name.split('.')[0] in ('participant', 'core')]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = context[:len(context)-node.level+1]
                    target = '.'.join(parts+([node.module] if node.module else []))
                else:
                    target = node.module or ''
                if target.split('.')[0] not in ('participant', 'core'):
                    continue
                pending.append(target)
                for alias in node.names:
                    child = target+'.'+alias.name
                    if module_path(child)[0] is not None:
                        pending.append(child)
    if missing:
        raise ValueError('Missing internal imports for '+arm['name']+': '+repr(missing))
    return dict(entrypoint=arm['entrypoint'], reachable_internal_modules=sorted(seen), missing_internal_modules=[],
                boundary='Static internal-import and frozen inventory check; no package import/model load')


def main():
    output = EXP/'runs/packet_v001'
    bundle = output/'bundle'
    if output.exists() and any(p.is_file() for p in output.rglob('*')):
        raise FileExistsError('Preserve existing prepared packet files')
    started = datetime.now(timezone.utc).isoformat()
    release_rel = 'experiments/20261108_main_release_readiness/runs/packet_v001/bundle'
    release_bundle = ROOT/release_rel
    release_manifest = release_bundle/'runtime_manifest.json'
    release_rows = source_rows(read(release_manifest), 'participant/')
    old_path = ROOT/'experiments/20261107_confirmation33_fixed_comparison/candidates_v001.json'
    exact(old_path, '1aef0f824610fb5136da4ffdd7a600c1dce6cddf8e19df273722860f987cae14')
    old = read(old_path)
    old_by_name = {a['name']: a for a in old['arms']}
    pair_path = ROOT/'experiments/20261108_final_pair_confirmation33/runs/packet_v001/bundle/candidates_v001.json'
    pair = read(pair_path)
    channel = next(a for a in pair['arms'] if a['name'] == 'CHANNEL_TABLE')
    exact(ROOT/channel['source_manifest'], channel['source_manifest_sha256'])
    shared_env = dict(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
                      PYTHONUNBUFFERED='1', PINGPANG_BACKEND='tensorrt', CUDA_VISIBLE_DEVICES='0')
    clean = ['SOLUTION', 'DECODER', 'PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'STREAM3D_WORKERS']
    arms = []
    for name in batch.ARM_ORDER:
        arm = dict(name=name, environment_set=dict(shared_env), clear_environment_exact=clean,
                   clear_environment_prefixes=['PINGPANG_'], prelude=None)
        if name in ('OFFICIAL', 'MASKED_TABLE'):
            arm.update(entrypoint='participant.solution:Solution' if name == 'OFFICIAL' else
                       'participant.table_guard_v001.masked_solution:Solution',
                local_runtime=release_rel+'/participant',
                server_runtime='/mnt/storage/experiments/20261108_main_release_readiness/server_batches/release_v001/bundle/participant',
                source_manifest=release_manifest.relative_to(ROOT).as_posix(),
                source_manifest_sha256=sha(release_manifest), files=release_rows)
        elif name == 'CHANNEL_TABLE':
            arm.update(entrypoint=channel['entrypoint'],
                local_runtime='experiments/20261108_final_pair_confirmation33/runs/packet_v001/bundle/versions/CHANNEL_TABLE/participant',
                server_runtime='/mnt/storage/experiments/20261108_branch_consolidation/server_batches/public15_v001/bundle/version/participant',
                source_manifest=channel['source_manifest'], source_manifest_sha256=channel['source_manifest_sha256'],
                local_identity_manifest=pair_path.relative_to(ROOT).as_posix(),
                local_identity_manifest_sha256=sha(pair_path), files=channel['files'])
        else:
            frozen = old_by_name[name]
            arm.update({k: frozen[k] for k in ('entrypoint', 'environment_set', 'clear_environment_exact',
                'clear_environment_prefixes', 'prelude', 'source_manifest', 'source_manifest_sha256', 'files')})
            arm.update(local_runtime='experiments/20261107_confirmation33_fixed_comparison/runs/packet_v001/bundle/versions/'+name+'/participant',
                server_runtime='/mnt/storage/experiments/20261107_confirmation33_fixed_comparison/server_batches/fixed33_v001/bundle/versions/'+name+'/participant')
        arms.append(arm)
    media = ROOT/'队友收集的外部集_格式处理完了'
    manifest_path = media/'manifest.json'
    videos = read(manifest_path)['videos']
    if len(videos) != 130 or sum(v['n_frames'] for v in videos) != 16126:
        raise ValueError('External130 original manifest scope differs')
    clips = []
    for video in videos:
        path = contained(media, video['path'])
        clips.append(dict(video, bytes=path.stat().st_size, sha256=sha(path)))
    plan = dict(schema='external130_fixed_runtime.v1', frozen_at_utc=started, arms=arms,
        protocol=dict(decoder='gpu', decoder_meaning='Unchanged official ffmpeg -hwaccel cuda NVDEC then RGB24 pipe',
            decoder_basis='Fixed for this external130 comparison, matching current release delivery; supersedes historical CPU decode',
            cpu_fallback_allowed=False, visible_gpus='0', model_backend='tensorrt', runs_per_arm=1,
            training_runs=0, server_scoring_runs=0, parameter_tuning=False, force_25FPS=False,
            preserve_original_native_media=True, per_arm_timeout_seconds=900, total_timeout_seconds=3600,
            estimated_minutes=[35,45], estimate_is_guarantee=False, automatic_retry=False,
            source_runtime_copied_before_execution=True, large_weights_uploaded=False,
            timing='Actual full inference; official prepare/infer/total plus process wall and one-second RSS/GPU samples; auxiliary engine preparation separately visible in prepare/solution_info'),
        engine=dict(server_path='/mnt/storage/experiments/20261108_main_release_readiness/server_batches/release_v001/runs/acceptance_v001/runs/pingpang_cold/trt_cache/8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
            relative_cache_path='8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
            sha256=batch.ENGINE_SHA, bytes=batch.ENGINE_BYTES,
            selection_basis='Current repeatable release deployment condition, frozen before external results; same engine for all five arms'),
        data=dict(input_directory='input/external130', original_directory=media.relative_to(ROOT).as_posix(),
            manifest_sha256=sha(manifest_path), manifest_unchanged=True, expected_video_count=130,
            expected_frame_count=16126, video_ids=[v['video_id'] for v in videos], clips=clips,
            resampling=False, transcoding=False, labels_included=False),
        source_identity_manifests={p.relative_to(ROOT).as_posix(): sha(p) for p in (release_manifest, old_path, pair_path)},
        labels_read=False, protected33_labels_or_outputs_read=False)
    identity = batch.verify_sources(plan, ROOT)
    closures = {a['name']: source_closure(ROOT/a['local_runtime'], a) for a in arms}
    channel_package = ROOT/arms[3]['local_runtime']/'pingpang/participant'
    required = ['channel_adaptation_v001/'+name for name in
        ('__init__.py', 'solution.py', 'selector.py', 'runtime.py', 'inputs.py', 'channel_detector.py')]
    required += ['weights/channel_adaptation_v001/'+kind+'/'+name for kind in ('dense','window')
                 for name in ('model.pt', 'normalization.json')]
    required += ['weights/masked_gap_v001/model.json', 'weights/table_guard_v001/model_final.pth',
                 'weights/table_guard_v001/metadata.json', 'weights/ball.onnx']
    listed = {r['path']:r for r in arms[3]['files']}
    channel_check = []
    for name in required:
        key = 'pingpang/participant/'+name
        if key not in listed:
            raise ValueError('CHANNEL dependency is absent from frozen inventory: '+key)
        row = listed[key]
        exact(channel_package/name, row['sha256'], row['bytes'])
        channel_check.append(row)
    output.mkdir(parents=True, exist_ok=True)
    bundle.mkdir(exist_ok=True)
    save(EXP/'data/runtime_plan_v001.json', plan)
    files = {'runtime_plan_v001.json': EXP/'data/runtime_plan_v001.json',
             'input/external130/manifest.json': manifest_path,
             'code/run_external130_batch.py': EXP/'code/run_external130_batch.py',
             'code/public_heads_batch.py': ROOT/'experiments/20261107_confirmation33_fixed_comparison/code/public_heads_batch.py',
             'rules/AGENTS.md': ROOT/'AGENTS.md'}
    for clip in clips:
        files['input/external130/'+clip['path']] = media/clip['path']
    for name, source in files.items():
        target = contained(bundle, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json', dict(schema='external130_packet.v1', files=rows,
        labels_included=False, runtime_plan_sha256=sha(bundle/'runtime_plan_v001.json'), videos=130,
        frames=16126, runtime_arms=5, models_uploaded=False, remote_runtime_copy_required=True))
    command = [sys.executable, '-B', str(bundle/'code/run_external130_batch.py'), '--bundle-root', str(bundle),
               '--output', str(output/'plan_check'), '--local-workspace', str(ROOT)]
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
    (output/'plan_check.log').write_text(result.stdout+result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Local plan-only validation failed: '+result.stdout[-1000:])
    archive = output/'external130_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as stream:
        for row in rows:
            stream.write(bundle/row['path'], row['path'])
        stream.write(bundle/'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    save(output/'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive)))
    check = subprocess.run([sys.executable, '-B', str(EXP/'code/external130_transport.py'), '--check'],
                           capture_output=True, text=True, encoding='utf-8')
    (output/'transport_check.log').write_text(check.stdout+check.stderr, encoding='utf-8')
    if check.returncode:
        raise RuntimeError('Sealed transport validation failed: '+check.stderr[-1000:])
    for path in (EXP/'code'/name for name in PREPARATION_SOURCES):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    receipt = dict(completed=True, started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive), runtime_plan_sha256=sha(bundle/'runtime_plan_v001.json'),
        payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'), input_manifest_sha256=sha(manifest_path),
        videos=130, frames=16126, media_bytes=sum(c['bytes'] for c in clips), runtime_arms=5, decoder='gpu',
        engine_sha256=batch.ENGINE_SHA, identity=identity, internal_import_closure=closures,
        channel_dependency_inventory=channel_check,
        main_release_channel_direct_dependency_missing=True,
        channel_resolution='Complete frozen branch runtime; final_pair local copy has identical runtime file hashes',
        plan_check_exit_code=result.returncode, transport_check_exit_code=check.returncode,
        plan_validated=True, network_calls=0, inference_runs=0, training_runs=0, score_runs=0, labels_read=False,
        remote_assets_verified=False, source_sha256={p.relative_to(ROOT).as_posix():sha(p)
            for p in (EXP/'code'/name for name in PREPARATION_SOURCES)},
        boundary='Local hashes, original media, internal import closure, AST and plan-only verified; server assets/environment/GPU execution still pending')
    save(output/'receipt.json', receipt)
    print(json.dumps({key:receipt[key] for key in ('completed','archive_bytes','archive_sha256','videos','frames','runtime_arms','decoder','network_calls','inference_runs')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

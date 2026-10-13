"""Invoke the immutable original runner in a private version checkout.

The official shell scripts contain absolute /participant paths. This helper
does not use those scripts or redirect that shared server path.
"""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
from zoneinfo import ZoneInfo


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--version',type=Path,required=True)
    ap.add_argument('--input',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--solution',choices=['participant.solution:Solution','participant.e06_v001.solution:Solution'],
                    default='participant.e06_v001.solution:Solution')
    ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--seed-cache',type=Path)
    args=ap.parse_args()
    version=args.version.resolve();task=version/'participant/pingpang'
    manifest=json.loads((version/'source_manifest.json').read_text(encoding='utf8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for rel,h in manifest['version_sources'].items():
        if sha(version/rel)!=h:raise ValueError(f'Frozen source changed: {rel}')
    if not args.verify_only and (args.input is None or not args.input.is_dir()):
        raise ValueError('Full run requires an existing input directory')
    args.output.mkdir(parents=True,exist_ok=False)
    seed_receipt=[]
    if args.seed_cache is not None:
        seed=args.seed_cache.resolve(strict=True)
        expected_sha='309e487eac030de0ff78ad8196f9c89414a8481c4345667d140f908c1b52cf66'
        entries=list(seed.rglob('*.engine'))
        if len(entries)!=1 or sha(entries[0])!=expected_sha:
            raise ValueError('Require verified original B0 engine cache')
        source=entries[0];target=args.output/'trt_cache'/source.relative_to(seed)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        seed_receipt.append(dict(source=str(source),target=str(target),sha256=sha(target)))
    env=os.environ.copy();env['PYTHONPATH']=str(task)
    for name in ('pingpang','basketball'):
        rc=subprocess.run([sys.executable,str(version/f'participant/{name}/integrity.py'),'--verify'],env=env).returncode
        if rc:return rc
    sys.path.insert(0,str(task))
    spec=importlib.util.find_spec(args.solution.split(':')[0])
    module=Path(spec.origin).resolve()
    if not module.is_relative_to((task/'participant').resolve()):
        raise ValueError('Solution resolves outside the private version')
    if args.verify_only:
        command=None;rc=0
    else:
        command=[sys.executable,str(task/'run.py'),'--input',str(args.input.resolve()),
            '--output',str(args.output.resolve()),'--solution',args.solution,'--decoder','gpu','--timeout-sec','7200']
        # GPU and both official check_env checks must have been completed by
        # the operator before calling this full-run mode.
        rc=subprocess.run(command,cwd=task,env=env).returncode
    receipt=dict(seed_engine_cache=seed_receipt,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),verify_only=args.verify_only,
        original_runner=str(task/'run.py'),runner_sha256=sha(task/'run.py'),
        solution_module=str(module),solution_sha256=sha(module),private_pythonpath=str(task),
        source_manifest_sha256=sha(version/'source_manifest.json'),command=command,exit_code=rc,
        shell_joint_flow_tested=False,shared_participant_link_modified=False,
        full_framework_run_requested=not args.verify_only,
        detector_inference_performed=False if args.verify_only else None)
    (args.output/'startup_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt,ensure_ascii=False));return rc


if __name__=='__main__':raise SystemExit(main())

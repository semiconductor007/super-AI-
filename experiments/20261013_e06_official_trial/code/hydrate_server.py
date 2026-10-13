"""Restore ignored official small assets and link verified participant weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--table-source',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();workspace=a.workspace.resolve();exp=Path(__file__).resolve().parents[1]
    if not exp.is_relative_to(workspace/'experiments'):
        raise ValueError('Experiment must be inside named workspace/experiments')
    a.output.mkdir(parents=True,exist_ok=False)
    version=exp/'versions/v001';archive=workspace/'participant.zip'
    subprocess.run([sys.executable,str(exp/'code/materialize_official_v2.py'),'--archive',str(archive),
                    '--version',str(version)],check=True)
    lock=json.loads((version/'source_manifest.json').read_text(encoding='utf8'))
    for rel,h in lock['version_sources'].items():
        if sha(version/rel)!=h:raise ValueError(f'Frozen source differs: {rel}')
    input_receipt=json.loads((exp/'server_input_manifest.json').read_text(encoding='utf8'))
    public=workspace/'participant/pingpang/public_data'
    verified={}
    for rel,h in input_receipt['files'].items():
        p=public/rel
        if sha(p)!=h:raise ValueError(f'Official input differs: {rel}')
        verified[str(p)]=h
    protocol=json.loads((exp/'protocol.json').read_text(encoding='utf8'))
    table_source=(a.table_source or workspace/'participant/pingpang/participant/weights/table_contact/table_epoch4.pth').resolve(strict=True)
    if not table_source.is_relative_to(workspace):raise ValueError('Table source outside workspace')
    if sha(table_source)!=protocol['weights']['table']['sha256']:raise ValueError('Table checkpoint differs')
    table_target=version/'participant/pingpang/participant/weights/e06/table_epoch4.pth'
    table_target.parent.mkdir(parents=True,exist_ok=True)
    if not table_target.exists():table_target.symlink_to(table_source)
    if sha(table_target)!=protocol['weights']['table']['sha256']:raise ValueError('Linked table checkpoint differs')
    ball=version/'participant/pingpang/participant/weights/ball.onnx'
    if sha(ball)!=protocol['weights']['ball']['sha256']:raise ValueError('Linked ball checkpoint differs')
    receipt=dict(status='ok',exit_code=0,private_version=str(version),public_input=str(public),
                 verified_inputs=verified,table_source=str(table_source),table_source_sha256=sha(table_source),
                 table_link=str(table_target),ball_sha256=sha(ball),shared_source_mutated=False)
    (a.output/'hydration_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt))


if __name__=='__main__':main()

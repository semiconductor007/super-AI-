"""Build one independent complete fixed-parent tree and freeze before public replay."""
import ast
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
OLD=ROOT/'experiments/20261016_event_verifier'
PARENT=ROOT/'experiments/20261017_fps_compatibility_fix/versions/v001'
VERSION=EXP/'versions/v001'
INNER=VERSION/'participant/pingpang/participant'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode())


def main():
    receipt=EXP/'analysis/build_receipt.json'
    if receipt.exists():raise FileExistsError(receipt)
    gate=OLD/'runs/confirmation_selection_v001/confirmation_evaluation.json'
    assert read(gate)['confirmation_gate_passed']
    protocol=OLD/'analysis/confirmation_protocol_v001.json'
    assert sha(protocol)=='2cb7e83d02f13d50a6c39556d355406aa653411f12b50b6afacdbd79e57365b7'
    cfg=read(protocol)
    parent_files=read(PARENT/'PACKAGE_MANIFEST.json')['files']
    copied={}
    for rel,identity in parent_files.items():
        if not rel.startswith('participant/'):continue
        source=PARENT/rel;target=VERSION/rel
        assert sha(source)==identity['sha256'] and not target.exists(),rel
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        copied[rel]=identity['sha256']
    package=INNER/'contact_pair_v001'
    old_inner=OLD/'versions/v001/participant/pingpang/participant/event_verifier_v001'
    book=(old_inner/'book.py').read_text(encoding='utf8')
    tree=ast.parse(book)
    functions=[ast.get_source_segment(book,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('identity','candidate_book')]
    assert len(functions)==2
    (package/'book.py').write_bytes(('"""Exact frozen candidate bookkeeping; replay/training imports omitted."""\n'+'\n\n'.join(functions)+'\n').encode())
    for name in ('features.py','models.py'):
        shutil.copyfile(old_inner/name,package/name)
    source=OLD/cfg['module_relative_path']
    assert sha(source)==cfg['module_sha256']
    shutil.copyfile(source,package/'selection.py')
    checkpoint=OLD/'runs/pilot_v001_pilot/temporal_best.pth'
    assert sha(checkpoint)==cfg['checkpoint_sha256']
    target=INNER/'weights/contact_pair_v001/temporal_best.pth'
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(checkpoint,target)
    dump(package/'config.json',dict(seed=cfg['seed'],epoch=cfg['checkpoint_epoch'],
         checkpoint_sha256=cfg['checkpoint_sha256'],training_protocol_sha256=sha(OLD/'protocol.json'),
         confirmation_protocol_sha256=sha(protocol),selection=cfg['config']))
    for rel,h in copied.items():assert sha(VERSION/rel)==h
    allfiles={p.relative_to(VERSION).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size)
              for p in sorted(VERSION.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    for p in package.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
    dump(receipt,dict(frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        parent_manifest_sha256=sha(PARENT/'PACKAGE_MANIFEST.json'),parent_runtime_files_unchanged=copied,
        files=allfiles,confirmation_result_sha256=sha(gate),confirmation_protocol_sha256=sha(protocol),
        explicit_entry='participant.contact_pair_v001.solution:Solution',default_entry_unchanged=True,
        new_weights=1,new_training=0,public_scoring_performed=False,
        policy='Single frozen head and pair substitution; no tuning on confirmation or public regression',
        runtime_features='Current video diagnostics only; runtime uses actual container FPS when available',
        limitations='Interval confirmation does not establish coordinate accuracy; runtime/score/FPS still unverified'))
    print(json.dumps(dict(parent_files=len(copied),total_files=len(allfiles),checkpoint_sha256=sha(target))))


if __name__=='__main__':main()

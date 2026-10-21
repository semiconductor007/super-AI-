"""Local identity/official integrity preflight and self-contained overlay bundle."""
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
RUNTIME=EXP/'versions/v001/participant'
RECEIVED=ROOT/'experiments/20261021_threeclass_candidate/received'
ANALYSIS=EXP/'analysis';ANALYSIS.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf8'))

support=RECEIVED/'code/run_server_comparison_v002.py'
text=support.read_text(encoding='utf8')
text=text.replace('BASE = "participant.contact_position_v001.solution:Solution"',
                  'BASE = "participant.ds_unified_v001.solution:ThreeClassSolution"')
text=text.replace('NEW = "participant.ds_unified_v001.solution:ThreeClassSolution"',
                  'NEW = "participant.static_revisit_v001.solution:Solution"')
text=text.replace('threeclass=NEW','static_revisit=NEW').replace('("threeclass", NEW)','("static_revisit", NEW)')
# Keep the inherited parser harmless but prohibit extra unplanned arms.
text=text.replace('ap.add_argument("--include-upstream", action="store_true")',
                  'ap.set_defaults(include_upstream=False)')
(EXP/'code/server_comparison.py').write_bytes(text.encode('utf8'))
for f in ('frozen_scorer.py',):shutil.copyfile(RECEIVED/'code'/f,EXP/'code'/f)
shutil.copyfile(RECEIVED/'public_input_manifest.json',EXP/'public_input_manifest.json')
parent=json.loads((EXP/'versions/v001/parent_manifest.json').read_text(encoding='utf8'))
for r in parent:assert sha(RUNTIME/r['path'])==r['sha256'],r['path']
files=[dict(path=p.relative_to(RUNTIME).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
       for p in sorted(RUNTIME.rglob('*')) if p.is_file()]
assert len(files)==156,len(files)
save(EXP/'runtime_manifest.json',dict(files=files))
checks=[]
for task in ('pingpang','basketball'):
    cmd=[sys.executable,'-B','integrity.py','--verify']
    result=subprocess.run(cmd,cwd=RUNTIME/task,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (ANALYSIS/f'{task}_integrity.txt').write_bytes(result.stdout)
    checks.append(dict(task=task,command=cmd,exit_code=result.returncode))
    assert result.returncode==0,result.stdout.decode('utf8',errors='replace')
for p in list((EXP/'code').glob('*.py'))+list((RUNTIME/'pingpang/participant/static_revisit_v001').glob('*.py')):
    ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
save(ANALYSIS/'preflight.json',dict(status='passed',at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
     parent_runtime_files_unchanged=153,complete_runtime_files=156,integrity=checks,
     interface_test_scope='Parent replaced with stub for lifecycle test, not a real GPU forward',
     server_runner_source_sha256=sha(support),server_runner_adapted_sha256=sha(EXP/'code/server_comparison.py'),
     adaptation='Only arm entries/names and disabling extra upstream arms; inherited resource monitor excludes own descendants',
     gpu_environment_check='deferred to server'))
# Minimal overlay: immutable parent binaries restored separately by manifest.
bundle=EXP/'static_revisit_v001_overlay.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(EXP.rglob('*')):
        if not p.is_file() or p==bundle:continue
        rel=p.relative_to(EXP)
        if rel.parts[0] in ('code',) or rel.as_posix() in ('protocol.json','runtime_manifest.json','public_input_manifest.json') or 'static_revisit_v001' in rel.parts:
            z.write(p,rel.as_posix())
save(ANALYSIS/'overlay_receipt.json',dict(path=bundle.name,bytes=bundle.stat().st_size,sha256=sha(bundle),
     content='Three new inference files, CPU/server helpers, frozen protocol and manifests; no data or weights'))
print(json.dumps(dict(status='passed',runtime_files=len(files),overlay_bytes=bundle.stat().st_size,checks=checks),ensure_ascii=False))

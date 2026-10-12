"""Final source, official-file and documentation checks, without rescoring."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo
import zipfile

ap=argparse.ArgumentParser()
ap.add_argument('--data-root',type=Path,required=True)
ap.add_argument('--code-root',type=Path,required=True)
args=ap.parse_args()
root=args.data_root;mirror=args.code_root;exp=Path(__file__).resolve().parents[1];version=exp/'versions/v001'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
output=exp/'analysis/verification.json'
if output.exists():raise FileExistsError(output)
report=dict(status='running',started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
    prior_document_check_failure='self-reference to not-yet-created verification.json; no inference or scoring failure')
output.write_text(json.dumps(report,ensure_ascii=False)+'\n',encoding='utf8')
try:
    lock=json.loads((version/'source_manifest.json').read_text())
    for rel,h in lock['version_sources'].items():assert sha(version/rel)==h,rel
    for rel,h in lock['auxiliary_sources'].items():assert sha(exp/rel)==h,rel
    assert sha(exp/'protocol.json')==lock['protocol_sha256']
    checks=[]
    with zipfile.ZipFile(root/'participant.zip') as z:
        for label,tree in [('version',version),('shared_git_mirror',mirror)]:
            for task in ('pingpang','basketball'):
                sub=tree/f'participant/{task}'
                integrity=json.loads((sub/'.integrity.json').read_text())
                for rel,h in integrity['protected'].items():
                    p=sub/rel;assert sha(p)==h and p.read_bytes()==z.read(f'participant/{task}/{rel}')
                    checks.append(dict(tree=label,path=f'participant/{task}/{rel}',sha256=h))
                for rel in ('participant/solution.py','participant/ball_detector.py') if task=='pingpang' else ('participant/solution.py',):
                    assert (sub/rel).read_bytes()==z.read(f'participant/{task}/{rel}')
            assert (tree/'participant/run_all.sh').read_bytes()==z.read('participant/run_all.sh')
    for doc in [exp/'实验记录.md',root/'experiments/20261012_e05_official_audit/实验记录.md']:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf8')):
            if '://' not in target and not re.match(r'^[A-Za-z]:',target):assert (doc.parent/target).exists(),(doc,target)
    spec=importlib.util.spec_from_file_location('isolated',exp/'code/run_isolated.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    sys.argv=[str(exp/'code/run_isolated.py'),'--version',str(version),
        '--output',str(exp/'runs/path_check_final_v001'),'--verify-only']
    assert m.main()==0
    report.update(status='ok',exit_code=0,source_version_unchanged_after_scoring=True,
        protocol_unchanged_after_scoring=True,protected_files=checks,protected_file_checks=len(checks),
        default_solutions_unchanged=True,all_local_links_exist=True,launcher_sha256=sha(exp/'code/run_isolated.py'),
        final_path_check='runs/path_check_final_v001/startup_receipt.json',helper_added_after_version_freeze=True,
        model_prepare_tested=False,GPU_inference_runs=0,script_sha256=sha(Path(__file__)))
    print(json.dumps(dict(status='ok',source_unchanged=True,protected_files=len(checks),links_valid=True)))
except Exception as e:
    report.update(status='failed',exit_code=1,error=str(e));raise
finally:
    report['finished_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

"""Freeze failed prototype and verify immutable parents; no shared mutations."""
from datetime import datetime,timezone,timedelta
import hashlib,json
from pathlib import Path
import zipfile

exp=Path(__file__).resolve().parents[1];root=exp.parents[1];version=exp/'versions/v003'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
write=lambda p,x:p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
now=lambda:datetime.now(timezone(timedelta(hours=8))).isoformat()
archive=root/'participant.zip'
assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
receipt=json.loads((version/'official_sources.json').read_text(encoding='utf8'))
verified_original=[];verified_shared=[]
with zipfile.ZipFile(archive) as z:
    for row in receipt['sources']:
        if not row['materialized']:continue
        rel=row['archive_member'];expected=z.read(rel)
        p=version/rel;assert p.read_bytes()==expected,str(p)
        verified_original.append(rel)
        if 'public_data/' not in rel and (p.suffix in ('.py','.sh','.json')):
            shared=root/rel
            assert shared.read_bytes()==expected,str(shared)
            verified_shared.append(rel)
old=[]
for name,v in [('20261013_e06_official_trial','v001'),('20261013_e06_v002_trial','v002')]:
    d=root/'experiments'/name/'versions'/v
    m=json.loads((d/'source_manifest.json').read_text(encoding='utf8'))
    source=m['version_sources']
    for rel,digest in source.items():assert sha(d/rel)==digest,str(d/rel)
    old.append(dict(version=v,files=len(source),source_manifest_sha256=sha(d/'source_manifest.json')))
write(exp/'analysis/preservation_checks.json',dict(checked_at=now(),archive_sha256=sha(archive),
    new_original_files=len(verified_original),shared_original_files=len(verified_shared),
    original_paths=verified_original,shared_paths=verified_shared,old_versions=old,
    official_integrity=dict(pingpang='passed',basketball='passed',method='original integrity.py --verify; CPU only'),server_access=False))
checks=json.loads((exp/'runs/state_v1/checks.json').read_text(encoding='utf8'))
write(exp/'runs/state_v1/run_status.json',dict(status='ok',exit_code=0,checks=checks['count'],
    actual_detector_inference=False,prepare_tested=False,lifecycle_runs=len(checks['lifecycle']),
    timing='exact start/end not recorded by original helper; see file metadata only',server_access=False))
(exp/'runs/state_v1/run.log').write_text('Captured tool stdout: {"count": 135, "lifecycle_runs": 30}\n',encoding='utf8')
failed=exp/'runs/net_gate_failed_v1';failed.mkdir(exist_ok=False)
write(failed/'run_status.json',dict(status='failed',exit_code=1,cause='JSON default encoding damaged Chinese frame path',
    source='tool execution evidence; no original redirected console log',timing='not separately measured',
    fix='read_text encoding=utf8',model_forwards=0,server_access=False))
(failed/'run.log').write_text('Recorded tool failure excerpt: FileNotFoundError for corrupted training JPEG path. Original full stderr was returned in the tool result, not redirected.\n',encoding='utf8')
(failed/'exit_code.txt').write_text('1\n',encoding='utf8')
write(exp/'analysis/diagnostic_receipt.json',dict(recorded_at=now(),
    net_gate=dict(path='analysis/net_gate_diagnostic.json',sha256=sha(exp/'analysis/net_gate_diagnostic.json'),
        started_at_field='summary serialization timestamp, not measured start',runtime_modified=False),
    quad_fit=dict(path='analysis/quad_fit_diagnostic.json',sha256=sha(exp/'analysis/quad_fit_diagnostic.json'),runtime_modified=False),
    extra_segmentation_forwards=0,contact_GT_used=False))
paths=[p for p in version.rglob('*') if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts
    and p.suffix not in ('.onnx','.mp4','.pyc','.pth','.pt','.ckpt','.engine') and p.name!='source_manifest.json']
manifest=dict(frozen_at=now(),frozen_stage='failed fixed-image and local temporal feasibility; before public event scoring',
    status='not_adopted_region_acceptance_failed',algorithm_parent='original participant.solution:Solution',
    git_parent='1c96a0c8c9daa91047b515afbe480c5126487e3f',protocol_sha256=sha(exp/'protocol.json'),
    version_sources={p.relative_to(version).as_posix():sha(p) for p in sorted(paths)},
    auxiliary_sources={p.relative_to(exp).as_posix():sha(p) for p in sorted((exp/'code').glob('*.py'))},
    weights=dict(ball_sha256='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543',
        surface_sha256='88133719f685952f5a577a95b9d955b39d4fdbdc7cee184ce89329c8304ed940',
        actual_surface_ORT_CPU_loading=True,full_prepare_tested=False,competition_permission='unresolved'),binary_assets_in_git=False)
with (version/'source_manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2);f.write('\n')
print(json.dumps(dict(frozen_files=len(paths),original_files=len(verified_original),shared_files=len(verified_shared),old=old)))

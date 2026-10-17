"""Reversible replacement by all 68 original files, verified before any rename."""
import hashlib,json,os,stat,zipfile
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_official_submission_diagnostic')
PREVIOUS=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
ROOT=Path('/participant');STAGE=Path('/participant_official_diagnostic_staging_20261017')
BACKUP=Path('/opt/gap_v002_20261016/participant_before_official_diag_v001')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def name(s):
    try:return s.encode('cp437').decode('utf8')
    except (UnicodeEncodeError,UnicodeDecodeError):return s
def main():
    assert ROOT.is_dir() and not ROOT.is_symlink()
    assert not STAGE.exists() and not BACKUP.exists()
    frozen=Path('/opt/gap_v002_20261016');old=json.loads((frozen/'PACKAGE_MANIFEST.json').read_text())['files']
    for rel,row in old.items():
        p=ROOT/Path(rel).relative_to('participant') if rel.startswith('participant/') else frozen/rel
        assert sha(p)==row['sha256'],rel
    doc=json.loads((EXP/'analysis/original_manifest.json').read_text());expected=doc['files']
    small=EXP/'delivery/official_runtime_files.zip';public=PREVIOUS/'delivery/official_public_inputs.zip'
    assert sha(small)==doc['runtime_archive_sha256'] and sha(public)==doc['public_archive_sha256']
    STAGE.mkdir();seen=set()
    for archive in (small,public):
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if item.is_dir():continue
                rel=name(item.filename);p=Path(rel)
                assert rel in expected and rel not in seen and p.parts[0]=='participant' and '..' not in p.parts
                assert not stat.S_ISLNK(item.external_attr>>16)
                target=STAGE/p.relative_to('participant');assert target.resolve().is_relative_to(STAGE)
                data=z.read(item);assert hashlib.sha256(data).hexdigest()==expected[rel]['sha256']
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
                target.chmod(((item.external_attr>>16)&0o777) or (0o755 if target.suffix=='.sh' else 0o644))
                if target.suffix=='.sh':target.chmod(target.stat().st_mode|0o111)
                seen.add(rel)
    assert seen==set(expected)
    for rel,row in expected.items():assert sha(STAGE/Path(rel).relative_to('participant'))==row['sha256']
    (STAGE/'input').mkdir()
    for task in ('pingpang','basketball'):(STAGE/'input'/task).symlink_to('../'+task+'/public_data',target_is_directory=True)
    os.rename(ROOT,BACKUP)
    try:os.rename(STAGE,ROOT)
    except BaseException:
        if not ROOT.exists():os.rename(BACKUP,ROOT)
        raise
    receipt=dict(original_files_verified=len(seen),default_entry='participant.solution:Solution',
                 participant_root=str(ROOT),backup=str(BACKUP),previous_files_verified=len(old),
                 framework_changed=False,algorithm='original official reference, both tasks',environment_changed=False)
    (EXP/'analysis/deployment.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
if __name__=='__main__':main()

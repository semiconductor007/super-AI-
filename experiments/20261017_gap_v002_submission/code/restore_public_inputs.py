"""Recover official ZIP filename encoding without editing manifests or video bytes."""
import hashlib,json,zipfile
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=EXP/'delivery/official_public_inputs.zip'
    assert sha(archive)=='09e16faa7ad1baaf8586038fbdd0546336a5c8b189bf268778a8c60ddabc1238'
    pub=EXP/'public_inputs_v002';pub.mkdir(exist_ok=False)
    files={}
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir():continue
            name=item.filename
            try:correct=name.encode('cp437').decode('utf-8')
            except UnicodeError:correct=name
            parts=Path(correct).parts
            assert parts[0]=='participant' and parts[1] in ('pingpang','basketball') and parts[2]=='public_data'
            p=(pub/parts[1]/Path(*parts[3:])).resolve();assert p.is_relative_to(pub)
            if p.exists():raise FileExistsError(p)
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(item))
            files[p.relative_to(pub).as_posix()]=dict(archive_member=name,sha256=sha(p),bytes=p.stat().st_size)
    counts={}
    for task in ('pingpang','basketball'):
        manifest=json.loads((pub/task/'manifest.json').read_text())
        for v in manifest['videos']:
            path=(pub/task/v['path']).resolve();assert path.is_relative_to(pub/task) and path.is_file(),v['path']
        counts[task]=len(manifest['videos'])
    wrapper=Path('/opt/gap_v002_20261016');manifest=json.loads((wrapper/'PACKAGE_MANIFEST.json').read_text())['files']
    for name,value in manifest.items():
        p=Path('/participant')/Path(name).relative_to('participant') if name.startswith('participant/') else wrapper/name
        assert sha(p)==value['sha256'],name
    out=EXP/'runs/deployment_recovery_v001';out.mkdir(exist_ok=False)
    receipt=dict(status='ok',exit_code=0,public_input_root=str(pub),video_counts=counts,files=files,
        verified_package_files=len(manifest),participant_is_symlink=Path('/participant').is_symlink(),
        manifest_and_video_bytes_changed=False,reason='Original ZIP names decoded as CP437 although bytes were UTF-8; restore filenames to unchanged manifest paths')
    (out/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');(out/'exit_code.txt').write_text('0\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
if __name__=='__main__':main()

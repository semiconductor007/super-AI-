"""Deploy the immutable delivery to a real system-disk /participant, no overwrite."""
import hashlib,json,os,stat,subprocess,sys,zipfile
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    delivery=EXP/'delivery';package=delivery/'gap_v002_85.17_20261016.zip';inputs=delivery/'official_public_inputs.zip'
    assert sha(package)=='59a54aafbb2d8d945384a3c9eac7f08a1052b5dd8eae6e10353c278b9bd16c9b'
    assert sha(inputs)=='09e16faa7ad1baaf8586038fbdd0546336a5c8b189bf268778a8c60ddabc1238'
    wrapper=Path('/opt/gap_v002_20261016');target=Path('/participant')
    if wrapper.exists() or target.exists() or target.is_symlink():raise FileExistsError('Existing deployment; inspect before proceeding')
    out=EXP/'runs/deployment_v001';out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(package) as z:
        for item in z.infolist():
            p=(Path('/opt')/item.filename).resolve()
            if not p.is_relative_to(wrapper):raise ValueError('Unsafe delivery member')
            if stat.S_ISLNK(item.external_attr>>16):raise ValueError('Unexpected symlink')
            if item.is_dir():p.mkdir(parents=True,exist_ok=True);continue
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(item))
            mode=(item.external_attr>>16)&0o777
            if mode:p.chmod(mode)
    with (out/'verify_package.log').open('x') as log:
        rc=subprocess.run([sys.executable,str(wrapper/'verify_package.py')],stdout=log,stderr=subprocess.STDOUT).returncode
    (out/'verify_package.exit_code.txt').write_text(str(rc)+'\n')
    if rc:raise RuntimeError('Package verification failed')
    os.rename(wrapper/'participant',target)
    assert target.is_dir() and not target.is_symlink()
    pub=EXP/'public_inputs';pub.mkdir(exist_ok=False);data={}
    with zipfile.ZipFile(inputs) as z:
        for item in z.infolist():
            if item.is_dir():continue
            parts=Path(item.filename).parts
            if len(parts)<4 or parts[0]!='participant' or parts[1] not in ('pingpang','basketball') or parts[2]!='public_data':raise ValueError('Unexpected input member')
            p=(pub/parts[1]/Path(*parts[3:])).resolve()
            if not p.is_relative_to(pub):raise ValueError('Unsafe public input path')
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(item));data[p.relative_to(pub).as_posix()]=sha(p)
    manifest=json.loads((wrapper/'PACKAGE_MANIFEST.json').read_text())['files']
    for name,identity in manifest.items():
        p=target/Path(name).relative_to('participant') if name.startswith('participant/') else wrapper/name
        assert sha(p)==identity['sha256'],name
    receipt=dict(package_sha256=sha(package),public_archive_sha256=sha(inputs),verified_files=len(manifest),
        participant_path=str(target),participant_is_symlink=False,input_root=str(pub),public_files=data,
        official_default_entry='participant.solution:Solution',basketball='official reference',algorithm_modified=False)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');(out/'exit_code.txt').write_text('0\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='public_files'}))
if __name__=='__main__':main()

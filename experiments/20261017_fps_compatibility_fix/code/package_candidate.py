"""Package the independent compatibility candidate with verified weights; no upload."""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
EXP=Path(__file__).resolve().parents[1];TARGET=EXP/'versions/v001'
def main():
    assert json.loads((EXP/'analysis/local_checks.json').read_text())['status']=='ok'
    result=subprocess.run([sys.executable,str(TARGET/'verify_package.py')],capture_output=True,text=True,encoding='utf8')
    assert result.returncode==0,result.stdout+result.stderr
    (EXP/'runs/local_v001/package_verify.log').write_bytes((result.stdout+result.stderr).encode())
    out=EXP/'delivery';out.mkdir(exist_ok=True);archive=out/'gap_v002_fps_compat_v001_20261017.zip'
    members=[]
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(TARGET.rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts:continue
            name='gap_v002_fps_compat_v001_20261017/'+p.relative_to(TARGET).as_posix()
            i=zipfile.ZipInfo(name);i.compress_type=zipfile.ZIP_DEFLATED;i.create_system=3
            i.external_attr=((0o100755 if p.suffix=='.sh' else 0o100644)<<16)
            data=p.read_bytes();z.writestr(i,data);members.append(dict(name=name,sha256=hashlib.sha256(data).hexdigest()))
    with zipfile.ZipFile(archive) as z:
        for row in members:assert hashlib.sha256(z.read(row['name'])).hexdigest()==row['sha256']
    receipt=dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                 members=len(members),verified=True,server_deployed=False,github_release_uploaded=False,
                 full_gpu_accuracy_and_fps='pending',official_submission=False)
    (EXP/'analysis/package_receipt.json').write_bytes((json.dumps(receipt,indent=2)+'\n').encode())
    print(json.dumps(receipt))
if __name__=='__main__':main()

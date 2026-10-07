"""Collect completed batch evidence without including raw video media."""
import argparse,hashlib,json,subprocess,tarfile
from pathlib import Path
from acquire import sha,dump,now
EXP=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',required=True);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--receipt',type=Path,required=True);a=ap.parse_args()
    assert a.run.replace('_','').isalnum()
    assert (EXP/'logs'/(a.run+'.rc')).exists(),'Worker has not completed'
    assert not a.archive.exists() and not a.receipt.exists(),'Do not overwrite earlier evidence'
    files=[]
    for run_id in [a.run,a.run+'_native',a.run+'_prepare']:
        run=EXP/'runs'/run_id
        if run.exists():files.extend(p for p in run.rglob('*') if p.is_file())
    files.extend(p for p in (EXP/'logs').glob(a.run+'.*') if p.is_file())
    files=sorted(set(files))
    receipt=dict(collected_at=now(),collector_sha256=sha(Path(__file__)),files={str(p.relative_to(a.root)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
    with tarfile.open(a.archive,'w:gz') as t:
        for p in files:t.add(p,arcname=str(p.relative_to(a.root)),recursive=False)
    receipt.update(archive_sha256=sha(a.archive),archive_bytes=a.archive.stat().st_size,files_count=len(files),
                   worker_exit_code=(EXP/'logs'/(a.run+'.rc')).read_text().strip(),
                   run_status=json.loads((EXP/'runs'/a.run/'run_status.json').read_text()),
                   git_head=subprocess.check_output(['git','-C',str(a.root),'rev-parse','HEAD'],text=True).strip())
    dump(a.receipt,receipt);print(json.dumps({k:v for k,v in receipt.items() if k!='files'},indent=2))

if __name__=='__main__':main()

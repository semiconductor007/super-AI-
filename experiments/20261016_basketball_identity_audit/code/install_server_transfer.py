"""Verify a local transfer bundle and add only missing identical-safe candidate files."""
import argparse,hashlib,json,pathlib,tarfile

def main(a):
    root=a.worktree.resolve(); added=0; identical=0
    with tarfile.open(a.archive,'r:gz') as archive:
        manifest=json.load(archive.extractfile('transfer_manifest.json')); entries={r['path']:r for r in manifest['files']}
        members={r.name:r for r in archive.getmembers() if r.name!='transfer_manifest.json'}
        assert set(members)==set(entries)
        checked=[]
        for name,member in members.items():
            assert member.isfile() and (name.startswith('participant/basketball/participant/') or name.startswith('experiments/20261016_basketball_identity_audit/'))
            target=(root/name).resolve(); assert target.is_relative_to(root)
            data=archive.extractfile(member).read(); assert hashlib.sha256(data).hexdigest()==entries[name]['sha256']
            if target.exists(): assert target.is_file() and target.read_bytes()==data,('Keep different remote file',name)
            checked.append((target,data))
        for target,data in checked:
            if target.exists(): identical+=1; continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream: stream.write(data)
            added+=1
    receipt={'archive_sha256':hashlib.sha256(a.archive.read_bytes()).hexdigest(),'files_verified':len(checked),'added':added,'already_identical':identical,'worktree':str(root)}
    a.receipt.write_text(json.dumps(receipt,indent=2),encoding='utf-8'); print(json.dumps(receipt),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['worktree','archive','receipt']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

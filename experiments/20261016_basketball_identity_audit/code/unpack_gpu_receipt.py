"""Verify every downloaded GPU artifact before writing a separate local evidence tree."""
import argparse,hashlib,json,pathlib,tarfile

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); root=a.output.resolve()
    with tarfile.open(a.archive,'r:gz') as archive:
        manifest=json.load(archive.extractfile('download_manifest.json'))
        expected={r['path']:r for r in manifest}; members={r.name:r for r in archive.getmembers() if r.name!='download_manifest.json'}
        assert set(expected)==set(members)
        for name,member in members.items():
            target=(root/name).resolve(); assert member.isfile() and target.is_relative_to(root)
            raw=archive.extractfile(member).read(); assert len(raw)==expected[name]['bytes']
            assert hashlib.sha256(raw).hexdigest()==expected[name]['sha256']
            target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw)
    receipt={'files_verified':len(members),'archive_sha256':hashlib.sha256(a.archive.read_bytes()).hexdigest(),'all_member_SHA_exact':True}
    (root/'download_verification.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['archive','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

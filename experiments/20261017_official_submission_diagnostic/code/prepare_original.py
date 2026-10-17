"""Build a byte-exact original runtime payload and full original file inventory."""
import hashlib,json,stat,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def digest(b):return hashlib.sha256(b).hexdigest()
def name(s):
    try:return s.encode('cp437').decode('utf8')
    except (UnicodeEncodeError,UnicodeDecodeError):return s
def main():
    original=ROOT/'participant.zip';expected='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    assert digest(original.read_bytes())==expected
    out=EXP/'delivery';out.mkdir(parents=True,exist_ok=True);manifest={}
    payload=out/'official_runtime_files.zip'
    with zipfile.ZipFile(original) as source,zipfile.ZipFile(payload,'x',compression=zipfile.ZIP_DEFLATED) as dest:
        for item in source.infolist():
            if item.is_dir():continue
            rel=name(item.filename);p=Path(rel)
            assert p.parts[0]=='participant' and '..' not in p.parts and not p.is_absolute()
            assert not stat.S_ISLNK(item.external_attr>>16)
            data=source.read(item);manifest[rel]=dict(bytes=len(data),sha256=digest(data))
            if '/public_data/' not in rel:
                info=zipfile.ZipInfo(rel);info.compress_type=zipfile.ZIP_DEFLATED
                info.external_attr=item.external_attr;dest.writestr(info,data)
    value=dict(original_zip_sha256=expected,files=manifest,total_files=len(manifest),
               runtime_archive_sha256=digest(payload.read_bytes()),runtime_archive_bytes=payload.stat().st_size,
               public_archive_sha256='09e16faa7ad1baaf8586038fbdd0546336a5c8b189bf268778a8c60ddabc1238')
    (EXP/'analysis').mkdir(exist_ok=True)
    (EXP/'analysis/original_manifest.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in value.items() if k!='files'}))
if __name__=='__main__':main()

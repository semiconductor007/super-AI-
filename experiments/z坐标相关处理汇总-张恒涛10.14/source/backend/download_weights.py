"""Read the published archive directory and fetch ONLY the uplifting checkpoint."""
import io
import json
import hashlib
import urllib.request
import zipfile
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
URL='https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/'
class RemoteZip(io.RawIOBase):
    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL,method='HEAD'),timeout=40) as r:
            self.url=r.url;self.size=int(r.headers['Content-Length'])
        self.pos=0;self.requests=[]
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,n,w=0):
        self.pos=n if w==0 else self.pos+n if w==1 else self.size+n
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b''
        start=self.pos;end=start+n-1
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(req,timeout=60) as r:
            assert r.status==206,(r.status,'server must honor range')
            assert r.headers['Content-Range']==f'bytes {start}-{end}/{self.size}'
            data=r.read()
        assert len(data)==n
        self.pos+=n;self.requests.append({'start':start,'end':end,'bytes':n})
        return data

remote=RemoteZip()
with zipfile.ZipFile(remote) as z:
    listing=[dict(name=i.filename,bytes=i.file_size,compressed=i.compress_size) for i in z.infolist()]
    (BASE/'logs/published_archive_listing.json').write_text(json.dumps(listing,indent=2))
    targets=[i for i in z.infolist() if i.filename.endswith('inference_uplifting/ours/model.pt')]
    assert len(targets)==1
    item=targets[0]
    print(json.dumps({'fetch':item.filename,'bytes':item.file_size,'archive_bytes':remote.size}),flush=True)
    data=z.read(item) # ZIP CRC checked before use.
    target=BASE/'weights/official_uplifting_ours.pt'
    with target.open('xb') as f:f.write(data)
receipt={'source_url':URL,'archive_bytes':remote.size,'member':item.filename,'uncompressed_bytes':len(data),
         'downloaded_bytes':sum(r['bytes'] for r in remote.requests),'sha256':hashlib.sha256(data).hexdigest(),
         'requests':remote.requests,'note':'only pretrained uplifting checkpoint fetched; no detector weights'}
(BASE/'weights/receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2),flush=True)

"""Fetch fixed source snapshots and one range-read table checkpoint, no execution."""
import io,json,hashlib,sys,urllib.request,zipfile,ssl
from pathlib import Path
from datetime import datetime,timezone,timedelta
from concurrent.futures import ThreadPoolExecutor
E=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,indent=2);f.write('\n')
def get(url):
 req=urllib.request.Request(url,headers={'User-Agent':'Codex-local-keypoint-probe'})
 with urllib.request.urlopen(req,timeout=25) as r:return r.read()
def sources():
 commit='7fb879716c1eef6a8c8114ef519385db872b3e2f';repo='KieDani/SegformerPlusPlus'
 tree=json.loads(get(f'https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1'))
 assert not tree.get('truncated')
 names=[x['path'] for x in tree['tree'] if x['type']=='blob' and (x['path'].startswith('model_without_OpenMMLab/') and x['path'].endswith(('.py','.yaml','.yml','.json')) or x['path']=='LICENSE.txt')]
 assert names and len(names)<150
 targets=[(repo,commit,n,E/'sources/segformerpp'/n) for n in names]
 up='1a64bf6488f3a142f733e73e8de00bfecf044b23'
 for n in ['tabledetection/models/segformer_pp.py','tabledetection/helper_tabledetection.py','tabledetection/transforms.py','tabledetection/dataset.py','inference/dataset.py','LICENSE.txt']:
  targets.append(('KieDani/UpliftingTableTennis',up,n,E/'sources/uplifting'/n))
 def fetch(t):
  r,c,n,p=t;url=f'https://raw.githubusercontent.com/{r}/{c}/{n}';data=get(url);p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists():assert p.read_bytes()==data
  else:p.write_bytes(data)
  return dict(repo=r,commit=c,path=n,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
 with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,targets))
 dump(E/'analysis/source_receipt.json',dict(checked_at=now(),files=records,executed=False))
 print(json.dumps(dict(sources=len(records),bytes=sum(x['bytes'] for x in records))),flush=True)
class RemoteZip(io.RawIOBase):
 def __init__(self):
  self.requests=[];self.pos=0
  from pip._vendor import truststore
  self.tls=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
  self.source='https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/'
  with urllib.request.urlopen(urllib.request.Request(self.source,method='HEAD'),context=self.tls,timeout=25) as r:self.url=r.url;self.size=int(r.headers['Content-Length'])
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,n,w=0):self.pos=n if w==0 else self.pos+n if w==1 else self.size+n;return self.pos
 def read(self,n=-1):
  n=min(self.size-self.pos,self.size-self.pos if n<0 else n)
  if n<=0:return b''
  assert n<=300_000_000,'refuse whole archive fallback'
  start=self.pos;end=start+n-1;req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
  with urllib.request.urlopen(req,context=self.tls,timeout=45) as r:
   assert r.status==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{self.size}'
   chunks=[];remaining=n
   while remaining:
    part=r.read(min(remaining,4*1024*1024));assert part;chunks.append(part);remaining-=len(part)
   data=b''.join(chunks)
  self.pos+=n;self.requests.append(dict(start=start,end=end,bytes=n));return data
def weight():
 r=RemoteZip()
 with zipfile.ZipFile(r) as z:
  listing=[dict(name=i.filename,bytes=i.file_size,compressed=i.compress_size) for i in z.infolist()]
  dump(E/'analysis/weight_archive_listing.json',listing)
  matches=[i for i in z.infolist() if i.filename=='weights/inference_tabledetection/segformerpp_b2/model.pt'];assert len(matches)==1
  i=matches[0];print(json.dumps(dict(fetch=i.filename,uncompressed=i.file_size,compressed=i.compress_size)),flush=True)
  assert i.file_size<300_000_000
  data=z.read(i)
 p=E/'weights/table_keypoints_b2.pt';p.parent.mkdir(exist_ok=True)
 with p.open('xb') as f:f.write(data)
 receipt=dict(checked_at=now(),source_url=r.source,resolved_url=r.url,archive_bytes=r.size,member=i.filename,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),downloaded_bytes=sum(x['bytes'] for x in r.requests),requests=r.requests,zip_crc_checked=True,executed=False)
 dump(E/'analysis/weight_receipt.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];run_id=sys.argv[2] if len(sys.argv)>2 else 'v001';out=E/'runs'/('fetch_'+mode+'_'+run_id);out.mkdir(parents=True,exist_ok=False)
 state=dict(status='running',started_at=now(),mode=mode,model_forwards=0,server_access=False)
 try:
  {'sources':sources,'weight':weight}[mode]();state.update(status='ok',exit_code=0)
 except BaseException as ex:state.update(status='failed',exit_code=1,error=f'{type(ex).__name__}: {ex}');raise
 finally:state['finished_at']=now();dump(out/'run_status.json',state)

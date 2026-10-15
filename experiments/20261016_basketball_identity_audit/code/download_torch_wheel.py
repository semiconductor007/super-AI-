"""Resumable official wheel ranges with final official SHA256; no environment mutation."""
import argparse, concurrent.futures, datetime, hashlib, html, json, os, pathlib, re, sys, time
import urllib.parse, urllib.request

INDEX='https://download.pytorch.org/whl/cu118/torch/'
NAME='torch-2.1.2+cu118-cp310-cp310-win_amd64.whl'

def save(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2),encoding='utf-8'); tmp.replace(p)

def main(a):
    a.output.mkdir(parents=True,exist_ok=True)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        with urllib.request.urlopen(INDEX,timeout=60) as response: index=response.read().decode()
        links=[html.unescape(s) for s in re.findall(r'href="([^"]+)"',index)]
        link=next(s for s in links if urllib.parse.unquote(urllib.parse.urlsplit(s).path).endswith('/'+NAME))
        parsed=urllib.parse.urlsplit(link); expected=urllib.parse.parse_qs(parsed.fragment)['sha256'][0]
        assert parsed.hostname in ['download.pytorch.org','download-r2.pytorch.org'] and len(expected)==64
        url=urllib.parse.urlunsplit(parsed._replace(fragment=''))
        request=urllib.request.Request(url,headers={'Range':'bytes=0-15','User-Agent':'basketball-training-setup'})
        with urllib.request.urlopen(request,timeout=60) as response:
            assert response.status==206,('Server does not support strict range',response.status)
            match=re.fullmatch(r'bytes 0-15/(\d+)',response.headers['Content-Range']); assert match
            total=int(match.group(1)); probe=response.read(); assert len(probe)==16
        metadata={'index':INDEX,'url':url,'filename':NAME,'official_sha256':expected,'bytes':total,'range_probe_206':True,
            'chunk_bytes':64*1024*1024,'workers':4,'original_pip_failure':'real terminal ReadTimeout near2.5GB, no remaining pip unpack file found'}
        save(a.output/'metadata.json',metadata); print(json.dumps(metadata,indent=2),flush=True)
        if a.probe_only: proc['exit_code']=0; return
        chunks=a.output/'chunks'; chunks.mkdir(exist_ok=True); step=metadata['chunk_bytes']
        def fetch(i):
            first=i*step; last=min(total,first+step)-1; size=last-first+1
            path=chunks/f'{i:03d}.part'
            for attempt in range(8):
                completed=path.stat().st_size if path.exists() else 0
                assert completed<=size
                if completed==size: return i
                start=first+completed
                req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{last}','User-Agent':'basketball-training-setup'})
                try:
                    with urllib.request.urlopen(req,timeout=90) as response:
                        assert response.status==206
                        assert response.headers['Content-Range']==f'bytes {start}-{last}/{total}'
                        with path.open('ab') as output:
                            remaining=last-start+1
                            while remaining:
                                value=response.read(min(1024*1024,remaining))
                                if not value: raise IOError('Early EOF, preserve partial range')
                                output.write(value); remaining-=len(value)
                    assert path.stat().st_size==size
                    return i
                except Exception as error:
                    print('range',i,'attempt',attempt+1,type(error).__name__,str(error)[:200],flush=True)
                    if attempt==7: raise
                    time.sleep(min(2**attempt,15))
        count=(total+step-1)//step; finished=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for future in concurrent.futures.as_completed([pool.submit(fetch,i) for i in range(count)]):
                finished.append(future.result()); completed=sum(p.stat().st_size for p in chunks.glob('*.part'))
                save(a.output/'progress.json',{'completed_chunks':len(finished),'total_chunks':count,'bytes_on_disk':completed,
                    'total_bytes':total,'at':datetime.datetime.now().astimezone().isoformat()})
                print('download',len(finished),'/',count,'chunks;',completed,'/',total,'bytes',flush=True)
        temporary=a.output/(NAME+'.assembling'); digest=hashlib.sha256()
        with temporary.open('wb') as output:
            for i in range(count):
                with (chunks/f'{i:03d}.part').open('rb') as source:
                    while value:=source.read(4*1024*1024): output.write(value); digest.update(value)
        assert temporary.stat().st_size==total and digest.hexdigest()==expected
        temporary.replace(a.output/NAME)
        save(a.output/'verification.json',{'official_sha256_matches':True,'sha256':expected,'bytes':total,'wheel':str(a.output/NAME)})
        proc['exit_code']=0
    except BaseException:
        proc['exit_code']=1
        raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=pathlib.Path,required=True); p.add_argument('--probe-only',action='store_true')
    main(p.parse_args())

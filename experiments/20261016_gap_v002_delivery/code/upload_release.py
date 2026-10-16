"""Upload the authorized delivery ZIP as a private-repository release asset.

Uses the existing Git credential helper in memory; never persists credentials.
"""
import hashlib
import json
import subprocess
import urllib.request
import urllib.parse
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
MIRROR=Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/annotation-interval-20261003')
REPO='semiconductor007/super-AI-';TAG='gap-v002-20261016'
API='https://api.github.com/repos/'+REPO
def main():
    receipt=json.loads((EXP/'analysis/package_receipt.json').read_text(encoding='utf-8'))
    archive=EXP/'delivery'/receipt['archive']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
    fill=subprocess.run(['git','-C',str(MIRROR),'credential','fill'],input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,timeout=30)
    if fill.returncode:raise RuntimeError('Existing GitHub authentication unavailable')
    cred=dict(s.split('=',1) for s in fill.stdout.splitlines() if '=' in s)
    token=cred['password'];del cred,fill
    headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','User-Agent':'Codex-V002-Delivery','X-GitHub-Api-Version':'2022-11-28'}
    def call(url,method='GET',data=None,content_type='application/json',timeout=45):
        if isinstance(data,dict):data=json.dumps(data).encode()
        req=urllib.request.Request(url,data=data,headers={**headers,'Content-Type':content_type},method=method)
        with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
    head=subprocess.check_output(['git','-C',str(MIRROR),'rev-parse','HEAD'],text=True).strip()
    body=('冻结2026-10-16实测的乒乓球gap-speed V002；公开开发集本地复算85.171536分，双4090暖引擎50.5/50.6 FPS。\n\n'
          'ZIP含完整工程、5份权重与离线依赖。篮球暂为官方参考版，队友篮球成品待另行整合。\n\n'
          '独立副本已接默认入口并保留原参考实现；本地入口/依赖及官方完整性通过。**默认入口服务器联合GPU验收待完成；尚未提交比赛。**\n\n'
          '解压后先读《部署与提交说明.md》，运行 verify_package.py 核验。此ZIP是方式一工程交付包，不是Docker镜像。\n\n'
          'SHA256: `'+receipt['sha256']+'`\n\n代码分支：delivery-gap-v002-20261016。')
    pointer=EXP/'analysis/release_draft.json'
    if pointer.exists():
        draft=json.loads(pointer.read_text(encoding='utf-8'));release=call(API+'/releases/'+str(draft['id']))
        assert release['tag_name']==TAG
    else:
        existing=call(API+'/releases?per_page=100')
        assert not any(x['tag_name']==TAG for x in existing),'Existing release: inspect before updating'
        release=call(API+'/releases','POST',dict(tag_name=TAG,target_commitish=head,name='乒乓球 V002 · 85.17本地分 · 完整工程包',body=body,draft=True,prerelease=True))
        pointer.write_bytes((json.dumps({'id':release['id'],'tag':TAG,'source_commit':head},indent=2)+'\n').encode())
    rid=release['id'];assets=call(API+f'/releases/{rid}/assets');uploaded=[]
    for path,ctype in [(archive,'application/zip'),(archive.with_name(archive.name+'.sha256'),'text/plain')]:
        digest=hashlib.sha256(path.read_bytes()).hexdigest();same=[a for a in assets if a['name']==path.name]
        if same:
            asset=same[0];assert asset['size']==path.stat().st_size and asset.get('digest')=='sha256:'+digest,'Existing asset mismatch; preserve and inspect'
        else:
            print('Uploading',path.name,path.stat().st_size,'bytes',flush=True)
            url=release['upload_url'].split('{',1)[0]+'?'+urllib.parse.urlencode({'name':path.name})
            asset=call(url,'POST',path.read_bytes(),ctype,timeout=240)
        assert asset['state']=='uploaded' and asset['size']==path.stat().st_size
        assert asset.get('digest')=='sha256:'+digest,'Remote SHA256 not confirmed'
        uploaded.append(dict(id=asset['id'],name=asset['name'],bytes=asset['size'],digest=asset['digest'],url=asset['browser_download_url']))
    release=call(API+f'/releases/{rid}','PATCH',dict(draft=False,prerelease=True,make_latest='false'))
    verify=call(API+'/releases/tags/'+TAG)
    assert not verify['draft'] and verify['id']==rid
    # Draft uploads have temporary untagged URLs; read canonical URLs after publication.
    published_assets={x['id']:x for x in verify['assets']}
    for item in uploaded:
        current=published_assets[item['id']]
        assert current['digest']==item['digest'] and current['size']==item['bytes']
        item['url']=current['browser_download_url']
    result=dict(status='published_prerelease_assets_verified',created_at=datetime.now().astimezone().isoformat(),repository=REPO,tag=TAG,
                release_url=verify['html_url'],source_commit=verify['target_commitish'],assets=uploaded,remote_sha256_verified=True,competition_submission=False)
    (EXP/'analysis/github_release.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

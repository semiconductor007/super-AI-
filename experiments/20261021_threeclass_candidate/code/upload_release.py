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
MIRROR=Path('C:/Users/user/AppData/Local/Temp/comb-audit-20261020')
REPO='semiconductor007/super-AI-';TAG='threeclass-candidate-20261021'
API='https://api.github.com/repos/'+REPO
def main():
    receipt=json.loads((EXP/'analysis/package_receipt.json').read_text(encoding='utf-8'))
    archives=[EXP/'delivery'/r['archive'] for r in receipt['archives']]
    for path,row in zip(archives,receipt['archives']):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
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
    body=('最新研发候选：原3D流程＋三分类兜底，保留原接触TCN。公开本地复算87.866748，队友完整反序推理50.6FPS；不是隐藏成绩。\n\n'
          '完整工程ZIP含全部权重及离线依赖；另附队友原始交付证据。使用显式入口 participant.ds_unified_v001.solution:ThreeClassSolution；默认仍旧z_gap。\n\n'
          '两任务官方完整性与153项SHA本地通过，未切换队长镜像或提交比赛；正式提交入口及联合GPU验收另行进行。\n\n'
          '代码：experiments/20261021_threeclass_candidate，分支threeclass-candidate-20261021。解压先读README并运行verify_candidate.py。')
    pointer=EXP/'analysis/release_draft.json'
    if pointer.exists():
        draft=json.loads(pointer.read_text(encoding='utf-8'));release=call(API+'/releases/'+str(draft['id']))
        assert release['tag_name']==TAG
    else:
        existing=call(API+'/releases?per_page=100')
        assert not any(x['tag_name']==TAG for x in existing),'Existing release: inspect before updating'
        release=call(API+'/releases','POST',dict(tag_name=TAG,target_commitish=head,name='三分类最新研发候选 · 87.87公开本地分 · 完整工程与证据',body=body,draft=True,prerelease=True))
        pointer.write_bytes((json.dumps({'id':release['id'],'tag':TAG,'source_commit':head},indent=2)+'\n').encode())
    rid=release['id'];assets=call(API+f'/releases/{rid}/assets');uploaded=[]
    for path,ctype in [(p,c) for a in archives for p,c in [(a,'application/zip'),(a.with_name(a.name+'.sha256'),'text/plain')]]:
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

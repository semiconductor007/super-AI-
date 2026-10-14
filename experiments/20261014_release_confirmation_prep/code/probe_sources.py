"""Snapshot primary metadata only; no candidate model/labels/predictions loaded."""
import argparse, concurrent.futures, hashlib, json, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

URLS={
 'racketvision_api':'https://huggingface.co/api/datasets/linfeng302/RacketVision',
 'tthq_video_list':'https://raw.githubusercontent.com/KieDani/UpliftingTableTennis/main/video_list.txt',
 't3set_readme':'https://raw.githubusercontent.com/jima-cs/T3Set/main/README.md',
 'racketvision_readme':'https://huggingface.co/datasets/linfeng302/RacketVision/raw/main/README.md',
}
def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);start=stamp()
 def get(item):
  key,url=item
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'competition-source-audit'}),timeout=25) as r:
    content=r.read(12*1024*1024)
    if len(content)>=12*1024*1024:raise ValueError('metadata size cap exceeded')
    meta=dict(id=key,url=url,resolved_url=r.url,status=r.status,bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
   (a.output/(key+'.txt')).write_bytes(content)
   if key=='racketvision_api':
    d=json.loads(content);names=[x['rfilename'] for x in d.get('siblings',[])]
    meta.update(commit=d.get('sha'),card=d.get('cardData'),tabletennis_files=[x for x in names if x.startswith('tabletennis/')],
                tabletennis_file_count=sum(x.startswith('tabletennis/') for x in names))
   return meta
  except Exception as e:return dict(id=key,url=url,error=type(e).__name__+': '+str(e),status='failed')
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(get,URLS.items()))
 out=dict(started_at=start,finished_at=stamp(),primary_sources=results,media_downloaded=False,predictions_read=False,model_runs=0)
 (a.output/'receipt.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
 for r in results:
  summary={k:v for k,v in r.items() if k!='tabletennis_files'}
  if 'tabletennis_files' in r:summary['first_tabletennis_paths']=r['tabletennis_files'][:12]
  print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

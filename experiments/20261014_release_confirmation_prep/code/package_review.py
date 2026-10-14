"""Portable review artifact referencing existing two-clip imagery; no model data."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',default='review_delivery_v001');a=ap.parse_args()
 if Path(a.run_id).name!=a.run_id or a.run_id in ('.','..'):ap.error('run-id must be a directory name')
 exp=a.workspace/'experiments/20261014_release_confirmation_prep';views=exp/'runs/pilot_views_v001';src=exp/'runs/source_previews_v001'
 dest=exp/'runs'/a.run_id;dest.mkdir(exist_ok=False);archive=dest/'标注可行性复核_2段.zip'
 files=[(exp/'复核说明.md','先读_复核说明.md'),(exp/'analysis/reviewer_result_template.json','review_result.json'),(exp/'analysis/pilot_annotation_draft.json','第二步再看/pilot_annotation_draft.json')]
 for mid in ('match3','match4'):
  files.append((src/f'{mid}_000.mp4',f'videos/{mid}_000.mp4'))
  files.append((views/mid/'frame_map.json',f'frame_map/{mid}.json'))
  files.extend((p,f'frames/{mid}/{p.name}') for p in sorted((views/mid/'native').glob('*.jpg')))
 files.extend((p,f'第二步再看/details/{p.name}') for p in sorted((views/'details').glob('*.jpg')))
 receipt=[]
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p,name in files:z.write(p,name);receipt.append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
 with zipfile.ZipFile(archive) as z:
  for r in receipt:assert hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256']
 out=dict(archive=str(archive.relative_to(a.workspace)),bytes=archive.stat().st_size,sha256=sha(archive),files=len(receipt),all_contents_verified=True,predictions_included=False,complete_scoring_gt=False)
 (dest/'contents.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8',newline='\n')
 (exp/f'analysis/{a.run_id}_receipt.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()

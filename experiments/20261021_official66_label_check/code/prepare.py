"""Restore original official runtime and freeze the one requested 66-video test."""
from pathlib import Path
import hashlib,json,shutil,zipfile
from datetime import datetime,timezone,timedelta
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def main():
 assert not (EXP/'protocol.json').exists()
 archive=ROOT/'participant.zip';assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
 runtime=EXP/'versions/official/participant';runtime.mkdir(parents=True,exist_ok=False);files=[]
 with zipfile.ZipFile(archive) as z:
  for n in z.namelist():
   if n.endswith('/') or '/public_data/' in n or not n.startswith('participant/'):continue
   rel=Path(n).relative_to('participant').as_posix();b=z.read(n);p=runtime/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
   files.append(dict(path=rel,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
 prior=ROOT/'experiments/20261021_frozen66_evaluation'
 for name in ['metrics.py','score_existing_labels.py']:shutil.copyfile(prior/'code'/name,EXP/'code'/name)
 for name in ['inputs.json','labels.json','receipt.json']:
  p=EXP/'prepared'/name;p.parent.mkdir(exist_ok=True);shutil.copyfile(prior/'prepared'/name,p)
 protocol=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),authorization='User requests the official original model on the same frozen 66 videos, just report comparison numbers; no further labelling, candidate tuning or additional public runs',candidate_entry='participant.solution:Solution',official_archive_sha256=sha(archive),runtime_files=files,evaluation_ids=read(prior/'protocol.json')['evaluation_ids'],input_sha256=sha(EXP/'prepared/inputs.json'),labels_sha256=sha(EXP/'prepared/labels.json'),scoring='Exact copied existing-label internal F1 scorer and masks; interval-only and interval+estimated XY <=50px. Assume label list complete outside excluded masks.',data_protocol='Same 66 source videos, same 93 canonical segments, 7324 frames, PyAV CPU RGB, nearest PTS 25Hz and 1080p resize',training=False,algorithm_changes=False,code_sha256={p.relative_to(EXP).as_posix():sha(p) for p in sorted((EXP/'code').glob('*.py'))})
 save(EXP/'protocol.json',protocol)
 with zipfile.ZipFile(EXP/'server_payload.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  payload=list((EXP/'code').glob('*.py'))+[EXP/'protocol.json',EXP/'prepared/inputs.json',EXP/'prepared/receipt.json']
  payload += [runtime/f['path'] for f in files if not f['path'].endswith('.onnx')]
  for p in payload:z.write(p,p.relative_to(EXP).as_posix())
 print(json.dumps(dict(files=len(files),official_solution_sha256=sha(runtime/'pingpang/participant/solution.py'),payload_bytes=(EXP/'server_payload.zip').stat().st_size,protocol_sha256=sha(EXP/'protocol.json'))))
if __name__=='__main__':main()

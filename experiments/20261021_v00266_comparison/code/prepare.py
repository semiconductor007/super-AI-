"""Restore the exact submitted V002 package and reuse the frozen 66-video protocol."""
from pathlib import Path
import hashlib,json,shutil,zipfile
from datetime import datetime,timezone,timedelta
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def main():
 assert not (EXP/'protocol.json').exists()
 archive=ROOT/'experiments/20261016_gap_v002_delivery/delivery/gap_v002_85.17_20261016.zip'
 assert sha(archive)=='59a54aafbb2d8d945384a3c9eac7f08a1052b5dd8eae6e10353c278b9bd16c9b'
 runtime=EXP/'versions/submitted/participant';runtime.mkdir(parents=True,exist_ok=False);files=[]
 prefix='gap_v002_20261016/'
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read(prefix+'PACKAGE_MANIFEST.json'))
  for n,rec in manifest['files'].items():
   b=z.read(prefix+n);assert hashlib.sha256(b).hexdigest()==rec['sha256'] and len(b)==rec['bytes'],n
   if not n.startswith('participant/'):continue
   rel=Path(n).relative_to('participant').as_posix();p=runtime/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
   files.append(dict(path=rel,sha256=rec['sha256'],bytes=len(b)))
  for n in ['provenance.json','PACKAGE_MANIFEST.json']:
   p=EXP/'source_package'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(prefix+n))
 prior=ROOT/'experiments/20261021_frozen66_evaluation'
 for name in ['metrics.py','score_existing_labels.py']:shutil.copyfile(prior/'code'/name,EXP/'code'/name)
 for name in ['inputs.json','labels.json','receipt.json']:
  p=EXP/'prepared'/name;p.parent.mkdir(exist_ok=True);shutil.copyfile(prior/'prepared'/name,p)
 protocol=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),authorization='User explicitly requests the previously submitted 85.17-point V002 on the same frozen 66 videos; numeric comparison only, no development or selection from protected outputs',candidate_entry='participant.solution:Solution',actual_class='participant.z_gap_v001.solution:Solution',delivery_archive=str(archive.relative_to(ROOT)),delivery_archive_sha256=sha(archive),runtime_files=files,evaluation_ids=read(prior/'protocol.json')['evaluation_ids'],input_sha256=sha(EXP/'prepared/inputs.json'),labels_sha256=sha(EXP/'prepared/labels.json'),scoring='Exact copied existing-label internal F1 scorer and masks; interval-only and interval+estimated XY <=50px. Assume label list complete outside excluded masks.',data_protocol='Same 66 source videos, 93 canonical segments and 7324 frames; nearest PTS 25Hz and 1080p PyAV CPU RGB, unchanged canonical clock adapter',training=False,algorithm_changes=False,new_models=False,competition_fps=None,code_sha256={p.relative_to(EXP).as_posix():sha(p) for p in sorted((EXP/'code').glob('*.py'))})
 save(EXP/'protocol.json',protocol)
 with zipfile.ZipFile(EXP/'server_payload.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  payload=list((EXP/'code').glob('*.py'))+[EXP/'protocol.json',EXP/'prepared/inputs.json',EXP/'prepared/receipt.json']
  payload += [runtime/f['path'] for f in files if not f['path'].endswith(('.onnx','.pt','.pth'))]
  for p in payload:z.write(p,p.relative_to(EXP).as_posix())
 print(json.dumps(dict(files=len(files),payload_bytes=(EXP/'server_payload.zip').stat().st_size,protocol_sha256=sha(EXP/'protocol.json'))))
if __name__=='__main__':main()

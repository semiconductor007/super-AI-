"""Restore only frozen external data/weights to this independent version."""
import argparse,hashlib,json,os,zipfile
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--version',default='v001');a=ap.parse_args();w=a.workspace.resolve();v=w/'experiments/20261015_z_auto_trial/versions'/a.version;lock=json.loads((v/'source_manifest.json').read_text())
 archive=w/'participant.zip';assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
 with zipfile.ZipFile(archive) as z:
  for rel,digest in lock['external_official_data'].items():
   target=v/rel;data=z.read(rel);assert hashlib.sha256(data).hexdigest()==digest
   if target.exists():assert sha(target)==digest
   else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
 for target_rel,source_rel,digest in [('participant/pingpang/participant/weights/ball.onnx','participant/pingpang/participant/weights/ball.onnx','a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'),('participant/pingpang/participant/weights/e06/table_epoch4.pth','participant/pingpang/participant/weights/table_contact/table_epoch4.pth','484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f')]:
  target=v/target_rel;source=(w/source_rel).resolve(strict=True);assert sha(source)==digest
  if target.exists():assert sha(target)==digest
  else:target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source)
 for rel,digest in lock['sources'].items():assert sha(v/rel)==digest,rel
 for item in json.loads((v/'runtime_assets.json').read_text()):
  target=v/item['path']
  if not target.exists():
   source=w/'experiments/20261015_z_auto_trial/versions/v001'/item['path'];assert sha(source)==item['sha256'];target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source.resolve())
  assert sha(target)==item['sha256'],item['path']
 for rel,digest in json.loads((w/'experiments/20261015_z_auto_trial/server_input_manifest.json').read_text())['files'].items():assert sha(w/'participant/pingpang/public_data'/rel)==digest,rel
 print(json.dumps(dict(status='ok',source_files=len(lock['sources']),official_data_files=len(lock['external_official_data']),all_assets_verified=True,shared_default_changed=False)))
if __name__=='__main__':main()

"""Experiment identity and local numerical helpers. No GPU imports here."""
import hashlib,json,re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def run_path(name):
    if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Invalid run identifier')
    return EXP/'runs'/name
def resolve_video(root,row,inventory_row):
    if row['video_sha256']!=inventory_row['video_sha256']:raise ValueError('Video identity differs from inventory')
    for relative in (inventory_row['video_path'],row['video_path']):
        path=(root/relative.replace('\\','/')).resolve()
        if not path.is_relative_to(root.resolve()):raise ValueError('Media path outside workspace')
        if path.exists():
            if sha(path)!=row['video_sha256']:raise ValueError('Existing video hash mismatch')
            return path
    raise FileNotFoundError(row['clip_id'])
def verified_inputs():
    p=read(EXP/'protocol.json')
    for name,key in [('labels/training_manifest.json','training_manifest_sha256'),('labels/reviewed_holdout.json','reviewed_holdout_sha256')]:
        if sha(EXP/name)!=p[key]:raise ValueError('Frozen input changed: '+name)
    if sha(ROOT/p['label_source'])!=p['label_sha256']:raise ValueError('Original normalized labels changed')
    inventory=ROOT/'experiments/20261003_event_pilot/analysis/dataset_inventory.json'
    if sha(inventory)!=p['inventory_sha256']:raise ValueError('Video inventory changed')
    return p,read(EXP/'labels/training_manifest.json')['clips'],read(EXP/'labels/reviewed_holdout.json')['clips'],read(inventory)['clips']
def check_sources():
    protocol=read(EXP/'protocol.json');path=EXP/'analysis/source_lock.json'
    if sha(path)!=protocol['source_lock_sha256']:raise ValueError('Source lock changed')
    lock=read(path)
    for row in lock['files']:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Frozen source changed: '+row['path'])
    return lock

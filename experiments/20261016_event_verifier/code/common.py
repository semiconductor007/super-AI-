"""Offline experiment paths and immutable input checks."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'04_训练集事件标注_154段.json'
ARCHIVE=ROOT/'官方乒乓球数据_20261011/01_官方原版训练集_154段.zip'
INVENTORY=ROOT/'experiments/20261003_event_pilot/analysis/dataset_inventory.json'
VERSION=EXP/'versions/v001'
TASK=VERSION/'participant/pingpang'

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def verified_inputs():
    if sha(SOURCE)!='dd831b355926b1eee8521e8efafda60a02d4072288ce9b561898ac21f0646b76':raise ValueError('Label source changed')
    if sha(ARCHIVE)!='c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17':raise ValueError('Official training ZIP changed')
    labels=read(SOURCE)['videos'];inventory={r['video_sha256']:r for r in read(INVENTORY)['clips']}
    if len(labels)!=154 or len(inventory)!=154:raise ValueError('Expected 154 unique clips')
    for v in labels:
        r=inventory[v['source_sha256']]
        if (r['decoded_frames'],r['width'],r['height'])!=(v['num_frames'],v['frame_width'],v['frame_height']):raise ValueError(v['video_id'])
    return labels,inventory

def check_lock():
    lock=read(EXP/'analysis/source_lock.json')
    for rel,h in lock['files'].items():
        if sha(EXP/rel)!=h:raise ValueError('Frozen source changed: '+rel)
    return lock

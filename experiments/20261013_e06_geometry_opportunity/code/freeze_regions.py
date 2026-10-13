import hashlib,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
EXP=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=EXP/'analysis/image_regions.json'
    regions=json.loads(p.read_text(encoding='utf8'))
    inputs=json.loads((EXP/'runs/image_only_v1/input_identity.json').read_text(encoding='utf8'))
    assert set(regions['videos'])=={v['video_id'] for v in inputs['videos']}
    assert not regions['events_seen'] and not regions['event_GT_seen']
    receipt=dict(frozen_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),regions_sha256=sha(p),
                 protocol_sha256=sha(EXP/'protocol.json'),image_identity_sha256=sha(EXP/'runs/image_only_v1/input_identity.json'),
                 geometry_before_current_event_review=True,qualification='public imagery has been used in prior experiments; not a blind independent review')
    with (EXP/'analysis/regions_frozen.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(receipt))
if __name__=='__main__':main()

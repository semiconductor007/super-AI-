"""Save a process-name-only final check and repair this batch's status formatting."""
import json,subprocess
from common import EXP,ROOT,now,dump

checks=[]
for args in (['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],
             ['ps','-eo','pid,ppid,comm,etimes']):
    r=subprocess.run(args,capture_output=True,text=True)
    checks.append(dict(args=args,rc=r.returncode,stdout=r.stdout,stderr=r.stderr))
record=dict(checked_at=now(),scope='Final post-transfer check; process names only; no shutdown command issued',checks=checks)
dump(EXP/'analysis/pilot_v001_collection/final_server_check.json',record)
p=ROOT/'STATUS.md';text=p.read_text(encoding='utf-8-sig')
# Only repair this batch's newly prepended bullet, preserving the prior status body.
marker='- **2026-10-16 接触分类先导已完成，GPU任务结束**：'
if text.startswith(marker):
    end=text.find('后续本地分析。')+len('后续本地分析。')
    tail=text[end:]
    if tail.startswith('\\n\\n'):tail='\n\n'+tail[4:]
    text=text[:end]+tail
    p.write_bytes(text.encode('utf-8'))
print(json.dumps(record,ensure_ascii=False))

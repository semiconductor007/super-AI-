"""Build an isolated browser workflow test; never mix synthetic labels with delivery."""
import json
import shutil
from pathlib import Path
from build_packages import ROOT

source=ROOT/'团队标注_20261003/B_标注包'
dest=Path.home()/'AppData/Local/Temp/codex-github-ssh-20261002/team-ui-fixture'
dest.mkdir(exist_ok=True)
for name in ['开始标注.html','team_workflow.js']:
    shutil.copyfile(source/name,dest/name)
data=json.loads((source/'data.js').read_text(encoding='utf-8').split(' = ',1)[1].strip().rstrip(';'))
data['package_id']+='__UI_TEST';data['clips']=data['clips'][:1]
for c in data['clips']:
    prefix='http://127.0.0.1:8767/B_%E6%A0%87%E6%B3%A8%E5%8C%85/'
    c['video']=prefix+c['video']
    for f in c['frames']:f['image']=prefix+f['image']
(dest/'data.js').write_text('window.PILOT_DATA = '+json.dumps(data,ensure_ascii=False)+';',encoding='utf-8')
(dest/'seed.js').write_text('window.TEAM_SEED = null;',encoding='utf-8')
(dest/'proposals.js').write_text('window.REVIEW_PROPOSALS = null;',encoding='utf-8')
print(dest)

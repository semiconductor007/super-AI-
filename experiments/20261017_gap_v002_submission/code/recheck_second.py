"""User requested two additional identical official runs; wait for the first."""
import json,time
from pathlib import Path
import joint_recheck
exp=joint_recheck.EXP
deadline=time.monotonic()+600
while True:
    first=json.loads((exp/'runs/joint_recheck_v001/run_status.json').read_text())
    if first['status']!='running':break
    if time.monotonic()>deadline:raise TimeoutError('First recheck has not finished')
    time.sleep(2)
assert first['status']=='ok'
joint_recheck.OUT=exp/'runs/joint_recheck_v002'
joint_recheck.main()

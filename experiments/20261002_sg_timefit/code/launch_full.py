"""Persistent supervised wrapper with log, PID and separate completion code."""
import subprocess
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261002_sg_timefit')
if (EXP/'logs/full.pid.txt').exists():raise RuntimeError('This run was already launched; inspect its status')
with (EXP/'logs/full_driver.log').open('wb') as log:
    p=subprocess.Popen(['bash',str(EXP/'code/run_full.sh')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(EXP/'logs/full.pid.txt').write_text(str(p.pid)+'\n');print('launched',p.pid)

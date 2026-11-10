"""A fixed list of independent folds using the already frozen training function."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback
import train_source_balanced as trainer


def main():
    p=argparse.ArgumentParser();p.add_argument('--tasks',required=True);p.add_argument('--worker',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume-root',type=Path);a=p.parse_args()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    base=trainer.base;wd=a.output/'workers'/a.worker;wd.mkdir(parents=True,exist_ok=False)
    tasks=[(kind,int(fid)) for kind,fid in (s.split(':') for s in a.tasks.split(','))]
    assert all(kind in ('dense','window') and 0<=fid<10 for kind,fid in tasks)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,completed_fits=0,tasks=tasks,public15_used=False,protected33_used=False,external130_used=False,trainer_sha256=base.sha(Path(trainer.__file__)),protocol_sha256=base.sha(trainer.EXP/'protocol_v001.json'))
    base.save(wd/'run_status.json',status);start=time.perf_counter()
    try:
        data={};runtime=base.runtime_modules();receipts=[]
        for kind,fid in tasks:
            if kind not in data:data[kind]=base.load_dataset(base.EXP/'runs/dataset_v002',kind)
            fold=next(f for f in data[kind][5] if f['fold_id']==fid)
            checkpoint=a.resume_root/kind/'folds'/f'{fid:02d}'/'latest_epoch.pt' if a.resume_root else None
            if checkpoint is not None and not checkpoint.is_file():raise FileNotFoundError(checkpoint)
            receipts.append(trainer.fit(data[kind],kind,fold,a.output/kind/'folds'/f'{fid:02d}',runtime,resume_from=checkpoint))
            status['completed_fits']=len(receipts);base.save(wd/'run_status.json',status)
        base.save(wd/'fit_receipts.json',receipts);status.update(completed=True,exit_code=0)
    except Exception:status.update(exit_code=1,error=traceback.format_exc());raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start)
        base.save(wd/'run_status.json',status);(wd/'exit_code.txt').write_text(str(status['exit_code'])+'\n')

if __name__=='__main__':main()

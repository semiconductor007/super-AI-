"""One fixed development training batch, timing only; no optimizer or score."""
import argparse
import importlib.util
import os
from pathlib import Path
import time
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--trainer',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    spec=importlib.util.spec_from_file_location('cost_trainer',a.trainer)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.configure_torch('cpu');runtime=m.runtime_modules();old,t,tv,norm,summary_norm=runtime
    old.event_loss_terms=m.device_event_loss_terms
    _,index,windows,supervision,folds,_=old.load_dataset(m.DATASET)
    cache=m.load_visual_cache(a.cache,index);fold=folds[0]
    bags,background,legal=old.membership(supervision,fold)
    with np.load(m.DATASET/'features.npz') as z: sequence,summary=z['sequence'],z['summary']
    ns=norm.fit_statistics(sequence[legal],'tcn');nz=summary_norm.fit_statistics(summary[legal])
    sequence=norm.transform(sequence,ns,'tcn');summary=summary_norm.transform(summary,nz)
    vs=m.fit_visual_statistics(cache,legal,fold['train_video_ids'])
    rng=np.random.default_rng(m.CONFIG['seed']);order=rng.permutation(len(bags))
    b=[bags[i] for i in order[:64]]
    bg=np.array_split(rng.permutation(background),int(np.ceil(len(bags)/64)))[0].tolist()
    results=[]
    for device,det in [('cpu',True),('cuda',False)]:
        torch.use_deterministic_algorithms(det)
        if device=='cuda':
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            torch.backends.cudnn.benchmark=False
        for arm,cls in [('T',t),('TV',tv)]:
            x=torch.from_numpy(sequence).to(device);z=torch.from_numpy(summary).to(device)
            if arm=='TV':x=m.VisualRows(x,cache,vs,device)
            torch.manual_seed(m.CONFIG['seed']);model=cls().to(device).train();times=[]
            for repeat in range(2):
                model.zero_grad(set_to_none=True);m.sync(device);start=time.perf_counter()
                loss,_=old.batch_losses(model,x,z,windows,b,bg);loss.backward();m.sync(device)
                times.append(time.perf_counter()-start)
            results.append(dict(device=device,deterministic=det,arm=arm,batch_seconds=times))
            del model,x,z
    receipt=dict(results=results,optimizer_steps=0,training_fits=0,scoring_runs=0,
        training_backward_batches=8,source=m.sha(a.trainer),torch=torch.__version__,
        cpu_affinity=len(os.sched_getaffinity(0)),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip()
        if Path('/sys/fs/cgroup/cpu.max').is_file() else None)
    m.save(a.output,receipt);print(receipt,flush=True)

if __name__=='__main__': main()

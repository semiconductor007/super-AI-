"""Conservative visible CPU quota inspection; unknown quota never enables boost."""
import json,math,os
from pathlib import Path,PurePosixPath

def inspect(root=Path('/')):
    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    result=dict(cpu_count=os.cpu_count(),affinity=affinity,quota_verified=False,effective_cpu_budget=None,limits=[],errors=[],scope='Visible cgroup ancestors and affinity; not exclusive host CPU ownership')
    def local(p):return root/str(p).lstrip('/')
    try:
        groups=[line.split(':',2) for line in local('/proc/self/cgroup').read_text().splitlines()]
        mounts=[line.split(' - ',1) for line in local('/proc/self/mountinfo').read_text().splitlines()]
        pairs=[]
        for left,right in mounts:
            fields=left.split();details=right.split();kind=details[0]
            if kind=='cgroup2':members=[x[2] for x in groups if x[0]=='0' and not x[1]]
            elif kind=='cgroup' and 'cpu' in details[2].split(','):members=[x[2] for x in groups if 'cpu' in x[1].split(',')]
            else:continue
            for member in members:pairs.append((kind,fields[3],fields[4],member))
        if len(pairs)!=1:raise ValueError('CPU hierarchy missing or ambiguous')
        kind,mount_root,mount_point,member=pairs[0]
        if any('\\' in s or '..' in PurePosixPath(s).parts for s in [mount_root,mount_point,member]):raise ValueError('Unsafe/namespace-unresolvable cgroup path')
        relative=PurePosixPath(member).relative_to(PurePosixPath(mount_root));stop=local(mount_point);current=stop/str(relative)
        while True:
            if kind=='cgroup2':
                path=current/'cpu.max';quota,period=path.read_text().split();limit=None if quota=='max' else int(quota)/int(period)
            else:
                path=current/'cpu.cfs_quota_us';quota=int(path.read_text());period=int((current/'cpu.cfs_period_us').read_text());limit=None if quota<0 else quota/period
            result['limits'].append(dict(path=str(path),cpus=limit))
            if current==stop:break
            if stop not in current.parents:raise ValueError('Cgroup outside visible mount')
            current=current.parent
        limits=[x['cpus'] for x in result['limits'] if x['cpus'] is not None]
        bounds=([len(affinity)] if affinity is not None else [])+limits
        if not bounds:raise ValueError('No verified CPU affinity or quota')
        result.update(quota_verified=True,effective_cpu_budget=max(0,math.floor(min(bounds))))
    except (OSError,ValueError,IndexError,ZeroDivisionError) as ex:result['errors'].append(repr(ex))
    result['recommended_finish_workers']=16 if result['quota_verified'] and result['effective_cpu_budget']>=16 else 8
    return result

if __name__=='__main__':print(json.dumps(inspect(),indent=2))

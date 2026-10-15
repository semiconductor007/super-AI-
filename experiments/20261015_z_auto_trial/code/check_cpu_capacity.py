"""Quota gating tests: ambiguous/missing quota must not enable 16 workers."""
import json,tempfile
from pathlib import Path
from unittest.mock import patch
import inspect_cpu_capacity as c

rows=[]
with tempfile.TemporaryDirectory(prefix='z_cpu_quota_') as d:
 root=Path(d)
 def put(name,value):
  p=root/name.lstrip('/');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
 def test(name,group,mount,files,wanted):
  put('/proc/self/cgroup',group);put('/proc/self/mountinfo',mount)
  for p,v in files.items():put(p,v)
  with patch.object(c.os,'sched_getaffinity',lambda pid:set(range(32)),create=True):out=c.inspect(root)
  assert out['recommended_finish_workers']==wanted,(name,out)
  rows.append(dict(case=name,finish_workers=out['recommended_finish_workers'],quota_verified=out['quota_verified'],budget=out['effective_cpu_budget']))
 v2='1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n'
 test('v2_unlimited_visible_root','0::/\n',v2,{'/sys/fs/cgroup/cpu.max':'max 100000'},16)
 test('v2_restrictive_parent','0::/job\n',v2,{'/sys/fs/cgroup/cpu.max':'800000 100000','/sys/fs/cgroup/job/cpu.max':'3200000 100000'},8)
 test('missing_nested_quota','0::/missing\n',v2,{},8)
 test('namespace_unresolved_parent','0::/../../other\n',v2,{},8)
 v1='1 0 0:1 / /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n'
 test('v1_verified_16','2:cpu,cpuacct:/job\n',v1,{'/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us':'1600000','/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us':'100000','/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_quota_us':'-1','/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_period_us':'100000'},16)
 test('missing_controller','3:memory:/\n','1 0 0:1 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n',{},8)
print(json.dumps(dict(status='ok',checks=rows),indent=2))

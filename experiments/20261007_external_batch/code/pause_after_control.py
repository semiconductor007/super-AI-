"""Honor user pause after a complete control run; never start the candidate."""
import argparse,json,os,signal,time
from pathlib import Path
from acquire import dump,now,sha
EXP=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--pipeline-pid',type=int,required=True);ap.add_argument('--control-pid',type=int,required=True);a=ap.parse_args()
run=EXP/'runs'/a.run
previous=json.loads((run/'run_status.json').read_text())
assert previous['stage']=='control' and previous['pid']==a.pipeline_pid
cmdline=Path('/proc')/str(a.pipeline_pid)/'cmdline'
assert b'code/pipeline.py' in cmdline.read_bytes()
status=json.loads((run/'control/run_status.json').read_text())
assert status['status']=='ok' and status['totals']['ok']==6 and status['totals']['frames']==20525
assert not (status['totals']['failed'] or status['totals']['skipped'] or status['totals']['cpu_fallback'] or status['validation']['n_errors'])
assert not (run/'candidate').exists()
stat=(Path('/proc')/str(a.control_pid)/'stat').read_text()
fields=stat[stat.rfind(')')+2:].split()
assert fields[0]=='Z' and int(fields[-1])==0,'Require successful control child exit before pausing'
stamp=now()
dump(run/'user_pause.json',dict(paused_at=stamp,requested_by='human user',reason='Quota nearly exhausted; pause at nearest complete stage and continue tomorrow',
                             previous_pipeline_status=previous,control_exit_code_observed=0,control_child_proc_stat=stat,
                             control_status_sha256=sha(run/'control/run_status.json'),candidate_started=False,
                             helper_sha256=sha(Path(__file__)),action='Kill only stopped orchestrator after successful child exit; official inference already complete'))
(run/'control.rc').write_text('0\n')
os.kill(a.pipeline_pid,signal.SIGKILL)
for _ in range(30):
    if (EXP/'logs'/(a.run+'.rc')).exists():break
    time.sleep(0.1)
dump(run/'run_status.json',dict(status='paused_by_user',started_at=previous['started_at'],paused_at=stamp,
                              complete_control_runs=1,candidate_runs=0,training_runs=0,
                              control_exit_code=0,orchestrator_exit_code=-9,official_comparison_complete=False))
print('Control completed successfully; candidate not started; orchestrator stopped at user request')

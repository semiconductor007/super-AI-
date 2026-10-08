"""Run guarded positive-label diagnostics and demonstrate old F1 is blocked."""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--mirror',type=Path,required=True)
    a=ap.parse_args();out=EXP/'runs/local_v1';out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for arm in ['official_native','trained_with_ours','official_with_ours']:
        cmd=[sys.executable,str(EXP/'code/coverage_gate.py'),'--contract',str(EXP/'partial_label_contract.json'),
             '--predictions',str(ROOT/'experiments/20261008_detector_foundation/runs/full_v2'/(arm+'_external')/'predictions.jsonl'),
             '--mirror',str(a.mirror),'--output',str(out/(arm+'_known_recall.json'))]
        result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
        (out/(arm+'.log')).write_bytes((result.stdout+result.stderr).encode('utf-8'))
        if result.returncode!=0:raise RuntimeError(arm+': '+result.stderr)
        score=json.loads((out/(arm+'_known_recall.json')).read_text(encoding='utf-8'))['aggregate']
        rows.append(dict(arm=arm,command=cmd,exit_code=result.returncode,aggregate=score))
    block=cmd[:-1]+[str(out/'forbidden_full_video_f1.json'),'--mode','event_f1']
    result=subprocess.run(block,capture_output=True,text=True,encoding='utf-8')
    (out/'blocked_full_video_f1.log').write_bytes((result.stdout+result.stderr).encode('utf-8'))
    assert result.returncode!=0 and 'IncompleteCoverage' in result.stderr
    assert not (out/'forbidden_full_video_f1.json').exists()
    report=dict(status='completed',checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),GPU_runs=0,
        inference_runs=0,training_runs=0,server_connected=False,known_label_diagnostics=rows,
        old_full_video_F1_request=dict(command=block,exit_code=result.returncode,rejected=True,no_score_file_created=True),
        ready_for_server=False,remaining_local_gate='Complete reviewed evaluation GT and interval boundaries not yet available')
    (out/'run_status.json').write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(dict(known_subset_recall={r['arm']:r['aggregate']['recall'] for r in rows},old_F1_blocked=True,ready_for_server=False)))


if __name__=='__main__':main()

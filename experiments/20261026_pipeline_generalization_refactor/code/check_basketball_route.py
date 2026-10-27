"""Check routing identity only; explicitly retain missing local dependencies."""
import argparse
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.task))
    missing=None
    try:
        importlib.import_module('participant.solution')
    except ModuleNotFoundError as exc:
        if exc.name!='scipy':
            raise
        missing='scipy'
        scipy=ModuleType('scipy')
        optimize=ModuleType('scipy.optimize')
        def unused_solver(*args,**kwargs):
            raise RuntimeError('Import-only stub must never execute a tracking assignment')
        optimize.linear_sum_assignment=unused_solver
        scipy.optimize=optimize
        sys.modules['scipy']=scipy
        sys.modules['scipy.optimize']=optimize
    original=importlib.import_module('participant.solution').Solution
    routed=importlib.import_module('participant.generalization_geometry_v001.solution').Solution
    assert routed is original
    result=dict(route_identity='passed',local_missing_dependency=missing,
        dependency_stub='import-only scipy.optimize' if missing else None,
        basketball_inference_run=False,official_joint_selftest='not run',new_algorithms=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes((json.dumps(result,indent=2)+'\n').encode('utf8'))
    print(json.dumps(result))


if __name__=='__main__':
    main()

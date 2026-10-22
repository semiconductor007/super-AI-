"""Run frozen AB then BA in a persistent server session, after explicit approval."""
import argparse
import importlib.util
from pathlib import Path
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--input',required=True,type=Path)
parser.add_argument('--trt-seed',required=True,type=Path)
options=parser.parse_args()
support=Path(__file__).with_name('server_comparison.py')
spec=importlib.util.spec_from_file_location('server_comparison',support)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
for run,reverse in [('full_v001',False),('full_v002_reverse',True)]:
    sys.argv=[str(support),'--input',str(options.input),'--trt-seed',str(options.trt_seed),'--run',run]
    if reverse:sys.argv.append('--reverse')
    module.main()

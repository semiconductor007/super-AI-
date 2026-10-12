"""Fixed post-hoc visual checks; source videos verified by historical hashes."""
import argparse
import importlib.util
from pathlib import Path
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--data-root',type=Path,required=True)
args = ap.parse_args()
root = args.data_root
source = root/'experiments/20261011_e03_official_trial/code/inspect_errors.py'
spec = importlib.util.spec_from_file_location('renderer',source)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
# Both recovered hits and their blocking events; two extreme-distance
# suppressed nonmatches. Selected for explaining failure modes, not a metric.
renderer.CASES = [('v000057',6),('v000057',10),('v000117',102),
                  ('v000117',111),('v000085',79),('v000106',133)]
sys.argv = [str(source),'--data-root',str(root),
    '--video-zip',str(root/'官方乒乓球数据_20261011/02_官方原版公开验证集_15段.zip'),
    '--output',str(Path(__file__).resolve().parents[1]/'analysis/visual_review')]
renderer.main()

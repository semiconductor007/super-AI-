"""Check uncertainty behavior and new entry syntax without importing GPU code."""
import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
folder = ROOT/'participant/pingpang/participant/table_guard_v1'
spec = importlib.util.spec_from_file_location('guard', folder/'guard.py')
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
b = [0., 0., 10., 10.]
def d(boxes): return dict(observations=[dict(box=x, score=.9) for x in boxes])
checks = []
def check(name, predicate):
    assert predicate, name
    checks.append(name)
check('original_uncertain_preserved', g.guard_bounds(None, d([b,b]))[0] is None)
check('consistent_observations_preserved', g.guard_bounds(b, d([b,b,b]))[0] == b)
check('majority_two_with_disagreeing_third_disabled', g.guard_bounds(b,d([b,[15.,0.,25.,10.],b]))[0] is None)
check('single_observation_disabled', g.guard_bounds(b,d([b]))[0] is None)
check('nonfinite_observation_disabled', g.guard_bounds(b,d([b,[0.,0.,float('nan'),10.]]))[0] is None)
check('reversed_observation_disabled', g.guard_bounds(b,d([b,[10.,0.,0.,10.]]))[0] is None)
check('unknown_whole_table_not_claimed', g.guard_bounds(b,d([b,b]))[1]['proves_whole_table'] is False)
class Original:
    def locate(self, frames): return b, d([b,b])
check('wrapper_keeps_original_diagnostic', g.GuardedLocator(Original()).locate([])[1]['observations'] == d([b,b])['observations'])
for p in folder.glob('*.py'):
    ast.parse(p.read_text())
    checks.append('syntax_'+p.name)
path = EXP/'analysis/guard_checks.json'
with path.open('x', encoding='utf-8') as f:
    json.dump(dict(status='passed', count=len(checks), cases=checks,
        GPU_runtime_verified=False, candidate_F1=None), f, indent=2)
print(json.dumps(dict(status='passed', count=len(checks))))

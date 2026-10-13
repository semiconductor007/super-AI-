"""Verify source identities and constructor/preprocess logic without importing it."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

exp=Path(__file__).resolve().parents[1];refs=exp/'analysis/upstream_reference'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=json.loads((exp/'analysis/source_reference_receipt.json').read_text())
for item in receipt:assert sha(refs/Path(item['path']).name)==item['sha256']
module=ast.parse((refs/'table_segmenter.py').read_text())
cls=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='TableSegmenter')
init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
conditions=[n for n in init.body if isinstance(n,ast.If) and 'loss' in ast.unparse(n.test)]
stub=SimpleNamespace(losses=SimpleNamespace(**{k:lambda **kw:None for k in ('DiceLoss','SoftBCEWithLogitsLoss','JaccardLoss','LovaszLoss','SoftBCEWithLogitsLoss')}))
stub.losses.BINARY_MODE='binary'
ns={'loss':'DICE','self':SimpleNamespace(),'smp':stub};error=None
try:exec(compile(ast.fix_missing_locations(ast.Module(body=conditions,type_ignores=[])),'<isolated upstream loss branches>','exec'),ns)
except ValueError as e:error=str(e)
assert error=='Loss not recognized'
utils=ast.parse((refs/'utils.py').read_text())
prep=next(n for n in utils.body if isinstance(n,ast.FunctionDef) and n.name=='preprocess')
scaling=[ast.unparse(n) for n in ast.walk(prep) if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div)]
result=dict(upstream_identity=json.loads((exp/'analysis/upstream_identity.json').read_text()),
    source_receipts=receipt,constructor_DICE_loss_path_raises=True,isolated_error=error,
    preprocess_contains_division=scaling,inference_adapter_does_not_execute_training_constructor=True,
    weight_load_compatibility='requires actual strict load probe',competition_licence_status='unresolved',
    server_access=False,training_runs=0)
(exp/'analysis/source_contract.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(DICE_constructor_error=error,preprocess_divisions=scaling)))

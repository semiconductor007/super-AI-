"""Collect completed-fold identities and retain the scheduling interruption."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    receipts=[]
    for kind,run in (('dense','lofo_parallel_v001'),('window','lofo_v001')):
        for fold in range(10):
            path=EXP/f'runs/{run}/{kind}/folds/{fold:02d}'
            r=read(path/'fit_result.json')
            assert r['fold_id']==fold and r['epochs']==80
            for name,key in (('model.pt','model_sha256'),('normalization.json','normalization_sha256'),('held_out.npz','held_out_sha256')):
                assert sha(path/name)==r[key]
            receipts.append(dict(r,path=path.relative_to(ROOT).as_posix()))
    partial=EXP/'runs/lofo_v001/dense/folds/01/epochs.jsonl'
    rows=[json.loads(line) for line in partial.read_text(encoding='utf-8').splitlines() if line.strip()]
    result=dict(completed_fits=20,completed_epochs=1600,
        completed_optimizer_steps=sum(r['optimizer_steps'] for r in receipts),
        completed_fit_seconds_sum=sum(r['fit_seconds'] for r in receipts),
        complete_fits=receipts,partial_fits=[dict(kind='dense',fold_id=1,completed_epochs=rows[-1]['epoch'],
            completed_optimizer_steps=rows[-1]['optimizer_steps'],used=False,
            reason='Sequential process transferred to independent parallel-fold execution',
            path=partial.parent.relative_to(ROOT).as_posix())],
        prepared_plan_sha256={kind:sha(EXP/f'analysis/{kind}_training_plan_v001.json') for kind in ('dense','window')},
        protocol_sha256=sha(EXP/'protocol_v001.json'),dataset_manifest_sha256=sha(EXP/'runs/dataset_v002/manifest.json'),
        public15_used=False,protected33_used=False,official_files_modified=False,
        created_utc=datetime.now(timezone.utc).isoformat())
    (EXP/'analysis/training_receipt_v001.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('completed_fits','completed_epochs','completed_optimizer_steps','completed_fit_seconds_sum','partial_fits')},ensure_ascii=False))


if __name__=='__main__': main()

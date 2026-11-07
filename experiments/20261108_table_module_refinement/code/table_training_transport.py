"""Existing SSH transport, with a narrow addition to retrieve the eleven model files."""
import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT/'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
PREVIOUS_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'


def main():
    import hashlib
    if hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() != PREVIOUS_SHA:
        raise ValueError('Existing transport changed')
    spec = importlib.util.spec_from_file_location('table_existing_transport', PREVIOUS)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT = EXP, ROOT
    previous.FIXED = dict(
        server_base='/mnt/storage/experiments/20261108_table_module_refinement/server_batches/training_v001',
        verify_command=['python', '-B', 'code/server_table_training.py', '--bundle-root', '.',
                        '--output', '../deploy_plan_only'],
        execute_command=['python', '-u', '-B', 'bundle/code/server_table_training.py', '--bundle-root', 'bundle',
                         '--output', 'runs/table_training_v001', '--execute'],
        status_paths=['runs/table_training_v001/training/batch_receipt.json',
                      'runs/table_training_v001/wrapper_receipt.json'], timeout_seconds=2400)
    old_helper = previous.helper
    def helper():
        transport = old_helper()
        original_collect = transport.collect
        def collect(client, name, cfg):
            original_collect(client, name, cfg)
            parent = EXP/'runs'/('server_'+name+'_v001')
            dest = sorted(p for p in parent.glob('collection_*') if p.is_dir())[-1]
            receipt = json.loads(next(dest.glob('collection_*.json')).read_text())
            prefix = 'runs/table_training_v001/training/'
            allowed = {prefix+f'folds/{i:02d}/model_final.pth' for i in range(10)}
            allowed.add(prefix+'full121/model_final.pth')
            rows = [r for r in receipt['excluded'] if r['path'] in allowed]
            with client.open_sftp() as sftp:
                sftp.get_channel().settimeout(120)
                for row in rows:
                    transport.safe(row['path'])
                    path = dest/'extracted'/row['path']
                    if path.exists():
                        raise ValueError('Model destination already exists')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sftp.get(cfg['server_base']+'/'+row['path'], str(path))
                    if path.stat().st_size != row['bytes'] or transport.sha(path) != row['sha256']:
                        raise ValueError('Downloaded model hash differs')
            result = dict(models_retrieved=len(rows), expected_complete_models=11,
                          models=rows, collection=str(dest))
            transport.save(dest/'model_collection.json', result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        transport.collect = collect
        return transport
    previous.helper = helper
    return previous.main()


if __name__ == '__main__':
    main()

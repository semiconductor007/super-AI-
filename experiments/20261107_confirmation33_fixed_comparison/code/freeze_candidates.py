"""Freeze the user-approved seven existing candidates before reading33 payloads."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    evidence=EXP/'analysis'
    old=read(evidence/'old_final_identity_v001.json')
    extra=read(evidence/'extra_candidates_identity_v001.json')
    current=read(evidence/'official_current_identity_v001.json')
    policy=read(EXP/'data/use_policy_v001.json')
    assert sha(ROOT/policy['scope_source'])==policy['scope_source_sha256']
    choices={x['arm']:x for x in extra['candidates']}
    bundle=ROOT/current['source_bundle']
    definitions=[
        ('OFFICIAL','participant.solution:Solution',bundle/'version/participant',bundle/'PAYLOAD_MANIFEST.json'),
        ('STATIC_FINAL',old['recommended']['entrypoint'],ROOT/old['recommended']['runtime_root'],ROOT/old['recommended']['manifest']),
        ('DENSE_UNION','participant.dense_context_v001.union_solution:Solution',bundle/'version/participant',bundle/'PAYLOAD_MANIFEST.json')]
    for name,key in [('WINDOW','WINDOW'),('EARLY_UNION','EARLY_UNION'),('STREAM3D_TABLE_FAST','TABLE_FAST'),('MASKED_GAP','MASKED_GAP')]:
        x=choices[key]; packet=extra['packets'][x['packet_key']]
        definitions.append((name,x['entrypoint'],ROOT/x['runnable_snapshot'],ROOT/packet['manifest_path']))
    arms=[]
    for name,entry,runtime,manifest_path in definitions:
        m=read(manifest_path)
        if name=='STATIC_FINAL':
            files=m['files']
        else:
            prefix='version/participant/'
            files=[dict(path=r['path'][len(prefix):],bytes=r['bytes'],sha256=r['sha256'])
                   for r in m['files']+m.get('external_assets',[]) if r['path'].startswith(prefix)]
        assert len({r['path'] for r in files})==len(files)
        env=dict(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                 PINGPANG_BACKEND='tensorrt',CUDA_VISIBLE_DEVICES='0')
        prelude=None
        if name=='STREAM3D_TABLE_FAST':
            env['STREAM3D_WORKERS']='16'
            prelude='import torch,cv2; torch.set_num_threads(2); torch.set_num_interop_threads(1); cv2.setNumThreads(1)'
        arms.append(dict(name=name,entrypoint=entry,source_runtime=runtime.relative_to(ROOT).as_posix(),
                         source_manifest=manifest_path.relative_to(ROOT).as_posix(),source_manifest_sha256=sha(manifest_path),
                         files=files,environment_set=env,prelude=prelude,
                         clear_environment_exact=['SOLUTION','DECODER','PYTHONPATH','CUDA_VISIBLE_DEVICES','STREAM3D_WORKERS'],
                         clear_environment_prefixes=['PINGPANG_'],
                         confirmation_history='Historical training/selection overlap and opened confirmation; capability reference only' if name=='STATIC_FINAL' else 'New small heads trained on development121; not a pristine blind dataset historically'))
    assert [a['name'] for a in arms]==policy['frozen_candidate_names']
    result=dict(schema='confirmation33_candidates.v1',frozen_at_utc=datetime.now(timezone.utc).isoformat(),arms=arms,
                scope_source=policy['scope_source'],scope_source_sha256=policy['scope_source_sha256'],
                identity_evidence_sha256={p.name:sha(p) for p in (evidence/'old_final_identity_v001.json',
                    evidence/'extra_candidates_identity_v001.json',evidence/'official_current_identity_v001.json')},
                protocol=dict(decoder='cpu',model_backend='tensorrt',visible_gpus='0',runs_per_arm=1,
                              preserve_original_native_media=True,force_25FPS=False,
                              accuracy_primary='Frozen native-time evaluator with existing source-completeness/unknown rules, strict time F1',
                              diagnostic='Existing40ms tolerance; no threshold selection',
                              coordinates='No exact XY claim unless original independent truth supports it',
                              timing='Measure prepare/infer/total and resources; CPU decode diagnostic speed is not official GPU speed score',
                              failure='Preserve evidence; no automatic alternative candidate or algorithm repair',
                              no_training_or_parameter_tuning=True),
                original_official_archive_sha256='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052',
                engine=dict(server_path='/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache/8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
                            relative_cache_path='8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
                            sha256='ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a'),
                confirmation33_media_labels_results_read_at_freeze=False,
                old_identity_caveat='A historical confirmation aggregate appeared in a source README during provenance audit; candidate identity had already been chosen and it was not used for selection; no33 result files were opened.')
    out=EXP/'candidates_v001.json'
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps(dict(arms=[a['name'] for a in arms],frozen_at_utc=result['frozen_at_utc'],sha256=sha(out))))


if __name__=='__main__': main()

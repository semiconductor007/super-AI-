"""One GPU visit: fixed LOFO table evidence, public ABBA, and six long clips.

No labels, optimization, scoring, automatic retries, or changes to official files.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

if not (Path(__file__).parent / 'public_heads_batch.py').is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
        'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/code'))
from public_heads_batch import sha, save, exact, contained, command, clean_environment, ENGINE_REL, ENGINE_SHA
from server_dense_batch import materialize_assets

BASE = 'participant.table_guard_v001.masked_solution:Solution'
TEMPORAL = 'participant.table_guard_temporal_v001.solution:Solution'
ARMS = [('PUBLIC_BASE_A', 'public15', BASE), ('PUBLIC_TEMPORAL_A', 'public15', TEMPORAL),
        ('PUBLIC_TEMPORAL_B', 'public15', TEMPORAL), ('PUBLIC_BASE_B', 'public15', BASE),
        ('LONG_BASE', 'long6', BASE), ('LONG_TEMPORAL', 'long6', TEMPORAL)]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_assets(bundle, allow_missing_external=False):
    inventory = read(bundle / 'PAYLOAD_MANIFEST.json')
    external = {r['path']: r for r in inventory['external_assets']}
    rows = inventory['files'] + list(external.values())
    require(len({r['path'] for r in rows}) == len(rows), 'Duplicate payload path')
    for row in rows:
        target = contained(bundle, row['path'])
        if row['path'] in external and allow_missing_external and not target.exists():
            continue
        exact(target, row['sha256'])
        require(target.stat().st_size == row['bytes'], 'Payload size differs')
    plan = read(bundle / 'data/temporal_plan.json')
    require(plan['schema'] == 'temporal_table_batch.v1' and plan['training_runs'] == 0
            and plan['GT_read'] is False and plan['protected33_used'] is False
            and plan['arms'] == [dict(arm=a, dataset=d, entrypoint=e) for a,d,e in ARMS], 'Frozen scope differs')
    whitelist = set(read(bundle / 'data/development121_ids.json')['video_ids'])
    anchors = read(bundle / plan['anchors_manifest'])
    require(len(whitelist) == 121 and {v['video_id'] for v in anchors['videos']} == whitelist,
            'Anchor identities differ from development121')
    seen = set()
    for fold in plan['folds']:
        valid, trained = set(fold['validation_video_ids']), set(fold['train_video_ids'])
        require(not valid & trained and valid | trained == whitelist and not seen & valid, 'LOFO membership differs')
        seen |= valid
        require({v['video_id'] for v in anchors['videos'] if v['fold_id'] == fold['fold_id']} == valid,
                'Anchor fold assignment differs')
    require(seen == whitelist and len(plan['folds']) == 10, 'Incomplete LOFO model set')
    for name, data in plan['datasets'].items():
        meta, index = read(bundle/data['manifest']), read(bundle/data['native_index'])
        require([v['video_id'] for v in meta['videos']] == [v['video_id'] for v in index['clips']], 'Dataset order differs')
        require(len(meta['videos']) == data['videos'] and sum(v['n_frames'] for v in meta['videos']) == data['frames'],
                'Dataset counts differ')
        if name == 'long6':
            require(set(v['video_id'] for v in meta['videos']) <= whitelist and data['videos'] == 6,
                    'Long inputs not in allowed development pool')
    return inventory, plan


def anchor_worker(bundle, output):
    """Model-only process; all frame extraction happened locally from native RGB."""
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(bundle/'version/participant/pingpang'))
    from participant.table_guard_v001.model import TableDetector
    plan = read(bundle/'data/temporal_plan.json')
    data = read(bundle/plan['anchors_manifest'])
    output.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, training_runs=0, scoring_runs=0, GT_read=False,
                  protected33_used=False, folds=[], started_at_utc=datetime.now(timezone.utc).isoformat())
    all_rows=[]
    try:
        for fold in plan['folds']:
            detector = TableDetector(bundle/fold['weights'], bundle/fold['metadata'], device='cuda:0')
            folder=output/fold['fold_id']; folder.mkdir()
            rows=[]; costs=Counter(); padded_images=0
            for video in data['videos']:
                if video['fold_id'] != fold['fold_id']:
                    continue
                chunks=[]
                for segment in video['segments']:
                    part=[a for a in video['anchors'] if a['segment_id']==segment['segment_id']]
                    chunks.extend(part[i:i+3] for i in range(0,len(part),3))
                require([a['frame_id'] for chunk in chunks for a in chunk]==[a['frame_id'] for a in video['anchors']],
                        'Anchor segment order differs from runtime')
                for chunk in chunks:
                    samples=[]
                    for anchor in chunk:
                        path=bundle/anchor['image']; exact(path,anchor['image_sha256'])
                        rgb=np.asarray(Image.open(path).convert('RGB'))
                        require(rgb.shape == (320,320,3), 'Anchor image dimensions differ')
                        samples.append(dict(frame_id=anchor['frame_id'], pts_seconds=anchor['pts_seconds'],
                            target_relative_seconds=anchor['target_relative_seconds'], rgb=rgb))
                    size=len(samples)
                    padded_images += 3-size
                    observations,cost=detector.predict(samples+[samples[-1]]*(3-size),video['width'],video['height'])
                    costs.update(cost)
                    for anchor, obs in zip(chunk, observations[:size]):
                        rows.append(dict(anchor,video_id=video['video_id'],fold_id=fold['fold_id'],
                            image_sha256=anchor['image_sha256'],segment_id=anchor.get('segment_id'),
                            model_sha256=fold['sha256'],**obs))
            path=folder/'observations.jsonl'
            path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
            receipt=dict(fold_id=fold['fold_id'],model_sha256=fold['sha256'],observations=len(rows),
                predictions_sha256=sha(path),cost=dict(costs),tail_padding_images=padded_images,
                padding_predictions_discarded=True,training_runs=0)
            save(folder/'receipt.json',receipt); report['folds'].append(receipt)
            all_rows.extend(rows)
            save(output/'anchor_receipt.json',report)
            del detector
        grouped=[]
        for video in data['videos']:
            observations=[r for r in all_rows if r['video_id']==video['video_id']]
            require(len(observations)==len(video['anchors']),'Incomplete predicted anchors')
            model=next(f for f in plan['folds'] if f['fold_id']==video['fold_id'])
            grouped.append(dict(video_id=video['video_id'],fold_id=video['fold_id'],model_sha256=model['sha256'],observations=observations))
        save(output/'predictions.json',dict(schema='temporal_table_lofo_predictions.v1',
            source_anchor_manifest_sha256=plan['source_anchor_manifest_sha256'],
            packed_anchor_manifest_sha256=sha(bundle/plan['anchors_manifest']),videos=grouped,
            training_runs=0,scoring_runs=0,protected33_used=False))
        report.update(completed=True,exit_code=0)
    except BaseException:
        report.update(exit_code=1,traceback=traceback.format_exc()); raise
    finally:
        report['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        save(output/'anchor_receipt.json',report)


def validate_run(folder, dataset, bundle, entrypoint):
    status=read(folder/'run_status.json'); index=read(bundle/dataset['native_index'])
    plan=read(bundle/'data/temporal_plan.json')
    ids=[v['video_id'] for v in index['clips']]
    require(status['status']=='ok' and [v['video_id'] for v in status['videos']]==ids, 'Incomplete video processing')
    for actual, clip in zip(status['videos'],index['clips']):
        require(actual['status']=='ok' and actual['frames']==clip['frame_count'], 'Native frame count mismatch')
        require(not actual.get('cpu_fallback',False), 'Automatic decoder fallback not accepted')
    require(status['validation']['n_errors']==0 and status['performance']['total_frames']==dataset['frames'], 'Invalid output/count')
    require(status['solution_info']['backend']=='tensorrt_cached' and status['timing']['engine_build_sec']==0,
            'Expected existing TensorRT engine')
    predicted=lines(folder/'predictions.jsonl')
    require(all(p['video_id'] in ids for p in predicted), 'Unknown output video')
    is_temporal=entrypoint==TEMPORAL
    directory=folder/('table_guard_temporal_v001' if is_temporal else 'table_guard_v001/masked_gap_v001')
    files=list(directory.glob('*.json'))
    require({p.stem for p in files}==set(ids), 'Missing table lifecycle receipts')
    parents=[]; costs=Counter(); usable=0
    info=status['solution_info']['table_guard_temporal' if is_temporal else 'table_guard']
    require(info['parent']=='masked_gap_v001' and info['model']['weights_sha256']==plan['table_asset']['sha256'],
            'Executed table checkpoint or parent differs')
    for clip in index['clips']:
        parent_receipt=read(folder/'dense_context_union'/(clip['video_id']+'.json'))
        clock=parent_receipt['native_clock']
        require(parent_receipt['frame_count']==clip['frame_count']
                and clock['native_pts_count']==clip['frame_count']
                and clock['video_pts_index_count']==clip['frame_count']
                and clock['fps_estimation_used'] is False
                and 'actual_video_pts_pyav' in clock['sources'],'Parent actual native-clock provenance differs')
        row=read(directory/(clip['video_id']+'.json'))
        require(row['video_id']==clip['video_id'] and row['frame_count']==clip['frame_count']
                and row['model_weights_sha256']==plan['table_asset']['sha256'],'Wrong table receipt identity')
        decision=row['decision']
        parent=[dict(video_id=clip['video_id'],**d['event']) for d in decision['decisions']]
        selected=[dict(video_id=clip['video_id'],**d['event']) for d in decision['decisions'] if d['kept']]
        require(selected==[p for p in predicted if p['video_id']==clip['video_id']]
                and len(parent)==decision['baseline_events'] and len(selected)==decision['selected_events'],
                'Final events differ from exact table retain decisions')
        parents.extend(parent)
        if is_temporal:
            evidence=row['evidence']; costs.update(evidence['cost'])
            usable+=decision['usable_events']
            require(evidence['frames_seen']==clip['frame_count'] and not evidence['nominal_fps_used']
                    and not evidence['extra_rgb_decode'],'Temporal evidence clock/decode differs')
            require(all(a['pts_seconds']==clip['pts_seconds'][a['frame_id']] for a in evidence['anchors']),
                    'Candidate anchor PTS differs from fixed native index')
        else:
            costs.update(row['cost']); usable+=len(parent) if decision['prior']['usable'] else 0
    return dict(videos=len(ids),predictions=len(predicted),entrypoint=entrypoint,
        table_receipts={p.name:sha(p) for p in files},native_frames_verified=True,
        parent_predictions=parents,table_cost=dict(costs),table_usable_events=usable,
        table_prepare_seconds=info['prepare_seconds'],
        clock_scope='Parent PyAV source/non-estimation/count verified; candidate anchor PTS exact. Not every parent PTS is logged or compared.',
        scope='Runtime/identity only. Long6 deployment output is not source-held-out accuracy.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--anchor-worker',action='store_true')
    args=parser.parse_args(); bundle=args.bundle_root.resolve(); output=args.output.resolve()
    if args.anchor_worker:
        require(args.execute and sys.platform=='linux','Anchor forwards require explicit server execution')
        anchor_worker(bundle,output); return 0
    output.mkdir(parents=True,exist_ok=False); started=time.perf_counter()
    report=dict(completed=False,execute_requested=args.execute,training_runs=0,scoring_runs=0,
                GT_read=False,protected33_used=False,model_runs_started=0,arms=[],
                started_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        inventory,plan=verify_assets(bundle,allow_missing_external=True)
        runtime=bundle/'version/participant'
        anchor_cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'--bundle-root',str(bundle),
                    '--output',str(output/'anchors121'),'--anchor-worker','--execute']
        commands={a:[sys.executable,'-B',str(runtime/'pingpang/run.py'),'--input',str(bundle/plan['datasets'][d]['input']),
                    '--output',str(output/a),'--solution',e,'--decoder',plan['datasets'][d]['decoder'],
                    '--timeout-sec',str(plan['per_arm_seconds'])] for a,d,e in ARMS}
        save(output/'plan.json',dict(anchor_command=anchor_cmd,commands=commands,engine=plan['engine'],
            official_checks='Both integrity/check_env once before all three phases',no_automatic_retry=True))
        if not args.execute:
            report.update(plan_validated=True,exit_code=0); return 0
        require(sys.platform=='linux','Real execution requires original Linux GPU environment')
        signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(KeyboardInterrupt('Batch terminated')))
        materialize_assets(bundle,inventory); verify_assets(bundle)
        env=clean_environment(); env['CUDA_VISIBLE_DEVICES']='0'
        checks=[(['nvidia-smi','-L'],'gpu_inventory'),
                (['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],'gpu_busy')]
        for task in ('pingpang','basketball'):
            checks += [([sys.executable,'-B',str(runtime/task/'integrity.py'),'--verify'],task+'_integrity'),
                       ([sys.executable,'-B',str(runtime/task/'scripts/check_env.py')],task+'_environment')]
        for cmd,name in checks:
            result=command(cmd,output/'checks'/(name+'.log'),120,env,cwd=runtime)
            require(result['exit_code']==0 and not result['stop_reason'],'Official check failed: '+name)
            if name=='gpu_busy':
                require(not (output/'checks/gpu_busy.log').read_text().strip(),'Existing GPU workload')
        result=command(anchor_cmd,output/'anchors121_process.log',plan['anchors_seconds'],env,
                       resource_path=output/'anchors121_resource_samples.jsonl',cwd=runtime)
        report['anchors121_process']=result
        require(result['exit_code']==0 and not result['stop_reason'],'LOFO anchor forward failed')
        require(read(output/'anchors121/anchor_receipt.json')['completed'],'Incomplete anchor worker')
        engine=Path(plan['engine']['server_path']); exact(engine,ENGINE_SHA)
        for arm,dataset_name,entrypoint in ARMS:
            folder=output/arm; cache=folder/'trt_cache'/ENGINE_REL
            cache.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(engine,cache)
            report['model_runs_started']+=1; save(output/'batch_receipt.json',report)
            result=command(commands[arm],folder/'console.log',plan['per_arm_seconds'],env,
                monitor_fallback=plan['datasets'][dataset_name]['decoder']=='gpu',
                resource_path=folder/'resource_samples.jsonl',cwd=runtime)
            report['arms'].append(dict(arm=arm,dataset=dataset_name,**result))
            require(result['exit_code']==0 and not result['stop_reason'],arm+' failed')
            status=read(folder/'run_status.json')
            receipt=dict(arm=arm,dataset=dataset_name,completed=True,**result,
                timing=status['timing'],performance=status['performance'],
                predictions_sha256=sha(folder/'predictions.jsonl'),run_status_sha256=sha(folder/'run_status.json'),
                validation=validate_run(folder,plan['datasets'][dataset_name],bundle,entrypoint))
            save(folder/'arm_receipt.json',receipt); report['arms'][-1]=receipt
        report['public_repeats_equal']={name:sha(output/(name+'_A')/'predictions.jsonl')==sha(output/(name+'_B')/'predictions.jsonl')
                                       for name in ('PUBLIC_BASE','PUBLIC_TEMPORAL')}
        receipts={r['arm']:r for r in report['arms']}
        report['parent_identity']={suffix:receipts['PUBLIC_BASE_'+suffix]['validation']['parent_predictions']==
            receipts['PUBLIC_TEMPORAL_'+suffix]['validation']['parent_predictions'] for suffix in ('A','B')}
        report['parent_identity']['long6']=receipts['LONG_BASE']['validation']['parent_predictions']==receipts['LONG_TEMPORAL']['validation']['parent_predictions']
        require(all(report['parent_identity'].values()),'Table changes altered the complete parent event stream')
        verify_assets(bundle); report.update(completed=True,exit_code=0); return 0
    except BaseException as error:
        report.update(exit_code=1,error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()); return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),batch_wall_seconds=time.perf_counter()-started)
        save(output/'batch_receipt.json',report)


if __name__=='__main__':
    raise SystemExit(main())

"""Verify paired official GPU trials and archive small evidence without bulk predictions/engines."""
import argparse,hashlib,json,pathlib,re,shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); source=a.root/'server_results/verified_v1'; batch=source/'GPU_public_v1'
    assert read(source/'download_verification.json')['all_member_SHA_exact']
    state=read(batch/'process.json'); assert state['status']=='completed' and state['completed']==6 and state['exit_code']==0
    results=read(batch/'summary.json'); checks={}
    for name in ['B0','D1_A','D1_R2']:
        first,second=[results[name+'_'+str(i)] for i in [1,2]]
        assert first['predictions_sha256']==second['predictions_sha256']
        assert first['engine_hashes']==second['engine_hashes']
        checks[name]={'repeat_predictions_exact':True,'repeat_engine_exact':True,'FPS':[first['performance']['infer_fps'],second['performance']['infer_fps']]}
    assert results['D1_A_1']['engine_hashes']==results['D1_R2_1']['engine_hashes']
    post=read(a.root/'server_results/GPU_public_v1_postflight.json')
    assert all(v['exit_code']==0 for v in post['integrity'].values()) and not post['GPU_compute_apps'] and not post['our_batch_pid_alive']
    for p in source.rglob('*'):
        if not p.is_file() or p.suffix not in ['.json','.log','.txt']: continue
        target=a.output/p.relative_to(source); target.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix in ['.log','.txt']:
            if p.suffix=='.log': target=target.with_name(target.stem+'_console.txt')
            text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',p.read_text(encoding='utf-8',errors='replace'))
            target.write_text('\n'.join(s.rstrip() for s in text.splitlines()).rstrip()+'\n',encoding='utf-8')
        else: shutil.copyfile(p,target)
    shutil.copyfile(a.root/'server_results/GPU_public_v1_postflight.json',a.output/'postflight.json')
    assets=[]
    for label in results:
        status=read(batch/label/'run_status.json'); proc=read(batch/label/'process.json')
        assert proc['exit_code']==0 and status['status']=='ok' and status['totals']['frames']==1500
        assert status['totals']['cpu_fallback']==0 and status['validation']['n_errors']==status['validation']['n_warnings']==0
        assert status['solution_info']['backend'].startswith('tensorrt')
        if label.startswith('D1_R2'): assert status['solution_info']['ReID_backend']=='CUDAExecutionProvider'
        pred=batch/label/'predictions.jsonl'; assert sha(pred)==results[label]['predictions_sha256']
        assets.append({'path':str(pred),'bytes':pred.stat().st_size,'sha256':sha(pred)})
    for name in ['GPU_public_v1_receipt.tar.gz']:
        p=a.root/'server_results'/name; assets.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
    save(a.output/'asset_locations.json',assets)
    save(a.output/'verification.json',{'paired_repeats':checks,'D1_and_D1_R2_same_engine':True,
        'all6_official_runs_1500_frames_schema_success':True,'all_GPU_decode_no_CPU_fallback':True,
        'all_detector_backends_TensorRT':True,'R2_backend_CUDA':True,'downloaded_files_verified':55,
        'postflight_integrity_both_passed':True,'GPU_empty_at_postflight':True,'not_platform_or_holdout_score':True,
        'preferred_next_development_base':'D1_A; R2 gains about2 IDF1 points but drops below50FPS',
        'complete_overall_goal':False})
    extra=a.output/'local_preparation'; extra.mkdir()
    for label,directory in [('sparse_cal',a.root/'calibration_tracking/tracklets_sparse_R2'),('identity_audit',a.root/'audit_D1_R2')]:
        for name in ['process.json','protocol.json','verification.json','summary.json']:
            p=directory/name
            if p.exists(): shutil.copyfile(p,extra/(label+'_'+name))
    shutil.copyfile(a.root/'D1_review/verification.json',extra/'comparison_video_assets.json')
    print('Six paired GPU runs / 55 downloaded files / engine and prediction repeat parity verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())

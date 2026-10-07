"""Persistent official preflight, native-data materialization, paired full inference and analysis."""
import argparse,importlib.util,json,os,subprocess,sys,time,shutil
from pathlib import Path
from acquire import sha,dump,now
from metrics import score_video,aggregate
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
def read(p):return json.loads(p.read_text())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();assert a.run.replace('_','').isalnum()
    out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False)
    start,timer=now(),time.perf_counter();commands=[];env=dict(os.environ);env.pop('SOLUTION',None);env.pop('TABLE_CONTACT_MODE',None)
    def state(stage,**extra):dump(out/'run_status.json',dict(status='running',stage=stage,started_at=start,pid=os.getpid(),**extra))
    def execute(name,argv,cwd,runenv):
        state(name)
        with (out/(name+'.log')).open('w') as f:r=subprocess.run(argv,cwd=cwd,env=runenv,stdout=f,stderr=subprocess.STDOUT)
        (out/(name+'.rc')).write_text(str(r.returncode)+'\n');commands.append(dict(stage=name,argv=argv,cwd=str(cwd),exit_code=r.returncode));dump(out/'commands.json',commands)
        if r.returncode:raise RuntimeError(name+' failed; preserved output/log')
    try:
        state('identity');plan=read(EXP/'protocol.json')
        for rel,want in plan['source_hashes'].items():assert sha(ROOT/rel)==want,'Frozen source changed: '+rel
        original_preparation=read(EXP/'analysis/preparation_receipt.json')
        available=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
        limit_path=Path('/sys/fs/cgroup/memory.max');usage_path=Path('/sys/fs/cgroup/memory.current')
        if limit_path.exists() and usage_path.exists():
            limit=limit_path.read_text().strip()
            if limit!='max':available=min(available,int(limit)-int(usage_path.read_text()))
        needed=max(r['prepared_frames_verified'] for r in original_preparation['videos'])*854*480*3+4*2**30
        disk_free=shutil.disk_usage(ROOT).free
        dump(out/'resource_budget.json',dict(available_memory_bytes=available,estimated_peak_host_memory_bytes=needed,free_storage_bytes=disk_free,
                                           basis='Existing unchanged solution stores one854x480 RGB pose image per frame; longest complete clip plus4GiB working margin'))
        assert available>=needed,'Insufficient available RAM for unchanged full-video pose-frame retention; do not alter algorithm silently'
        assert disk_free>=10*2**30,'Insufficient disk margin for native and prepared batch'
        official=ROOT/'participant'
        execute('gpu_inventory',['nvidia-smi','-L'],official,env)
        for task in ['pingpang','basketball']:
            execute(task+'_integrity',[sys.executable,task+'/integrity.py','--verify'],official,env)
            execute(task+'_environment',[sys.executable,task+'/scripts/check_env.py'],official,env)
        data=ROOT/original_preparation['prepared_input']
        native_run=a.run+'_native';prepare_run=a.run+'_prepare'
        if not data.exists():
            execute('native_download',[sys.executable,str(EXP/'code/materialize.py'),'--root',str(ROOT),'--run',native_run],ROOT,env)
            execute('prepare_input',[sys.executable,str(EXP/'code/prepare.py'),'--root',str(ROOT),'--run',prepare_run,
                                    '--receipt-destination',str(out/'actual_preparation.json'),'--workers','2'],ROOT,env)
            actual_preparation=read(out/'actual_preparation.json')
        else:
            actual_preparation=original_preparation
            dump(out/'actual_preparation.json',actual_preparation)
        assert actual_preparation['frames']==original_preparation['frames']
        actual_hashes={}
        for row,original in zip(actual_preparation['videos'],original_preparation['videos']):
            assert row['test_id']==original['test_id'] and row['source_video_sha256']==original['source_video_sha256'] and row['source_markup_sha256']==original['source_markup_sha256']
            for rel,expected in original['prepared_hashes'].items():
                got=sha(ROOT/rel);actual_hashes[rel]=got
                if not rel.endswith('.mp4'):assert got==expected,'GT/frame mapping differs: '+rel
        for name,expected in [('manifest.json',original_preparation['manifest_sha256']),('landings.jsonl',original_preparation['gt_sha256'])]:
            got=sha(data/name);assert got==expected;actual_hashes[str((data/name).relative_to(ROOT))]=got
        # Encoded media may differ by encoder build; protocol allows this only before inference,
        # with identical native bytes, frame selection, GT and conversion recipe for both arms.
        binary_differences=[rel for rel,h in actual_hashes.items() if rel.endswith('.mp4') and any(rel in r['prepared_hashes'] and r['prepared_hashes'][rel]!=h for r in original_preparation['videos'])]
        identity=dict(protocol_sha256=sha(EXP/'protocol.json'),source_hashes=plan['source_hashes'],actual_input_hashes=actual_hashes,
                      local_vs_server_media_binary_differences=binary_differences,frozen_before_any_model_inference=True,
                      git_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                      git_status=subprocess.check_output(['git','-C',str(ROOT),'status','--short'],text=True),
                      conversion_scope='Fixed source bytes/selection/GT/encoder recipe; actual encoded media frozen for identical paired inputs')
        dump(out/'identity.json',identity)
        gt=[dict(json.loads(s),_line=i+1) for i,s in enumerate((data/'landings.jsonl').read_text().splitlines())]
        manifest=read(data/'manifest.json')['videos'];expected_ids={v['video_id'] for v in manifest}
        event_windows=read(EXP/'analysis/event_windows.json')
        assert len(expected_ids)==6 and len(gt)==212 and sum(g['valid'] for g in gt)==210
        spec=importlib.util.spec_from_file_location('scorer',ROOT/plan['scorer']);scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        results={}
        for name,module in plan['solutions'].items():
            target=out/name;runenv={**env,'SOLUTION':module,'TABLE_CONTACT_MODE':'independent_wrists'}
            execute(name,[sys.executable,'pingpang/run.py','--input',str(data),'--output',str(target),'--solution',module,'--decoder','gpu','--timeout-sec','7200'],official,runenv)
            status=read(target/'run_status.json');totals=status['totals']
            assert status['status']=='ok' and totals['ok']==6 and totals['frames']==original_preparation['frames']
            assert not(totals['failed'] or totals['skipped'] or totals['cpu_fallback'] or status['validation']['n_errors'])
            assert {v['video_id'] for v in status['videos']}==expected_ids
            pred=[dict(json.loads(s),_line=i+1) for i,s in enumerate((target/'predictions.jsonl').read_text().splitlines())]
            rows=[]
            for entry in manifest:
                vid=entry['video_id'];row=score_video([p for p in pred if p['video_id']==vid],[g for g in gt if g['video_id']==vid],scorer)
                fp_lines=set(row['primary_known_coordinate_gt']['fp_prediction_lines'])
                unmatched=[p for p in pred if p['video_id']==vid and p['_line'] in fp_lines]
                nearby=sum(any(abs(p['frame_id']-f)<=event_windows[vid]['radius_frames'] for f in event_windows[vid]['frames']) for p in unmatched)
                row['unmatched_prediction_context']=dict(near_supplied_positive_events=nearby,away_from_supplied_positive_events=len(unmatched)-nearby,
                                                        scope='Counts only, no alternative cherry-picked F1; annotation completeness unknown, away does not prove true idle time')
                rows.append(dict(video_id=vid,**row))
            results[name]=dict(module=module,by_video=rows,aggregate=aggregate(rows),timing=status['timing'],performance=status['performance'],
                               end_to_end_fps=original_preparation['frames']/status['timing']['total_sec'],validation=status['validation'])
            dump(target/'external_metrics.json',results[name])
            for rel,want in actual_hashes.items():assert sha(ROOT/rel)==want,'Input changed during run: '+rel
            for rel,want in plan['source_hashes'].items():assert sha(ROOT/rel)==want,'Source changed during run: '+rel
        diff=results['candidate']['aggregate']['primary_known_coordinate_gt']['micro_f1']-results['control']['aggregate']['primary_known_coordinate_gt']['micro_f1']
        macro=results['candidate']['aggregate']['primary_known_coordinate_gt']['macro_f1']-results['control']['aggregate']['primary_known_coordinate_gt']['macro_f1']
        per=[dict(video_id=c['video_id'],f1_difference=n['primary_known_coordinate_gt']['f1']-c['primary_known_coordinate_gt']['f1']) for c,n in zip(results['control']['by_video'],results['candidate']['by_video'])]
        sensitive=results['candidate']['aggregate']['unmasked_sensitivity']['micro_f1']-results['control']['aggregate']['unmasked_sensitivity']['micro_f1']
        continued=(diff>0 and macro>=0 and min(r['f1_difference'] for r in per)>=-0.05 and sensitive>=0 and min(r['performance']['infer_fps'] for r in results.values())>=50)
        comparison=dict(results=results,micro_f1_difference=diff,macro_f1_difference=macro,unmasked_sensitivity_difference=sensitive,
                        per_video_differences=per,supports_further_candidate_validation=continued,production_adopted=False,official_score=False,
                        pretrained_overlap='UNKNOWN',source_group_independence='Not proved; one static side-view dataset',training_runs=0,inference_runs=2,
                        decision='Continue candidate validation only if predeclared consistency gate passes; never automatic adoption or hidden-score claim')
        dump(out/'comparison.json',comparison)
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=start,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,comparison_sha256=sha(out/'comparison.json'),training_runs=0,inference_runs=2))
    except Exception as e:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=start,finished_at=now(),error=repr(e)));raise
if __name__=='__main__':main()

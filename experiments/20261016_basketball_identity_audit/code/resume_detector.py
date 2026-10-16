"""Resume interrupted D1 into a new fit directory; keep original checkpoint/history untouched."""
import argparse,copy,csv,datetime,hashlib,importlib.metadata,json,os,pathlib,shutil,sys

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        os.environ['YOLO_CONFIG_DIR']=str(a.output/'ultralytics_settings')
        import torch,numpy as np
        from ultralytics import YOLO
        assert torch.__version__=='2.1.2+cu118' and np.__version__=='1.26.4' and torch.cuda.is_available()
        assert importlib.metadata.version('ultralytics')=='8.4.131'
        original=read(a.previous/'protocol.json'); source=a.previous/'fit/weights/last.pt'
        state=torch.load(str(source),map_location='cpu')
        completed=state['epoch']+1; assert 0<completed<20 and state['optimizer'] is not None
        assert state.get('scaler') is not None and state.get('ema') is not None
        fit=a.output/'fit'; weights=fit/'weights'; weights.mkdir(parents=True)
        preserved=[source,a.previous/'fit/weights/best.pt',a.previous/'fit/results.csv']
        old_hashes={str(p):sha(p) for p in preserved}
        for p in preserved: shutil.copyfile(p,weights/p.name if p.suffix=='.pt' else fit/p.name)
        with (fit/'results.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
        assert len(rows)==completed and [int(r['epoch']) for r in rows]==list(range(1,completed+1))
        protocol=copy.deepcopy(original)
        protocol.update(fit_runs=2,logical_experiments=1,execution_kind='resume original D1 with optimizer/scaler/EMA',
            resumed_completed_epochs=completed,total_target_epochs=20,original_protocol_sha256=sha(a.previous/'protocol.json'),
            preserved_inputs=old_hashes,random_state_note='Library resume restores training state; RNG sequence is not asserted bit-identical to an uninterrupted run')
        protocol['config']['project']=str(a.output); protocol['config']['exist_ok']=True
        save(a.output/'protocol.json',protocol)
        model=YOLO(str(weights/'last.pt')); expected=original['config']
        def check_resume(trainer):
            assert trainer.start_epoch==completed and trainer.epochs==20
            for name in ['seed','imgsz','batch','classes','single_cls','optimizer','lr0','lrf','mosaic','rect','data']:
                assert getattr(trainer.args,name)==expected[name],(name,getattr(trainer.args,name),expected[name])
            assert pathlib.Path(trainer.save_dir).resolve()==fit.resolve()
            save(a.output/'resume_effective.json',{'start_epoch_zero_based':trainer.start_epoch,'target_epochs':trainer.epochs,
                'optimizer_scaler_EMA_restored_by_library':True,'args':vars(trainer.args)})
        model.add_callback('on_train_start',check_resume)
        model.train(resume=str(weights/'last.pt'),save_dir=str(fit),device=0,workers=0)
        with (fit/'results.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
        assert [int(r['epoch']) for r in rows]==list(range(1,21))
        assert all(sha(pathlib.Path(p))==h for p,h in old_hashes.items())
        best=weights/'best.pt'; assert best.is_file() and len(model.names)==80
        save(a.output/'checkpoint.json',{'path':str(best),'sha256':sha(best),'actual_epochs_record':str(fit/'results.csv'),
            'selection':original['checkpoint'],'completed_epochs':20,'not_yet_ONNX_or_MOT_validated':True,
            'logical_training_experiments':1,'execution_attempts':2})
        proc['exit_code']=0
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['previous','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())

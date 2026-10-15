"""Quantify single-class transfer losses before a detector pilot; preserve original descriptor."""
import argparse,copy,datetime,hashlib,json,os,pathlib,sys
import torch,yaml

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        assert torch.__version__=='2.1.2+cpu'
        assert sha(a.initial)=='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
        os.environ['YOLO_CONFIG_DIR']=str(a.output/'ultralytics_settings')
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
        torch.set_num_threads(4); torch.manual_seed(20261016)
        original=YOLO(str(a.initial),task='detect').model.float().eval().cpu()
        one=DetectionModel(copy.deepcopy(original.yaml),ch=3,nc=1,verbose=False)
        one.load(original,verbose=False)
        old=original.state_dict(); new=one.state_dict()
        changed=[{'name':k,'old_shape':list(old[k].shape) if k in old else None,'new_shape':list(v.shape),'elements':v.numel()}
            for k,v in new.items() if k not in old or old[k].shape!=v.shape]
        same=[k for k,v in new.items() if k in old and old[k].shape==v.shape]
        assert all(torch.equal(new[k],old[k]) for k in same)
        original_descriptor=a.data/'data.yaml'; descriptor=yaml.safe_load(original_descriptor.read_text(encoding='utf-8'))
        names=descriptor['names']
        assert descriptor.get('nc',len(names))==1
        assert names==['player'] or names=={0:'player'}
        eighty=copy.deepcopy(descriptor); eighty['nc']=80; eighty['names']=[original.names[i] for i in range(80)]
        assert eighty['names'][0]=='person'
        target=a.data/'data_coco80.yaml'
        value=yaml.safe_dump(eighty,allow_unicode=True,sort_keys=False)
        if target.exists(): assert target.read_text(encoding='utf-8')==value, 'Do not overwrite a different descriptor'
        else: target.write_text(value,encoding='utf-8')
        assert all(eighty[k]==descriptor[k] for k in ['path','train','val'])
        report={'initial_sha256':sha(a.initial),'original_state_arrays':len(old),'single_class_state_arrays':len(new),
            'shape_compatible_arrays_loaded':len(same),'incompatible_arrays':changed,
            'uninitialized_elements_from_single_class_adaptation':sum(x['elements'] for x in changed),
            'new_model_total_state_elements':sum(v.numel() for v in new.values()),
            'nc80_descriptor':str(target),'nc80_descriptor_sha256':sha(target),
            'original_descriptor_sha256':sha(original_descriptor),'original_data_frames_sha256':sha(a.data/'frames.jsonl'),
            'same_images_and_labels':True,'preserve_class0_semantics':'person0 receives original basketball player supervision',
            'scope':'architecture/weight transfer diagnostic only, no training, no GPU, no dev/holdout'}
        save(a.output/'summary.json',report); proc['exit_code']=0
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['initial','data','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())

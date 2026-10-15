"""Synthetic CPU kernel setting selection, not MOT accuracy or full inference FPS."""
import argparse,json,pathlib,time
import numpy as np,onnxruntime as ort

def main(a):
    rng=np.random.default_rng(20261016); X=rng.normal(size=(8,3,256,128)).astype(np.float32); records=[]; reference=None
    for threads in [1,2,4]:
        opt=ort.SessionOptions(); opt.intra_op_num_threads=threads; opt.inter_op_num_threads=1
        sess=ort.InferenceSession(str(a.model),sess_options=opt,providers=['CPUExecutionProvider'])
        sess.run(None,{'images':X}); times=[]
        for _ in range(3):
            t=time.perf_counter(); value=sess.run(None,{'images':X})[0]; times.append(time.perf_counter()-t)
        if reference is None: reference=value
        assert np.allclose(value,reference,atol=1e-4,rtol=1e-4)
        records.append({'threads':threads,'batch':8,'median_sec':float(np.median(times)),'times':times,
            'max_abs_vs_threads1':float(np.abs(value-reference).max())})
    report={'synthetic_batch_only_NOT_full_inference_speed':True,'other_CPU_work_may_run':True,
        'runs':records,'selected_threads':min(records,key=lambda r:r['median_sec'])['threads'],'no_dev_metric_used':True}
    a.output.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--model',type=pathlib.Path,required=True); ap.add_argument('--output',type=pathlib.Path,required=True); main(ap.parse_args())

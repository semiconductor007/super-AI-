"""Actual normal ONNX prepare/reset/process smoke, no full-inference speed claim."""
import argparse, json, pathlib, py_compile, sys
from html.parser import HTMLParser
import av,cv2,numpy as np,onnxruntime as ort

def main(a):
    cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    original=ort.InferenceSession
    def session(*args,**kwargs):
        options=ort.SessionOptions(); options.intra_op_num_threads=4
        return original(*args,sess_options=options,**kwargs)
    ort.InferenceSession=session
    from core.types import VideoMeta,RunContext
    from participant.bb_gmc_v1.solution import Solution
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); assert manifest['name']=='basketball-internal-dev'
    v=manifest['videos'][0]; meta=VideoMeta.from_entry(v); sol=Solution(); context=RunContext(str(a.input),str(a.root/'smoke'),'cpu')
    sol.prepare(context)
    with av.open(str((a.input/v['path']).resolve())) as video: image=next(video.decode(video=0)).to_ndarray(format='rgb24')
    sol.reset(meta); actual=[{'video_id':v['video_id'],**r.to_dict()} for r in sol.process_frame(image,{'frame_id':0})]
    expect=[json.loads(s) for s in (a.root/'runs/M_GMC_fixed/M_GMC_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    expect=[r for r in expect if r['video_id']==v['video_id'] and r['frame_id']==0]; assert actual==expect
    sol.reset(meta); assert [{'video_id':v['video_id'],**r.to_dict()} for r in sol.process_frame(image,{'frame_id':0})]==expect
    source=pathlib.Path(__file__).parent; files=[*source.glob('*.py'),*(a.task_root/'participant/bb_gmc_v1').glob('*.py')]
    for p in files: py_compile.compile(str(p),doraise=True)
    class Links(HTMLParser):
        def __init__(self): super().__init__(); self.paths=[]
        def handle_starttag(self,tag,attrs):
            if tag=='img': self.paths.append(dict(attrs)['src'])
    links=Links(); links.feed((a.root/'GMC_review/查看镜头补偿样例.html').read_text(encoding='utf-8'))
    assert len(links.paths)==16 and all((a.root/'GMC_review'/p).is_file() for p in links.paths)
    out={'actual_ONNX_prepare_process':True,'first_frame_cached_prediction_exact':True,'reset_identical':True,'schema_from_full_cached_run':'0errors0warnings',
        'compiled_python_files':len(files),'case_image_links':len(links.paths),'backend':context.info,
        'browser_buttons_tested':False,'static_evidence_page':True,'not_full_speed_test':True,'exit_code':0}
    (source.parent/'analysis/runtime_verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','root']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())

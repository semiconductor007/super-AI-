"""Exercise the actual frozen official detector with supplied heat outputs.

Validates capture compatibility and preprocessing identity, not model quality.
"""
import argparse
import importlib.util
import json
import tempfile
from pathlib import Path
import numpy as np
from capture_heatmaps import capture_video

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--official-detector',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    spec=importlib.util.spec_from_file_location('frozen_ball',a.official_detector)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    heat=np.zeros((7,3,288,512),np.float32)
    heat[1,1,60,90]=.91
    heat[2,1,100,130]=.81;heat[2,1,100,160]=.92
    heat[3,1,90:105,130:133]=.89
    heat[4,1,100,130]=.7 # Strict threshold: this does not emit.
    heat[5,1,100,130]=.71
    heat[6,1,80:83,170:173]=.95
    inputs_a=[];inputs_b=[]
    def infer(history):
        def f(inp):
            history.append(inp.copy());return heat[len(history)-1][None].copy()
        return f
    baseline=m.BallDetector(infer(inputs_a),'unused.onnx')
    captured=m.BallDetector(infer(inputs_b),'unused.onnx')
    frames=[np.full((1080,1920,3),v,np.uint8) for v in (0,40,80,120,160,200,240)]
    baseline.reset();expected=[baseline.detect(f,1920,1080) for f in frames]
    video=dict(video_id='actual_official_decoder_fixture',angle='fixture',n_frames=len(frames),width=1920,height=1080)
    with tempfile.TemporaryDirectory(prefix='official-capture-check-') as temp:
        root=Path(temp)
        summary=capture_video(video,root,root,captured,[],1,
                              lambda *args:((i,f) for i,f in enumerate(frames)),lambda v:v)
        records=[json.loads(s) for s in (root/video['video_id']/'diagnostics.jsonl').read_text(encoding='utf-8').splitlines()]
        assert [r['official_detection'] for r in records]==expected
        assert len(inputs_a)==len(inputs_b)==len(frames)
        for u,v in zip(inputs_a,inputs_b):np.testing.assert_array_equal(u,v)
        assert expected[0] is None and expected[4] is None and expected[5]['conf']<.75
        assert records[0]['center_frame_is_padding']
        for i,row in enumerate(records):
            raw=np.load(root/video['video_id']/f'heatmaps/input_{i:06d}.npy',allow_pickle=False)
            np.testing.assert_array_equal(raw,heat[i,1])
            assert row['heat_target_frame_id']==max(0,i-1)
    result=dict(status='ok',official_class_imported_from=str(a.official_detector.resolve()),
                supplied_heat_cases=len(frames),preprocessing_arrays_equal=True,raw_float32_equal=True,
                captured_and_unwrapped_outputs_equal=True,summary=summary,model_forwards=0,
                gpu_checks=0,scope='actual official decode with synthetic heat tensors; no trained model inference')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()

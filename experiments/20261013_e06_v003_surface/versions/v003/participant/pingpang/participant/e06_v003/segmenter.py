"""Participant-local ORT loader with fixed input range and weight identity."""
import hashlib
from pathlib import Path
import cv2
import numpy as np

ONNX_SHA='88133719f685952f5a577a95b9d955b39d4fdbdc7cee184ce89329c8304ed940'


class Segmenter:
    def __init__(self,path,providers=None):
        import onnxruntime as ort
        path=Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ONNX_SHA:raise ValueError('Require pinned segmentation ONNX')
        options=ort.SessionOptions();options.intra_op_num_threads=4
        if providers is None:
            providers=['CUDAExecutionProvider','CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=providers)
        self.providers=self.session.get_providers()
        if self.session.get_inputs()[0].shape!=[1,3,320,640]:raise ValueError('Unexpected model shape')
    def probability(self,rgb):
        x=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)[None].astype(np.float32)
        result=self.session.run(None,{'rgb_0_255':x})[0][0,0]
        if not np.isfinite(result).all():raise ValueError('Invalid surface output')
        return result

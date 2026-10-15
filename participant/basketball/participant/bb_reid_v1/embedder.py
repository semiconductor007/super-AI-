"""ONNX OSNet, RGB128x256/ImageNet normalization, batched unit embeddings."""
import cv2,numpy as np,onnxruntime as ort

class Embedder:
    def __init__(self,path,threads=4):
        options=ort.SessionOptions()
        if threads is not None: options.intra_op_num_threads=threads
        # CPU: verified bit-identical 6750-frame R1 output against ordinary execution.
        # Prevent pathological subnormal arithmetic; GPU deployment still needs its own check.
        options.add_session_config_entry('session.set_denormal_as_zero','1')
        providers=['CUDAExecutionProvider','CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=providers)
        self.mean=np.asarray([.485,.456,.406],np.float32).reshape(1,3,1,1)
        self.std=np.asarray([.229,.224,.225],np.float32).reshape(1,3,1,1)
    def extract(self,rgb,detections):
        h,w=rgb.shape[:2]; images=[]; indices=[]; result=np.zeros((len(detections),512),np.float32)
        for i,det in enumerate(detections):
            x1,y1=np.floor(det[:2]).astype(int); x2,y2=np.ceil(det[2:4]).astype(int)
            x1=max(0,x1); y1=max(0,y1); x2=min(w,x2); y2=min(h,y2)
            if x2<=x1 or y2<=y1: continue
            patch=cv2.resize(rgb[y1:y2,x1:x2],(128,256),interpolation=cv2.INTER_LINEAR)
            images.append(patch.astype(np.float32).transpose(2,0,1)/255.); indices.append(i)
        if images:
            value=self.session.run(None,{'images':(np.asarray(images)-self.mean)/self.std})[0]
            value/=np.maximum(np.linalg.norm(value,axis=1,keepdims=True),1e-12); result[indices]=value
        return result

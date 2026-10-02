"""Table locator with confidence/agreement fallback and fixed padding."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large


class TableLocator:
    def __init__(self, device='cuda:0'):
        root=Path(__file__).resolve().parents[1]
        self.provenance=json.loads((root/'model_provenance.json').read_text())
        path=Path(self.provenance['checkpoint'])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=self.provenance['sha256']:
            raise ValueError('Table checkpoint hash mismatch')
        self.device=torch.device(device)
        self.model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,
                                              num_classes=91).to(self.device)
        self.model.load_state_dict(torch.load(path,map_location='cpu'))
        self.model.eval()

    @torch.inference_mode()
    def locate(self, frames):
        images=[]
        for frame in frames:
            image=cv2.resize(frame,(320,320))
            images.append(torch.from_numpy(image.copy()).permute(2,0,1).float().to(self.device)/255)
        outputs=self.model(images)
        observations=[]
        for frame,out in zip(frames,outputs):
            mask=(out['labels']==67)&(out['scores']>=0.5)
            boxes,scores=out['boxes'][mask],out['scores'][mask]
            if len(boxes):
                index=scores.argmax();h,w=frame.shape[:2]
                box=boxes[index].cpu().numpy()*[w/320,h/320,w/320,h/320]
                observations.append(dict(box=box.tolist(),score=float(scores[index])))
        best=[]
        for observation in observations:
            cluster=[p for p in observations if self.iou(p['box'],observation['box'])>=0.5]
            if len(cluster)>len(best):
                best=cluster
        if len(best)<2:
            return None,dict(reason='fewer than two agreeing confident observations',
                             observations=observations)
        box=np.median([p['box'] for p in best],axis=0)
        h,w=frames[0].shape[:2]
        pad=20*h/1080
        bounds=(box+[-pad,-pad,pad,pad]).clip([0,0,0,0],[w,h,w,h])
        return bounds.tolist(),dict(reason='confident agreeing table detections',
                                     raw_box=box.tolist(),padding_pixels=pad,
                                     observations=observations)

    @staticmethod
    def iou(a,b):
        x=max(0,min(a[2],b[2])-max(a[0],b[0]))
        y=max(0,min(a[3],b[3])-max(a[1],b[1]))
        inter=x*y
        union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
        return inter/max(union,1e-8)

"""Fixed COCO wrist/forearm evidence veto, with uncertain-pose fallback."""
import time
import numpy as np
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn


class WristFilter:
    def __init__(self,checkpoint,device,config):
        self.device=torch.device(device);self.config=config
        self.model=keypointrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=480,max_size=854).to(self.device).eval()
        self.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        with torch.inference_mode():
            self.model([torch.zeros(3,480,854,device=self.device)])

    @torch.inference_mode()
    def infer(self,frames):
        result={};items=sorted(frames.items());batch=self.config['batch_size']
        for start in range(0,len(items),batch):
            group=items[start:start+batch]
            tensors=[torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).to(self.device).float().div_(255) for _,image in group]
            outputs=self.model(tensors)
            for (fid,image),row in zip(group,outputs):
                keep=row['scores']>=self.config['person_confidence']
                result[fid]=dict(width=image.shape[1],height=image.shape[0],
                                scores=row['scores'][keep].cpu().tolist(),
                                boxes=row['boxes'][keep].cpu().tolist(),
                                keypoints=row['keypoints'][keep].cpu().tolist(),
                                keypoint_scores=row['keypoints_scores'][keep].cpu().tolist())
        return result

    def filter_with_poses(self,candidates,poses,original_size):
        ow,oh=original_size;kept=[];evidence=[];rejected=0;reliable=0
        for candidate in candidates:
            fid=candidate['frame_id'];row=poses.get(fid);ratios=[]
            if row is not None:
                ball=np.array([candidate['x']*row['width']/ow,candidate['y']*row['height']/oh])
                for points,scores in zip(row['keypoints'],row['keypoint_scores']):
                    p=np.asarray(points);s=np.asarray(scores);reference=np.median(s[s>0]) if np.any(s>0) else float('inf')
                    for elbow,wrist in ((7,9),(8,10)):
                        if min(s[elbow],s[wrist])<self.config['joint_score_relative_to_median']*reference:continue
                        length=float(np.linalg.norm(p[wrist,:2]-p[elbow,:2]))
                        if length<self.config['minimum_forearm_pixels_at_480']:continue
                        ratio=float(np.linalg.norm(ball-p[wrist,:2])/length);ratios.append(ratio)
            nearest=min(ratios) if ratios else None
            reject=nearest is not None and nearest<self.config['wrist_distance_over_forearm']
            if ratios:reliable+=1
            if reject:rejected+=1
            else:kept.append(candidate)
            evidence.append(dict(frame_id=fid,nearest_wrist_distance_over_forearm=nearest,rejected=reject))
        return kept,dict(candidates=len(candidates),reliable_pose_candidates=reliable,rejected_near_wrist=rejected,
                         uncertain_pose_fallbacks=len(candidates)-reliable,evidence=evidence)

    def filter(self,candidates,frame_provider,original_size):
        started=time.perf_counter()
        frames=frame_provider({c['frame_id'] for c in candidates})
        poses=self.infer(frames)
        kept,diagnostic=self.filter_with_poses(candidates,poses,original_size)
        diagnostic['pose_seconds']=time.perf_counter()-started
        diagnostic['pose_frames']=len(frames)
        diagnostic['poses']=poses
        return kept,diagnostic

"""Table-only finetuning; model selection uses grouped internal holdout only."""
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.ops import box_iou

EXP = Path(__file__).resolve().parents[1]
DATA = Path('/mnt/storage/datasets/pp_train_data')
SPLIT = Path('/mnt/storage/experiments/blurball_training_20260929/train_run/split.json')
CFG = dict(seed=20261002, epochs=12, batch_size=8, lr=0.0003,
           optimizer='AdamW', weight_decay=0.0001, frames_per_video=4,
           image_size=320, table_label=67, confidence=0.5,
           selection='maximum mean best-table IoU on grouped internal holdout',
           validation_groups=['03','08','11','15','23'],
           public_gt_used_for_training=False, public_gt_used_for_selection=False,
           pretrained='torchvision COCO SSDLite320 MobileNetV3 large',
           frozen_batchnorm_statistics=True)


class Tables(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.cvtColor(cv2.imread(str(EXP / row['image'])), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(image.copy()).permute(2,0,1).float()/255
        return x, dict(boxes=torch.tensor(row['boxes'],dtype=torch.float32),
                       labels=torch.full((len(row['boxes']),),67,dtype=torch.int64))


def collate(batch):
    return tuple(zip(*batch))


def build_data():
    split = json.loads(SPLIT.read_text())
    train_ids = set(split['train_video_ids'])
    validation_ids = set(split['validation_video_ids'])
    assert not train_ids & validation_ids
    skipped=[]
    rows = {'train':[], 'validation':[]}
    cache = EXP/'cache/images'
    cache.mkdir(parents=True,exist_ok=True)
    for path in sorted((DATA/'annotations').rglob('*.json')):
        ann = json.loads(path.read_text())
        assert ann['video_id'] in train_ids | validation_ids
        valid = []
        for frame in ann['frames']:
            boxes = [b for a in frame['annotations'] if a['label']=='table'
                     for b in a['bbox_xyxy'] if b[2]>b[0] and b[3]>b[1]]
            if boxes:
                valid.append((int(frame['frame_id']),boxes))
        if not valid:
            skipped.append(dict(video_id=ann['video_id'],reason='No table annotations; excluded, not treated as background'))
            continue
        chosen = [valid[i] for i in sorted(set(np.linspace(0,len(valid)-1,4).round().astype(int)))]
        cap = cv2.VideoCapture(str(DATA/ann['video_path']))
        subset = 'train' if ann['video_id'] in train_ids else 'validation'
        wanted = {fid for fid,_ in chosen}
        decoded = {}
        for index in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:
                raise RuntimeError(f'Cannot sequentially decode {ann["video_id"]} frame {index}')
            if index in wanted:
                decoded[index]=image
        for fid,boxes in chosen:
            image=decoded[fid]
            h,w = image.shape[:2]
            scaled = (np.asarray(boxes,dtype=float)*[320/w,320/h,320/w,320/h]).clip(0,320)
            dst=cache/f'{ann["video_id"]}_{fid:05d}.jpg'
            cv2.imwrite(str(dst),cv2.resize(image,(320,320)))
            rows[subset].append(dict(video_id=ann['video_id'],frame_id=fid,
                                    image=str(dst.relative_to(EXP)),boxes=scaled.tolist()))
        cap.release()
    (EXP/'training_samples.json').write_text(json.dumps(rows,indent=2))
    (EXP/'data_exclusions.json').write_text(json.dumps(skipped,indent=2))
    return rows


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    ious=[]; confident=[]
    for images,targets in loader:
        out=model([x.to(device) for x in images])
        for pred,target in zip(out,targets):
            mask=pred['labels']==67
            boxes,scores=pred['boxes'][mask],pred['scores'][mask]
            if len(boxes):
                index=scores.argmax()
                iou=float(box_iou(boxes[index:index+1].cpu(),target['boxes']).max())
                score=float(scores[index])
            else:
                iou=score=0.
            ious.append(iou); confident.append(score>=0.5 and iou>=0.5)
    return dict(mean_iou=float(np.mean(ious)),recall_iou50_conf50=float(np.mean(confident)),
                n_images=len(ious))


def main():
    torch.set_num_threads(4); cv2.setNumThreads(1)
    random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable')
    torch.hub.set_dir(str(EXP/'cache/torch_hub'))
    (EXP/'weights').mkdir(exist_ok=True)
    (EXP/'training_config.json').write_text(json.dumps(CFG,indent=2))
    start=time.time()
    rows=build_data()
    print('DATA', {k:len(v) for k,v in rows.items()},flush=True)
    tr=DataLoader(Tables(rows['train']),batch_size=8,shuffle=True,collate_fn=collate)
    va=DataLoader(Tables(rows['validation']),batch_size=8,shuffle=False,collate_fn=collate)
    model=ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
                                     trainable_backbone_layers=6).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    baseline=evaluate(model,va,device)
    history=[dict(epoch=0,**baseline)]
    best=baseline['mean_iou']
    selected=0
    torch.save(model.state_dict(),EXP/'weights/table_best.pth')
    print('BASELINE',baseline,flush=True)
    for epoch in range(1,CFG['epochs']+1):
        model.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
        losses=[]
        for images,targets in tr:
            losses_dict=model([x.to(device) for x in images],
                              [{k:v.to(device) for k,v in t.items()} for t in targets])
            loss=sum(losses_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at epoch {epoch}')
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10)
            opt.step();losses.append(float(loss.detach()))
        metrics=evaluate(model,va,device)
        row=dict(epoch=epoch,loss=float(np.mean(losses)),**metrics)
        history.append(row)
        if metrics['mean_iou']>best:
            best=metrics['mean_iou'];selected=epoch
            torch.save(model.state_dict(),EXP/'weights/table_best.pth')
        print(json.dumps(row),flush=True)
        (EXP/'training_history.json').write_text(json.dumps(history,indent=2))
    checkpoint=EXP/'weights/table_best.pth'
    cfg=dict(CFG,selected_epoch=selected,best_mean_iou=best,
             checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
             elapsed_seconds=time.time()-start,
             train_images=len(rows['train']),validation_images=len(rows['validation']),
             train_videos=len({r['video_id'] for r in rows['train']}),
             validation_videos=len({r['video_id'] for r in rows['validation']}))
    (EXP/'model_provenance.json').write_text(json.dumps(cfg,indent=2))
    print('FINISHED',json.dumps(cfg),flush=True)


if __name__=='__main__':
    main()

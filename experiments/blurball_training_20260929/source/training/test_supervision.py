"""CPU-only checks for coordinate labels, missing masks, split and masked loss."""
import tempfile
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from .prepare import read_ball_centers
from .train import (MaskedGaussianMSE, TripletDataset, grouped_split, restore_best_exports,
                    publish_audit, atomic_torch_save, sha256)


class SupervisionTests(unittest.TestCase):
    def test_metadata_to_actual_coordinates_and_unknown_masks(self):
        annotation = {'frame_width':1920, 'frame_height':1080, 'frames':[
            {'frame_id':0, 'annotations':[{'label':'ball','bbox_xyxy':[[950,530,970,550]]}]},
            {'frame_id':1, 'annotations':[]},
            {'frame_id':2, 'annotations':[{'label':'ball','bbox_xyxy':[[2000,530,2010,540]]}]},
            {'frame_id':3, 'annotations':[{'label':'ball','bbox_xyxy':[[1,1,3,3],[4,4,6,6]]}]},
        ]}
        centers,known,counts=read_ball_centers(annotation,1280,720,5)
        np.testing.assert_array_equal(known,[True,False,False,False,False])
        np.testing.assert_allclose(centers[0],[640,360])
        self.assertEqual(counts['labelled'],1)

    def test_duplicate_label_frame_rejected(self):
        annotation={'frame_width':1280,'frame_height':720,
                    'frames':[{'frame_id':0},{'frame_id':0}]}
        with self.assertRaises(ValueError):
            read_ball_centers(annotation,1280,720,2)

    def test_missing_frame_gradient_is_zero(self):
        logits=torch.zeros((1,3,288,512),requires_grad=True)
        centers=torch.tensor([[[256.,144.],[256.,144.],[256.,144.]]])
        known=torch.tensor([[True,False,False]])
        loss,count=MaskedGaussianMSE(2.5)(logits,centers,known)
        loss.backward()
        self.assertEqual(count,1)
        self.assertGreater(float(logits.grad[0,0].abs().sum()),0.)
        self.assertEqual(float(logits.grad[0,1:].abs().sum()),0.)

    def test_padding_is_masked_and_rgb_cache_is_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'clips'/'00__00_001'
            directory.mkdir(parents=True)
            rgb=np.zeros((2,288,512,3),dtype=np.uint8)
            rgb[:,:,:,0]=255
            np.save(directory/'rgb.npy',rgb)
            np.savez(directory/'labels.npz',centers_model=np.array([[256,144],[257,145]],dtype=np.float32),
                     centers_orig=np.array([[640,360],[642.5,362.5]],dtype=np.float32),
                     known=np.array([True,True]),inverse_affine=np.array([[2.5,0,0],[0,2.5,0]]))
            record={'relative_cache':'clips/00__00_001','num_frames':2}
            dataset=TripletDataset(tmp,[record])
            batch=dataset[0]
            np.testing.assert_array_equal(batch['known'].numpy(),[True,True,False])
            np.testing.assert_array_equal(batch['frame_ids'].numpy(),[0,1,1])
            np.testing.assert_allclose(batch['input'][:3,144,256].numpy(),
                                       [(1-.485)/.229,(0-.456)/.224,(0-.406)/.225],atol=1e-6)

    def test_resume_rebuilds_best_and_final_audit_without_new_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            (run/'weights').mkdir()
            def val(hit,loss):
                return {'hit_rate_10px_at1080p':hit,'hit_rate_50px_at1080p':hit,'loss':loss}
            def export(name,epoch,v):
                atomic_torch_save(run/'weights'/name,{'model_state_dict':{'weight':torch.tensor([float(epoch)])},
                    'epoch':epoch,'validation_loss':v['loss'],
                    'validation_hit_rate_10':v['hit_rate_10px_at1080p'],
                    'validation_hit_rate_50':v['hit_rate_50px_at1080p']})
            baseline=val(.9,.1)
            trained=val(.8,.2)
            newer=val(.95,.05)
            export('pretrained_evaluated.pth',0,baseline)
            export('epoch_001.pth',1,trained)
            export('epoch_002.pth',2,newer)
            # Simulate best aliases updated by epoch 2 but only epoch 1 committed.
            export('best_trained.pth',2,newer)
            export('best_overall.pth',2,newer)
            state={'epoch':1,'best_trained':{'epoch':1,'validation':trained},
                   'best_overall':{'epoch':0,'validation':baseline}}
            restore_best_exports(run,state)
            self.assertEqual(sha256(run/'weights/best_trained.pth'),sha256(run/'weights/epoch_001.pth'))
            self.assertEqual(sha256(run/'weights/best_overall.pth'),sha256(run/'weights/pretrained_evaluated.pth'))
            history=[{'epoch':0,'validation':baseline,'wall_seconds':1.,'peak_cuda_allocated_bytes':10,'peak_cuda_reserved_bytes':20},
                     {'epoch':1,'validation':trained,'wall_seconds':2.,'peak_cuda_allocated_bytes':12,'peak_cuda_reserved_bytes':22}]
            config={'validation_threshold':.7,'patience':3,'max_train_batches':0}
            # This executes without another training epoch, as for a final resume.
            audit=publish_audit(run,config,{},history,state['best_trained'],state['best_overall'],0)
            sidecar=json.loads((run/'weights/best_trained.provenance.json').read_text())
            self.assertEqual(audit['checkpoint_selection']['selected_epoch'],1)
            self.assertEqual(sidecar['checkpoint_sha256'],sha256(run/'weights/epoch_001.pth'))
            self.assertFalse(audit['trained_beats_pretrained_on_selection_metric'])

    def test_resume_rejects_wrong_immutable_epoch_before_replacing_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            (run/'weights').mkdir()
            sentinel=b'not replaced on validation error'
            (run/'weights/best_trained.pth').write_bytes(sentinel)
            atomic_torch_save(run/'weights/epoch_001.pth',{'epoch':2,'model_state_dict':{}})
            state={'epoch':1,'best_trained':{'epoch':1,'validation':{}},
                   'best_overall':{'epoch':0,'validation':{}}}
            with self.assertRaises(ValueError):
                restore_best_exports(run,state)
            self.assertEqual((run/'weights/best_trained.pth').read_bytes(),sentinel)

    def test_folder_split_disjoint(self):
        records=[{'group':g,'video_id':g+'_001'} for g in ('00','01','03','08','11','15','23')]
        train,val,split=grouped_split(records,20260929,['03','08','11','15','23'])
        self.assertEqual([r['group'] for r in train],['00','01'])
        self.assertEqual(len(val),5)
        self.assertFalse(set(split['train_groups'])&set(split['validation_groups']))


if __name__=='__main__':
    unittest.main()

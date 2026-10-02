"""CPU contract tests for gaps, original frames and annotation trust boundaries."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
try:
    import torch
except ModuleNotFoundError:
    torch=None

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.temporal_event_v1.features import make_windows
if torch is not None:
    from participant.temporal_event_v1.model import ARCHITECTURE, TemporalEventHead, load_trained_head
from validate_labels import validate


def track_for(times,missing=()):
    return [dict(frame_id=i,visible=i not in missing,x=None if i in missing else 100+10*i,
                 y=None if i in missing else 200+5*i,confidence=0. if i in missing else .9)
            for i in range(len(times))]


class FeatureTests(unittest.TestCase):
    def test_missing_frame_still_gets_window_and_location_evidence(self):
        times=np.arange(20)/25;track=track_for(times,(8,9))
        f,xy,known=make_windows(track,times,1920,1080)
        self.assertEqual(f.shape,(20,13,16))
        self.assertEqual(f[8,6,2],0)
        self.assertEqual(f[8,6,3],1)
        self.assertTrue(known[8]);np.testing.assert_allclose(xy[8],[180,240],atol=1e-4)
        self.assertTrue(np.isfinite(f).all())

    def test_long_missing_gap_not_fabricated(self):
        times=np.arange(24)/25;f,xy,known=make_windows(track_for(times,range(7,17)),times,1920,1080)
        self.assertFalse(known[11]);self.assertTrue(np.isnan(xy[11]).all())
        self.assertEqual(f[11,6,3],0)

    def test_variable_pts_and_original_ids_preserved(self):
        times=np.array([0,.0167,.0334,.0501,.1001,.1168,.1335,.1502])
        f,xy,known=make_windows(track_for(times),times,1920,1080)
        self.assertEqual(len(f),len(times));self.assertTrue(known.all())
        np.testing.assert_allclose(xy[:,0],100+10*np.arange(len(times)),atol=1e-4)
        self.assertEqual(f[0,0,15],0)
        self.assertEqual(f[-1,-1,15],0)
        broken=track_for(times);broken.pop(3)
        with self.assertRaises(ValueError):make_windows(broken,times,1920,1080)

    def test_physical_time_context_is_same_at_25_and_60fps(self):
        # Equal real-world trajectories have equal query positions at equal times.
        results=[]
        for fps in (25,60):
            times=np.arange(fps+1)/fps
            track=[dict(frame_id=i,visible=True,x=100+200*t,y=200+100*t,confidence=.9) for i,t in enumerate(times)]
            f,_,_=make_windows(track,times,1920,1080)
            results.append(f[int(fps*.4),:,:2])
        # Nearest actual observation is used where available; interpolation sampling
        # error is bounded by one source frame, not treated as exact resampling.
        np.testing.assert_allclose(results[0],results[1],atol=200/1920/60)

    @unittest.skipIf(torch is None,'Torch unavailable locally; requires official server environment')
    def test_network_outputs_every_frame_and_gradients_are_finite(self):
        torch.manual_seed(20261003)
        times=np.arange(20)/25;f,_,_=make_windows(track_for(times,(7,8,9)),times,1920,1080)
        model=TemporalEventHead();out=model(torch.from_numpy(f))
        self.assertEqual(out.shape,(20,3));self.assertTrue(torch.isfinite(out).all())
        out.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    @unittest.skipIf(torch is None,'Torch unavailable locally; requires official server environment')
    def test_synthetic_checkpoint_cannot_be_loaded_for_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fake.pth'
            torch.save(dict(architecture=ARCHITECTURE,provenance=dict(status='synthetic_test'),state_dict=TemporalEventHead().state_dict()),path)
            with self.assertRaises(ValueError):load_trained_head(path)


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.inv=dict(clips=[dict(clip_id='00__001',video_sha256='a'*64,decoded_frames=3,
                                 timestamps_seconds=[0,.04,.08],width=1280,height=720)])
        self.labels=dict(schema_version=1,inventory_sha256='b'*64,reviewer='unit-test',clips=[
            dict(clip_id='00__001',video_sha256='a'*64,full_video_reviewed=True,
                 review_status='primary_review_complete',events=[dict(frame_id=1,timestamp=.04,
                 event_type='bounce',end_frame_id=1,x=100,y=100,review_status='primary_review_complete')])])

    def test_primary_review_is_not_yet_training_approval(self):
        result=validate(self.labels,self.inv,'b'*64)
        self.assertEqual(result['known_events'],1);self.assertFalse(result['ready_for_training'])

    def test_incomplete_negative_labels_rejected(self):
        self.labels['clips'][0]['full_video_reviewed']=False
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)

    def test_wrong_frame_alignment_rejected(self):
        self.labels['clips'][0]['events'][0]['timestamp']=.08
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)

    def test_uncertain_overlap_not_silently_used_as_truth(self):
        self.labels['clips'][0]['events'].append(dict(frame_id=0,timestamp=0,event_type='uncertain',end_frame_id=2,review_status='primary_review_complete'))
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)

    def test_known_between_frames_can_keep_type_without_position(self):
        event=self.labels['clips'][0]['events'][0]
        event.update(end_frame_id=2,timestamp_end=.08,timing_status='between_frames',
                     x=None,y=None,position_status='unknown')
        result=validate(self.labels,self.inv,'b'*64)
        self.assertEqual(result['known_events'],1)
        self.assertEqual(result['between_frame_events'],1)
        self.assertEqual(result['bounce_positions_unknown'],1)

    def test_between_frame_requires_adjacent_endpoint_and_original_pts(self):
        event=self.labels['clips'][0]['events'][0]
        event.update(timing_status='between_frames',end_frame_id=2,timestamp_end=.04)
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)
        event.update(timestamp_end=.08,end_frame_id=1)
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)
        event.update(end_frame_id=3,timestamp_end=.12)
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)

    def test_null_coordinate_requires_explicit_unknown_evidence(self):
        event=self.labels['clips'][0]['events'][0]
        event['x']=None
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)
        event.update(position_status='unknown',x=100,y=100)
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)

    def test_uncertain_interval_conflicts_with_known_interval_endpoint(self):
        event=self.labels['clips'][0]['events'][0]
        event.update(timing_status='between_frames',end_frame_id=2,timestamp_end=.08)
        self.labels['clips'][0]['events'].append(dict(frame_id=2,timestamp=.08,event_type='uncertain',
                                                    end_frame_id=2,review_status='primary_review_complete'))
        with self.assertRaises(ValueError):validate(self.labels,self.inv,'b'*64)


if __name__=='__main__':
    if torch is not None:torch.set_num_threads(2)
    unittest.main(verbosity=2)

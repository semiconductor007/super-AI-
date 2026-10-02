"""Meaningful synthetic contact/noise/pose fallback checks, no public labels."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage/participant/pingpang');sys.path.insert(0,str(ROOT))
from participant.table_contact_v2.events import detect_events
from participant.table_contact_v2.wrists import WristFilter
t=np.arange(15,dtype=float)
real=np.column_stack([t,30+2*t,80-3*np.abs(t-6),np.ones(len(t))])
noise=np.column_stack([t,30+2*t,50+2*t,np.ones(len(t))]);noise[6,2]+=10
assert [e['frame_id'] for e in detect_events(real,mode='independent_sides')[0]]==[6]
assert len(detect_events(noise,mode='baseline')[0])==1
assert not detect_events(noise,mode='independent_sides')[0]
filter=WristFilter.__new__(WristFilter)
filter.config=dict(joint_score_relative_to_median=.5,minimum_forearm_pixels_at_480=8.,wrist_distance_over_forearm=.5)
points=np.zeros((17,3));points[7,:2]=[80,100];points[9,:2]=[100,100]
poses={6:dict(width=854,height=480,keypoints=[points.tolist()],keypoint_scores=[[2.]*17])}
near=dict(frame_id=6,x=102.,y=100.,score=1.)
far=dict(frame_id=6,x=200.,y=200.,score=1.)
assert not filter.filter_with_poses([near],poses,(854,480))[0]
assert filter.filter_with_poses([far],poses,(854,480))[0]==[far]
assert filter.filter_with_poses([near],{},(854,480))[0]==[near]
print('PASS real bounce kept; isolated localization spike rejected; wrist proximity veto; far contact kept; missing pose fallback')

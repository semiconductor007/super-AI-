"""Conservative conflict release. No labels, new detections or fitted coordinates.

Input trajectory uses the official processing-frame indexing. Every baseline
output is retained. Unknown pair evidence keeps the original rejection.
"""
from dataclasses import asdict, dataclass
import math
from statistics import median


@dataclass(frozen=True)
class Config:
    reference_fps: int = 25
    reference_width: int = 1920
    reference_height: int = 1080
    time_radius_sec: float = 0.4
    separation_heat_cells: float = 4.0
    support_each_side: int = 2
    max_support_gap_sec: float = 0.08
    max_step_ratio: float = 3.0
    jump_floor_heat_cells_per_reference_frame: float = 1.0
    valley_drop_reference_px: float = 2.0

    def __post_init__(self):
        if (self.reference_fps,self.reference_width,self.reference_height)!=(25,1920,1080):
            raise ValueError('v001 scope is fixed at official 25fps 1920x1080')
        if self.support_each_side!=2:
            raise ValueError('v001 requires two support observations on each side')
        if any(not math.isfinite(v) or v<=0 for k,v in asdict(self).items()):
            raise ValueError('Configuration values must be finite and positive')


def point(p, index):
    fid,x,y,conf=p
    if not isinstance(fid,int) or fid<0 or any(not math.isfinite(v) for v in (x,y,conf)):
        raise ValueError('Invalid official trajectory point')
    return dict(processing_frame_id=fid,frame_id=max(0,fid-1),x=x,y=y,
        ball_confidence=conf,trajectory_index=index,source='official_Y')


def candidates_from_traj(traj):
    if any(traj[i][0]>=traj[i+1][0] for i in range(len(traj)-1)):
        raise ValueError('Official processing frame IDs must strictly increase')
    candidates=[]
    for j in range(1,len(traj)-1):
        a,b,c=traj[j-1:j+2]
        if b[2]>a[2] and b[2]>=c[2] and b[2]-a[2]>=2.0 and b[2]-c[2]>=1.0:
            candidates.append(point(b,j))
    return candidates


def heat_distance(a,b,cfg):
    return math.hypot((a['x']-b['x'])*512/cfg.reference_width,
                      (a['y']-b['y'])*288/cfg.reference_height)


def support(candidate,traj,cfg):
    j=candidate['trajectory_index']
    if j<2 or j+2>=len(traj):
        return dict(adequate=False,reason='insufficient_two_sided_support')
    pts=[point(traj[k],k) for k in range(j-2,j+3)]
    gaps=[(b['processing_frame_id']-a['processing_frame_id'])/cfg.reference_fps
          for a,b in zip(pts,pts[1:])]
    if any(gap>cfg.max_support_gap_sec+1e-12 for gap in gaps):
        return dict(adequate=False,reason='support_gap',gaps_sec=gaps)
    speeds=[heat_distance(a,b,cfg)/(gap*cfg.reference_fps)
            for a,b,gap in zip(pts,pts[1:],gaps)]
    # Compare incident steps to the two outer steps. This is a conservative
    # plausibility heuristic, not a table-contact score or a physical bound.
    limit=cfg.max_step_ratio*median((speeds[0],speeds[3]))+cfg.jump_floor_heat_cells_per_reference_frame
    adequate=max(speeds[1:3])<=limit
    return dict(adequate=adequate,reason='supported' if adequate else 'isolated_step_outlier',
        incident_speed_heat_cells_per_reference_frame=max(speeds[1:3]),limit=limit,
        support_processing_frames=[p['processing_frame_id'] for p in pts])


def relation(a,b,traj,cfg):
    delta=abs(a['processing_frame_id']-b['processing_frame_id'])/cfg.reference_fps
    if delta>=cfg.time_radius_sec-1e-12:
        return dict(relation='outside_time_radius',time_gap_sec=delta)
    distance=heat_distance(a,b,cfg)
    if distance<=cfg.separation_heat_cells:
        return dict(relation='same_or_near',distance_heat_cells=distance,time_gap_sec=delta)
    evidence=[support(p,traj,cfg) for p in (a,b)]
    if not all(r['adequate'] for r in evidence):
        return dict(relation='unknown',reason='local_support',support=evidence,
            distance_heat_cells=distance,time_gap_sec=delta)
    left,right=sorted((a['trajectory_index'],b['trajectory_index']))
    middle=traj[left+1:right]
    segment=traj[left:right+1]
    if len(middle)<2 or any((q[0]-p[0])/cfg.reference_fps>cfg.max_support_gap_sec+1e-12
                           for p,q in zip(segment,segment[1:])):
        return dict(relation='unknown',reason='interval_support',distance_heat_cells=distance,time_gap_sec=delta)
    valley=min(p[2] for p in middle)
    drop=min(a['y'],b['y'])-valley
    if drop<cfg.valley_drop_reference_px:
        return dict(relation='unknown',reason='weak_intervening_valley',valley_drop_px=drop,
            distance_heat_cells=distance,time_gap_sec=delta)
    return dict(relation='separate_turns',distance_heat_cells=distance,time_gap_sec=delta,
        valley_drop_px=drop,support=evidence)


def select(traj,baseline,cfg):
    candidates=candidates_from_traj(traj)
    lookup={(p['frame_id'],p['x'],p['y']):p for p in candidates}
    def key(p):return p['frame_id'],p['x'],p['y']
    anchors=[]
    for p in baseline:
        if key(p) not in lookup:
            raise ValueError('Baseline event is absent from complete official Y candidates')
        anchors.append(lookup[key(p)])
    if len({key(p) for p in anchors})!=len(anchors):
        raise ValueError('Duplicate baseline events')
    fixed={key(p) for p in anchors}
    additions=[]
    decisions=[]
    for candidate in candidates:
        if key(candidate) in fixed:continue
        nearby=[p for p in anchors+additions if
            abs(candidate['processing_frame_id']-p['processing_frame_id'])/cfg.reference_fps
            <cfg.time_radius_sec-1e-12]
        if not nearby:
            # v001 only revisits candidates rejected by the inherited gate.
            decisions.append(dict(candidate=candidate,accepted=False,reason='no_original_gate_conflict'))
            continue
        pairs=[dict(anchor=p,evidence=relation(candidate,p,traj,cfg)) for p in nearby]
        accepted=all(p['evidence']['relation']=='separate_turns' for p in pairs)
        decisions.append(dict(candidate=candidate,accepted=accepted,reason='separate_all_conflicts' if accepted
                              else 'original_suppression_retained',pairs=pairs))
        if accepted:additions.append(candidate)
    selected=sorted(anchors+additions,key=lambda p:(p['frame_id'],p['x'],p['y']))
    assert fixed.issubset({key(p) for p in selected})
    return [dict(frame_id=p['frame_id'],x=p['x'],y=p['y']) for p in selected],dict(
        config=asdict(cfg),baseline_count=len(anchors),candidate_count=len(candidates),
        additions_count=len(additions),retained_all_baseline=True,decisions=decisions)

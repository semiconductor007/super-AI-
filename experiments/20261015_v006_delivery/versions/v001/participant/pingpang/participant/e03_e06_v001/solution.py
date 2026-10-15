"""One original detector pass, unchanged B0, R/12 supplements, then E06."""
import json
import math
from pathlib import Path
from core.types import Landing
from ..official_reference import Solution as OfficialSolution
from ..e03_events import EventConfig,generate_events
from ..e06_v001.solution import Solution as SpatialSolution
from ..e06_v001.prior import build_prior,select
from .supplement import supplement

ROOT=Path(__file__).resolve().parent

class Solution(SpatialSolution):
    def __init__(self):
        super().__init__()
        self.event_config=EventConfig(**json.loads((ROOT/'r_config.json').read_text(encoding='utf-8')))
        self.use_e03=True
        self.use_e06=True

    def prepare(self,context):
        super().prepare(context)
        context.info.update(e03_e06_config=self.event_config.to_dict(),
            e03_e06_selection='original B0 blocks additions; unchanged E06 runs last',
            e03_e06_runtime_dependencies='inner participant only')

    def reset(self,meta):
        super().reset(meta)
        self.observations=[]
        self.previous_time=None
        self.time_source=None

    def process_frame(self,frame_rgb,frame_meta):
        fid=frame_meta['frame_id']
        pts=frame_meta.get('pts')
        mode='manifest_frame_clock' if pts is None else 'provided_pts_seconds'
        if self.time_source is not None and self.time_source!=mode:
            raise ValueError('Timestamp source changed')
        current=fid/self.meta.fps if pts is None else float(pts)
        if not math.isfinite(current) or (self.previous_time is not None and current<=self.previous_time):
            raise ValueError('Require finite increasing timestamps')
        old_len=len(self.traj)
        result=super().process_frame(frame_rgb,frame_meta)
        if fid:
            row=dict(frame_id=fid-1,timestamp_sec=self.previous_time,visible=False)
            if len(self.traj)>old_len:
                f,x,y,c=self.traj[-1]
                if f!=fid:raise ValueError('Unexpected original trajectory alignment')
                row.update(visible=True,x=x,y=y,confidence=c)
            self.observations.append(row)
        self.previous_time=current
        self.time_source=mode
        return result

    def finish_video(self,meta):
        if self.finished:return []
        if meta.video_id!=self.meta.video_id or self.processed!=meta.n_frames:
            raise ValueError('Finish metadata/frame count differs')
        self.baseline.extend(p.to_dict() for p in OfficialSolution.finish_video(self,meta))
        _,e03=generate_events(self.observations,self.event_config)
        combined,additions=supplement(self.baseline,e03['candidates']) if self.use_e03 else (list(self.baseline),[])
        observations=[]
        if self.config.enabled and self.use_e06 and meta.n_frames/meta.fps<=self.config.max_video_seconds:
            _,table=self.locator.locate(self.table_frames)
            observations=table['observations']
        prior=build_prior(observations,meta.width,meta.height,meta.fps,meta.n_frames,self.config)
        selected,diag=select(combined,prior,self.config)
        self.finished=True
        self.event_diagnostics=dict(e03=e03,additions=additions,baseline_events=self.baseline,
            combined_before_filter=combined,e06=diag,processed_frames=self.processed,
            timestamp_source=self.time_source,negative_prefill_excluded=True,new_tail_inference=False)
        if self.output is not None:
            (self.output/f'{meta.video_id}_events.json').write_text(json.dumps(self.event_diagnostics,indent=2)+'\n',encoding='utf-8')
        return [Landing(**p) for p in selected]

"""Official preprocessing/inference plus one conservative endpoint rule."""
import math
from .shape import analyze_heatmap

class TipDetector:
    def __init__(self,base,config):
        self.base=base;self.config=config;self.heat=None
        infer=base._infer
        def capture(inp):
            output=infer(inp);self.heat=output[0,1].copy();return output
        base._infer=capture
        self.reset()

    def reset(self):
        self.base.reset();self.input_frame=-1;self.previous=None
        self.raw_detections=[];self.decisions=[]

    def detect(self,rgb,width,height):
        self.input_frame+=1;f=self.input_frame-1;self.heat=None
        det=self.base.detect(rgb,width,height)
        self.raw_detections.append(dict(input_frame_id=self.input_frame,observed_frame_id=f,
                                       center_is_padding=f<0,detection=det))
        if f<0 or det is None or det['conf']<self.config['confidence_threshold']:return det
        reason='fallback';chosen=None;cosine=None
        stats=analyze_heatmap(self.heat,threshold=.7,orig_width=width,orig_height=height)
        if self.previous is not None and f-self.previous[0]<=self.config['max_neighbor_gap_frames'] and stats['component_count']==1:
            c=stats['components'][0];span=c['projection_max']-c['projection_min']
            dx=det['x']-self.previous[1]['x'];dy=det['y']-self.previous[1]['y']
            ax=c['axis_x']*width/512;ay=c['axis_y']*height/288
            norm=math.hypot(dx,dy)*math.hypot(ax,ay);dot=dx*ax+dy*ay
            cosine=abs(dot)/norm if norm else 0
            if (c['principal_ratio']>=self.config['min_principal_ratio']
                and span>=self.config['min_span_heat_pixels']
                and cosine>=self.config['min_direction_cosine']):
                side='max' if dot>0 else 'min'
                chosen=dict(x=c[f'orig_endpoint_{side}_x'],y=c[f'orig_endpoint_{side}_y'],conf=det['conf'])
                reason='incoming_direction_'+side
        self.decisions.append(dict(frame_id=f,original=det,chosen=chosen,reason=reason,direction_cosine=cosine))
        self.previous=(f,det)
        return chosen if chosen is not None else det

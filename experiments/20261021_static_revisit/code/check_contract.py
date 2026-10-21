"""Behavioral counterexamples and finish/reset interface checks, CPU only."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types

EXP=Path(__file__).resolve().parents[1]
TASK=EXP/'versions/v001/participant/pingpang'
sys.path.insert(0,str(TASK))
from participant.static_revisit_v001.filter import apply_filter

def obs(frames, x=100., y=100., conf=.9):
    return [dict(observed_frame_id=f,center_is_padding=False,
                 detection=dict(x=x,y=y,conf=conf)) for f in frames]

def event(f=25,x=100.,y=100.): return dict(frame_id=f,x=x,y=y)
def run(events, rows, **kw): return apply_filter(events,rows,**dict(width=1920,height=1080,fps=25,**kw))
cases=[]
def check(name, assertion):
    assert assertion, name
    cases.append(dict(case=name,passed=True))

support=obs([0,1,10,11,25,26,40,41])
check('separate_compact_returns_trigger', not run([event()],support)[0])
slow=[dict(observed_frame_id=f,center_is_padding=False,detection=dict(x=76+f*2.,y=100.,conf=.9)) for f in range(25)]
out,r=run([event(f=12)],slow)
check('moving_single_link_chain_is_preserved',bool(out) and r['decisions'][0]['reason']=='noncompact_component')
check('single_continuous_hold_preserved',bool(run([event()],obs(range(51)))[0]))
check('one_pass_near_apex_preserved',bool(run([event()],obs(range(22,29)))[0]))
check('two_visits_preserved',bool(run([event()],obs([0,1,2,25,26,27]))[0]))
check('brief_repetitions_preserved',bool(run([event(f=6)],obs([0,1,3,4,6,7]))[0]))
check('far_apart_returns_not_accumulated',bool(run([event()],obs([0,25,1000,2000,3000]))[0]))
check('nearby_real_ball_not_inside_forbidden_disk',bool(run([event(x=119.7)],support)[0]))
check('different_event_coordinates_preserved',bool(run([event(x=100.001)],support)[0]))
check('padding_not_support',bool(run([event()], [{**r,'center_is_padding':True} for r in support])[0]))
check('duplicate_frames_not_support',bool(run([event()],obs([25]*10))[0]))
conflict=support+obs([25],x=105.)
check('conflicting_observation_preserved',bool(run([event()],conflict)[0]))
check('low_confidence_not_support',bool(run([event()],obs([0,1,10,11,25,26,40,41],conf=.74))[0]))
bad=obs([0,1,10,11,25,26,40,41],x=float('nan'))
check('nonfinite_observation_preserved',bool(run([event()],bad)[0]))
check('unknown_clock_preserved', bool(apply_filter([event()],support,width=1920,height=1080,fps=None)[0]))
check('unknown_geometry_preserved', bool(apply_filter([event()],support,width=0,height=1080,fps=25)[0]))
check('noninteger_frame_rate_supported',not apply_filter([event()],support,width=1920,height=1080,fps=24.97)[0])
scaled=obs([0,1,10,11,25,26,40,41],x=100*2/3,y=100*2/3)
check('720p_scale_equivalent',not apply_filter([event(x=100*2/3,y=100*2/3)],scaled,width=1280,height=720,fps=25)[0])
over=obs(range(4097))
check('window_limit_preserves_event',bool(apply_filter([event(f=2048)],over,width=1920,height=1080,fps=2000)[0]))
check('empty_events_are_empty',run([],support)[0]==[])
check('empty_observations_preserve',run([event()],[])[0]==[event()])
kept=run([event(f=24),event()],support)[0]
check('retained_values_preserved_and_ordered',kept==[event(f=24)])
check('filter_idempotent',run(kept,support)[0]==kept)

# Parent returns no GPU work; the real adapter's finish/reset and file writes run.
from core.types import Landing
stub=types.ModuleType('participant.ds_unified_v001.solution')
class FakeParent:
    def prepare(self,context): pass
    def reset(self,meta):
        self.finished=False
        self.actual_fps=24.97
        self.output=None
        self.event_diagnostics={'raw_detections':support if meta.video_id=='first' else []}
        self.runtime_metrics={}
        self.video_wall_started=time.perf_counter()
    def finish_video(self,meta):
        assert self.output is None
        self.finished=True
        return [Landing(**event())]
stub.ThreeClassSolution=FakeParent
sys.modules[stub.__name__]=stub
engine=types.ModuleType('participant.z_auto_v001.engine')
engine.scalar=lambda d:d
sys.modules[engine.__name__]=engine
from participant.static_revisit_v001.solution import Solution
s=Solution()
context=types.SimpleNamespace(info={})
s.prepare(context)
with tempfile.TemporaryDirectory() as tmp:
    meta=types.SimpleNamespace(video_id='first',width=1920,height=1080,fps=25)
    s.reset(meta)
    s.output=Path(tmp)
    check('adapter_filters_after_parent',s.finish_video(meta)==[])
    check('finish_is_not_repeated',s.finish_video(meta)==[])
    detail=json.loads((Path(tmp)/'first_events.json').read_text(encoding='utf8'))
    check('adapter_writes_deletion_evidence',len(detail['static_revisit_v001']['deleted'])==1)
    meta.video_id='second'
    s.reset(meta)
    check('reset_isolates_next_video',len(s.finish_video(meta))==1)
check('context_reports_frozen_configuration',context.info['static_revisit_config']['minimum_visits']==3)
from allowed_data import select_objects
with tempfile.TemporaryDirectory() as tmp:
    inventory=Path(tmp)/'inventory.json'
    inventory.write_text('{\n  "segments": [\n    {\n      "video_id": "protected",\n      "events": NOT_JSON_DO_NOT_DECODE\n    },\n    {\n      "video_id": "allowed",\n      "events": []\n    }\n  ]\n}\n',encoding='utf8')
    permitted=list(select_objects(inventory,'segments',{'allowed'},{'protected'}))
    check('protected_payload_not_json_decoded',[s['video_id'] for s in permitted]==['allowed'])
    try:
        list(select_objects(inventory,'segments',{'allowed'},set()))
    except ValueError:
        check('unknown_video_fails_closed',True)
    else:
        check('unknown_video_fails_closed',False)
from replay_local import nearby_training_labels
check('segment_label_offset_alignment',nearby_training_labels(
    dict(canonical_offset=100,events=[dict(event_id='B1',kind='landing',canonical_frames=[5])]),5)[0]['canonical_frames']==[105])
print(json.dumps(dict(status='passed',checks=len(cases),cases=cases),ensure_ascii=False,indent=2))

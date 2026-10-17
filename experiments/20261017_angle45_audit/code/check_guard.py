"""Guard boundary/protection and actual candidate-wrapper lifecycle checks.

The parent is a replay provider, not a GPU model: verifies integration around
finish/serialization only and does not claim complete inference equivalence.
"""
import argparse
import copy
from dataclasses import dataclass
import json
import sys
import tarfile
import time
import types
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay_p1 as h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--runtime',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve()
    assert out.is_relative_to(h.EXP/'runs');out.mkdir(parents=True,exist_ok=False)
    stage=args.runtime.resolve()
    identity=h.read(stage/'candidate_source_identity.json')
    for rel,sha in {**identity['frozen_sources_copied'],**identity['added_candidate_files']}.items():
        assert h.sha(stage/rel)==sha
    path=h.ROOT/'participant/pingpang/participant/impulse_guard_v001/consistency.py'
    guard=h.load('checked_guard',path)
    intake=h.EXP/'cache/p1_server_intake_20261017'
    manifest=h.read(intake/'manifest.json')['videos']
    with tarfile.open(intake/'full_v001_results.tar.gz') as t:
        ds={v['video_id']:json.load(t.extractfile('runs/full_v001/V2_A/diagnostics/'+v['video_id']+'_events.json')) for v in manifest}
    d=ds['v000085'];p=next(p for p in d['z_gap_v001']['final_output'] if p['frame_id']==154)
    checks=[]
    def verify(name,events,diag,fps,retained):
        original=copy.deepcopy(diag);src=copy.deepcopy(events)
        result,dec=guard.filter_events(events,diag,fps)
        assert bool(result)==retained,(name,dec)
        assert diag==original and events==src,(name,'input mutation')
        checks.append(dict(name=name,passed=True,reasons=[x['reason'] for x in dec]))
        return result
    verify('known_opposing_impulse', [p], d,25,False)
    unknown=copy.deepcopy(d);unknown['raw_detections']=[]
    verify('missing_observations_keep',[p],unknown,25,True)
    direct=copy.deepcopy(d);direct['automatic_z']['events'].append(p)
    verify('direct_z_protected_even_opposing',[p],direct,25,True)
    verify('different_coordinate_hypothesis_keep',[dict(p,x=p['x']+.1)],d,25,True)
    verify('invalid_clock_keep',[p],d,0,True)
    clock=copy.deepcopy(d);clock['timestamp_source']='provided_pts_seconds'
    verify('unsupported_pts_clock_keep',[p],clock,25,True)
    gapped=copy.deepcopy(d)
    for row in gapped['raw_detections']:
        if not row['center_is_padding'] and 151<=row['observed_frame_id']<=156 and row['observed_frame_id']!=154:row['detection']=None
    verify('long_gaps_unknown_keep',[p],gapped,25,True)
    weak=copy.deepcopy(d)
    for row in weak['raw_detections']:
        if row['observed_frame_id']==154:row['detection']['conf']=.74
    verify('weak_event_observation_keep',[p],weak,25,True)
    linear=dict(timestamp_source='manifest_frame_clock',automatic_z=dict(events=[]),raw_detections=[
        dict(center_is_padding=False,observed_frame_id=i,detection=dict(x=20+3*i,y=30+4*i,conf=.9)) for i in range(5)])
    verify('linear_zero_impulse_keep',[dict(frame_id=2,x=26,y=38)],linear,25,True)
    malformed=copy.deepcopy(d);malformed['raw_detections'].append(copy.deepcopy(malformed['raw_detections'][2]))
    verify('duplicate_frame_unknown_keep',[p],malformed,25,True)
    corrupt=copy.deepcopy(d)
    for row in corrupt['raw_detections']:
        if row['observed_frame_id']==154:row['detection']['x']=float('inf')
    # Infinity compares equal to itself in the input-copy equality assertion.
    verify('nonfinite_input_unknown_keep',[p],corrupt,25,True)
    shifted=copy.deepcopy(d)
    def change(q):return dict(q,x=2*(-q['y'])+123,y=2*q['x']-74)
    for row in shifted['raw_detections']:
        if row['detection'] is not None:row['detection'].update(change(row['detection']))
    shifted['automatic_z']['events']=[change(q) for q in shifted['automatic_z']['events']]
    verify('translation_rotation_scale_invariance',[change(p)],shifted,25,False)
    # Isolate actual wrapper from unavailable GPU libraries with a replay-only parent.
    @dataclass
    class Landing:
        frame_id:int
        x:float
        y:float
        def to_dict(self):return dict(frame_id=self.frame_id,x=self.x,y=self.y)
    class Parent:
        def finish_video(self,meta):
            assert self.output is None,'parent diagnostic writes must be suppressed'
            if getattr(self,'fail',False):raise RuntimeError('simulated parent failure')
            self.finished=True
            return [Landing(**p) for p in self.event_diagnostics['z_gap_v001']['final_output']]
    def package(name,path=None):
        mod=types.ModuleType(name);mod.__path__=[] if path is None else [str(path)];sys.modules[name]=mod;return mod
    package('core');ct=types.ModuleType('core.types');ct.Landing=Landing;sys.modules['core.types']=ct
    root=stage/'participant/pingpang/participant'
    package('staged_participant',root)
    package('staged_participant.z_gap_v001');parent=types.ModuleType('staged_participant.z_gap_v001.solution');parent.Solution=Parent;sys.modules[parent.__name__]=parent
    package('staged_participant.z_auto_v001');engine=types.ModuleType('staged_participant.z_auto_v001.engine');engine.scalar=lambda x:x;sys.modules[engine.__name__]=engine
    package('staged_participant.impulse_guard_v001',root/'impulse_guard_v001')
    wrapper=h.load('staged_participant.impulse_guard_v001.solution',root/'impulse_guard_v001/solution.py')
    integration=[]
    for meta in manifest:
        vid=meta['video_id'];diag=copy.deepcopy(ds[vid]);obj=wrapper.Solution()
        folder=out/'diagnostics'/vid;folder.mkdir(parents=True)
        obj.output=folder;obj.finished=False;obj.event_diagnostics=diag;obj.runtime_metrics={};obj.video_wall_started=time.perf_counter()
        actual=[p.to_dict() for p in obj.finish_video(types.SimpleNamespace(**meta))]
        expected,_=guard.filter_events(ds[vid]['z_gap_v001']['final_output'],ds[vid],meta['fps'])
        assert actual==expected and obj.output==folder
        assert h.read(folder/(vid+'_events.json'))['impulse_guard_v001']['final_output']==expected
        assert h.read(folder/(vid+'_performance.json'))['impulse_guard_removed']==len(ds[vid]['z_gap_v001']['final_output'])-len(expected)
        assert obj.finish_video(types.SimpleNamespace(**meta))==[]
        integration.append(dict(video_id=vid,finished_once=True,pure_function_equal=True,diagnostic_serialization_ok=True))
    obj=wrapper.Solution();obj.output=out;obj.finished=False;obj.fail=True
    try:obj.finish_video(types.SimpleNamespace(**manifest[0]))
    except RuntimeError:pass
    else:raise AssertionError('parent failure swallowed')
    assert obj.output==out
    # Recheck original snapshot files; no old code was edited.
    verified=0
    for rel,digest in h.read(h.SNAP/'source_manifest.json')['sources'].items():
        f=h.SNAP/rel
        if f.exists():assert h.sha(f)==digest;verified+=1
    h.write(out/'validation_receipt.json',dict(status='passed',boundary_checks=checks,
        wrapper_replay_parent_checks=integration,parent_exception_output_restored=True,
        frozen_sources_verified=verified,staged_sources_verified=len(identity['frozen_sources_copied']),
        runtime_assets_missing=identity['missing_baseline_assets'],full_gpu_inference_verified=False,
        scope='pure-filter evidence boundaries, coordinate invariance, staging identity, real wrapper finish/serialization lifecycle with replay parent; no GPU model execution',
        script_sha256=h.sha(__file__),guard_sha256=h.sha(path)))
    print('Passed',len(checks),'boundary checks and',len(integration),'actual-wrapper replay lifecycle checks; source files unchanged:',verified)


if __name__=='__main__':main()

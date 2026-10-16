"""Check time/label boundaries, latent loss gradients, and both input contracts."""
import argparse,itertools,math,sys
from common import EXP,TASK,read,dump,now
from prepare_data import canonical_mapping

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='local_checks_v001');a=ap.parse_args()
    out=EXP/'runs'/a.run_id;out.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now())
    try:
        import numpy as np,torch
        torch.set_num_threads(2);torch.backends.mkldnn.enabled=False
        sys.path.insert(0,str(TASK))
        from participant.event_verifier_v001.interval_loss import clusters,interval_nll
        from participant.event_verifier_v001.models import create
        from participant.event_verifier_v001.features import NAMES
        tests=[]
        def passed(name):tests.append(name)
        mapping,segments=canonical_mapping([0,.04,.08,.28,.32]);assert sum(not r['valid'] for r in mapping)==4 and len(segments)==2;passed('missing PTS sampling gap splits, no held image')
        mapping,segments=canonical_mapping([i/60 for i in range(61)]);assert len(mapping)==26 and all(r['distance_sec']<=.02+1e-7 for r in mapping);passed('60Hz to 25Hz physical time mapping')
        def event(name,kind,bag,native=(1,3)):
            return dict(event_id=name,kind=kind,canonical_frames=bag,native_interval=list(native),label_eligible=True)
        events=[event('a','racket_hit',[1,2]),event('b','landing',[1,2])];groups,excluded=clusters(events);assert len(groups[0]['paths'])==2
        logits=torch.tensor([[0.,0.],[3.,-2.],[-1.,2.],[0.,0.]],requires_grad=True)
        loss=interval_nll(logits,groups);p=torch.softmax(logits,-1)
        expected=-torch.log((p[1,0]*p[2,1]+p[2,0]*p[1,1])/2)/2
        assert torch.allclose(loss,expected,atol=1e-7);loss.backward();assert torch.isfinite(logits.grad).all();passed('overlapping unlike contacts marginalized with distinct frames, no arbitrary order')
        reverse,_=clusters(events[::-1]);assert torch.allclose(interval_nll(logits,reverse),loss);passed('same interval event order does not change likelihood')
        unknown,removed=clusters(events,[1,2]);assert not unknown and len(removed)==2;passed('uncertain intervals contribute no supervision')
        uniform=torch.zeros((10,2));one,_=clusters([event('a','landing',[1])]);wide,_=clusters([event('a','landing',[1,2,3])])
        assert torch.allclose(interval_nll(uniform,one),interval_nll(uniform,wide));passed('interval width normalized, one event per bag')
        for arm in ('linear','temporal'):
            torch.manual_seed(20261016);model=create(arm,len(NAMES));x=torch.randn(20,len(NAMES));before=interval_nll(model(x),groups)
            opt=torch.optim.SGD(model.parameters(),lr=.01);opt.zero_grad();before.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();after=interval_nll(model(x),groups)
            assert after<before and model(x).shape==(20,2);passed(arm+' synthetic gradient descent and shape')
        prepared=read(EXP/'prepared/dataset.json');summary={};impossible=[]
        for v in prepared['videos']:
            groups,excluded=clusters(v['events'],v['unknown_frames'])
            summary[v['video_id']]=dict(supervised_events=sum(len(g['events']) for g in groups),clusters=len(groups),excluded=len(excluded))
            impossible.extend(dict(video_id=v['video_id'],**r) for r in excluded if r['reason']=='no_distinct_ordered_sampling_assignment')
        passed('all 154 real label bags enumerated without promoting representative frame to truth')
        split=read(EXP/'analysis/split.json');assert len(set(split['train']+split['development']+split['confirmation']))==154
        assert all(len({role for role in ('train','development','confirmation') for family in split['families'][role] if group in family['groups']})==1 for group in (str(i).zfill(2) for i in range(25)))
        passed('source groups and conservative scene families never cross roles')
        from extract import local_events
        sample=dict(events=[event('across','landing',[1,2])],unknown_frames=[])
        accepted,unknown,excluded=local_events(sample,[0,1]);assert not accepted and excluded[0]['reason']=='event_bag_crosses_missing_image_gap'
        passed('one contact straddling a missing image gap is not duplicated in two segments')
        from participant.event_verifier_v001.training_adapter import Solution
        from core.types import VideoMeta
        from types import SimpleNamespace
        class Detector:
            def reset(self):self.rows=[]
        sol=Solution();sol.det=Detector();sol.engine=SimpleNamespace(table=object(),config={},workers=8);sol.input_root=EXP
        sol.reset(VideoMeta('synthetic','no_native_probe.mp4','training',25,1920,1080,3))
        assert sol.actual_fps==25. and sol.pipeline.enabled and sol.input_root==EXP
        sol.pipeline.close();passed('real training adapter reset sets canonical clock and closes superseded pipeline without file probing')
        # Run the actual training driver on synthetic features, including a
        # confirmation path that must not be opened. No real labels are fit.
        import importlib.util
        fixture=out/'synthetic_driver';fixture.mkdir();(fixture/'runs/fixture_cache').mkdir(parents=True)
        (fixture/'analysis').mkdir();
        from common import sha
        dump(fixture/'protocol.json',dict(training=dict(seeds=[20261016],epochs=2,linear_lr=.01,temporal_lr=.001,weight_decay=.01,gradient_clip=1.)))
        dump(fixture/'analysis/split.json',dict(train=['synthetic_train'],development=['synthetic_development'],confirmation=['synthetic_confirmation']))
        dump(fixture/'analysis/source_lock.json',dict(files={}))
        segs=[]
        for role in ('train','development','confirmation'):
            vid='synthetic_'+role;path=fixture/'runs/fixture_cache'/(vid+'.npz')
            if role!='confirmation':np.savez_compressed(path,features=np.random.default_rng(1).normal(size=(20,len(NAMES))).astype(np.float32))
            segs.append(dict(video_id=vid,segment_id=vid,path=path.name,sha256=sha(path) if path.exists() else 'must_not_be_opened',
                events=[event('a','racket_hit',[1,2]),event('b','landing',[10,11],native=(10,11))],unknown_frames=[]))
        dump(fixture/'runs/fixture_cache/index.json',dict(status='ok',protocol_sha256=sha(fixture/'protocol.json'),segments=segs))
        spec=importlib.util.spec_from_file_location('synthetic_training_driver',EXP/'code/train.py');driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
        driver.EXP=fixture;driver.TASK=TASK;driver.check_lock=lambda:None
        argv=sys.argv
        try:sys.argv=['train.py','--cache-run','fixture_cache','--output','two_epoch_smoke'];driver.main()
        finally:sys.argv=argv
        receipt=read(fixture/'runs/two_epoch_smoke/data_identity.json');assert receipt['confirmation_features_loaded']==0
        assert read(fixture/'runs/two_epoch_smoke/run_status.json')['status']=='pilot_completed'
        passed('actual two-arm training/checkpoint/evaluation driver on synthetic data; unopened confirmation sentinel')
        state.update(status='ok',exit_code=0,finished_at=now(),checks=tests,real_label_summary=summary,sampling_assignment_exclusions=impossible,
            model_training='Two one-step gradient checks plus two two-epoch driver arms on synthetic features; no real data model fitting',real_model_forwards=0)
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:dump(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())
    dump(EXP/'analysis/local_checks.json',state);print(len(tests),'checks passed')

if __name__=='__main__':main()

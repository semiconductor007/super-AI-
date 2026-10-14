"""Frozen public-15 pilot with manually assisted table inputs.

Fixed sliding windows are an exploratory integration, not the upstream's
single-shot contract. Unsupported scenes explicitly abstain (no denominator
removal). No GT file is parsed here and no detector or weight is modified.
"""
import sys,json,hashlib,time,argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];UP=ROOT/'work/z_uplifting_20261014'
sys.path.insert(0,str(UP/'code'));sys.path.insert(0,str(ROOT/'work/official_visual_review_20261011/deps'))
from backend import np,torch,load_backend,predict,world_to_old
import cv2

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

MANIFEST=ROOT/'work/local_improvement_20261013/inputs/manifest.json'
TABLES=BASE/'coverage/public_table_inputs.json'
ARMS=['official_reference','official_manual_table_post','uplifting_valley','official_plus_uplifting']

def freeze():
    tab=read(TABLES);td={v['video_id']:v for v in tab['videos']}
    vs=read(MANIFEST)['videos'];assert len(vs)==len(td)==15
    source={}
    for v in vs:
        vid=v['video_id'];d=ROOT/'work/local_improvement_20261013/runs/e01'/vid
        paths={'track':d/'official_reference_track.jsonl','events':d/'official_reference_events.json',
               'receipt':d/'receipt.json','video':ROOT/'work/official_e04_20261012/inputs/videos'/f'{vid}.mp4'}
        rec=read(paths['receipt'])
        assert rec['model_sha256']=='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
        assert rec['original_detector_sha256']=='212c050ba2701fc33085eacb532be9a5eb286736a3dc454d0c3b1d391d62bd3b'
        assert rec['original_solution_sha256']=='98ea900788f70f8cbbe5e3f115cfd1d2850887d3c36511682c75315517236350'
        assert rec['source_video_sha256']==sha(paths['video'])==td[vid]['source_video_sha256']
        assert rec['source_frames']==v['n_frames']
        for k in ('track','events'):assert rec['file_hashes'][paths[k].name]==sha(paths[k])
        source[vid]={'meta':{k:v[k] for k in ['video_id','angle','fps','width','height','n_frames']},
                    'inputs':{k:{'path':str(x),'sha256':sha(x)} for k,x in paths.items()}}
    old=read(BASE/'protocols/protocol.json')
    cfg={'created_at':now(),'version':'manual-table-public15-pilot-v1','arms':ARMS,
       'purpose':'all15 official public videos scored, including explicit abstentions on unsupported geometry; known development data',
       'preexisting_case_results_known':True,'no_score_based_parameter_search':True,
       'manual_table_inputs':{'path':str(TABLES),'sha256':sha(TABLES),
          'warning':'manual image geometry, common-plane point derivations correlated; not automated table detection or independently measured 13 points'},
       'unchanged_backend':'pretrained ours; official ball observations; resolution normalization; true timestamps; no training',
       'frozen_v37_protocol':{'path':str(BASE/'protocols/protocol.json'),'sha256':sha(BASE/'protocols/protocol.json')},
       'rolling':old['rolling'],'confidence':.75,'min_observations':5,'minimum_points_each_side':2,
       'height_band_m':.05,'table_xy_bounds_old_world':[0,1.525,0,2.74],
       'candidate':'same center-only local minimum with two-side drop/rise as v37 pilot',
       'nms':'original chronological >=10 physical-frame spacing; no score-based gap change',
       'coordinates':'original official observed ball xy at the selected frame; no new coordinate reconstruction',
       'geometry_gate':'not applied; camera extrinsics unavailable; explicitly the valley-only event ablation',
       'unsupported':'uplifting emits none, all full-video GT remain in scoring; composite retains original baseline; polygon control retains originals as unknown',
       'manual_polygon_control':'only filter original event xy against the closed quadrilateral [0,1,5,4] with zero padding; do not alter original timing/gap/coordinates',
       'composite':'all original events protected; add qualified raw valleys only if >=10 frames from every original and earlier new candidates; original anchors have no new polygon filtering',
       'scoring':'same frozen scorer +/-1 frame and 50px one-to-one; 25*F1 per angle; no FPS/total100 claim for cached run',
       'timing':'backend + video timestamp read only; no end-to-end runtime points',
       'seed':20261014,'torch_threads':4,'sources':source,
       'evaluation_files':{k:{'path':str(x),'sha256':sha(x)} for k,x in {
           'manifest':MANIFEST,
           'gt':ROOT/'work/local_improvement_20261013/inputs/gt_public.jsonl',
           'scorer':ROOT/'work/local_improvement_20261013/code/frozen_scorer.py'}.items()},
       'hashes':{str(x):sha(x) for x in [Path(__file__),UP/'code/backend.py',UP/'upstream/uplifting/model.py',UP/'weights/official_uplifting_ours.pt']}}
    dump(BASE/'protocols/public_pilot.json',cfg)
    print(json.dumps({'frozen':True,'protocol_sha256':sha(BASE/'protocols/public_pilot.json'),'supported':sum(v['status']=='supported' for v in td.values()),'total':len(td)}),flush=True)


def select(candidates,anchors=None):
    new=[];decisions=[]
    for c in sorted(candidates,key=lambda x:x['frame_id']):
        blocked=[] if anchors is None else [a['frame_id'] for a in anchors if abs(a['frame_id']-c['frame_id'])<10]
        if not c['height_pass'] or not c['table_xy_pass']:decision='evidence_gate'
        elif blocked:decision='protected_original_anchor'
        elif new and c['frame_id']-new[-1]['frame_id']<10:decision='original_min_gap10'
        else:
            decision='emitted';new.append({k:c[k] for k in ('frame_id','x','y')})
        decisions.append(dict(frame_id=c['frame_id'],decision=decision,blocked_by=blocked))
    out=new if anchors is None else sorted([dict(a) for a in anchors]+new,key=lambda x:x['frame_id'])
    return {'events':out,'additions':new if anchors is not None else [],'decisions':decisions}


def run():
    cfg=read(BASE/'protocols/public_pilot.json');pp=BASE/'protocols/public_pilot.json'
    for p,h in cfg['hashes'].items():assert sha(p)==h,p
    assert sha(TABLES)==cfg['manual_table_inputs']['sha256']
    td={v['video_id']:v for v in read(TABLES)['videos']}
    torch.set_num_threads(4);torch.manual_seed(20261014);start=time.perf_counter();model,info=load_backend()
    allpreds={a:[] for a in ARMS};results=[]
    for vid,source in cfg['sources'].items():
        meta=source['meta'];inputs=source['inputs']
        for x in inputs.values():assert sha(x['path'])==x['sha256'],x['path']
        tr=rows(inputs['track']['path']);orig=read(inputs['events']['path'])['events'];tab=td[vid]
        assert len(tr)==meta['n_frames'] and all(t['frame_id']==i for i,t in enumerate(tr))
        for e in orig:assert all(e[a]==tr[e['frame_id']][a] for a in ('x','y'))
        r={'video_id':vid,'table_status':tab['status'],'table_reason':tab.get('reason'),
           'frames':meta['n_frames'],'manual_table_entry':tab,'candidates':[],'windows':[],
           'input_source':source,'protocol_sha256':sha(pp)}
        if tab['status']=='supported':
            tb=np.array(tab['table_xy_px'],float);visibility=np.array(tab['visibility'],float)
            assert tb.shape==(13,2) and visibility.shape==(13,) and np.isfinite(tb).all()
            assert all(visibility[i]==1 for i in [0,1,4,5])
            cap=cv2.VideoCapture(inputs['video']['path']);pts=[]
            while True:
                ok,frame=cap.read()
                if not ok:break
                pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000.)
                assert frame.shape[:2]==(meta['height'],meta['width'])
            cap.release();pts=np.array(pts)
            assert len(pts)==meta['n_frames'] and np.all(np.diff(pts)>0)
            r['source_pts_s']=pts.tolist()
            fs=[i for i,t in enumerate(tr) if t['visible'] and t['confidence']>=.75]
            begin=time.perf_counter()
            for f in fs:
                ff=[g for g in fs if abs(pts[g]-pts[f])<=.16+1e-9]
                k=ff.index(f);w={'center':f,'frames':ff}
                if len(ff)<5 or k<2 or len(ff)-k-1<2:
                    w['status']='unknown_insufficient_points';r['windows'].append(w);continue
                xy=np.array([[tr[g]['x'],tr[g]['y']] for g in ff])
                pos,spin=predict(model,xy,pts[ff],tb,resolution=(meta['width'],meta['height']),visibility=visibility)
                old=world_to_old(pos);z=old[:,2]-.02
                valley=bool(z[k]-z[k-2]<0<z[k+2]-z[k] and z[k]<=z[k-1] and z[k]<z[k+1])
                w.update(status='inferred',z_bottom_m=z.tolist(),old_world_m=old.tolist(),center_is_valley=valley)
                r['windows'].append(w)
                if valley:
                    r['candidates'].append(dict(frame_id=f,x=tr[f]['x'],y=tr[f]['y'],z_bottom_m=float(z[k]),
                        old_xyz_m=old[k].tolist(),height_pass=bool(abs(z[k])<=.05),
                        table_xy_pass=bool(0<=old[k,0]<=1.525 and 0<=old[k,1]<=2.74),evidence_frames=ff))
            r['backend_seconds']=time.perf_counter()-begin
            quad=tb[[0,1,5,4]].astype(np.float32)
            polygon=[];pa=[]
            for e in orig:
                inside=cv2.pointPolygonTest(quad,(float(e['x']),float(e['y'])),False)>=0
                pa.append(dict(event=e,inside=inside))
                if inside:polygon.append(e)
            r['polygon_control_decisions']=pa
        else:
            r['backend_seconds']=0.;r['source_pts_s']=None;polygon=[dict(e) for e in orig]
            r['polygon_control_decisions']=[dict(event=e,inside=None,state='unsupported_keep_unknown') for e in orig]
        r['arms']={'official_reference':{'events':orig},'official_manual_table_post':{'events':polygon},
           'uplifting_valley':select(r['candidates']),'official_plus_uplifting':select(r['candidates'],orig)}
        for arm,obj in r['arms'].items():
            for e in obj['events']:
                assert e['x']==tr[e['frame_id']]['x'] and e['y']==tr[e['frame_id']]['y']
                allpreds[arm].append({'video_id':vid,**e})
        path=BASE/'runs/public'/f'{vid}.json';dump(path,r)
        results.append({'video_id':vid,'path':str(path),'sha256':sha(path),'status':tab['status'],
            'inferred_windows':sum(w['status']=='inferred' for w in r['windows']),
            'counts':{arm:len(obj['events']) for arm,obj in r['arms'].items()},'backend_seconds':r['backend_seconds']})
        print(json.dumps(results[-1],ensure_ascii=False),flush=True)
    preds={}
    for arm,ev in allpreds.items():
        path=BASE/'runs/public'/f'{arm}.jsonl'
        with path.open('x') as f:
            for e in ev:f.write(json.dumps(e,ensure_ascii=False)+'\n')
        preds[arm]={'path':str(path),'sha256':sha(path),'events':len(ev)}
    dump(BASE/'runs/public_receipt.json',{'status':'complete','created_at':now(),'protocol_sha256':sha(pp),'results':results,
       'predictions':preds,'torch_version':torch.__version__,'model_info':info,'parsed_GT_records':False,
       'elapsed_seconds':time.perf_counter()-start,'timing_scope':cfg['timing'],'all15_videos_accounted_for':True})
    print(json.dumps({'complete':True,'elapsed_s':time.perf_counter()-start,'prediction_counts':{a:len(e) for a,e in allpreds.items()}}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['freeze','run']);args=ap.parse_args()
    if args.mode=='freeze':freeze()
    else:run()

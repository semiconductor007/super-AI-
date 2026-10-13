"""Frozen image geometry applied to one verified historical paired batch.

No detector/model calls. Output is a geometry-reference potential, not inference.
"""
import argparse, hashlib, importlib.util, json, math, sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
OLD=ROOT/'experiments/20261013_e06_official_trial'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True);ap.add_argument('--run-id',required=True);args=ap.parse_args()
    assert Path(args.run_id).name==args.run_id and args.run_id not in ('.','..')
    out=EXP/'runs'/args.run_id;out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),training_runs=0,model_forwards=0,server_access=False,full_inference_fps=None)
    dump(out/'run_status.json',status)
    try:
        frozen=load(EXP/'analysis/regions_frozen.json')
        assert sha(EXP/'analysis/image_regions.json')==frozen['regions_sha256']
        assert sha(EXP/'protocol.json')==frozen['protocol_sha256']
        assert sha(EXP/'runs/image_only_v1/input_identity.json')==frozen['image_identity_sha256']
        inputs={}
        receipt=load(OLD/'analysis/result_receipt_full_v003.json')['files']
        for rel,v in receipt.items():
            p=OLD/rel;assert sha(p)==v['sha256'],rel;inputs[str(p)]=v['sha256']
        lock=load(OLD/'versions/v001/source_manifest.json')
        for rel,h in lock['version_sources'].items():assert sha(OLD/'versions/v001'/rel)==h,rel
        scorer=args.code_root/'experiments/blurball_20260929/code/scoring/score.py'
        assert sha(scorer)==load(OLD/'protocol.json')['data']['scorer_sha256']
        spec=importlib.util.spec_from_file_location('score',scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
        run=OLD/'runs/full_v003';pub=OLD/'versions/v001/participant/pingpang/public_data'
        manifest=load(pub/'manifest.json')['videos'];byid={m['video_id']:m for m in manifest}
        gt=sc.load_events(pub/'gt_public.jsonl',byid,ground_truth=True)
        original=rows(run/'B0/predictions.jsonl');existing=rows(run/'E06_v001/predictions.jsonl')
        orig_score=load(run/'B0/public_score.json');existing_score=load(run/'E06_v001/public_score.json')
        assert sc.evaluate(pub/'manifest.json',pub/'gt_public.jsonl',run/'B0/predictions.jsonl',run/'B0/run_status.json')['scores']==orig_score['scores']
        assert sc.evaluate(pub/'manifest.json',pub/'gt_public.jsonl',run/'E06_v001/predictions.jsonl',run/'E06_v001/run_status.json')['scores']==existing_score['scores']
        regions=load(EXP/'analysis/image_regions.json');all_ledger=[];arms={a:[] for a in ['geometry_nominal','v001_plus_geometry','optimistic_unknown']}
        for m in manifest:
            vid=m['video_id'];d=load(run/f'E06_v001/diagnostics/{vid}_events.json');prior=d['prior']
            assert [dict(video_id=vid,**r['event']) for r in d['decisions']]==[p for p in original if p['video_id']==vid]
            assert [dict(video_id=vid,**r['event']) for r in d['decisions'] if r['kept']]==[p for p in existing if p['video_id']==vid]
            polygons=[np.array(p,np.float32)*3 for p in regions['videos'][vid]['polygons']]
            hull=cv2.convexHull(np.concatenate(polygons)).reshape(-1,2)
            band=regions['boundary_uncertainty_at_1080']*m['height']/1080
            previous=next(r for r in existing_score['per_video'] if r['video_id']==vid)
            line_kind={r['prediction_line']:'TP' for r in previous['matches']}
            line_kind.update({i:'FP' for i in previous['fp_prediction_lines']});line_kind.update({i:'ignored' for i in previous['ignored_prediction_lines']})
            pred_line={tuple(p[k] for k in ('video_id','frame_id','x','y')):i for i,p in enumerate(existing,1)}
            for original_line,p in enumerate(original,1):
                if p['video_id']!=vid:continue
                point=(float(p['x']),float(p['y']))
                sd=float(cv2.pointPolygonTest(hull,point,True))
                inner=min(float(cv2.pointPolygonTest(poly,point,True)) for poly in polygons)
                cls='certainly_outside' if sd < -band else 'certainly_inside' if inner>band else 'unknown'
                distance=max(0.,-sd-band-20.*m['height']/1080)
                penalty=.8*prior['reliability']*min(1.,distance/prior['distance_scale']) if prior['usable'] else 0.
                keep=1.-penalty>=.5
                if keep:arms['geometry_nominal'].append(dict(p))
                key=tuple(p[k] for k in ('video_id','frame_id','x','y'));line=pred_line.get(key)
                if line is not None:
                    kind=line_kind[line]
                    if keep:arms['v001_plus_geometry'].append(dict(p))
                    if kind!='FP' or (cls=='certainly_inside') or (cls=='certainly_outside' and keep):arms['optimistic_unknown'].append(dict(p))
                    all_ledger.append(dict(**p,existing_prediction_line=line,original_prediction_line=original_line,score_kind=kind,
                        geometry_class=cls,signed_possible_hull_distance_px=sd,signed_all_polygons_inside_distance_px=inner,
                        uncertain_band_px=band,outside_distance_after_uncertainty_and_padding_px=distance,
                        prior_usable=prior['usable'],legacy_box_agreement=prior['reliability'],legacy_distance_scale=prior['distance_scale'],
                        nominal_spatial_score=1.-penalty,nominal_keep=keep,visual_review='pending',
                        evidence=f'{vid}_f{p["frame_id"]}.jpg'))
            # Render every retained event, including TP and ignored, for safety review.
            events=[r for r in all_ledger if r['video_id']==vid]
            target={r['frame_id']:r for r in events};images={}
            cap=cv2.VideoCapture(str(EXP/f'runs/image_only_v1/{vid}.mp4'));fid=-1
            while True:
                ok,frame=cap.read()
                if not ok:break
                fid+=1
                if fid in target:
                    image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));image.save(out/f'{vid}_f{fid}.jpg',quality=95)
                    im=image.resize((640,360));dr=ImageDraw.Draw(im)
                    dr.line([tuple(v/3) for v in hull]+[tuple(hull[0]/3)],fill='#ffff00',width=2)
                    p=target[fid];x,y=p['x']/3,p['y']/3
                    dr.ellipse((x-5,y-5,x+5,y+5),outline='#ff3030',width=3)
                    images[fid]=im
            cap.release();assert set(images)==set(target)
            sheet=Image.new('RGB',(1920,390*math.ceil(len(events)/3)),'#202020');dr=ImageDraw.Draw(sheet)
            for i,r in enumerate(events):
                x=(i%3)*640;y=(i//3)*390;sheet.paste(images[r['frame_id']],(x,y+30))
                dr.text((x+5,y+5),f'{vid} f{r["frame_id"]} {r["score_kind"]} {r["geometry_class"]} keep={r["nominal_keep"]}',fill='white')
            sheet.save(out/f'{vid}_events.png')
        reports={}
        for arm,pred in arms.items():
            # Correct counts after matching. No reused speed claims for synthetic outputs.
            byvid={vid:[dict(p,_line=i) for i,p in enumerate(pred,1) if p['video_id']==vid] for vid in byid}
            scores=[dict(video_id=m['video_id'],angle=m['angle'],**sc.score_events(byvid[m['video_id']],gt[m['video_id']])) for m in manifest]
            perangle=[]
            for angle in sc.ANGLES:
                subset=[r for r in scores if r['angle']==angle]
                c={k:sum(r[k] for r in subset) for k in ('tp','fp','fn')}
                perangle.append(dict(angle=angle,**sc.prf(**c)))
            accuracy=sum(25*r['f1'] for r in perangle)
            reports[arm]=dict(accuracy_out_of_75=accuracy,delta_from_v001=accuracy-existing_score['scores']['accuracy_out_of_75'],
                aggregate={k:sum(r[k] for r in scores) for k in ('tp','fp','fn')},per_angle=perangle,per_video=scores)
            with (out/f'{arm}_predictions.jsonl').open('x',encoding='utf8') as f:
                for p in pred:f.write(json.dumps(p,ensure_ascii=False)+'\n')
        clear=[r for r in all_ledger if r['score_kind']=='FP' and r['geometry_class']=='certainly_outside' and not r['nominal_keep']]
        lost=[r for r in all_ledger if r['score_kind']=='TP' and not r['nominal_keep']]
        n=reports['geometry_nominal']
        summary=dict(scope='image-defined geometric reference potential on reused public15, not runtime performance or hidden upper bound',
            baseline=dict(accuracy_out_of_75=orig_score['scores']['accuracy_out_of_75'],aggregate=orig_score['aggregate_event_metrics']),
            existing=dict(accuracy_out_of_75=existing_score['scores']['accuracy_out_of_75'],aggregate=existing_score['aggregate_event_metrics']),
            classification={k:dict(Counter(r['geometry_class'] for r in all_ledger if r['score_kind']==k)) for k in ('TP','FP','ignored')},
            clear_additional_rejections=clear,matched_events_removed=lost,reports=reports,
            provisional_gate=dict(clear_FP=len(clear),clips=sorted({r['video_id'] for r in clear}),nominal_gain=n['delta_from_v001'],matched_removed=len(lost),
                pass_numerical=len(clear)>=3 and len({r['video_id'] for r in clear})>=2 and n['delta_from_v001']>=.5 and len(lost)==0,
                visual_review_required=True))
        dump(out/'ledger.json',all_ledger);dump(out/'summary.json',summary)
        inputs.update({str(scorer):sha(scorer),str(pub/'manifest.json'):sha(pub/'manifest.json'),str(pub/'gt_public.jsonl'):sha(pub/'gt_public.jsonl'),str(EXP/'analysis/image_regions.json'):sha(EXP/'analysis/image_regions.json')})
        dump(out/'input_identity.json',inputs)
        status.update(status='ok',exit_code=0,finished_at=now(),events=len(all_ledger),residual_FP=sum(r['score_kind']=='FP' for r in all_ledger),qualification='awaiting visual review')
        dump(out/'run_status.json',status);(out/'exit_code.txt').write_text('0\n',encoding='utf8')
        print(json.dumps(dict(classification=summary['classification'],gate=summary['provisional_gate'],arm_metrics={k:dict(accuracy=v['accuracy_out_of_75'],aggregate=v['aggregate']) for k,v in reports.items()}),ensure_ascii=False))
    except Exception:
        status.update(status='failed',exit_code=1,finished_at=now());dump(out/'run_status.json',status);(out/'exit_code.txt').write_text('1\n',encoding='utf8');raise

if __name__=='__main__':main()

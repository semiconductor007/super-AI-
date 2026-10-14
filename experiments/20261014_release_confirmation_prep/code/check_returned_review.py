"""Check delivered review identity/schema; never certify visual truth or score."""
import argparse,hashlib,json,math
from pathlib import Path
from datetime import datetime,timezone,timedelta

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists(): ap.error('new output required')
    exp=a.workspace/'experiments/20261014_release_confirmation_prep'
    incoming=a.workspace/'标注可行性复核_2段_复核结果_20261014'
    r=read(incoming/'review_result.json');freeze=read(incoming/'phase1_freeze.json');stage2=read(incoming/'stage2_open_receipt.json')
    checks=[]
    def check(name,ok):
        checks.append({'check':name,'passed':bool(ok)})
        if not ok: raise ValueError(name)
    check('purpose',r['purpose']=='independent visual feasibility review, not scoring GT')
    check('reported_no_predictions',r['model_predictions_seen'] is False)
    check('reported_draft_blind_primary_pass',r['draft_seen_before_independent_pass'] is False)
    for item in freeze['frozen_files']:
        p=(incoming/item['path']).resolve()
        check('frozen_path_in_delivery',p.is_relative_to(incoming.resolve()))
        check('frozen_hash:'+item['path'],sha(p)==item['sha256'])
    check('stage2_links_phase1',stage2['first_phase_freeze_sha256']==sha(incoming/'phase1_freeze.json'))
    for item in stage2['files']:
        p=(incoming/item['path']).resolve();check('stage2_path_in_delivery',p.is_relative_to(incoming.resolve()))
        check('stage2_returned_hash:'+item['path'],sha(p)==item['sha256'])
        original=exp/'analysis/pilot_annotation_draft.json' if item['path'].endswith('pilot_annotation_draft.json') else exp/'runs/pilot_views_v001/details'/p.name
        check('stage2_original_hash:'+p.name,sha(original)==item['sha256'])
    clips=[]
    for c in r['clips']:
        mid=c['clip'];n,fps={'match3':(150,30),'match4':(250,50)}[mid]
        v=incoming/'input_stage1/videos'/f'{mid}_000.mp4';original=exp/'runs/source_previews_v001'/v.name
        check(mid+':video_same_bytes',sha(v)==sha(original))
        mapping=read(incoming/'input_stage1/frame_map'/f'{mid}.json')
        check(mid+':map_same',mapping==read(exp/'runs/pilot_views_v001'/mid/'frame_map.json'))
        check(mid+':declared_full_native_coverage',c['native_frames_reviewed']==list(range(n)) and c['complete_pass_finished'] is True)
        check(mid+':native_format',c['native_fps']==fps and c['image_size']==[1920,1080])
        widths=[];supported=0;points=0
        for event in c['events']:
            lo,hi=event['native_frame_interval_inclusive'];check(mid+':event_interval',0<=lo<=hi<n)
            check(mid+':event_map',event['frame_map_samples_with_native_id_in_interval']==[x for x in mapping if lo<=x['native_frame_id']<=hi])
            check(mid+':no_arbitrary_single_frame',event.get('single_input_gt_frame') is None)
            supported+=event['classification']=='table_contact'
            if event['contact_xy'] is not None:
                x,y=event['contact_xy'];box=event['position_bounds'];check(mid+':point_bounds',all(math.isfinite(v) for v in [x,y]+box) and 0<=box[0]<=x<=box[2]<1920 and 0<=box[1]<=y<=box[3]<1080);points+=event['classification']=='table_contact'
            if event['classification']=='table_contact': widths.append({'id':event['id'],'native_interval':[lo,hi],'width_in_target_frames':(hi-lo)*25/fps,'has_position':event['contact_xy'] is not None})
        for u in c['unknown_intervals']:
            lo,hi=u['native_frame_interval_inclusive'];check(mid+':unknown_interval',0<=lo<=hi<n)
        clips.append({'clip':mid,'video_sha256':sha(v),'native_frames_declared_reviewed':n,'supported_contact_candidates':supported,'supported_candidates_with_estimated_position':points,'unknown_intervals':len(c['unknown_intervals']),'all_contacts_covered':c['all_contacts_covered'],'candidate_intervals':widths})
    out={'checked_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'review_directory':str(incoming.relative_to(a.workspace)),'review_sha256':sha(incoming/'review_result.json'),'report_sha256':sha(incoming/'独立复核.md'),'reviewer_model_user_report':'Astra Ultra; human user stated this in current chat','reviewer_model_from_file':r['model_and_reasoning_if_known'],'checks':checks,'clips':clips,'source_identity_and_schema_verified':True,'visual_truth_certified':False,'review_execution_order_independently_proven':False,'score_allowed':False,'formal_8s_media_qualified':False,'training_154_file_read':False,'notes':['Freeze hashes and receipt consistency do not prove who viewed which image or independently prove execution order.','13 support candidates, 12 estimated points and 10 unknown intervals do not form complete scoring GT.','No model outputs examined; visual point ranges remain uncalibrated estimates.']}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:out[k] for k in ['source_identity_and_schema_verified','score_allowed','clips']},ensure_ascii=False))

if __name__=='__main__':main()

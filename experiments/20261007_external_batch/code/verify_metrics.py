"""Small adversarial checks of the missing-label policy and cross-video aggregation."""
import argparse,importlib.util,json
from pathlib import Path
from metrics import score_video,aggregate,timing_capacity
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scorer',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    spec=importlib.util.spec_from_file_location('fixed_scorer',a.scorer);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
    checks=[]
    known=dict(frame_id=10,x=10,y=10,valid=True);unknown=dict(frame_id=11,x=None,y=None,valid=False)
    def p(f,x,line):return dict(frame_id=f,x=x,y=10,_line=line)
    r=score_video([p(10,10,1),p(12,999,2)],[known,unknown],s)
    assert r['primary_known_coordinate_gt']['tp']==1 and r['primary_known_coordinate_gt']['fp']==0 and r['primary_known_coordinate_gt']['neutral_prediction_lines']==[2]
    assert r['unmasked_sensitivity']['fp']==1 and r['timing_all_gt']['tp']==2;checks.append('Missing spatial label never interpolated; primary valid matching has priority over unknown-time neutralization')
    r=score_video([p(10,999,1),p(20,999,2)],[known,unknown],s)
    assert r['primary_known_coordinate_gt']['fn']==1 and r['primary_known_coordinate_gt']['fp']==1 and r['timing_all_gt']['tp']==1;checks.append('Near-unknown prediction neutralized only locally; far prediction remains FP and known GT remains FN')
    r=score_video([p(10,10,1)],[known,dict(known,frame_id=11)],s)
    assert r['primary_known_coordinate_gt']['tp']==1 and r['primary_known_coordinate_gt']['fn']==1;checks.append('One prediction cannot match two GT events')
    empty=score_video([],[],s);assert empty['primary_known_coordinate_gt']['f1']==0;checks.append('Empty output / empty GT defined without NaN')
    # Same frame and coordinates in different videos must not be joined.
    a1=score_video([p(10,10,1)],[],s);a2=score_video([],[known],s)
    combined=aggregate([a1,a2]);assert combined['primary_known_coordinate_gt']['tp']==0 and combined['primary_known_coordinate_gt']['fp']==1 and combined['primary_known_coordinate_gt']['fn']==1
    checks.append('Per-video aggregation prevents a prediction in one video matching another video GT')
    assert timing_capacity([dict(frame_id=10),dict(frame_id=13)],100)==1
    assert timing_capacity([dict(frame_id=10),dict(frame_id=14)],100)==2
    checks.append('Spacing capacity uses tolerance windows rather than blindly counting short GT gaps')
    a.output.write_text(json.dumps(dict(status='ok',checks=checks,GPU_runs=0,training_runs=0),indent=2)+'\n',encoding='utf-8',newline='\n')
    print('6 metric policy checks passed')
if __name__=='__main__':main()

"""Label and source-camera diagnostics before any new model outputs."""
import argparse,json,zipfile
from pathlib import Path
from fractions import Fraction
from collections import Counter
from acquire import dump
from metrics import timing_capacity
EXP=Path(__file__).resolve().parents[1]
def nearest(n):return (2*n.numerator+n.denominator)//(2*n.denominator)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    inv=json.loads((EXP/'source_inventory.json').read_text());native=json.loads((EXP/'analysis/native_video_receipts.json').read_text())
    by_id={r['test_id']:r for r in native['videos']};rows=[];windows={}
    for r in inv['videos']:
        i=r['test_id'];n=by_id[i]['probe']['frames'];target_n=(n*25+119)//120
        frames=[min(nearest(Fraction(f*25,120)),target_n-1) for f in r['bounce_frames']]
        with zipfile.ZipFile(a.root/'datasets/openttgames'/('test_'+str(i))/('test_'+str(i)+'.zip')) as z:events=json.loads(z.read('events_markup.json'))
        windows['opentt_test'+str(i)+'_25fps']=dict(radius_frames=25,frames=sorted({min(nearest(Fraction(int(f)*25,120)),target_n-1) for f,kind in events.items() if kind in ['bounce','net']}),
                meaning='Neighborhood of supplied positive event annotations, not an adjudicated active-rally mask; main evaluation still uses the complete video')
        cap=timing_capacity([dict(frame_id=f) for f in frames],target_n,6)
        rows.append(dict(test_id=i,duration_seconds=n/120,native_frames=n,prepared_frames=target_n,bounces=len(frames),
                         valid_coordinate_gt=len(frames)-len(r['invalid_native_bounce_coordinates']),missing_native_coordinate_frames=r['invalid_native_bounce_coordinates'],
                         same_target_frame_counts={str(f):c for f,c in Counter(frames).items() if c>1},
                         adjacent_target_gaps_under6=[b-a for a,b in zip(frames,frames[1:]) if b-a<6],
                         optimistic_time_capacity_with_nms_gap6=cap,minimum_unmatchable_under_spacing=len(frames)-cap))
    result=dict(videos=rows,total_native_frames=sum(r['native_frames'] for r in rows),total_prepared_frames=sum(r['prepared_frames'] for r in rows),
                total_duration_seconds=sum(r['duration_seconds'] for r in rows),all_bounces=212,valid_coordinate_gt=210,
                provisional_visual_groups={'blue_curtain_yellow_floor':[1,3,4,5,6],'brown_floor_liga_pro_background':[7]},
                source_group_basis='First/middle/last annotated bounce source frames inspected; visual venue/camera clues only, match identity and full-footage overlap not proved',
                model_predictions_seen=False)
    dump(EXP/'analysis/label_statistics.json',result);dump(EXP/'analysis/event_windows.json',windows);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

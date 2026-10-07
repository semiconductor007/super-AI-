"""Check publisher test overlap by moving ball-coordinate sequences, not model scores."""
import argparse,json,zipfile,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from acquire import dump
EXP=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    registry=defaultdict(list);pairs=defaultdict(list);counts={}
    for i in range(1,8):
        zpath=a.root/'datasets/openttgames'/('test_'+str(i))/('test_'+str(i)+'.zip')
        with zipfile.ZipFile(zpath) as z:ball=json.loads(z.read('ball_markup.json'))
        points={int(f):(p['x'],p['y']) for f,p in ball.items() if 0<=p.get('x',-1)<1920 and 0<=p.get('y',-1)<1080}
        n=0
        for fid in sorted(points):
            if not all(fid+j in points for j in range(5)):continue
            seq=[points[fid+j] for j in range(5)]
            if len(set(seq))<4 or abs(seq[-1][0]-seq[0][0])+abs(seq[-1][1]-seq[0][1])<10:continue
            key=hashlib.sha256(json.dumps(seq,separators=(',',':')).encode()).hexdigest();n+=1
            for previous,previous_fid in registry[key]:
                if previous!=i:pairs[(previous,i)].append(dict(first_frame=previous_fid,second_frame=fid,offset=fid-previous_fid))
            registry[key].append((i,fid))
        counts[str(i)]=n
    result=dict(method='Exact5 consecutive native-frame coordinate pairs, at least4 distinct positions and motion>=10px, valid positions only',
                sequences_checked=counts,matching_pairs=[dict(videos=list(pair),matching_windows=len(hits),offset_counts=dict(Counter(str(h['offset']) for h in hits)),examples=hits[:8]) for pair,hits in sorted(pairs.items())],
                pilot_test2_included_for_overlap_check=True,model_predictions_seen=False,
                limitations='No matching windows is not proof of unseen pretraining or no differently annotated/reencoded overlap. Coordinate-window matches are clues requiring direct frame verification; no automatic source identity claim.')
    dump(EXP/'analysis/overlap_screen.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

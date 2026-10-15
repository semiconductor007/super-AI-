"""First six failed calibration queries, true and wrong top matches, unchanged protocol."""
import argparse,json,pathlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    features=np.load(a.retrieval/'calibration_embeddings.npz')['features']; paths=json.loads((a.retrieval/'crop_paths.json').read_text(encoding='utf-8'))
    pi={p:i for i,p in enumerate(paths)}; queries=json.loads((a.data/'calibration_queries.json').read_text(encoding='utf-8'))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16); samples=[]
    for q in queries:
        ids=np.asarray([pi[p] for p in q['gallery']]); sims=np.sum(features[ids]*features[pi[q['query']]],axis=1)
        labels=np.asarray(q['gallery_track_ids']); top=int(np.argmax(sims))
        if labels[top]==q['track_id']: continue
        positive=np.flatnonzero(labels==q['track_id']); best=int(positive[np.argmax(sims[positive])])
        samples.append({'video_id':q['video_id'],'query_id':q['track_id'],'query':q['query'],
            'wrong':q['gallery'][top],'wrong_id':int(labels[top]),'wrong_similarity':float(sims[top]),
            'positive':q['gallery'][best],'positive_similarity':float(sims[best])})
        if len(samples)==6: break
    for page in range((len(samples)+2)//3):
        sheet=Image.new('RGB',(720,980),'white'); draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(samples[page*3:page*3+3]):
            y=j*325; draw.text((6,y),r['video_id']+f' / query ID{r["query_id"]}',font=font,fill='black')
            for k,(label,path) in enumerate([(f'查询 ID{r["query_id"]}',r['query']),(f'误匹配ID{r["wrong_id"]} {r["wrong_similarity"]:.3f}',r['wrong']),(f'同人候选 {r["positive_similarity"]:.3f}',r['positive'])]):
                x=k*240; draw.text((x+5,y+24),label,font=font,fill='black'); sheet.paste(Image.open(path),(x+50,y+54))
        sheet.save(a.output/f'failed_queries_{page+1}.jpg',quality=94)
    (a.output/'cases.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['data','retrieval','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())

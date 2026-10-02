"""Inspect public event/ball annotations only; do not download videos or train."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION='36471a76b969a0340df59258a813bf8214e68e7c'
REPOSITORY='https://github.com/moamal01/table_tennis_data'
BASE=f'https://raw.githubusercontent.com/moamal01/table_tennis_data/{REVISION}/'


def fetch(path, cache):
    destination=cache/path
    if destination.exists():raw=destination.read_bytes()
    else:
        request=urllib.request.Request(BASE+path,headers={'User-Agent':'AIPlus-supervision-audit'})
        with urllib.request.urlopen(request,timeout=25) as response:raw=response.read(2_000_001)
        if len(raw)>2_000_000:raise ValueError('Annotation size exceeds inspection limit')
        json.loads(raw)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(raw)
    return json.loads(raw),dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def event_kind(value):
    if value=='bounce':return 'bounce'
    if isinstance(value,str) and value.split(' ')[0].startswith(
            ('left_forehand_','right_forehand_','left_backhand_','right_backhand_')):return 'racket'
    return 'other'


def inspect_pair(spec,cache):
    group,index=spec
    event_name=f'game_{index}' if group=='train' else f'test_{index}'
    ball_name=f'train_{index}' if group=='train' else f'test_{index}'
    annotations,event_source=fetch(f'data/raw/game_data/{group}/{event_name}.json',cache)
    balls,ball_source=fetch(f'data/raw/ball_data/{group}/{ball_name}.json',cache)
    visible={int(fid):xy for fid,xy in balls.items()
             if isinstance(xy,dict) and xy.get('x',-1)>=0 and xy.get('y',-1)>=0}
    counts=dict(bounce=0,racket=0,other=0)
    contexts=[];center_observed=0
    for fid,label in annotations.items():
        kind=event_kind(label);counts[kind]+=1
        if kind=='other':continue
        center=int(fid);center_observed+=int(center in visible)
        # Sampling grid for the proposed 0.48-second head. 120fps is the
        # publisher's stated rate; original video PTS has NOT been decoded.
        queries=[round(center+offset*.04*120) for offset in range(-6,7)]
        contexts.append(sum(q in visible for q in queries))
    return dict(video=event_name,publisher_split=group,event_counts=counts,
                ball_rows=len(balls),visible_ball_rows=len(visible),
                ball_annotation_max_frame=max(map(int,balls),default=-1),
                contact_centers_with_ball_row=center_observed,
                sampled_context_positions=13,
                full_048s_context_contacts=sum(n==13 for n in contexts),
                mean_observed_context_fraction=sum(contexts)/(13*len(contexts)) if contexts else 0,
                sources=[event_source,ball_source])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path);args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve previous inspection; use another output')
    cache=args.output.parent/'external_supervision/raw'
    specs=[('train',i) for i in range(1,6)]+[('test',i) for i in range(1,8)]
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(lambda s:inspect_pair(s,cache),specs))
    total={kind:sum(r['event_counts'][kind] for r in rows) for kind in ['bounce','racket','other']}
    result=dict(repository=REPOSITORY,revision=REVISION,event_counts=total,videos=rows,
                fps=120,fps_evidence='Publisher README; actual video PTS unverified',
                license='CC BY-NC-SA 4.0; competition/derived-weight suitability not established',
                publisher_test_used_for_training=False,video_downloads=0,training_runs=0,
                decision='Metadata candidate only: source timing, sparse ball context, domain transfer and license need resolution')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(event_counts=total,videos=len(rows),video_downloads=0,training_runs=0,
                         full_048s_context_contacts=sum(r['full_048s_context_contacts'] for r in rows)),indent=2))


if __name__=='__main__':main()

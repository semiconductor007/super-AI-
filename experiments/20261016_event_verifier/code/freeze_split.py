"""Conservative camera-family grouping, decided without model predictions."""
import hashlib
from collections import Counter
from common import EXP,read,dump,sha,now

def main():
    target=EXP/'analysis/split.json'
    if target.exists():raise FileExistsError(target)
    dataset=read(EXP/'prepared/dataset.json');videos=dataset['videos']
    # Over-merging similar broadcast domains is conservative; this is not
    # evidence of exact match/venue identity. Numeric folders alone are weaker.
    families=[['00','14','18','23','24'],['01','15','16'],['02','03','04'],['06','07','08','12'],['17','20'],
              ['05'],['09'],['10'],['11'],['13'],['19'],['21'],['22']]
    assert sorted(g for family in families for g in family)==sorted(set(v['group'] for v in videos))
    records=[]
    for family in families:
        rows=[v for v in videos if v['group'] in family]
        name='family_'+'_'.join(family);tie=hashlib.sha256(('20261016:'+name).encode()).hexdigest()
        records.append(dict(family=name,groups=family,video_ids=sorted(v['video_id'] for v in rows),count=len(rows),tie=tie))
    roles=['train','development','confirmation'];ratios=[.6,.2,.2];assigned={r:[] for r in roles};counts={r:0 for r in roles}
    for record in sorted(records,key=lambda r:(-r['count'],r['tie'])):
        role=max(roles,key=lambda role:((154*ratios[roles.index(role)]-counts[role])/(154*ratios[roles.index(role)]),-roles.index(role)))
        assigned[role].append(record);counts[role]+=record['count']
    out=dict(created_at=now(),dataset_sha256=sha(EXP/'prepared/dataset.json'),method='descending family size; largest relative remaining quota; deterministic SHA tie',
        seed=20261016,split_ratios=ratios,families=assigned,counts=counts,
        scene_review='25 first-clip groups at first/middle/last frame; broad similar red/grey broadcasts deliberately merged; not proof all source matches identified',
        independence='Internal group holdout only. Unknown pretraining/E06 overlap; historical groups previously inspected. Not hidden competition validation.')
    for role in roles:
        ids={i for f in assigned[role] for i in f['video_ids']}
        out[role]=sorted(ids)
        ev=[e for v in videos if v['video_id'] in ids for e in v['events'] if e['label_eligible']]
        out[role+'_event_counts']=dict(Counter(e['kind'] for e in ev))
    assert not (set(out['train'])&set(out['development']) or set(out['train'])&set(out['confirmation']) or set(out['development'])&set(out['confirmation']))
    dump(target,out);print(counts)

if __name__=='__main__':main()

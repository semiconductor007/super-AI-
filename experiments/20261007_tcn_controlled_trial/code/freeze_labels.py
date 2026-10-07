"""Materialize the fixed, visually reviewed proxy; never edit raw team exports."""
import copy, hashlib, json, sys
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]; ROOT=EXP.parents[1]
sys.path.insert(0,str(ROOT/'experiments/20261007_team_event_pilot/code'))
from interval_events import assignments, components, frame_set, validate_coverage

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def ranges(ids):
    result=[]
    for i in sorted(ids):
        if result and i==result[-1][1]+1: result[-1][1]=i
        else: result.append([i,i])
    return result

# Decisions after opening every full-frame sheet, then crops listed below.
# Each (kind, a, b) means exactly one event somewhere in that interval.
DECISIONS={
 '03__03_005': ([(2,18,19),(1,20,22),(1,28,30),(2,35,37),(1,42,44),(2,49,51)],[[52,74]],
   '发球自侧触台20-22；球擦网后沿台边跳动无法逐次可靠区分，52-74保留未知。',[(16,39),(48,71)]),
 '08__08_003': ([(2,4,6),(1,7,9),(1,17,19),(2,21,23),(1,30,32),(2,34,36),(1,41,44),(2,45,46),(1,49,51)],[],
   '发球击球较旧3帧晚；补近端接球前41-44触台候选。末次远端挥拍后球持续向外，未确认击球。',[(0,23),(26,37),(38,61)]),
 '11__11_002': ([(2,30,32),(1,33,35),(1,44,46),(2,50,52),(1,62,65),(2,72,74),(1,84,86),(2,89,91),(1,95,97)],[],
   '末次触台后远端未触球，球继续向右离台；未把地面弹跳标为触台。',[(88,111)]),
 '15__15_006': ([(2,6,8),(1,9,11),(1,18,20),(2,22,24),(1,28,30),(2,33,35),(1,39,40)],[],
   '补发球方9-11触台候选，人体遮挡所以不用精确坐标。末次远端扑救未改变球的向外轨迹。',[(4,23),(36,55)]),
 '20__20_002': ([(2,0,4),(1,22,26),(2,38,42),(1,55,58),(2,61,64),(1,82,86),(2,95,99),(1,113,117),(2,120,124),(1,138,142),(2,158,162),(1,175,179),(2,182,186),(1,201,205),(2,221,225),(1,237,241),(2,243,247),(1,260,264),(2,277,281),(1,286,290)],[[300,306]],
   '60fps多球连续往返，接触以短区间保留；最后右侧球落地，300-306拍前重叠是否擦拍未知，不补虚构回球。',[(50,73),(286,309),(310,327)]),
 '21__21_001': ([(2,22,25),(1,32,35),(1,59,61),(2,69,71),(1,90,92),(2,106,109)],[],
   '末次回球沿前缘向下出界，120-142放大未见触台反弹，不补末次触台。',[(120,142)]),
 '22__22_003': ([(2,49,52),(1,58,61),(1,85,88),(2,105,108),(1,125,127),(2,134,136),(1,159,161),(2,162,164),(1,184,187),(2,201,204),(1,225,228),(2,241,244),(1,259,262)],[[268,271]],
   '补此前漏记的左侧184-187触台；末尾截断的击球尝试无法确认，268-271保留未知。',[(175,198)]),
 '24__24_004': ([(2,18,20),(1,21,23),(1,31,34),(2,40,42)],[[47,51]],
   '末球临近左侧台边，未确认触台；47-51边缘邻域保留未知，不靠庆祝推导精确接触帧。',[]),
}

def main():
    protocol=json.loads((EXP/'protocol.json').read_text(encoding='utf-8'))
    source=ROOT/protocol['label_source']; assert sha(source)==protocol['label_sha256']
    src=json.loads(source.read_text(encoding='utf-8')); rows={r['clip_id']:r for r in src['clips']}
    previous_path=ROOT/'experiments/20261007_team_event_pilot/labels/reviewed_subset.json'
    previous=json.loads(previous_path.read_text(encoding='utf-8'))
    reviewed=[]
    for target in protocol['review_targets']:
        cid=target['clip_id']; base=rows[cid]; n=base['frames']
        if cid=='23__23_006':
            r=copy.deepcopy(next(c for c in previous['clips'] if c['clip_id']==cid))
            r['reused_review_path']=previous_path.relative_to(ROOT).as_posix();r['reused_review_sha256']=sha(previous_path)
        else:
            events,unknown,note,crops=DECISIONS[cid]
            ev=[dict(kind=k,a=a,b=b,position=None,timestamp_start=base['timestamps_seconds'][a],timestamp_end=base['timestamps_seconds'][b],timing_quality='interval_candidate_not_exact_GT') for k,a,b in events]
            bg=set(range(n))-frame_set([(e['a'],e['b']) for e in ev],n)-frame_set(unknown,n)
            r=dict(clip_id=cid,assignment=base['assignment'],frames=n,video_sha256=base['video_sha256'],events=ev,unknown_intervals=unknown,background_intervals=ranges(bg),inspected_ranges=[[0,n-1]],note=note,
                   visual_evidence=dict(full_sheets=[[a,min(a+23,n-1)] for a in range(0,n,24)],crop_sheets=crops,source='Existing team package JPEG frames; GT ball rings used for navigation only, not event or model input truth'),
                   reviewer='current agent full visual pass, 2026-10-07',independent_human_verified=False,quality='agent_adjudicated_proxy')
        r['split']=target['split'];r['timestamps_seconds']=base['timestamps_seconds']; validate_coverage(r)
        for c in components(r['events']):assignments(c)
        reviewed.append(r)
    assert len(reviewed)==9
    dump(EXP/'labels/reviewed_holdout.json',dict(source_label_sha256=sha(source),scope=protocol['holdout_scope'],clips=reviewed))
    # Carry three prior full training reviews as explicit overlays; no raw edit.
    overlays={r['clip_id']:r for r in previous['clips'] if rows[r['clip_id']]['split']=='train'}
    training=[]
    for base in src['clips']:
        if base['split']!='train':continue
        r=copy.deepcopy(base)
        if r['clip_id'] in overlays:
            v=overlays[r['clip_id']]
            for key in ('events','unknown_intervals','background_intervals'):r[key]=copy.deepcopy(v[key])
            guard=set()
            for a,b in [(e['a'],e['b']) for e in r['events']]+r['unknown_intervals']:
                guard.update(range(max(0,a-1),min(r['frames'],b+2)))
            r['training_background_intervals']=ranges(frame_set(r['background_intervals'],r['frames'])-guard)
            r['label_quality']='agent_full_review_overlay_primary';r['review_overlay_sha256']=sha(previous_path)
        r['training_weight']=1.0 if r['assignment'] in ('C','E') else protocol['weak_weight']
        r['independent_human_verified']=False
        for c in components(r['events']):assignments(c)
        training.append(r)
    dump(EXP/'labels/training_manifest.json',dict(source_label_sha256=sha(source),source_inventory_sha256=src['source_inventory_sha256'],scope='Primary CE tentative; ABD weak 0.25; no independent human second review; B positive-only',clips=training))
    protocol['reviewed_holdout_sha256']=sha(EXP/'labels/reviewed_holdout.json')
    protocol['training_manifest_sha256']=sha(EXP/'labels/training_manifest.json')
    protocol['inventory_sha256']=src['source_inventory_sha256']
    protocol['training_allowed']=True
    protocol['training_gate']='Server official integrity/environment + Torch gradient smoke + actual A0 full detector extraction must pass first'
    protocol['loss']='Per clip: mean exact joint interval component NLL + mean supervised-background CE, omit absent term; clip weight CE=1, ABD=0.25; unknown excluded; B has no background supervision'
    protocol['training_labels_quality']='Primary CE tentative, not strong GT; three prior reviewed CE training clips overlay; all independent human verification absent'
    dump(EXP/'protocol.json',protocol)
    dump(EXP/'analysis/review_summary.json',dict(reviewed_clips=len(reviewed),frames=sum(r['frames'] for r in reviewed),events=sum(len(r['events']) for r in reviewed),unknown_frames=sum(len(frame_set(r['unknown_intervals'],r['frames'])) for r in reviewed),train_clips=len(training),primary_train_clips=sum(r['assignment'] in ('C','E') for r in training),weak_train_clips=sum(r['assignment'] in ('A','B','D') for r in training),full_review_training_overlays=list(overlays),independent_human_verified=False,server_training_started=False))
if __name__=='__main__':main()

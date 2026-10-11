"""Read-only CPU feasibility probe; no final E03 inference or parameter search.

Loads frozen historical event code and changes two comparisons in memory only.
Counts accessible GT among pre-pose/pre-NMS candidates, never reports them as
final event scores. Model predictions, labels and protected code are not edited.
"""
import ast
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
MIRROR=Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/annotation-interval-20261003')
HIST=ROOT/'experiments/20261008_detector_foundation'

def read(p): return json.loads(p.read_text(encoding='utf8'))
def lines(p): return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def close(p,g): return abs(p['frame_id']-g['frame_id'])<=1 and (p['x']-g['x'])**2+(p['y']-g['y'])**2<=2500
def matchable_gt(pred,gt):
    # GT can be assigned at most one distinct candidate and vice versa.
    owned={}
    def augment(j,seen):
        for i,p in enumerate(pred):
            if i in seen or not close(p,gt[j]):continue
            seen.add(i)
            if i not in owned or augment(owned[i],seen):
                owned[i]=j;return True
        return False
    for j in range(len(gt)):augment(j,set())
    return sorted(set(owned.values()))

class GatePatch(ast.NodeTransformer):
    def __init__(self,first,second):self.first=first;self.second=second;self.count=0
    def visit_Compare(self,node):
        self.generic_visit(node)
        if len(node.comparators)!=1 or ast.unparse(node.comparators[0])!='cfg.min_y_velocity_change':return node
        old=ast.unparse(node.left)
        expr=None
        if self.first and old=='impulse':expr='np.linalg.norm(incoming-outgoing)'
        if self.second and old=='vi[1] - vo[1]':expr='np.linalg.norm(vi-vo)'
        if expr:self.count+=1;node.left=ast.parse(expr,mode='eval').body
        return node

def main():
    started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    protocol=read(HIST/'protocol_v2.json'); receipt=read(HIST/'analysis/result_receipt_full_v2.json')['files']
    used={}
    def verified(rel):
        p=ROOT/rel
        if not p.exists():p=MIRROR/rel
        actual=sha(p)
        expected=protocol['source_hashes'].get(rel) or receipt.get(rel,{}).get('sha256')
        assert expected is not None and actual==expected,(rel,'identity mismatch')
        used[rel]=actual;return p
    bounce=verified('participant/pingpang/participant/bounce_events.py')
    event=verified('participant/pingpang/participant/table_contact_v2/events.py')
    package=types.ModuleType('participant');package.__path__=[str(bounce.parent)];sys.modules['participant']=package
    spec=importlib.util.spec_from_file_location('participant.bounce_events',bounce)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    functions={}
    for name,f,s in [('base',False,False),('first_gate_only',True,False),('both_gates',True,True)]:
        tree=ast.parse(event.read_text(encoding='utf8'));patch=GatePatch(f,s);tree=patch.visit(tree)
        assert patch.count==int(f)+int(s)
        namespace={};exec(compile(ast.fix_missing_locations(tree),str(event),'exec'),namespace)
        functions[name]=namespace['detect_events']
    manifest=read(ROOT/'participant/pingpang/public_data/manifest.json')['videos']
    gt_all=lines(ROOT/'participant/pingpang/public_data/gt_public.jsonl')
    # Bind original official GT rather than relying on a handwritten local copy.
    import zipfile
    with zipfile.ZipFile(ROOT/'participant.zip') as z:
        assert z.read('participant/pingpang/public_data/gt_public.jsonl')==(ROOT/'participant/pingpang/public_data/gt_public.jsonl').read_bytes()
    reports={}
    for arm in ('official_with_ours','trained_with_ours'):
        videos=[]
        for meta in manifest:
            vid=meta['video_id'];rel=f'experiments/20261008_detector_foundation/runs/full_v2/{arm}_public'
            track=lines(verified(rel+f'/diagnostics/{vid}_track.jsonl'))
            saved=read(verified(rel+f'/diagnostics/{vid}_events.json'))
            gt=[g for g in gt_all if g['video_id']==vid and g['valid']]
            diag=saved['diagnostics'];bounds=diag['table_bounds']
            assert [p['frame_id'] for p in track]==list(range(meta['n_frames']))
            arr=np.array([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in track])
            captures={}
            for name,fn in functions.items():
                candidates=[]
                def capture(rows):candidates.extend(rows);return rows,{}
                _,d=fn(arr,bounds,'independent_wrists',capture)
                if name=='base':
                    for key in ('candidates','removed_outlier_frames','interpolated_frames','rejected_outside_table','rejected_independent_support'):
                        assert d[key]==diag[key],(arm,vid,key,d[key],diag[key])
                captures[name]=candidates
            base_ids={p['frame_id'] for p in captures['base']}
            relaxed_ids={p['frame_id'] for p in captures['both_gates']}
            assert base_ids<=relaxed_ids
            final_matched=matchable_gt(saved['events'],gt)
            base_possible=matchable_gt(captures['base'],gt)
            first_possible=matchable_gt(captures['first_gate_only'],gt)
            both_possible=matchable_gt(captures['both_gates'],gt)
            poses=diag['candidate_filter']['poses']
            missing=sorted(relaxed_ids-{int(x) for x in poses})
            opportunities=[]
            for j,g in enumerate(gt):
                before=[p for p in captures['base'] if close(p,g)]
                after=[p for p in captures['both_gates'] if close(p,g)]
                if not before and after:
                    opportunities.append(dict(gt=g,new_candidate_frames=[p['frame_id'] for p in after],
                        pose_cache_missing=[p['frame_id'] for p in after if str(p['frame_id']) not in poses]))
            videos.append(dict(video_id=vid,angle=meta['angle'],valid_gt=len(gt),final_baseline_matched=len(final_matched),
                candidates={name:len(c) for name,c in captures.items()},
                accessible_gt={'base':len(base_possible),'first_gate_only':len(first_possible),'both_gates':len(both_possible)},
                new_candidate_frames=sorted(relaxed_ids-base_ids),missing_pose_frames=missing,
                newly_accessible_gt=opportunities,
                relaxed_raw_old_scores_below_zero=sum(p['score']<0 for p in captures['both_gates']),
                final_output_for_relaxed_gate=None))
        summary=dict(valid_gt=sum(v['valid_gt'] for v in videos),baseline_final_tp=sum(v['final_baseline_matched'] for v in videos),
            candidates={n:sum(v['candidates'][n] for v in videos) for n in functions},
            accessible_gt={n:sum(v['accessible_gt'][n] for v in videos) for n in functions},
            newly_accessible_gt=sum(len(v['newly_accessible_gt']) for v in videos),
            missing_pose_queries=sum(len(v['missing_pose_frames']) for v in videos),
            relaxed_raw_old_scores_below_zero=sum(v['relaxed_raw_old_scores_below_zero'] for v in videos))
        reports[arm]=dict(summary=summary,by_video=videos)
    # Mathematical sanity: vector change is rotation-invariant; signed Y is not.
    vi=np.array([10.,2.]);vo=np.array([10.,-2.]);rot=np.array([[0.,-1.],[1.,0.]])
    rotation=dict(original_y_impulse=float(vi[1]-vo[1]),rotated_y_impulse=float((rot@vi)[1]-(rot@vo)[1]),
        original_vector_change=float(np.linalg.norm(vi-vo)),rotated_vector_change=float(np.linalg.norm(rot@vi-rot@vo)))
    assert rotation['original_vector_change']==rotation['rotated_vector_change']
    result=dict(started_at=started,ended_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        purpose='Design feasibility only, changes source comparisons in memory; no production code edits',
        threshold=2.5,threshold_units='original pixel/frame at 25fps; frozen prior value, not tuned',
        source_commit='801b413',inputs=used,code_sha256=sha(Path(__file__)),reports=reports,rotation_sanity=rotation,
        new_training_runs=0,new_gpu_inference_runs=0,server_access=False,
        final_E03_precision_F1=None,
        limitation='GT-assisted pre-pose/pre-NMS opportunity count; does not measure final precision/F1, hidden-test gain or exact physical contact position.')
    out=EXP/'analysis/gate_opportunities.json';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({a:r['summary'] for a,r in reports.items()},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

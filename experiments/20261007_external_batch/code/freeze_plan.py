"""Freeze prospective recipe, labels, source code and input provenance before server inference."""
import argparse,json,ast,zipfile
from pathlib import Path
from acquire import sha,dump,now
from metrics import timing_capacity
EXP=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--history-root',type=Path,required=True);a=ap.parse_args()
    assert not (EXP/'protocol.json').exists(),'Freeze already exists; do not revise after model outputs'
    old=read(a.root/'experiments/20261007_data_usage_audit/external_plan.json');sources={}
    for cat in ['runtime_source_hashes','fixed_base_source_hashes']:
        for rel,want in old[cat].items():
            if not (rel.startswith('participant/pingpang/') or rel==old['scorer']):continue
            p=a.root/rel
            if not p.exists():p=a.history_root/rel
            assert sha(p)==want,rel;sources[rel]=want
    for rel in ['participant/pingpang/run.py','participant/pingpang/validate.py','participant/pingpang/core/dataset.py',
                'participant/pingpang/core/decoder.py','participant/pingpang/core/runner.py']:
        p=a.root/rel
        if not p.exists():p=a.history_root/rel
        sources[rel]=sha(p)
    for p in sorted((EXP/'code').glob('*.py')):
        ast.parse(p.read_text());sources[str(p.relative_to(a.root)).replace('\\','/')]=sha(p)
    for p in [EXP/'source_inventory.json',EXP/'evaluation_design.json',EXP/'analysis/native_video_receipts.json',EXP/'analysis/preparation_receipt.json',EXP/'analysis/event_windows.json']:
        sources[str(p.relative_to(a.root)).replace('\\','/')]=sha(p)
    preparation=read(EXP/'analysis/preparation_receipt.json');data=a.root/preparation['prepared_input']
    from importlib.util import spec_from_file_location,module_from_spec
    # Official loader is simple and does not initialize any model.
    import sys
    sys.path.insert(0,str(a.root/'participant/pingpang'))
    from core.dataset import load_manifest
    entries=load_manifest(data/'manifest.json');assert len(entries)==6
    all_gt=[json.loads(s) for s in (data/'landings.jsonl').read_text().splitlines()]
    assert len(all_gt)==212 and sum(g['valid'] for g in all_gt)==210
    spacing=[]
    for e in entries:
        gt=[g for g in all_gt if g['video_id']==e.video_id]
        capacity=timing_capacity(gt,e.n_frames,6)
        spacing.append(dict(video_id=e.video_id,all_gt=len(gt),optimistic_time_capacity_with_fixed_nms_gap6=capacity,
                            minimum_unmatchable_under_spacing=len(gt)-capacity,scope='Timing window and spacing only; not a detector-performance forecast'))
    dump(EXP/'analysis/spacing_diagnostic.json',dict(videos=spacing,total_gt=212,total_capacity=sum(r['optimistic_time_capacity_with_fixed_nms_gap6'] for r in spacing)))
    protocol=read(EXP/'evaluation_design.json')
    protocol.update(created_at=now(),source_hashes=sources,scorer=old['scorer'],prepared_input=preparation['prepared_input'],frames=preparation['frames'],
                    weights=old['weights'],local_input_hashes={k:v for r in preparation['videos'] for k,v in r['prepared_hashes'].items()},
                    new_confirmatory_videos=6,all_gt=212,valid_spatial_gt=210,prior_pilot_not_pooled=True,
                    model_predictions_seen=False,server_connected=False,estimated_server_minutes=[40,60],estimate_is_unmeasured=True,
                    note='Time estimate includes direct native author download and CPU conversion. Revise from actual measured phases; stop on extended network blockers.')
    dump(EXP/'protocol.json',protocol)
    print(json.dumps(dict(protocol_sha256=sha(EXP/'protocol.json'),frames=preparation['frames'],media_bytes=preparation['media_bytes'],spacing=spacing),indent=2))
if __name__=='__main__':main()

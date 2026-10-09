"""Freeze a future inference batch locally. No SSH or GPU work."""
import argparse
import json
from pathlib import Path
from compare_cached import ROOT, EXP, read, save, w


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mirror', required=True, type=Path)
    a=ap.parse_args()
    old=read(ROOT/'experiments/20261008_detector_foundation/protocol_v2.json')
    sources={rel:digest for rel,digest in old['source_hashes'].items()
        if rel.startswith('participant/') or rel == old['scorer']}
    for folder in (ROOT/'participant/pingpang/participant/table_guard_v1', EXP/'code'):
        for p in folder.glob('*.py'):
            sources[p.relative_to(ROOT).as_posix()]=w.gate.sha(p)
    for p in (Path(w.__file__), Path(w.gate.__file__)):
        sources[p.relative_to(ROOT).as_posix()]=w.gate.sha(p)
    c=read(EXP/'analysis/five_window_contract.json')
    for rel in ('experiments/20261010_window_comparison/analysis/five_window_contract.json',
        *[c[k]['path'] for k in ('manifest','ground_truth','review_plan','parent_plan','source_manifest','evidence')],
        read(ROOT/c['evidence']['path'])['ledger_identity']['path']):
        sources[rel]=w.gate.sha(ROOT/rel)
    unverified=[]
    for rel,digest in sources.items():
        p=ROOT/rel if (ROOT/rel).exists() else a.mirror/rel
        if not p.exists():
            if '/weights/' not in rel and p.suffix not in ('.mp4', '.onnx', '.pth'):
                raise FileNotFoundError(rel)
            unverified.append(rel)
        elif w.gate.sha(p)!=digest:
            raise ValueError('Frozen existing source changed: '+rel)
    plan=dict(status='prepared_not_executed', training_runs=0, inference_runs_planned=4,
        solutions=dict(trained_guard='participant.table_guard_v1.trained:Solution',
                       official_guard='participant.table_guard_v1.official:Solution'),
        execution_order=['trained_guard_external','official_guard_external','trained_guard_public','official_guard_public'],
        external_input=old['external_input'], public_input=old['public_input'], scorer=old['scorer'],
        source_hashes=sources, actual_server_input_hashes=old['actual_server_input_hashes'],
        locally_unavailable_assets_verify_on_server=unverified,
        external_score='Frozen five100s windows only; no test3 or whole-video F1',
        baseline_comparison='Cached full_v2 outputs, same frozen window contract; historical FPS not a same-allocation comparison',
        adoption='No automatic replacement; inspect F1, FP, public regression and full-run speed first',
        selection_scope='External and public development; no unseen-test conclusion',
        runtime_changes='New guard only; existing models, event thresholds and default remain unchanged')
    save(EXP/'gpu_protocol.json',plan)
    print(json.dumps(dict(prepared=True, sources=len(sources), future_inferences=4, GPU_runs=0)))

if __name__=='__main__': main()

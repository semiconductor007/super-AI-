"""Build a NEW, source-only V002 plus impulse guard runtime; never overwrite."""
import argparse
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay_p1 as h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(h.EXP/'cache'):
        raise ValueError('Use a new path inside this experiment cache directory')
    original=h.read(h.SNAP/'source_manifest.json');verified={};missing=[]
    for rel,digest in original['sources'].items():
        src=h.SNAP/rel
        if not src.exists():missing.append(rel);continue
        assert h.sha(src)==digest,(rel,'frozen source mismatch')
        verified[rel]=digest
    out.mkdir(parents=True,exist_ok=False)
    for rel in verified:
        target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(h.SNAP/rel,target)
        assert h.sha(target)==verified[rel]
    guard=h.ROOT/'participant/pingpang/participant/impulse_guard_v001'
    additions={}
    for src in guard.iterdir():
        if not src.is_file() or src.suffix not in ('.py','.md'):continue
        rel=Path('participant/pingpang/participant/impulse_guard_v001')/src.name
        dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        additions[rel.as_posix()]=h.sha(dst)
    h.write(out/'candidate_source_identity.json',dict(status='source_only_not_gpu_ready',
        explicit_entry='participant.impulse_guard_v001.solution:Solution',
        baseline_source_manifest_sha256=h.sha(h.SNAP/'source_manifest.json'),
        frozen_sources_copied=verified,added_candidate_files=additions,missing_baseline_assets=missing,
        external_assets=str((h.ROOT/'experiments/20261016_gap_speed/EXTERNAL_ASSETS.json').relative_to(h.ROOT)),
        default_entry_changed=False,official_files_modified=False,
        note='Restore original model/dependency assets by V002 manifests before full GPU verification; no environment changes'))
    print('Staged',len(verified),'unchanged baseline files and',len(additions),'new candidate files;',len(missing),'missing original assets documented')


if __name__=='__main__':main()

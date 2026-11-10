"""Use the established exact-baseline dense-head replay for temporal candidates."""
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP.parent / '20261109_hierarchical_contact/code'))
import replay_hierarchy as replay

replay.REFITS = ('pool_control', 'temporal_attention')

if __name__ == '__main__':
    replay.main()

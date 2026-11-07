"""Narrow adapter: two frozen table chains through the existing native33 runner."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if not (HERE/'run_fixed33_batch.py').is_file():
    sys.path.insert(0, str(ROOT/'experiments/20261107_confirmation33_fixed_comparison/code'))
if not (HERE/'server_branch_batch.py').is_file():
    sys.path.insert(0, str(ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/code'))
import run_fixed33_batch as legacy
import server_branch_batch as branch

read, save, sha, exact = legacy.read, legacy.save, legacy.sha, legacy.exact
require = branch.require
ARMS = {'MASKED_TABLE': 'participant.table_guard_v001.masked_solution:Solution',
        'CHANNEL_TABLE': 'participant.table_guard_v001.channel_solution:Solution'}
PROTOCOL_SHA = 'acf1330785d120e8cbbc445a1536ae85a40d431ac7cd4f010ea7bffc73bf6cc5'
SOURCE_MANIFEST_SHA = '83dbfccfb1b57c8a1ffcb17122796c67c47ca2f2401ba2c5917053580d60e74d'
SOURCE_PLAN_SHA = '1c4b7de64fe54268cff9f0c48c4e86e496630d5b1232f899a47fb6d4edd710ce'
_validate_arm_output = legacy.validate_arm_output
BUNDLE = PLAN = None


def load_contract(bundle):
    """Keep the original label-free33 manifest; bind only the two frozen arms."""
    global BUNDLE, PLAN
    BUNDLE = Path(bundle).resolve()
    exact(BUNDLE/'protocol_v001.json', PROTOCOL_SHA)
    exact(BUNDLE/'source/PAYLOAD_MANIFEST.json', SOURCE_MANIFEST_SHA)
    exact(BUNDLE/'source/full_runtime_plan.json', SOURCE_PLAN_SHA)
    exact(BUNDLE/'data_manifest.json', legacy.DATA_MANIFEST_SHA)
    protocol, inventory = read(BUNDLE/'protocol_v001.json'), read(BUNDLE/'source/PAYLOAD_MANIFEST.json')
    PLAN = read(BUNDLE/'source/full_runtime_plan.json')
    candidates, data = read(BUNDLE/'candidates_v001.json'), read(BUNDLE/'data_manifest.json')
    prefix = 'version/participant/'
    files = [dict(r, path=r['path'][len(prefix):]) for r in inventory['files']+inventory['external_assets']
             if r['path'].startswith(prefix)]
    files = [{k:r[k] for k in ('path', 'bytes', 'sha256')} for r in files]
    require(protocol['arms'] == ARMS and protocol['arm_order'] == list(ARMS)
            and protocol['runs_per_arm'] == 1 and candidates['protocol_sha256'] == PROTOCOL_SHA
            and [(a['name'], a['entrypoint']) for a in candidates['arms']] == list(ARMS.items())
            and all(a['files'] == files and a['source_manifest_sha256'] == SOURCE_MANIFEST_SHA
                    for a in candidates['arms']) and candidates['protocol']['decoder'] == 'cpu'
            and candidates['engine']['sha256'] == PLAN['engine']['sha256'], 'Frozen pair contract differs')
    require(protocol['table_weights_sha256'] == branch.TABLE_SHA == PLAN['table_asset']['sha256']
            and protocol['weights'] == PLAN['channel_head_assets'], 'Frozen weights differ')
    exact(BUNDLE/'input/native33/manifest.json', data['manifest_sha256'])
    legacy.validate_data_metadata(data, read(BUNDLE/'input/native33/manifest.json'))
    require(data['expected_frame_count'] == 3912, 'Native33 frame total differs')
    legacy.CANDIDATES_SHA = sha(BUNDLE/'candidates_v001.json')
    # Existing receipt validators use their module-local ID list; only the
    # authorized input membership changes, never their decision equations.
    for module in (branch.table, branch.channel, branch.table.gap, branch.previous):
        module.IDS = data['video_ids']
    return candidates, data


def validate_arm_output(folder, manifest):
    """Original complete33/schema checks plus the already-used table checks."""
    folder = Path(folder)
    require(BUNDLE is not None and folder.name in ARMS, 'Load the pair contract before validation')
    result = _validate_arm_output(folder, manifest)
    branch.PACKAGE = BUNDLE/'versions'/folder.name/'participant/pingpang/participant/table_guard_v001'
    decision = branch.validate_decisions(folder, manifest, PLAN, folder.name)
    # These public-validator return labels are metadata, not validation limits.
    parent = decision['parent_validation']
    parent['videos'] = len(manifest['clips'])
    if 'masked_gap' in parent:
        parent['masked_gap']['videos'] = len(manifest['clips'])
    result['decision_validation'] = decision
    return result


legacy.ARM_ORDER = list(ARMS)
legacy.load_contract = load_contract
legacy.validate_arm_output = validate_arm_output


def main(argv=None):
    return legacy.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())

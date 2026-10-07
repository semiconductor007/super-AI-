"""Verify the previously prepared server input before a fresh retry, no conversion."""
import argparse,json
from pathlib import Path
from acquire import sha,dump,now
EXP=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--previous-run',required=True);ap.add_argument('--receipt',type=Path,required=True);a=ap.parse_args()
    previous=EXP/'runs'/a.previous_run
    identity=json.loads((previous/'identity.json').read_text());actual=json.loads((previous/'actual_preparation.json').read_text())
    assert identity['protocol_sha256']==sha(EXP/'protocol.json')
    for rel,want in identity['source_hashes'].items():assert sha(a.root/rel)==want,'Frozen source changed: '+rel
    for rel,want in identity['actual_input_hashes'].items():assert sha(a.root/rel)==want,'Actual server input changed: '+rel
    for row in actual['videos']:
        i=row['test_id'];base=a.root/'datasets/openttgames'/('test_'+str(i))
        assert sha(base/('test_'+str(i)+'.mp4'))==row['source_video_sha256']
        assert sha(base/('test_'+str(i)+'.zip'))==row['source_markup_sha256']
    assert not a.receipt.exists(),'Refuse overwrite retry receipt'
    dump(a.receipt,dict(verified_at=now(),previous_run=a.previous_run,previous_identity_sha256=sha(previous/'identity.json'),
                        actual_conversion_receipt_sha256=sha(previous/'actual_preparation.json'),
                        actual_server_input_hashes=identity['actual_input_hashes'],source_hashes=identity['source_hashes'],
                        all_native_sources_and_prepared_files_unchanged=True,
                        note='A retry pipeline actual_preparation is a local reference recipe; the prior server conversion receipt and actual-input identity provide server provenance. No conversion repeated.'))
    print('Verified all native sources, actual prepared server bytes, and frozen sources for retry')

if __name__=='__main__':main()

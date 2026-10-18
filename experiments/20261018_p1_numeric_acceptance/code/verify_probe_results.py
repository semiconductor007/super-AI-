"""Recompute six archived heat differences locally with the standard library."""
from array import array
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import struct
import sys
import tarfile
import zipfile


def heat_values(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        raw=z.read('heat.npy')
    assert raw[:6]==b'\x93NUMPY'
    version=tuple(raw[6:8])
    if version==(1,0):
        size=struct.unpack('<H',raw[8:10])[0]
        offset=10
    elif version in [(2,0),(3,0)]:
        size=struct.unpack('<I',raw[8:12])[0]
        offset=12
    else:raise ValueError(version)
    header=ast.literal_eval(raw[offset:offset+size].decode('utf-8'))
    assert header['descr']=='<f4' and header['fortran_order'] is False
    payload=raw[offset+size:]
    values=array('f')
    assert values.itemsize==4
    values.frombytes(payload)
    if sys.byteorder!='little':values.byteswap()
    count=1
    for n in header['shape']:count*=n
    assert count==len(values)
    return values,hashlib.sha256(payload).hexdigest(),header['shape']


def main():
    root=Path(__file__).resolve().parents[1]
    receipt=json.loads((root/'analysis/archive_receipt_v001.json').read_text(encoding='utf-8'))
    archive=root/'delivery/table_repeat_v001_evidence.tar.gz'
    assert archive.stat().st_size==receipt['bytes']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
    verified=0
    with tarfile.open(archive) as t:
        manifest=json.load(t.extractfile('MANIFEST.json'))['files']
        assert len(manifest)==receipt['payload_files']
        assert len(t.getmembers())==receipt['members']
        for name,rec in manifest.items():
            member=t.getmember(name)
            rel=PurePosixPath(name)
            assert not rel.is_absolute() and '..' not in rel.parts and member.isfile()
            data=t.extractfile(member).read()
            assert len(data)==rec['bytes'] and hashlib.sha256(data).hexdigest()==rec['sha256']
            target=root.joinpath(*rel.parts)
            if target.exists():assert target.read_bytes()==data,name
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)
            verified+=1
    result=json.loads((root/'runs/table_repeat_v001/result.json').read_text(encoding='utf-8'))
    assert result['status']=='completed_diagnostic' and result['exit_code']==0
    assert result['p1_adapter_loaded'] is False and result['z_model_constructed'] is False
    assert len(result['results'])==2
    checks=[]
    for case in result['results']:
        assert case['all_inputs_byte_identical'] and len(case['repeats'])==3
        assert len({r['input_tensor_sha256'] for r in case['repeats']})==1
        baseline=None
        baseline_decoded=case['repeats'][0]['decoded']
        for repeat in case['repeats']:
            path=root/'runs/table_repeat_v001'/repeat['heat_archive']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==repeat['heat_archive_sha256']
            values,sha,shape=heat_values(path)
            assert sha==repeat['heat_sha256'] and list(shape)==repeat['heat_shape']
            if baseline is None:baseline=values
            different=sum(a!=b for a,b in zip(baseline,values))
            maximum=max(abs(a-b) for a,b in zip(baseline,values))
            maximum=struct.unpack('<f',struct.pack('<f',maximum))[0]
            assert different==repeat['different_heat_values']
            assert maximum==repeat['max_heat_abs_difference']
            decoded=repeat['decoded']
            assert [x is None for x in decoded['keypoints_xy']]==[x is None for x in baseline_decoded['keypoints_xy']]
            coordinates=[abs(a-b) for x,y in zip(baseline_decoded['keypoints_xy'],decoded['keypoints_xy'])
                         if x is not None for a,b in zip(x,y)]
            assert max(coordinates,default=0.0)==repeat['max_decoded_coordinate_difference_px']
            assert decoded['visibility']==baseline_decoded['visibility']
            assert (decoded['geometry']['usable'],decoded['geometry']['reason'])==(
                baseline_decoded['geometry']['usable'],baseline_decoded['geometry']['reason'])
            assert repeat['same_visibility'] and repeat['same_geometry_decision']
            checks.append(dict(video_id=case['video_id'],repeat=repeat['repeat'],
                               heat_shape=shape,different_values=different,max_heat_abs_difference=maximum))
    summary=dict(status='passed',archive_sha256=receipt['sha256'],payload_files_checked=verified,
                 heat_arrays_recomputed=6,float32_max_differences_exact=True,tolerance_used=False,
                 checks=checks,new_inference=0,interpretation='Original upstream heat variation reproduced without P1; not a proof of the first nondeterministic operator or of all previous P1 differences')
    target=root/'analysis/local_evidence_verification.json'
    if target.exists():raise FileExistsError(target)
    target.write_bytes((json.dumps(summary,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps({k:v for k,v in summary.items() if k!='checks'},ensure_ascii=False))


if __name__=='__main__':main()

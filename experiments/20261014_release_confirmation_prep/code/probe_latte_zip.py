"""Read a public ZIP directory only; no derived labels or model weights."""
import argparse, datetime, hashlib, json, struct, urllib.request
from pathlib import Path

def get_range(url, start, end):
    request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(request, timeout=30) as response:
        expected = f'bytes {start}-{end}/'
        if response.status != 206 or not response.headers.get('Content-Range', '').startswith(expected):
            raise RuntimeError('Server did not honor the requested range; no full download')
        data = response.read(end-start+2)
    if len(data) != end-start+1:
        raise RuntimeError('Range length mismatch')
    return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    url = 'https://huggingface.co/datasets/ember-lab-berkeley/LATTE-MV/resolve/fbde76cd8c7300039c2c3ca6889ad7815fd042b5/test_data.zip'
    result = {'url': url, 'started_at': datetime.datetime.now().astimezone().isoformat(), 'derived_labels_read': False}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as response:
            size = int(response.headers['Content-Length'])
        tail = get_range(url, max(0,size-65557), size-1)
        idx = tail.rfind(b'PK\x05\x06')
        if idx < 0: raise RuntimeError('No ZIP end directory')
        fields = struct.unpack_from('<4s4H2LH', tail, idx)
        count, cd_size, cd_offset = fields[4], fields[5], fields[6]
        if count == 65535 or cd_size > 8*1024*1024: raise RuntimeError('ZIP64 or large directory needs separate preparation')
        cd = get_range(url, cd_offset, cd_offset+cd_size-1)
        (args.output/'central_directory.bin').write_bytes(cd)
        files, offset = [], 0
        while offset < len(cd):
            f = struct.unpack_from('<4s6H3L5H2L',cd,offset)
            if f[0] != b'PK\x01\x02': raise RuntimeError('Invalid central entry')
            n,e,c = f[10:13]
            name = cd[offset+46:offset+46+n].decode('utf-8' if f[3]&2048 else 'cp437')
            files.append({'path':name,'compressed_bytes':f[8],'bytes':f[9],'method':f[4],'local_header_offset':f[16]})
            offset += 46+n+e+c
        if len(files)!=count: raise RuntimeError('Directory entry count mismatch')
        result.update(status='directory_verified', archive_bytes=size, directory_sha256=hashlib.sha256(cd).hexdigest(), entries=len(files), videos=[f for f in files if f['path'].lower().endswith('.mp4')], bytes_downloaded=len(tail)+len(cd))
        (args.output/'entries.json').write_text(json.dumps(files,indent=2)+'\n',encoding='utf-8')
    except Exception as error:
        result.update(status='failed',error=str(error))
    result['finished_at'] = datetime.datetime.now().astimezone().isoformat()
    (args.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__ == '__main__': main()

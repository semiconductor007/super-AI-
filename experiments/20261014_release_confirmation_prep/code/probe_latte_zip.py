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
    parser.add_argument('--archive', choices=['test_data.zip','release_data.zip'], default='test_data.zip')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    url = 'https://huggingface.co/datasets/ember-lab-berkeley/LATTE-MV/resolve/fbde76cd8c7300039c2c3ca6889ad7815fd042b5/'+args.archive
    result = {'url': url, 'started_at': datetime.datetime.now().astimezone().isoformat(), 'derived_labels_read': False}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as response:
            size = int(response.headers['Content-Length'])
        tail = get_range(url, max(0,size-65557), size-1)
        idx = tail.rfind(b'PK\x05\x06')
        if idx < 0: raise RuntimeError('No ZIP end directory')
        fields = struct.unpack_from('<4s4H2LH', tail, idx)
        count, cd_size, cd_offset = fields[4], fields[5], fields[6]
        extra_bytes = 0
        if count == 65535 or cd_offset == 0xffffffff or cd_size == 0xffffffff:
            loc = struct.unpack_from('<4sLQL',tail,idx-20)
            if loc[0] != b'PK\x06\x07' or loc[1] != 0 or loc[3] != 1: raise RuntimeError('Unsupported split ZIP64')
            end64 = get_range(url,loc[2],loc[2]+55)
            z64 = struct.unpack('<4sQ2H2L4Q',end64)
            if z64[0] != b'PK\x06\x06' or z64[4] != 0 or z64[5] != 0: raise RuntimeError('Invalid ZIP64')
            count,cd_size,cd_offset = z64[7],z64[8],z64[9]
            extra_bytes += len(end64)
        result.update(directory_bytes=cd_size,directory_entries=count)
        if cd_size > 32*1024*1024 or cd_size == 0: raise RuntimeError('Empty or large directory needs separate preparation')
        cd = get_range(url, cd_offset, cd_offset+cd_size-1)
        (args.output/'central_directory.bin').write_bytes(cd)
        files, offset = [], 0
        while offset < len(cd):
            f = struct.unpack_from('<4s6H3L5H2L',cd,offset)
            if f[0] != b'PK\x01\x02': raise RuntimeError('Invalid central entry')
            n,e,c = f[10:13]
            name = cd[offset+46:offset+46+n].decode('utf-8' if f[3]&2048 else 'cp437')
            sizes=[f[9],f[8],f[16]]
            extra=cd[offset+46+n:offset+46+n+e];ep=0
            while ep+4<=len(extra):
                tag,ln=struct.unpack_from('<2H',extra,ep);payload=extra[ep+4:ep+4+ln];ep+=4+ln
                if tag==1:
                    zp=0
                    for si in range(3):
                        if sizes[si]==0xffffffff:
                            sizes[si]=struct.unpack_from('<Q',payload,zp)[0];zp+=8
            if any(v==0xffffffff for v in sizes): raise RuntimeError('Missing ZIP64 entry fields')
            files.append({'path':name,'compressed_bytes':sizes[1],'bytes':sizes[0],'method':f[4],'flags':f[3],'crc32':f[7],'local_header_offset':sizes[2]})
            offset += 46+n+e+c
        if len(files)!=count: raise RuntimeError('Directory entry count mismatch')
        result.update(status='directory_verified', archive_bytes=size, directory_sha256=hashlib.sha256(cd).hexdigest(), entries=len(files), videos=[f for f in files if f['path'].lower().endswith('.mp4')], bytes_downloaded=len(tail)+len(cd)+extra_bytes)
        (args.output/'entries.json').write_text(json.dumps(files,indent=2)+'\n',encoding='utf-8')
    except Exception as error:
        result.update(status='failed',error=str(error))
    result['finished_at'] = datetime.datetime.now().astimezone().isoformat()
    (args.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    display={k:v for k,v in result.items() if k!='videos'}
    if 'videos' in result: display.update(video_count=len(result['videos']),video_examples=result['videos'][:8])
    print(json.dumps(display))

if __name__ == '__main__': main()

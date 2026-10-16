"""Future CPU-only server collection of the 49 development coordinate ledgers.

No feature inference, training, GT scoring, confirmation-book reads, or source edits.
"""
import json,sys,tarfile,math
from common import EXP,TASK,read,dump,sha,now,check_lock

def main():
    check_lock()
    index_path=EXP/'runs/pilot_v001_features/index.json';index=read(index_path)
    split=read(EXP/'analysis/split.json');retained=read(EXP/'analysis/pilot_v001_collection/retained_server_diagnostics.json')['files']
    assert index['status']=='ok' and index['protocol_sha256']==sha(EXP/'protocol.json')
    entries=[r for r in index['segments'] if r['video_id'] in split['development']]
    # Freeze expected scope from the already checked frame scorer, when present.
    expected_path=EXP/'analysis/development_book_request.json';request=read(expected_path)
    assert sha(index_path)==request['cache_index_sha256']
    assert [r['segment_id'] for r in entries]==request['segments']
    paths=[]
    for r in entries:
        name=r['segment_id']
        if '/' in name or '\\' in name or name in ('.','..'):raise ValueError('Unsafe segment identifier')
        book=EXP/'runs/pilot_v001_features/features'/(name+'_candidates.json')
        diag=EXP/'runs/pilot_v001_features/diagnostics'/(name+'_events.json')
        key=diag.relative_to(EXP).as_posix()
        if sha(diag)!=retained[key]['sha256']:raise ValueError('Changed diagnostic: '+name)
        if not book.is_file():raise FileNotFoundError(book)
        paths.append((r,book,diag))
    sys.path.insert(0,str(TASK))
    from participant.event_verifier_v001.book import candidate_book
    records={};total=0
    for r,p,diag in paths:
        values=read(p)
        if values!=candidate_book(read(diag)):raise ValueError('Ledger differs from frozen diagnostic: '+r['segment_id'])
        identities=[]
        for c in values:
            f=c['frame_id']
            if type(f) is not int or not 0<=f<r['frames']:raise ValueError('Invalid frame')
            if not all(math.isfinite(c[k]) for k in ('x','y')):raise ValueError('Invalid coordinate')
            identities.append((f,c['x'],c['y']))
        if len(set(identities))!=len(identities):raise ValueError('Duplicate hypothesis')
        total+=len(values)
        records[r['segment_id']]=dict(path=p.relative_to(EXP).as_posix(),sha256=sha(p),bytes=p.stat().st_size,
            hypotheses=len(values),source_diagnostic_sha256=sha(diag))
    out=EXP/'analysis/development_books_v001';out.mkdir(exist_ok=False)
    manifest=dict(created_at=now(),scope='Development coordinate ledgers only; no new inference',
        request_sha256=sha(expected_path),cache_index_sha256=sha(index_path),script_sha256=sha(__file__),
        confirmation_books_opened=0,records=records)
    dump(out/'manifest.json',manifest)
    archive=EXP/'delivery/development_candidate_books_v001.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive,'x:gz') as tar:
        for _,p,_ in paths:tar.add(p,arcname=p.relative_to(EXP).as_posix())
        tar.add(out/'manifest.json',arcname='analysis/development_books_v001/manifest.json')
    receipt=dict(archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,books=len(paths),hypotheses=total)
    dump(out/'receipt.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()

"""Verify original basketball ZIP, audit labels and freeze a game-disjoint split.

No model predictions or scores are used. Original archive and annotations are
preserved; output paths must be new to prevent silent split/data replacement.
"""
import argparse, collections, csv, datetime, hashlib, json, math, os, pathlib, shutil, sys, zipfile

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()

def intervals(frames):
    result=[]
    for f in frames:
        if result and result[-1][1]==f-1: result[-1][1]=f
        else: result.append([f,f])
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=pathlib.Path,required=True)
    ap.add_argument('--dataset-dir',type=pathlib.Path,required=True)
    ap.add_argument('--output',type=pathlib.Path,required=True)
    ap.add_argument('--public-manifest',type=pathlib.Path,required=True)
    ap.add_argument('--seed',type=int,default=20261015)
    ap.add_argument('--reuse-inventory',type=pathlib.Path,default=None,
        help='Reuse extracted files only after SHA256 verification against a prior inventory')
    args=ap.parse_args()
    source=args.archive.resolve(); data=args.dataset_dir.resolve(); out=args.output.resolve()
    if out.exists(): raise FileExistsError('Output already exists; use a new path')
    if data.exists() and args.reuse_inventory is None: raise FileExistsError('Existing dataset requires --reuse-inventory')
    with zipfile.ZipFile(source) as archive:
        needed=sum(i.file_size for i in archive.infolist())
    if not data.exists() and shutil.disk_usage(source.parent).free<needed+1024**3:
        raise RuntimeError('Insufficient free disk space for a new extraction')
    out.mkdir(parents=True); data.mkdir(parents=True,exist_ok=args.reuse_inventory is not None)
    started=datetime.datetime.now().astimezone().isoformat()
    print('Hashing original archive...',flush=True)
    archive_hash=sha(source)
    print('Archive SHA256',archive_hash,flush=True)
    inventory=[]
    if args.reuse_inventory is not None:
        previous=json.loads(args.reuse_inventory.read_text(encoding='utf-8'))
        assert previous['archive_sha256']==archive_hash
        inventory=previous['files']
        for item in inventory:
            target=(data/item['path']).resolve(); target.relative_to(data)
            assert target.stat().st_size==item['bytes'] and sha(target)==item['sha256']
        print('All existing extracted-file SHA256 values verified; no overwrite',flush=True)
    else:
      with zipfile.ZipFile(source) as archive:
        for i,entry in enumerate(archive.infolist()):
            if entry.is_dir(): continue
            path=pathlib.PurePosixPath(entry.filename)
            if path.is_absolute() or '..' in path.parts or path.parts[0]!='bb_train_data':
                raise ValueError('Unsafe or unexpected archive path '+entry.filename)
            relative=pathlib.PurePosixPath(*path.parts[1:])
            target=(data/pathlib.Path(*relative.parts)).resolve()
            target.relative_to(data)
            target.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256(); size=0
            # ZipExtFile verifies CRC when read to EOF; no second full read needed.
            with archive.open(entry) as src,target.open('xb') as dst:
                for block in iter(lambda:src.read(4*1024*1024),b''):
                    dst.write(block); h.update(block); size+=len(block)
            assert size==entry.file_size
            inventory.append({'path':relative.as_posix(),'bytes':size,'sha256':h.hexdigest(),'zip_crc32':f'{entry.CRC:08x}','zip_crc_verified':True})
            if len(inventory)%10==0: print('Extracted and CRC-verified',len(inventory),'files',flush=True)
    save(out/'file_inventory.json',{'archive':str(source),'archive_bytes':source.stat().st_size,'archive_sha256':archive_hash,'files':inventory})
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    videos=manifest['videos']; vm={v['video_id']:v for v in videos}
    assert len(vm)==len(videos)==68
    games=collections.defaultdict(list)
    for v in videos:
        assert v['n_frames']==750 and v['fps']==25 and v['width']==1920 and v['height']==1080
        path=(data/v['path']).resolve(); path.relative_to(data); assert path.is_file()
        games[v['game']].append(v['video_id'])
    assert len(games)==34 and all(len(v)==2 for v in games.values())
    public=json.loads(args.public_manifest.read_text(encoding='utf-8'))
    public_games={v['game'] for v in public['videos']}
    public_ids={v['video_id'] for v in public['videos']}
    assert not (set(games)&public_games) and not (set(vm)&public_ids)
    # Salted hash ordering, fixed before reading GT or seeing any new predictions.
    ordered=sorted(games,key=lambda g:hashlib.sha256(f'{args.seed}|{g}'.encode('utf-8')).hexdigest())
    group_games={'train':ordered[:24],'dev':ordered[24:29],'holdout':ordered[29:]}
    assert len(set().union(*(set(g) for g in group_games.values())))==34
    assert all(not(set(a)&set(b)) for i,a in enumerate(group_games.values()) for b in list(group_games.values())[i+1:])
    video_split={vid:name for name,gs in group_games.items() for game in gs for vid in games[game]}
    split={'created_at':started,'archive_sha256':archive_hash,'seed':args.seed,
        'method':'sort game names by SHA256(UTF8(str(seed)+"|"+game)); first24 train, next5 dev, last5 holdout',
        'used_predictions_or_scores':False,'game_field':'original manifest.game',
        'subsets':{name:{'games':gs,'video_ids':[v['video_id'] for v in videos if video_split[v['video_id']]==name]} for name,gs in group_games.items()},
        'official_public_games_disjoint':True,'holdout_policy':'Not used for tuning/model selection; metadata/label schema audit only in this run'}
    save(out/'split_by_game.json',split)
    counts={vid:collections.Counter() for vid in vm}; tracks={vid:set() for vid in vm}; seen={vid:{} for vid in vm}
    failures=[]; total=0; min_track=None; max_frame=-1; conflicts=[]; exact_duplicates=[]; zero_ids=[]
    outputs={name:(out/'splits'/name) for name in group_games}
    for directory in outputs.values(): directory.mkdir(parents=True)
    with (data/'gt_train.jsonl').open('rb') as f:
            for line_no,line in enumerate(f,1):
                try:
                    r=json.loads(line); vid=r['video_id']; v=vm[vid]
                    fid=r['frame_id']; tid=r['track_id']; box=r['bbox']
                    assert isinstance(fid,int) and not isinstance(fid,bool) and 0<=fid<v['n_frames'],'frame range/type'
                    assert isinstance(tid,int) and not isinstance(tid,bool) and tid>=0,'GT track ID type/range'
                    assert isinstance(box,list) and len(box)==4,'bbox shape'
                    assert all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in box),'bbox number'
                    x1,y1,x2,y2=box
                    assert 0<=x1<x2<=v['width'] and 0<=y1<y2<=v['height'],'bbox bounds'
                except Exception as error:
                    if len(failures)<30: failures.append({'line':line_no,'error':str(error)})
                    raise ValueError(f'Invalid original label on line {line_no}: {error}') from error
                key=(fid,tid)
                if key in seen[vid]:
                    previous=seen[vid][key]
                    issue={'video_id':vid,'game':v['game'],'subset':video_split[vid],'frame_id':fid,'track_id':tid,
                        'first_line':previous['line'],'next_line':line_no,'first_bbox':previous['bbox'],'next_bbox':box}
                    (exact_duplicates if previous['bbox']==box else conflicts).append(issue)
                else:
                    seen[vid][key]={'line':line_no,'bbox':box}
                if tid==0: zero_ids.append({'video_id':vid,'frame_id':fid,'line':line_no,'handling':'preserve source GT ID; map IDs per video in the metric/training adapter'})
                counts[vid][fid]+=1; tracks[vid].add(tid)
                total+=1; max_frame=max(max_frame,fid)
                min_track=tid if min_track is None else min(min_track,tid)
    # Do not choose one conflicting annotation or invent identities. Exclude the
    # whole affected clip from usable derived sets until separately reviewed.
    # Frozen game assignment is unchanged; no replacement games are sampled.
    quarantined={r['video_id'] for r in conflicts+exact_duplicates}
    save(out/'annotation_issues.json',{'conflicting_duplicate_keys':conflicts,'exact_duplicate_keys':exact_duplicates,
        'gt_id_zero_rows':zero_ids,'quarantined_video_ids':sorted(quarantined),
        'policy':'Whole duplicate-key clips withheld from usable splits; all original labels preserved; no game reshuffle or automatic bbox/identity correction',
        'id_zero_policy':'Nonnegative GT identity labels are valid for dense ID mapping; prediction IDs must still be positive'})
    handles={name:(directory/'gt.jsonl').open('xb') for name,directory in outputs.items()}
    box_counts=collections.Counter()
    try:
        with (data/'gt_train.jsonl').open('rb') as f:
            for line in f:
                r=json.loads(line); vid=r['video_id']
                if vid in quarantined: continue
                name=video_split[vid]; handles[name].write(line); box_counts[name]+=1
    finally:
        for handle in handles.values(): handle.close()
    actual_tracks=sum(len(x) for x in tracks.values())
    assert total==manifest['counts']['boxes']==404797
    assert actual_tracks==manifest['counts']['tracks']==815
    import av
    media=[]; video_audit=[]
    for i,v in enumerate(videos,1):
        with av.open(str(data/v['path'])) as container:
            stream=container.streams.video[0]
            meta={'video_id':v['video_id'],'width':stream.width,'height':stream.height,'fps':float(stream.average_rate),
                'container_declared_frames':stream.frames,'codec':stream.codec_context.name}
            first=next(container.decode(video=0))
            assert first.width==v['width'] and first.height==v['height']
            assert meta['width']==v['width'] and meta['height']==v['height']
            assert meta['container_declared_frames']==v['n_frames']
            meta['fps_delta_from_manifest']=meta['fps']-v['fps']
            if abs(meta['fps_delta_from_manifest'])>1e-6:
                # Frame-index labels must not be shifted by resampling a small
                # timestamp-rate discrepancy. Fully decode affected clips.
                count=1; previous_pts=first.pts; steps=collections.Counter()
                for frame in container.decode(video=0):
                    count+=1
                    if frame.pts is not None and previous_pts is not None: steps[frame.pts-previous_pts]+=1
                    previous_pts=frame.pts
                assert count==v['n_frames']
                meta.update(fully_decoded_frames=count,pts_step_counts=dict(steps),
                    fps_handling='Original media/order retained; labels scored by frame index; manifest nominal25 retained; no resampling')
            meta['first_frame_decoded']=True; media.append(meta)
        vid=v['video_id']; empty=[f for f in range(v['n_frames']) if counts[vid][f]==0]
        video_audit.append({'video_id':vid,'game':v['game'],'cam':v['cam'],'subset':video_split[vid],
            'frames':v['n_frames'],'boxes':sum(counts[vid].values()),'tracks':len(tracks[vid]),
            'frames_with_gt':len(counts[vid]),'empty_frames':len(empty),'empty_runs_inclusive':intervals(empty),
            'max_boxes_per_frame':max(counts[vid].values(),default=0),'quarantined':vid in quarantined})
        if i%10==0: print('Media metadata/first-frame checked',i,'of',len(videos),flush=True)
    save(out/'media_checks.json',{'scope':'All metadata and first frames checked; clips with FPS deviations fully decoded; no media conversion','videos':media})
    save(out/'video_label_audit.json',{'videos':video_audit})
    summaries={}
    for name,directory in outputs.items():
        entries=[]
        for v in videos:
            if video_split[v['video_id']]!=name or v['video_id'] in quarantined: continue
            e=dict(v); e['path']=pathlib.Path(os.path.relpath(data/v['path'],directory)).as_posix()
            assert (directory/e['path']).resolve()==(data/v['path']).resolve()
            entries.append(e)
        subset_vids={v['video_id'] for v in entries}
        summary={'assigned_games':len(group_games[name]),'assigned_videos':len(split['subsets'][name]['video_ids']),
            'games':len({v['game'] for v in entries}),'videos':len(entries),'frames':sum(v['n_frames'] for v in entries),
            'boxes':box_counts[name],'tracks':sum(len(tracks[v]) for v in subset_vids),
            'empty_frames':sum(x['empty_frames'] for x in video_audit if x['video_id'] in subset_vids),
            'cams':dict(collections.Counter(v['cam'] for v in entries))}
        save(directory/'manifest.json',{'name':f'basketball-internal-{name}','counts':summary,'split_seed':args.seed,
            'source_archive_sha256':archive_hash,'annotation_quarantine_applied':True,'videos':entries})
        summaries[name]=summary
    with (out/'frame_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['video_id','game','subset','frame_id','gt_boxes'])
        for v in videos:
            for fid in range(v['n_frames']): writer.writerow([v['video_id'],v['game'],video_split[v['video_id']],fid,counts[v['video_id']][fid]])
    summary={'status':'complete','archive_sha256':archive_hash,'dataset_dir':str(data),
        'totals':{'videos':len(videos),'games':len(games),'frames':sum(v['n_frames'] for v in videos),'boxes':total,
            'tracks':actual_tracks,'empty_frames':sum(x['empty_frames'] for x in video_audit),'min_track_id':min_track,'max_annotated_frame':max_frame},
        'subsets':summaries,'structural_label_errors':failures,'conflicting_duplicate_keys':len(conflicts),
        'quarantined_videos':len(quarantined),'gt_zero_id_rows':len(zero_ids),'zip_crc_all_files_passed':True,
        'media_check_scope':'All68 metadata/first-frame checks; FPS-deviating clips fully decoded; no resampling',
        'fps_metadata_deviation_videos':sum(abs(x['fps_delta_from_manifest'])>1e-6 for x in media),
        'fully_decoded_media_frames':sum(x.get('fully_decoded_frames',0) for x in media),
        'official_public_overlap_games':sorted(set(games)&public_games),'official_public_overlap_video_ids':sorted(set(vm)&public_ids),
        'split_file_sha256':sha(out/'split_by_game.json'),'source_manifest_sha256':sha(data/'manifest.json'),
        'source_gt_sha256':sha(data/'gt_train.jsonl'),'finished_at':datetime.datetime.now().astimezone().isoformat()}
    save(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); main()

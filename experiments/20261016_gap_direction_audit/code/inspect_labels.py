"""Structural/source eligibility only; does not certify visual label accuracy."""
import hashlib,json,zipfile
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    output=EXP/'analysis/label_eligibility.json'
    if output.exists():raise FileExistsError(output)
    source=ROOT/'04_训练集事件标注_154段.json'
    raw=source.read_bytes();d=json.loads(raw.decode('utf-8-sig'));videos=d['videos']
    archive=ROOT/'官方乒乓球数据_20261011/01_官方原版训练集_154段.zip'
    errors=[];rows=[];eventtypes=Counter();confidence=Counter();lengths=Counter();phase=Counter();exact=0;pos_exact=0;valid=0
    missing_negative=[];empty_negative=[];negative_frames=0;total_frames=0;groups=Counter();ids=[]
    with zipfile.ZipFile(archive) as z:
        members=set(z.namelist())
        for v in videos:
            vid=v['video_id'];ids.append(vid);n=v['num_frames'];total_frames+=n
            path=v['video_path'];groups[path.split('/')[-2]]+=1
            if path not in members:
                errors.append(dict(video=vid,issue='missing_zip_member',path=path));same=False
            else:
                same=sha(z.read(path))==v['source_sha256']
                if not same:errors.append(dict(video=vid,issue='video_hash_mismatch'))
            if 'reviewed_non_event_intervals' not in v:missing_negative.append(vid)
            neg=v.get('reviewed_non_event_intervals',[])
            if not neg:empty_negative.append(vid)
            covered=set()
            for item in neg:
                a,b=item['frame_interval']
                if not (0<=a<=b<n):errors.append(dict(video=vid,issue='negative_bounds'))
                covered.update(range(max(0,a),min(n-1,b)+1))
            negative_frames+=len(covered)
            for e in v['events']:
                a,b=e['frame_interval'];eventtypes[e['event_type']]+=1;confidence[e['event_existence_confidence']]+=1
                lengths[b-a+1]+=1;phase[e['phase']]+=1
                exact+=e.get('frame_id') is not None;pos_exact+=bool(e.get('position',{}).get('is_exact',False));valid+=e.get('official_valid') is not None
                if not (0<=a<=b<n):errors.append(dict(video=vid,event=e['event_id'],issue='event_bounds'))
                if not (a<=e['representative_frame_id']<=b):errors.append(dict(video=vid,event=e['event_id'],issue='representative_outside'))
                if covered.intersection(range(a,b+1)):errors.append(dict(video=vid,event=e['event_id'],issue='explicit_negative_overlap'))
            p=v['annotation_provenance']
            rows.append(dict(video_id=vid,source_hash_verified=same,events=len(v['events']),explicit_negative_frames=len(covered),
                complete_pass_claim=p.get('complete_video_pass_done'),review_method=p.get('review_method'),
                training_ready_claim=p.get('final_training_ready'),interval=p.get('training_video_reviewed_frame_interval',p.get('reviewed_video_span'))))
    if len(set(ids))!=len(ids):errors.append(dict(issue='duplicate_video_ids'))
    result=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        scope='Authorized reconsideration of 154 labels in current user turn; structural/source checks only, no visual review or training. Source assertions are not independent evidence.',
        source=str(source.relative_to(ROOT)),source_sha256=sha(raw),source_bytes=len(raw),archive=str(archive.relative_to(ROOT)),archive_sha256=sha(archive.read_bytes()),
        video_count=len(videos),group_count=len(groups),groups=dict(groups),total_frames=total_frames,event_types=dict(eventtypes),confidence=dict(confidence),interval_lengths=dict(lengths),phases=dict(phase),
        exact_frame_fields=exact,exact_position_claims=pos_exact,known_official_valid=valid,
        missing_negative_field_videos=missing_negative,no_explicit_negative_videos=empty_negative,explicit_negative_frames=negative_frames,
        needs_event_review=sum(bool(e['needs_event_review']) for v in videos for e in v['events']),
        other_contacts=sum(len(v.get('other_contacts_and_uncertainties',[])) for v in videos),
        complete_pass_claims=dict(Counter(str(v['annotation_provenance'].get('complete_video_pass_done','missing')) for v in videos)),
        provenance=d['provenance'],errors=errors,videos=rows,script_sha256=sha(Path(__file__).read_bytes()))
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('videos','groups','missing_negative_field_videos','no_explicit_negative_videos')},ensure_ascii=False,indent=2))
    print('missing negative field',len(missing_negative),'no explicit negative',len(empty_negative))
if __name__=='__main__':main()

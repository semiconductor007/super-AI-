"""Verify recovered evidence and reproduce frozen paired metrics on local CPU."""
import argparse,hashlib,importlib.util,json,tarfile
from pathlib import Path
from acquire import sha,dump,now
from metrics import score_video,aggregate
EXP=Path(__file__).resolve().parents[1]

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--history-root',type=Path,required=True);ap.add_argument('--run',required=True);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--receipt',type=Path,required=True);a=ap.parse_args()
    receipt=read(a.receipt);assert sha(a.archive)==receipt['archive_sha256']
    with tarfile.open(a.archive) as t:
        assert len(t.getnames())==len(set(t.getnames())) and set(t.getnames())==set(receipt['files'])
        for m in t.getmembers():
            path=(a.root/m.name).resolve();assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
            assert path.is_relative_to(EXP.resolve())
            raw=t.extractfile(m).read();assert hashlib.sha256(raw).hexdigest()==receipt['files'][m.name]['sha256'] and len(raw)==receipt['files'][m.name]['bytes']
            if path.exists():assert path.read_bytes()==raw,'Refuse overwrite differing evidence: '+m.name
            else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    run=EXP/'runs'/a.run;status=read(run/'run_status.json');plan=read(EXP/'protocol.json')
    verified=dict(verified_at=now(),files=len(receipt['files']),archive_sha256=receipt['archive_sha256'],status=status,metrics_reproduced=False,training_runs=0)
    if status['status']!='ok':
        dump(EXP/'analysis'/('result_verification_'+a.run+'.json'),verified);print(json.dumps(verified,indent=2));return
    assert sha(run/'comparison.json')==status['comparison_sha256']
    comparison=read(run/'comparison.json');identity=read(run/'identity.json');assert identity['protocol_sha256']==sha(EXP/'protocol.json')
    scorer_path=a.history_root/plan['scorer'];assert sha(scorer_path)==plan['source_hashes'][plan['scorer']]
    spec=importlib.util.spec_from_file_location('scorer',scorer_path);scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    gt=[dict(json.loads(s),_line=i+1) for i,s in enumerate((a.root/plan['prepared_input']/'landings.jsonl').read_text().splitlines())]
    findings={};wins=ties=losses=0
    for name in ['control','candidate']:
        base=a.root/comparison['control_reference_directory'] if name=='control' and 'control_reference_directory' in comparison else run/name
        assert base.resolve().is_relative_to(EXP.resolve())
        if name=='control' and 'control_reference_directory' in comparison:
            for rel,want in read(run/'control_reference.json')['evidence_hashes'].items():assert sha(a.root/rel)==want
        pred=[dict(json.loads(s),_line=i+1) for i,s in enumerate((base/'predictions.jsonl').read_text().splitlines())]
        rows=[]
        for expected in comparison['results'][name]['by_video']:
            vid=expected['video_id'];got=score_video([p for p in pred if p['video_id']==vid],[g for g in gt if g['video_id']==vid],scorer)
            for metric,value in got.items():assert value==expected[metric],(name,vid,metric)
            rows.append(dict(video_id=vid,**got))
        assert aggregate(rows)==comparison['results'][name]['aggregate']
        findings[name]=dict(aggregate=aggregate(rows),infer_fps=comparison['results'][name]['performance']['infer_fps'],by_video=[])
        for row in rows:
            m=row['primary_known_coordinate_gt'];findings[name]['by_video'].append(dict(video_id=row['video_id'],tp=m['tp'],fp=m['fp'],fn=m['fn'],f1=m['f1'],matched_gt_lines=sorted(pair['gt_line'] for pair in m['matches'])))
    changes=[]
    for c,n in zip(findings['control']['by_video'],findings['candidate']['by_video']):
        assert c['video_id']==n['video_id'];diff=n['f1']-c['f1'];wins+=diff>0;ties+=diff==0;losses+=diff<0
        old=set(c['matched_gt_lines']);new=set(n['matched_gt_lines'])
        changes.append(dict(video_id=c['video_id'],f1_difference=diff,gained_gt_lines=sorted(new-old),lost_gt_lines=sorted(old-new)))
    findings.update(verified_at=now(),wins=int(wins),ties=int(ties),losses=int(losses),changes=changes,
                    micro_f1_difference=comparison['micro_f1_difference'],macro_f1_difference=comparison['macro_f1_difference'],
                    supports_further_candidate_validation=comparison['supports_further_candidate_validation'],
                    production_adopted=False,official_score=False,training_runs=0,inference_runs=2)
    verified['metrics_reproduced']=True
    dump(EXP/'analysis'/('result_verification_'+a.run+'.json'),verified)
    dump(EXP/'analysis'/('comparison_'+a.run+'.json'),comparison)
    dump(EXP/'analysis'/('findings_'+a.run+'.json'),findings)
    print(json.dumps({k:v for k,v in findings.items() if k not in ['control','candidate','changes']},indent=2))

if __name__=='__main__':main()

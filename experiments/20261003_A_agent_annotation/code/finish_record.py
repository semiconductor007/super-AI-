"""Publish compact evidence; large predictions/checkpoints remain local."""
import json
from collections import Counter
from local_pilot import EXP,ROOT,dump,sha,now

def main():
    labels=json.loads((EXP/'A_agent_labels.json').read_text(encoding='utf-8'))
    protocol=json.loads((EXP/'analysis/local_protocol.json').read_text(encoding='utf-8'))
    raw=json.loads((EXP/'runs/local_oracle_calibration_v2/summary.json').read_text(encoding='utf-8'))
    compact=[]
    for r in raw['results']:
        row={k:r[k] for k in ('seed','shuffled_contact_types','checkpoint_sha256','threshold')}
        for k in ('train','development_proxy','confirmation_proxy','confirmation_untrained'):
            row[k]={a:b for a,b in r[k].items() if a!='per_clip'}
        if 'public' in r:row['public']={k:{a:b for a,b in r['public'][k].items() if a!='per_video'} for k in ('candidate','frozen_A0')}
        compact.append(row)
    dump(EXP/'analysis/results.json',dict(finished_at=now(),annotation_clips=25,annotation_frames=3995,
        events_by_type=Counter(e['event_type'] for c in labels['clips'] for e in c['events']),
        uncertain_intervals=sum(len(c['uncertain_intervals']) for c in labels['clips']),
        production_adoption=False,reason='Public cached-track accuracy decreases; oracle weak-label agreement is not competition accuracy',
        training_runs=6,epochs_each=180,total_epochs=1080,selected_checkpoint_epoch=10,new_calibration_training_runs=0,
        official_full_runs=0,server_power_on_requests=0,additional_human_work_requests=0,results=compact))
    dump(EXP/'analysis/provenance.json',dict(source_package='20261003_team_A_v1',
        source_inventory_sha256=labels['inventory_sha256'],label_sha256=sha(EXP/'A_agent_labels.json'),
        protocol_sha256=sha(EXP/'analysis/local_protocol.json'),
        source_files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted((EXP/'code').glob('*.py'))],
        public_track_sources=raw['results'][0]['public']['sources'],
        public_gt_sha256=raw['results'][0]['public']['gt_sha256'],
        local_checkpoint_directory='experiments/20261003_A_agent_annotation/runs/local_oracle_v1',
        runtime='bundled Python 3.12, numpy; no dependency installation or official environment change',
        source_note='recalibrate.py scorer path made a command argument after successful original run; training, selection and evaluation computations unchanged'))

if __name__=='__main__':main()

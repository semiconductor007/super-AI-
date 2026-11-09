"""Summarize already-scored fixed runs; never change matching or model selection."""
import argparse
import hashlib
import json
from pathlib import Path

ARMS = ['OFFICIAL', 'STATIC_FINAL', 'MASKED_TABLE', 'CHANNEL_TABLE', 'STREAM3D_TABLE_FAST']

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports, details, source_hashes = {}, {}, {}
    for arm in ARMS:
        root = args.scores / arm
        status = read(root / 'score_status.json')
        assert status['status'] == 'ok' and status['complete_inference_verified']
        for name, expected in status['files_sha256'].items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
        reports[arm] = read(root / 'comparison.json')
        assert reports[arm]['metadata']['arm'] == arm
        details[arm] = read(root / 'all130_safe_details.json')
        source_hashes[arm] = hashlib.sha256((root / 'comparison.json').read_bytes()).hexdigest()
    assert len({r['metadata']['labels_receipt_sha256'] for r in reports.values()}) == 1
    tables = {}
    for policy in ('safe', 'as_recorded'):
        tables[policy] = {}
        for scope in ('all130_diagnostic', 'camera_screened89_provisional', 'camera_issue41_diagnostic'):
            table = []
            for arm in ARMS:
                result = reports[arm]['results'][policy][scope]
                row = dict(arm=arm, fps=reports[arm]['metadata']['completion']['performance']['infer_fps'])
                for variant, value in result.items():
                    row[variant] = dict(micro=value['micro'], source_macro=value['source_group_macro'],
                                        GT_provenance=value['GT_provenance_recall_only'])
                table.append(row)
            tables[policy][scope] = table
    paired = {}
    for baseline in ('OFFICIAL', 'MASKED_TABLE'):
        base = details[baseline]['variants']['representative_time']
        base_hits = {(r['video_id'], r['event_id']) for r in base['event_details'] if r['status'] == 'TP'}
        base_groups = {r['source_group']: r for r in reports[baseline]['results']['safe']['all130_diagnostic']['representative_time']['per_source_group']}
        for arm in ARMS:
            if arm == baseline:
                continue
            hits = {(r['video_id'], r['event_id']) for r in details[arm]['variants']['representative_time']['event_details'] if r['status'] == 'TP'}
            changes = []
            for row in reports[arm]['results']['safe']['all130_diagnostic']['representative_time']['per_source_group']:
                before = base_groups[row['source_group']]
                changes.append(dict(source_group=row['source_group'],
                    delta_TP=row['TP']-before['TP'], delta_FP=row['FP']-before['FP'],
                    delta_FN=row['FN']-before['FN'],
                    delta_F1=None if row['F1'] is None or before['F1'] is None else row['F1']-before['F1']))
            paired[arm+'_vs_'+baseline] = dict(retained_GT=len(hits & base_hits),
                gained_GT=[list(k) for k in sorted(hits-base_hits)], lost_GT=[list(k) for k in sorted(base_hits-hits)],
                source_changes=changes, improved_groups=sum(r['delta_F1'] is not None and r['delta_F1'] > 1e-12 for r in changes),
                degraded_groups=sum(r['delta_F1'] is not None and r['delta_F1'] < -1e-12 for r in changes))
    output = dict(schema='external130_fixed_comparison_summary.v1', source_comparison_sha256=source_hashes,
        tables=tables, paired_reference_time=paired,
        interpretation='Mixed AI-visual and local-human reference; source independence unproven; estimated XY; exposed reference evaluation, not official score. No automatic adoption.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    for row in tables['safe']['all130_diagnostic']:
        print(json.dumps({k: row[k] if k in ('arm', 'fps') else row[k]['micro']
                          for k in ('arm', 'fps', 'representative_time', 'representative_spatiotemporal')}, ensure_ascii=False))

if __name__ == '__main__':
    main()

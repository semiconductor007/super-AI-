"""Declare a single source-evidenced geometry correction, not a stage sweep."""
from common import EXP, read, dump, sha, now, check_lock


def main():
    check_lock()
    path = EXP / 'analysis/pair_selection_protocol_v002.json'
    if path.exists():
        raise FileExistsError(path)
    first = read(EXP / 'analysis/pair_selection_protocol_v001.json')
    config = dict(first['config'])
    config.pop('eligible_alternative_stages')
    config['eligible_source_stages'] = ['e03', 'b0']
    module = EXP / 'versions/selection_v002/participant/pingpang/participant/event_selection_v002/selection.py'
    dump(path, dict(**{k: v for k, v in first.items() if k not in ('frozen_at', 'rationale', 'config', 'module_sha256')},
        frozen_at=now(), version=2, config=config, module_sha256=sha(module),
        module_relative_path=module.relative_to(EXP).as_posix(),
        previous_protocol_sha256=sha(EXP / 'analysis/pair_selection_protocol_v001.json'),
        previous_result_sha256=sha(EXP / 'runs/pair_selection_v002/development_evaluation.json'),
        support_sha256=sha(EXP / 'analysis/pair_support_v001.json'),
        rationale='V001 branch membership proxy includes greedy temporal suppression. Verified original E06 function retains all 12 fixed disagreement alternatives (11 suppressed before E06). Use actual spatial keep instead; all confidence/context/uniqueness/spacing rules unchanged. Only existing thresholded E03/B0 alternatives, not arbitrary z peaks.',
        protocol_amendment='V001 remains stopped and is not silently retuned. This separately declared correction follows verified control-flow evidence, after v001 development was inspected; not blind and not proof of generalization.',
        further_search='No threshold, context, source-list or spacing sweep after this corrected run; failure keeps parent. Success is only grounds for a frozen confirmation batch.'))
    print(dict(path=str(path), sha256=sha(path)))


if __name__ == '__main__':
    main()

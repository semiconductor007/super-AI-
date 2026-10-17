"""Freeze one conservative first-seed selector before its development evaluation."""
from common import EXP, dump, sha, now, check_lock


def main():
    check_lock()
    out = EXP / 'analysis/pair_selection_protocol_v001.json'
    if out.exists():
        raise FileExistsError(out)
    module = EXP / 'versions/selection_v001/participant/pingpang/participant/event_selection_v001/selection.py'
    config = dict(conditional_class_threshold=.9, context_radius=7, parent_minimum_gap=10,
                  eligible_alternative_stages=['2d_selected', 'z_selected'])
    dump(out, dict(frozen_at=now(), scope='Single development pair substitution prototype; no GT in selector',
        rationale=dict(threshold='Existing .9 diagnostic level, not calibrated existence probability or newly swept',
                       context='Actual temporal receptive field is 15 frames; require seven real frames on either side',
                       gap='Only reopen existing less-than-10-frame competitions, preserve other parent spacing',
                       geometry='Alternative must already have survived 2D or z branch selection',
                       ambiguity='Mutually unique pairs only; otherwise fall back to parent',
                       prototype_limit='No standalone rejection, addition, new coordinates or recovered unfiltered peaks'),
        config=config, seed=20261016, checkpoint_epoch=79,
        module_sha256=sha(module),
        checkpoint_sha256='f1b123e6fb5ac2f5468a39591292d592415bc1f666fce84dea39a30c691268b8',
        input_receipt_sha256=sha(EXP / 'runs/candidate_coordinate_wiring_v001/receipt.json'),
        input_stream_sha256=sha(EXP / 'runs/candidate_coordinate_wiring_v001/scored_coordinate_candidates.jsonl'),
        cache_index_sha256=sha(EXP / 'runs/pilot_v001_features/index.json'),
        split_sha256=sha(EXP / 'analysis/split.json'),
        prior_knowledge='Development class diagnostics have already been viewed; this is development, not blind evidence',
        evaluation=dict(primary='One-to-one coverage of eligible annotated landing intervals, exact canonical interval',
                        secondary='Outputs in eligible hit-only intervals, overlaps/unknowns separately',
                        time_only=True, official_xy_or_validity_scoring=False,
                        no_full_video_precision_or_f1=True, confirmation_opened=False,
                        proceed_gate='No loss in annotated landing coverage and either greater coverage or fewer hit-only outputs',
                        failure='Keep parent; no threshold/stage/guard sweep after this result')))
    print(dict(protocol=str(out), sha256=sha(out)))


if __name__ == '__main__':
    main()

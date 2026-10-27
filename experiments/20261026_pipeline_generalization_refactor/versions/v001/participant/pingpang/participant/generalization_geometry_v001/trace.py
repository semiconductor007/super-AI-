"""Read-only event provenance from already computed diagnostics; no model calls."""
from ..contact_pair_v001.book import candidate_book


def identity(p):
    return int(p['frame_id']), float(p['x']), float(p['y'])


def event_id(p):
    f, x, y = identity(p)
    return f'{f}:{x.hex()}:{y.hex()}'


def build_trace(d, final, meta):
    book = {}
    auto = d.get('automatic_z', {})
    raw = {r['observed_frame_id']: r for r in d.get('raw_detections', [])
           if not r.get('center_is_padding')}
    regs = {r['frame_id']: r for r in auto.get('registration', [])}
    chosen = next((r for r in auto.get('reference_review', [])
                   if r['frame_id'] == auto.get('reference_frame')), None)
    fps = auto.get('actual_container_fps') or meta.fps
    e03_times = {r['frame_id']: r.get('timestamp_sec') for r in d.get('e03', {}).get('centers', [])}

    def row(p):
        key = identity(p)
        if key not in book:
            f, x, y = key
            observed = raw.get(f, {})
            q = observed.get('detection')
            reg = regs.get(f, {})
            book[key] = dict(event_id=event_id(p), frame_id=f, x=x, y=y,
                input_frame_id=observed.get('input_frame_id'),
                raw_observation_matches=bool(q and q['x'] == x and q['y'] == y),
                observation_time_sec=f/fps, time_source='container_average_fps' if
                    auto.get('actual_container_fps') else 'manifest_integer_fps',
                e03_time_source=d.get('timestamp_source'),
                e03_timestamp_sec=e03_times.get(f),
                reference_frame=auto.get('reference_frame'),
                geometry_status=None if chosen is None else chosen['geometry'].get('reason'),
                registration_status=reg.get('status', 'unknown'),
                registration_coordinates=reg.get('coordinate_contract'),
                sources=[], selected_stages=[], decisions=[])
        return book[key]

    def stage(name, events, source=False):
        for p in events:
            r = row(p)
            target = r['sources'] if source else r['selected_stages']
            if name not in target:
                target.append(name)

    def note(p, at, action, reason, blockers=(), **extra):
        row(p)['decisions'].append(dict(stage=at, action=action, reason=reason,
            blocking_event_ids=[event_id(q) for q in blockers], **extra))

    b0 = d.get('baseline_events', [])
    candidates = d.get('e03', {}).get('candidates', [])
    stage('B0', b0, True)
    stage('E03', candidates, True)
    stage('Z_valley', auto.get('candidates', []), True)
    for candidate in candidate_book(d):
        if 'b0_unsuppressed_y_maximum' in candidate['stages']:
            stage('B0_unsuppressed_y_maximum', [candidate], True)
            if identity(candidate) not in {identity(p) for p in b0}:
                note(candidate, 'B0', 'not_selected', 'B0_internal_reason_not_recorded')
    stages = [('B0', b0), ('E03_supplement', d.get('combined_before_filter', [])),
              ('E06', d.get('combo_final_original', [])),
              ('E05', d.get('final_release_output', [])),
              ('Z', auto.get('events', [])), ('base_fusion', auto.get('fused', []))]
    for name, key in [('joint', 'z_joint_v001'), ('plane', 'z_plane_v001'),
                      ('gap', 'z_gap_v001'), ('old_head', 'contact_pair_v001')]:
        stages.append((name, d.get(key, {}).get('final_output', [])))
    stages.append(('final', final))
    for name, events in stages:
        stage(name, events)
    stage('gap_short', d.get('z_gap_v001', {}).get('after_short_gap', []))
    for p in d.get('ds_unified_v001', {}).get('original_output', []):
        stage('new_head_input', [p])
    stage('new_head', [r for r in d.get('ds_unified_v001', {}).get('decisions', []) if not r['deleted']])

    # Reconstruct the already-defined supplement guard in its original order.
    # This is diagnostic only; it never changes the selected event arrays.
    accepted = {identity(p) for p in d.get('additions', [])}
    prior = list(b0)
    for p in candidates:
        blockers = [q for q in prior if abs(p['frame_id']-q['frame_id']) < 10]
        add = identity(p) in accepted
        note(p, 'E03_supplement', 'added' if add else 'not_added',
             'retained_original_supplement' if add else
             'ten_frame_guard' if blockers else 'unknown_recorded_reason', blockers)
        if add:
            prior.append(p)
    for r in d.get('e06', {}).get('decisions', []):
        note(r['event'], 'E06', 'kept' if r['kept'] else 'removed', r['reason'])
    by_frame = {p['frame_id']: p for p in candidates}
    prior = list(d.get('combo_final_original', []))
    for r in d.get('local_release', {}).get('decisions', []):
        p = by_frame.get(r['frame_id'])
        if p is None:
            continue
        radius = 1 if r['reason'] == 'one_frame_duplicate_guard' else 9
        blockers = ([q for q in prior if abs(p['frame_id']-q['frame_id']) <= radius]
                    if r['reason'] in ('one_frame_duplicate_guard', 'ten_frame_guard_preserved') else [])
        note(p, 'E05', 'added' if r['accepted'] else 'not_added', r['reason'], blockers)
        if r['accepted']:
            prior.append(p)
    prior = []
    selected_z = {identity(p) for p in auto.get('events', [])}
    for p in auto.get('candidates', []):
        valid = p.get('height_pass') and p.get('xy_pass')
        kept = identity(p) in selected_z
        blockers = prior[-1:] if valid and not kept else []
        note(p, 'Z', 'selected' if kept else 'not_selected',
             'height_or_xy_gate' if not valid else 'z_valley_selected' if kept else
             'ten_frame_guard', blockers)
        if kept:
            prior.append(p)
    prior = list(auto.get('events', []))
    fused = {identity(p) for p in auto.get('fused', [])}
    for p in sorted(auto.get('current_2d', []), key=lambda p: p['frame_id']):
        blockers = [q for q in prior if abs(p['frame_id']-q['frame_id']) < 10]
        present = identity(p) in fused
        note(p, 'base_fusion', 'present' if present else 'not_added',
             'original_fusion_output' if present else 'ten_frame_guard', blockers)
        if not blockers:
            prior.append(p)
    for r in d.get('z_joint_v001', {}).get('decisions', []):
        blockers = [dict(frame_id=q['other_frame_id'], x=q['other_x'], y=q['other_y'])
                    for q in r.get('conflicts', [])]
        note(r['candidate'], 'joint', 'added' if r.get('accepted') else 'unchanged',
             r['decision'], blockers)
    for name, rows in [('plane', d.get('z_plane_v001', {}).get('decisions', [])),
                       ('gap_short', d.get('z_gap_v001', {}).get('short_gap_decisions', [])),
                       ('gap_one_side', d.get('z_gap_v001', {}).get('one_sided_decisions', []))]:
        for r in rows:
            evidence = r.get('evidence', r.get('geometry', {}))
            note(r['event'], name, 'kept' if r['kept'] else 'removed',
                 evidence.get('reason', 'recorded_geometric_decision'),
                 geometry_reference_frame=auto.get('reference_frame'))
    for change in d.get('contact_pair_v001', {}).get('changes', []):
        old, new = change['old']['candidate'], change['new']['candidate']
        note(old, 'old_head', 'replaced', change['reason'], replacement_event_id=event_id(new))
        note(new, 'old_head', 'replacement', change['reason'], replaced_event_id=event_id(old))
    for r in d.get('ds_unified_v001', {}).get('decisions', []):
        note(r, 'new_head', 'removed' if r['deleted'] else 'kept',
             'frozen_threeclass_policy', z_known=r['z_known'],
             p_landing=r.get('p_landing'), p_racket_hit=r.get('p_racket_hit'))
    for r in d.get('static_revisit_v001', {}).get('decisions', []):
        note(r['event'], 'static', 'kept' if r['kept'] else 'removed', r['reason'])
    final_ids = {identity(p) for p in final}
    rows = []
    for key, r in sorted(book.items()):
        r['final_selected'] = key in final_ids
        rows.append(r)
    return dict(schema='g1_event_provenance.v1', video_id=meta.video_id,
        label_free=True, observation_time_is_average_fps_not_vfr_pts=True,
        e03_clock_may_differ=True, events=rows,
        final_event_ids=[event_id(p) for p in final],
        independent_evidence_warning='2D, Z, heads and geometric gates share upstream observations')

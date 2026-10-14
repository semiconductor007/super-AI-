"""Frozen, narrow changes to official contact generation and table gate order."""
import math
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
PREVIOUS = BASE.parent / 'local_improvement_20261013'
sys.dont_write_bytecode = True
for directory in (PREVIOUS / 'runtime', BASE.parent / 'official_visual_review_20261011/deps', PREVIOUS / 'code'):
    sys.path.insert(0, str(directory))
from participant.solution import Solution, MIN_GAP, CONF_TH, FALL_AMP, RISE_AMP
from core.types import Landing
from e06_local import event_decision

ARMS = ('official_reference', 'hard_post', 'soft_post', 'hard_pre', 'soft_pre',
        'hard_pre_no_amplitude', 'hard_pre_turn_add')
ANGLE_DEGREES = 45.0

def angle_at(trajectory, index):
    if index < 1 or index + 1 >= len(trajectory):
        return None
    a, b, c = trajectory[index-1:index+2]
    ux, uy = b[1]-a[1], b[2]-a[2]
    vx, vy = c[1]-b[1], c[2]-b[2]
    before, after = math.hypot(ux, uy), math.hypot(vx, vy)
    if before == 0 or after == 0:
        return None
    return dict(degrees=math.degrees(math.atan2(abs(ux*vy-uy*vx), ux*vx+uy*vy)),
                incoming_length=before, outgoing_length=after)

def predicates(trajectory, index, mode):
    _, x, y, _ = trajectory[index]
    prev_y, next_y = trajectory[index-1][2], trajectory[index+1][2]
    y_extremum = y > prev_y and y >= next_y
    amplitudes = y-prev_y >= FALL_AMP and y-next_y >= RISE_AMP
    y_original = y_extremum and amplitudes
    angular = dict(state='not_requested', passed=False)
    if mode == 'hard_pre_turn_add':
        adjacent = [angle_at(trajectory, k) for k in (index-1, index, index+1)]
        if any(a is None for a in adjacent):
            angular = dict(state='unknown', passed=False, reason='missing_or_zero_length_angle_support')
        else:
            left, middle, right = adjacent
            passed = (middle['degrees'] >= ANGLE_DEGREES
                      and middle['incoming_length'] >= FALL_AMP
                      and middle['outgoing_length'] >= RISE_AMP
                      and middle['degrees'] > left['degrees']
                      and middle['degrees'] >= right['degrees'])
            angular = dict(state='known', passed=passed, left_degrees=left['degrees'],
                           right_degrees=right['degrees'], **middle,
                           support_input_frames=[p[0] for p in trajectory[index-2:index+3]])
    passed = y_extremum if mode == 'hard_pre_no_amplitude' else y_original or angular['passed']
    return dict(passed=bool(passed), y_extremum=bool(y_extremum), original_amplitude_pass=bool(amplitudes),
                original_y_pass=bool(y_original), incoming_y=y-prev_y, outgoing_y=y-next_y,
                adjacent_input_frame_gaps=[trajectory[index][0]-trajectory[index-1][0],
                                           trajectory[index+1][0]-trajectory[index][0]], angular=angular)

class FixedDetection:
    def reset(self): self.current = None
    def detect(self, image, width, height): return self.current

class VariantSolution(Solution):
    def __init__(self, arm, bounds, width, height):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.bounds, self.width, self.height = arm, bounds, width, height
        self.det = FixedDetection()
        self.audit = {}
        self.reset(None)

    def _emit(self, need_future):
        output = []
        for j in range(1, len(self.traj)-need_future):
            fid, x, y, confidence = self.traj[j]
            evidence = predicates(self.traj, j, self.arm)
            if not evidence['passed']:
                continue
            event = dict(frame_id=max(0, fid-1), x=x, y=y)
            table_arm = 'e06_soft' if self.arm in ('soft_pre', 'soft_post') else 'e06_hard'
            decision = event_decision(event, confidence, self.bounds, self.width, self.height, table_arm)
            pre = self.arm in ('hard_pre', 'soft_pre', 'hard_pre_no_amplitude', 'hard_pre_turn_add')
            last_before = self.last_emit
            if pre and not decision['keep']:
                reason = 'table_rejected_before_gap'
            elif fid-self.last_emit < MIN_GAP:
                reason = 'blocked_by_gap'
            else:
                reason = 'emitted'
                output.append(Landing(**event))
                self.last_emit = fid
            if fid not in self.audit:
                self.audit[fid] = dict(input_frame_id=fid, event=event, original_confidence=confidence,
                    candidate=evidence, table_decision=decision, first_decision=reason,
                    table_gate_application=('pre_gap' if pre else 'post_gap' if self.arm in ('hard_post','soft_post') else 'diagnostic_only'),
                    last_emit_input_frame_before=last_before, need_future=need_future,
                    last_emit_input_frame_after=self.last_emit)
        return output

def replay(raw, arm, bounds, width, height):
    solution = VariantSolution(arm, bounds, width, height)
    generated = []
    for expected, row in enumerate(raw):
        assert row['input_frame_id'] == expected and row['target_frame_id'] == expected-1
        solution.det.current = row['detections']['official_reference']
        generated.extend(solution.process_frame(None, dict(frame_id=expected, width=width, height=height)))
    generated.extend(solution.finish_video(None))
    events = [dict(frame_id=e.frame_id, x=e.x, y=e.y) for e in generated]
    post_decisions = []
    if arm in ('hard_post', 'soft_post'):
        kept = []
        for event in events:
            point = raw[event['frame_id']+1]['detections']['official_reference']
            assert point is not None and point['x'] == event['x'] and point['y'] == event['y']
            gate = event_decision(event, point['conf'], bounds, width, height,
                                  'e06_hard' if arm == 'hard_post' else 'e06_soft')
            post_decisions.append(dict(event=event, **gate))
            if gate['keep']:
                kept.append(event)
        events = kept
    return dict(events=events, candidates=list(solution.audit.values()), post_decisions=post_decisions,
                conf_threshold=CONF_TH, min_gap=MIN_GAP, original_event_coordinates=True,
                temporal_resampling=False, interpolation=False, table_bounds=bounds,
                candidate_audit_scope='Predicate-passing candidates at first eligibility; not all angular-unknown points')

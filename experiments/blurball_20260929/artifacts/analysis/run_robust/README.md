# Post-hoc error analysis

Run: `/mnt/storage/experiments/blurball_20260929/run_robust`

No model calls, training, threshold changes, video modifications, or GPU decoding. All TP/FP/FN identities come from the frozen score.json.

For each angle and TP/FP/FN, sort by video_id, anchor frame, source line; take the first. TP/FN anchor=GT frame; FP anchor=prediction frame.

Each contact sheet shows TP/FP/FN rows and anchor−1/anchor/anchor+1 columns. Markers appear only at their labeled event frame. Yellow trails use only preceding detector observations.

- Detector visibility is not verified ball visibility; no per-frame ball GT is available here.
- A detection within ±1 frame and 50px of a contact supports event-stage investigation but does not prove the track was correct.
- Nearby detection support does not imply visibility on the exact contact frame; a missing contact-frame observation can still prevent a local-turn heuristic from firing.
- No nearby detection suggests missing tracking support; it does not prove whether occlusion, thresholding, or localization caused it.
- Nearest-event temporal/spatial comparisons are not causal attribution and do not change the score matching.
- The ±2..5-frame category is a descriptive window, not a new acceptance threshold.
- False positives remain causally unresolved without inspecting frames or per-frame ball/event-type labels.

Summary:
```json
{
  "detector_visibility_rate": 0.8330962541488858,
  "fn_nearby_detector_visibility_rate": 0.9537037037037037,
  "fn_exact_contact_frame_visible_count": 34,
  "fn_exact_contact_frame_within_50px_count": 34,
  "fn_evidence_counts": {
    "near_contact_ball_observation_exists_but_event_unmatched": 35,
    "visible_detections_but_none_within_50px_of_contact": 1
  },
  "fn_event_offset_counts": {
    "no_single_near_miss_explains_error": 32,
    "spatially_close_event_2_to_5_frames_away": 3,
    "event_within_time_tolerance_but_outside_spatial_tolerance": 1
  },
  "fp_event_offset_counts": {
    "no_single_near_miss_explains_error": 42,
    "spatially_close_event_2_to_5_frames_away": 3,
    "event_within_time_tolerance_but_outside_spatial_tolerance": 1
  },
  "tp_signed_frame_offset_counts": {
    "0": 45,
    "-1": 6,
    "1": 5
  },
  "tp_position_error_mean_px": 10.723556927421651,
  "tp_position_error_max_px": 40.51957541948357
}
```

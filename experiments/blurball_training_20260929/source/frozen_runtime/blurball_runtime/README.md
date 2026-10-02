# BlurBall competition adapter

Upstream: https://github.com/cogsys-tuebingen/blurball

Pinned commit: `2f0f5496f7ba4b5b1a36790749935121b2ce972d` (main observed 2026-09-29).

`vendor/blurball.py` is the **unchanged** upstream `src/models/blurball.py`.
`vendor/LICENSE.md` contains the upstream MIT license. Keep this notice when
copying/releasing the vendored model. Other files in this adapter implement the
competition integration and do not import the upstream training framework.

## Files and dependencies

Copy this entire `blurball_adapter/` directory into the target project. Runtime
requires only Python 3.10+, torch 2.1.2+, NumPy, and OpenCV. No upgrades to the
competition's torch/NumPy/CUDA/TensorRT dependencies are required. Inference does
not use Hydra, OmegaConf, torchvision, scipy, pandas, or matplotlib.

Official checkpoint: `blurball_best`, 6,156,034 bytes.

SHA-256: `3545206c7155194ea654899d33579c88c9fd8e82c632cbdbae3b0c0ec3f2985f`

Official share: https://cloud.cs.uni-tuebingen.de/index.php/s/6Z8TpM3sXRKHzGC

Verified download method (the public share token is not a private credential):

```sh
curl -L --retry 3 -u '6Z8TpM3sXRKHzGC:' \
  'https://cloud.cs.uni-tuebingen.de/public.php/webdav/blurball_best' \
  -o blurball_best
```

The checkpoint contains `model_state_dict`, loaded with `weights_only=True`,
CPU map_location and `strict=True`. No missing or extra state keys are ignored.
The model architecture uses only longstanding torch operators. Actual CUDA and
torch 2.1.2 execution must be confirmed on the target server; local syntax and
streaming logic checks alone do not establish GPU compatibility or accuracy.

## Model and preprocessing facts

- Three chronologically ordered RGB frames are concatenated as 9 channels.
- Official input/output size is 512 × 288. The model returns `{0: logits}` with
  shape `[batch, 3, 288, 512]`; output channel `j` belongs to input frame `j`.
- This is a blur-aware heatmap model, **not** separate center/angle/length heads.
  Heatmap sigmoid, threshold connected components, and weighted centroids give
  detection centers. Component heatmap mass is the upstream ranking score;
  a separate `confidence` field contains its maximum sigmoid probability.
- `preprocess_rgb` reproduces the official *training/evaluation* centered affine
  warp with `cv2.INTER_LINEAR`, followed by `/255`, RGB ImageNet mean
  `[.485,.456,.406]`, std `[.229,.224,.225]`. The inverse affine maps every output
  center and blur extent to original-image pixels. The competition's 1080p and
  720p frames both have the expected 16:9 aspect ratio.
- Our principal-axis blur direction is modulo 180 degrees and our
  `blur_length` is the full extent in original pixels. The upstream postprocessor
  returns half extent in model pixels; `blur_half_length_model` preserves that
  definition explicitly. Do not assume direction indicates velocity sign.
- The official generic video runner reads OpenCV BGR without converting to RGB;
  its dataset loader does read RGB. This adapter follows the trained RGB path.
- The upstream video preprocessing drops near-duplicate frames and its video
  runner leaves a partial final triplet unprocessed. Both behaviors would risk
  altering scored frame IDs. This adapter never deletes input frames and emits
  each real input frame exactly once, including the tail.
- Fixed upstream `max_disp=300` is not imposed: it can be resolution- and
  frame-rate-sensitive. Candidate trajectories and event logic can impose their
  own validation-calibrated temporal constraints.

## Integration

```python
from blurball_adapter import BlurBallPredictor, BlurBallStream

predictor = BlurBallPredictor('blurball_best', device='cuda:0',
                             threshold=0.5, amp=True)
predictor.warmup(batch_size=4)  # measure initialization separately
stream = BlurBallStream(predictor, step=3, batch_size=4)
trajectory = []
for frame_id, rgb in source:
    trajectory.extend(stream.push(rgb, frame_id))
trajectory.extend(stream.finish())
```

`push` may return an empty list while buffering. Results contain:
`frame_id`, `visible`, `x`, `y`, `score`, `confidence`, `blur_angle_deg`,
`blur_length`, and `candidates`. Invisible frames retain the original frame ID
with `x/y=None`, rather than producing a bogus point at (0,0). A fresh stream or
`reset()` is required for each video. IDs must strictly increase and are not
renumbered.

- `step=3`: non-overlapping triplets, faster. Default threshold 0.5.
- `step=1`: overlapping triplets, at most three observations per frame. Merges
  candidate lists and selects highest heatmap mass, as in the upstream default
  selection. Official recommended threshold is 0.7. Costs ~3× model work.
- Padding duplicates only the final model input for a short clip or incomplete
  step-3 triplet. Padded predictions are discarded. Real duplicated frames in
  the original video are preserved.
- `amp=True`: CUDA autocast float16, with sigmoid and postprocessing float32.
  Compare against `amp=False` on held-out validation before selecting it.
- This adapter detects ball positions only. Touch-table event identification,
  event merging and competition scoring are integration responsibilities.

## CLI

From the parent directory of this package:

```sh
python -m blurball_adapter.video_inference \
  --video /path/to/video.mp4 --weights /path/to/blurball_best \
  --output /path/to/trajectory.jsonl --step 3 --batch-size 4
python -m unittest blurball_adapter.test_inference -v
```

The CLI stores one row for every decoded frame and a separate metadata JSON with
full pipeline timing. Its timer includes decoding, RGB conversion, preprocessing,
GPU model inference, postprocessing and final flush; model loading/warmup and JSON
serialization are recorded/excluded separately. This timing is useful evidence,
but the final competition harness remains authoritative for scoring speed.

## Validation performed in local preparation

- All Python source files passed syntax compilation.
- 800 combinations of step (1/3), batch size (1/2/4/10), clip length (0–99)
  passed streaming tests with fake frame-tagged predictions: original IDs, exact
  frame/output-channel association, tail coverage and idempotent finish.
- The local machine has no torch/OpenCV in its selected Python runtime, so real
  checkpoint execution and the included image geometry/normalization tests must
  be run on the server. This is not reported as a real model evaluation.

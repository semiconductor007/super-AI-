# Optional final table guard

Explicit entrypoints:

- `participant.table_guard_v001.masked_solution:Solution` inherits the complete MASKED chain.
- `participant.table_guard_v001.channel_solution:Solution` inherits the complete CHANNEL chain.

Deploy this directory beside the existing participant modules. Put the chosen
checkpoint at `participant/weights/table_guard_v001/model_final.pth`; no old
module or default entrypoint is replaced. The unchanged `prior.py` is a byte copy
of the E06 v001 negative-evidence formula and defaults.

The model loads once in `prepare`. Configuration metadata is resolved in this
order: explicit `RunContext.extra["table_guard_metadata"]`, the checkpoint's
adjacent `metadata.json`, then the bundled metadata for the original full121
checkpoint. An external metadata file must supply the same schema keys as
`model_metadata.json`, including the chosen checkpoint SHA256. `num_classes`
and `table_label` determine model construction and the detection class; the
current model uses 91 and 67. No downloading, fitting, threshold search or
experiment-directory import occurs during inference.

Optional explicit context overrides are `table_guard_weights` and
`table_guard_device` (default `cuda:0`). A bad checkpoint or incompatible metadata
fails preparation; weak, missing or inconsistent predicted boxes retain the
parent events through the original neutral prior.

Sampling uses parent-provided RGB and native PTS at relative 0, .48 and .96 s.
An existing timestamp index needs at most three resizes. The online timestamp
path temporarily replaces the nearest candidate until each target is crossed;
it therefore resizes more early frames but retains at most three 320 RGB images.
Ties within 1e-12 s choose the earlier frame. There is no additional decoder.
Duration is last minus first PTS plus the median positive native interval.
Videos over 10 s skip table inference. Other eligible videos use one batch of
three predictions after the complete parent `finish_video`.

Per-video receipts under `table_guard_v001/<parent>/` record sample identities,
resize count and time, bounded RGB cache bytes, synchronized model-forward
time, preprocessing and post-gate time, decisions and parent/output counts.
Preparation cost is in `context.info["table_guard"]`. Parent receipts describe
only their own original scope; the official runner's whole inference timing
includes this wrapper, including receipt writes. Local synthetic checks are
not complete-video speed or accuracy evidence.

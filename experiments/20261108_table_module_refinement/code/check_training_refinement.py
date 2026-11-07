"""CPU-only geometry, deterministic sampling, and two-image finite-loss checks."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import train_table_refined as trainer

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / 'experiments/20261108_table_prior_potential'
EXP = Path(__file__).resolve().parents[1]


def digest_tensors(tensors):
    value = hashlib.sha256()
    for tensor in tensors:
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def main():
    import cv2
    import numpy as np
    import torch
    import torchvision

    started = time.perf_counter()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    seed = trainer.FIXED['seed']
    # Independent, explicit coordinates check both border boxes and interior boxes.
    image = torch.arange(3 * 320 * 320, dtype=torch.float32).reshape(3, 320, 320) / (3 * 320 * 320 - 1)
    boxes = torch.tensor([[0., 0., 320., 320.], [10., 20., 50., 80.], [100., 150., 250., 300.]])
    flipped_image, flipped_boxes = trainer.horizontal_flip(image, boxes)
    expected_flip = torch.tensor([[0., 0., 320., 320.], [270., 20., 310., 80.], [70., 150., 220., 300.]])
    assert torch.equal(flipped_boxes, expected_flip)
    assert torch.equal(flipped_image[:, :, 0], image[:, :, -1])
    twice_image, twice_boxes = trainer.horizontal_flip(flipped_image, flipped_boxes)
    assert torch.equal(twice_image, image) and torch.equal(twice_boxes, boxes)
    zoomed_image, zoomed_boxes = trainer.zoom_out(image, boxes, .8, 17, 31)
    expected_zoom = torch.tensor([[17., 31., 273., 287.], [25., 47., 57., 95.], [97., 151., 217., 271.]])
    assert torch.allclose(zoomed_boxes, expected_zoom, atol=1e-5)
    assert torch.equal(zoomed_image[:, 0, 0], torch.tensor([.485, .456, .406]))
    identity_image, identity_boxes = trainer.zoom_out(image, boxes, 1., 0, 0)
    assert torch.equal(identity_image, image) and torch.equal(identity_boxes, boxes)
    unchanged_input = digest_tensors([image, boxes])

    def augmentation_trace():
        generator = torch.Generator().manual_seed(seed)
        trace, originals = [], 0
        for _ in range(24):
            result, transformed = trainer.augment_training(image, boxes, generator)
            assert result.shape == image.shape and torch.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
            assert torch.isfinite(transformed).all() and transformed.min() >= 0 and transformed.max() <= 320
            assert (transformed[:, 2:] > transformed[:, :2]).all()
            trace.append(digest_tensors([result, transformed]))
            originals += int(torch.equal(result, image) and torch.equal(transformed, boxes))
        return trace, originals

    trace, originals = augmentation_trace()
    trace_again, originals_again = augmentation_trace()
    assert trace == trace_again and originals == originals_again and 0 < originals < len(trace)
    assert digest_tensors([image, boxes]) == unchanged_input
    data_path = PRIOR / 'runs/table_images_v001/samples.json'
    plan_path = PRIOR / 'runs/packet_v001/bundle/training_plan.json'
    allow_path = ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'
    data, plan = trainer.load(data_path), trainer.load(plan_path)
    whitelist = set(trainer.load(allow_path)['video_ids'])
    assert len(whitelist) == 121 and set(plan['expected_video_ids']) == whitelist
    assert {r['video_id'] for r in data['training_rows']} == whitelist
    assert {r['video_id'] for r in data['anchor_rows']} == whitelist
    sampling_checks = []
    jobs = [(f['fold_id'], set(f['train_video_ids']), set(f['validation_video_ids'])) for f in plan['folds']]
    jobs.append(('full121', whitelist, set()))
    for fit_id, train_ids, held_out in jobs:
        rows = [r for r in data['training_rows'] if r['video_id'] in train_ids]
        assert train_ids | held_out == whitelist and not train_ids & held_out
        generator = torch.Generator().manual_seed(seed)
        sampler, counts = trainer.source_sampler(rows, generator)
        first, second = list(sampler), list(sampler)
        replay, _ = trainer.source_sampler(rows, torch.Generator().manual_seed(seed))
        assert first == list(replay) and first != second
        assert len(first) == len(second) == len(rows) and sampler.replacement
        assert all(0 <= index < len(rows) and rows[index]['video_id'] not in held_out for index in first + second)
        assert set(counts) == {r['camera_family'] for r in rows}
        for row, weight in zip(rows, sampler.weights.tolist()):
            assert math.isclose(weight, 1 / math.sqrt(counts[row['camera_family']]), abs_tol=1e-12)
        draws = Counter(rows[index]['camera_family'] for index in first)
        assert sum(draws.values()) == len(rows) and not set(draws) - set(counts)
        sampling_checks.append(dict(fit_id=fit_id, images=len(rows), source_counts=counts,
                                    first_epoch_source_draws=dict(draws), first_epoch_unique_images=len(set(first)),
                                    fixed_seed_replay=True, generator_advances=True,
                                    optimizer_updates=12 * math.ceil(len(rows) / 8)))
    assert sum(r['optimizer_updates'] for r in sampling_checks) == 7284
    # Actual dataset items receive augmentation only in the training dataset.
    smoke_rows = []
    for vid in ('00_001', '22_001'):
        row = dict(next(r for r in data['training_rows'] if r['video_id'] == vid))
        path = ROOT / row['image']['path']
        assert path.is_relative_to(PRIOR / 'runs/table_images_v001/images')
        assert trainer.sha(path) == row['image']['sha256']
        row['_image_path'] = str(path)
        smoke_rows.append(row)
    augmented = trainer.Images(smoke_rows, torch.Generator().manual_seed(seed))
    items = [augmented[index] for index in range(2)]
    anchors = trainer.Images(smoke_rows)
    assert torch.equal(anchors[0][1]['boxes'], torch.tensor(smoke_rows[0]['boxes_320']))
    initialization = PRIOR / 'runs/pretrained_v001/ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
    assert trainer.sha(initialization) == trainer.COCO_SHA
    trainer.seed_all(seed)
    model = trainer.make_model(initialization)
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    state_before = digest_tensors(model.state_dict().values())
    loss_started = time.perf_counter()
    with torch.no_grad():
        losses = model([item[0] for item in items], [item[1] for item in items])
    assert all(torch.isfinite(value).item() for value in losses.values())
    assert digest_tensors(model.state_dict().values()) == state_before
    result = dict(
        schema='table_training_refinement_checks.v1', passed=True, created_utc=datetime.now(timezone.utc).isoformat(),
        scope=dict(device='cpu', image_forward_batches=1, images=2, optimizer_steps=0, training_fits=0,
                   event_scoring_runs=0, public15_used=False, protected33_used=False),
        geometry=dict(horizontal_flip_exact=True, flip_twice_identity=True, zoom_out_exact=True,
                      complete_box_preserved=True, canvas_rgb_exact=True, zoom_identity=True),
        augmentation=dict(repeated_seed_identical=True, trace_images=len(trace), untouched_images=originals,
                          image_and_box_ranges_valid=True, input_tensors_not_mutated=True,
                          anchor_dataset_augmentation_disabled=True, trace_sha256=hashlib.sha256(''.join(trace).encode()).hexdigest()),
        development_fix={'issue': 'Synthetic brightness/blur/resize float32 output reached 1.000000238418579 and failed strict RGB<=1.',
                         'resolution': 'Require RGB within 1e-6 roundoff of [0,1], then clamp this numerical roundoff to [0,1]; no augmentation range change.'},
        sampling=sampling_checks, planned_optimizer_updates=7284, refinement=trainer.REFINEMENT,
        real_image_loss=dict(video_ids=[r['video_id'] for r in smoke_rows], frames=[r['frame_id'] for r in smoke_rows],
                             image_sha256=[r['image']['sha256'] for r in smoke_rows],
                             components={k: float(v) for k, v in losses.items()},
                             model_state_unchanged=True, seconds=time.perf_counter() - loss_started),
        environment=dict(python=__import__('sys').version, torch=torch.__version__, torchvision=torchvision.__version__,
                         numpy=np.__version__, opencv=cv2.__version__),
        inputs=dict(development_whitelist_sha256=trainer.sha(allow_path), samples_sha256=trainer.sha(data_path),
                    old_plan_sha256=trainer.sha(plan_path), clean_coco_sha256=trainer.sha(initialization),
                    trainer_sha256=trainer.sha(Path(trainer.__file__)), check_script_sha256=trainer.sha(Path(__file__))),
        elapsed_seconds=time.perf_counter() - started,
        limitations='Only geometry, RNG, membership, strict COCO loading and finite CPU loss are checked; no model-quality, GPU-speed, or event-gain claim.')
    output = EXP / 'analysis/training_checks_v001.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(output, result)
    print(json.dumps(dict(passed=True, output=str(output), losses=result['real_image_loss']['components'],
                         elapsed_seconds=result['elapsed_seconds']), ensure_ascii=False))


if __name__ == '__main__':
    main()

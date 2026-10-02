"""Supervised BlurBall fine-tuning using training-video ball boxes only."""
from __future__ import annotations
import argparse
from collections import OrderedDict
from contextlib import nullcontext
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .prepare import atomic_json

SELECTION_RULE = ('maximize internal grouped holdout hit_rate_10px_at1080p at fixed threshold; '
                  'tie-break lower masked sigmoid MSE; official evaluation GT is excluded')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_seed(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class TripletDataset(Dataset):
    """Non-overlapping triplets; labels mask unannotated and padded frames."""
    def __init__(self, cache_dir, records, max_open=8):
        self.cache_dir = Path(cache_dir)
        self.records = records
        self.labels = []
        self.windows = []
        self._maps = OrderedDict()
        self.max_open = max_open
        for ri, record in enumerate(records):
            directory = self.cache_dir/record['relative_cache']
            with np.load(directory/'labels.npz', allow_pickle=False) as labels:
                self.labels.append({key: labels[key].copy() for key in labels.files})
            n = record['num_frames']
            for start in range(0, n, 3):
                if self.labels[ri]['known'][start:min(start+3, n)].any():
                    self.windows.append((ri, start))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        ri, start = self.windows[index]
        record = self.records[ri]
        n = record['num_frames']
        ids = np.minimum(np.arange(start, start+3), n-1)
        if ri not in self._maps:
            self._maps[ri] = np.load(self.cache_dir/record['relative_cache']/'rgb.npy', mmap_mode='r', allow_pickle=False)
            if len(self._maps) > self.max_open:
                self._maps.popitem(last=False)
        self._maps.move_to_end(ri)
        rgb = np.asarray(self._maps[ri][ids]).copy()
        tensor = rgb.transpose(0, 3, 1, 2).astype(np.float32) / np.float32(255.)
        mean = np.asarray([.485, .456, .406], dtype=np.float32)[None, :, None, None]
        std = np.asarray([.229, .224, .225], dtype=np.float32)[None, :, None, None]
        tensor = np.ascontiguousarray(((tensor-mean)/std).reshape(9, 288, 512))
        labels = self.labels[ri]
        known = labels['known'][ids].copy() & (np.arange(start, start+3) < n)
        return {'input': torch.from_numpy(tensor),
                'centers': torch.from_numpy(labels['centers_model'][ids].copy()),
                'known': torch.from_numpy(known), 'record_index': ri,
                'frame_ids': torch.from_numpy(ids),
                'centers_orig': torch.from_numpy(labels['centers_orig'][ids].copy())}


class MaskedGaussianMSE(nn.Module):
    def __init__(self, sigma=2.5):
        super().__init__()
        self.sigma = float(sigma)
        self.register_buffer('xs', torch.arange(512, dtype=torch.float32).view(1, 1, 1, 512), persistent=False)
        self.register_buffer('ys', torch.arange(288, dtype=torch.float32).view(1, 1, 288, 1), persistent=False)

    def forward(self, logits, centers, known):
        # Generate FP32 supervision from real box centers, never blur pseudo-labels.
        cx = centers[..., 0, None, None].float()
        cy = centers[..., 1, None, None].float()
        distance2 = (self.xs-cx).square() + (self.ys-cy).square()
        target = torch.exp(-distance2/(2*self.sigma*self.sigma))
        per_frame = (logits.float().sigmoid()-target).square().mean(dim=(-2, -1))
        mask = known.float()
        denominator = mask.sum()
        if denominator.item() == 0:
            return logits.sum()*0., 0
        loss = (per_frame*mask).sum()/denominator
        return loss, int(denominator.item())


def load_records(cache_dir, expected_videos):
    records = [json.loads(path.read_text()) for path in sorted(Path(cache_dir).glob('clips/*/metadata.json'))]
    if len(records) != expected_videos:
        raise ValueError(f'Expected {expected_videos} cached training videos, found {len(records)}')
    ids = [record['video_id'] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated video_id in training cache')
    for record in records:
        directory = Path(cache_dir)/record['relative_cache']
        if not (directory/'rgb.npy').is_file() or not (directory/'labels.npz').is_file():
            raise FileNotFoundError(directory)
    return records


def grouped_split(records, seed, validation_groups):
    groups = sorted({record['group'] for record in records})
    val_groups = sorted(set(validation_groups))
    if not val_groups or not set(val_groups).issubset(groups):
        raise ValueError('Validation groups must be nonempty and present in the cache')
    train_groups = sorted(set(groups)-set(val_groups))
    if not train_groups:
        raise ValueError('No training groups remain')
    train = [record for record in records if record['group'] in train_groups]
    val = [record for record in records if record['group'] in val_groups]
    return train, val, {'seed': seed, 'unit': 'source_video_parent_directory',
                        'group_selection': 'fixed before fitting: 03,08,11,15,23',
                        'train_groups': train_groups, 'validation_groups': val_groups,
                        'train_video_ids': [r['video_id'] for r in train],
                        'validation_video_ids': [r['video_id'] for r in val]}


def atomic_torch_save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    torch.save(data, temp)
    os.replace(temp, path)


def save_inference(path, model, epoch, train_loss, val):
    # This export deliberately contains no optimizer, RNG, NumPy or custom objects.
    atomic_torch_save(path, {'model_state_dict': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                            'epoch': int(epoch), 'train_loss': float(train_loss or 0.),
                            'validation_loss': float(val['loss']),
                            'validation_hit_rate_10': float(val['hit_rate_10px_at1080p']),
                            'validation_hit_rate_50': float(val['hit_rate_50px_at1080p'])})


def selection_rank(entry):
    return (entry['validation']['hit_rate_10px_at1080p'], -entry['validation']['loss'])


def restore_best_exports(run_dir, state):
    """Rebuild mutable best aliases from epoch exports committed in state.

    A newer, incomplete epoch may already have replaced a best alias. Never
    trust those aliases on resume, even when their filenames are present.
    Validate BOTH sources before changing either destination.
    """
    run_dir = Path(run_dir)
    copies = []
    for name in ('best_trained', 'best_overall'):
        selected = state[name]
        epoch = int(selected['epoch'])
        if epoch < (1 if name == 'best_trained' else 0) or epoch > int(state['epoch']):
            raise ValueError('Invalid committed selected epoch for '+name)
        source = run_dir/'weights'/('pretrained_evaluated.pth' if epoch == 0 else f'epoch_{epoch:03d}.pth')
        payload = torch.load(source, map_location='cpu', weights_only=True)
        if int(payload.get('epoch', -1)) != epoch or 'model_state_dict' not in payload:
            raise ValueError('Immutable export epoch/payload mismatch: '+str(source))
        expected = selected['validation']
        for key, metric in (('validation_loss','loss'), ('validation_hit_rate_10','hit_rate_10px_at1080p'),
                            ('validation_hit_rate_50','hit_rate_50px_at1080p')):
            if float(payload[key]) != float(expected[metric]):
                raise ValueError('Immutable export validation metadata mismatch: '+str(source))
        copies.append((source,run_dir/'weights'/(name+'.pth')))
    for source,destination in copies:
        temp = destination.with_name(destination.name+'.tmp')
        shutil.copyfile(source,temp)
        os.replace(temp,destination)


def publish_audit(run_dir, config, split, history, best_trained, best_overall, bad_epochs):
    """Publish complete evidence from committed history, including final resume."""
    run_dir = Path(run_dir)
    row = history[-1]
    checkpoint_sha = sha256(run_dir/'weights/best_trained.pth')
    audit = {'config':config,'split':split,'history':history,
             'wall_seconds':row['wall_seconds'],
             'peak_cuda_allocated_bytes':max(item['peak_cuda_allocated_bytes'] for item in history),
             'peak_cuda_reserved_bytes':max(item['peak_cuda_reserved_bytes'] for item in history),
             'public_validation_gt_used_for_training':False,
             'public_validation_gt_used_for_selection':False,
             'checkpoint_sha256':checkpoint_sha,
             'checkpoint_selection':{'selected_epoch':best_trained['epoch'],'rule':SELECTION_RULE,
                  'fixed_threshold':config['validation_threshold'],
                  'checkpoint_path':str(run_dir/'weights/best_trained.pth'),
                  'checkpoint_sha256':checkpoint_sha,
                  'internal_validation':best_trained['validation']},
             'best_overall':best_overall,
             'trained_beats_pretrained_on_selection_metric':selection_rank(best_trained)>selection_rank(history[0]),
             'stopped_early':bad_epochs>=config['patience'] if config['patience']>0 else False,
             'partial_epoch_smoke_run':bool(config['max_train_batches'])}
    atomic_json(run_dir/'training_audit.json',audit)
    atomic_json(run_dir/'weights/best_trained.provenance.json',{
        'checkpoint_sha256':checkpoint_sha,
        'public_validation_gt_used_for_training':False,
        'public_validation_gt_used_for_selection':False,
        'checkpoint_selection':audit['checkpoint_selection'],
        'training_audit_path':str(run_dir/'training_audit.json')})
    return audit


def make_loader(dataset, args, shuffle, epoch=0):
    generator = torch.Generator().manual_seed(args.seed+epoch)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=True, drop_last=False,
                      worker_init_fn=worker_seed, generator=generator,
                      persistent_workers=False)


@torch.inference_mode()
def validate(model, loader, dataset, criterion, runtime, device, amp, threshold):
    model.eval()
    total_loss, labelled, detected = 0., 0, 0
    hits = {10:0, 20:0, 50:0}
    errors = []
    started = time.perf_counter()
    for batch in loader:
        inputs = batch['input'].to(device, non_blocking=True)
        centers = batch['centers'].to(device, non_blocking=True)
        known_gpu = batch['known'].to(device, non_blocking=True)
        context = torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext()
        with context:
            logits = model(inputs)[0]
        loss, count = criterion(logits, centers, known_gpu)
        total_loss += float(loss)*count
        labelled += count
        maps = logits.float().sigmoid().cpu().numpy()
        known = batch['known'].numpy()
        truth = batch['centers_orig'].numpy()
        for bi in range(len(maps)):
            ri = int(batch['record_index'][bi])
            record = dataset.records[ri]
            frame = SimpleNamespace(inverse_affine=dataset.labels[ri]['inverse_affine'],
                                    width=record['width'], height=record['height'])
            for channel in range(3):
                if not known[bi, channel]:
                    continue
                candidates = runtime.decode_heatmap(maps[bi,channel], frame, threshold, 16)
                if not candidates:
                    continue
                candidate = candidates[0]
                delta = np.asarray([candidate['x'], candidate['y']])-truth[bi, channel]
                delta *= np.asarray([1920./record['width'], 1080./record['height']])
                error = float(np.linalg.norm(delta))
                errors.append(error)
                detected += 1
                for tolerance in hits:
                    hits[tolerance] += int(error <= tolerance)
    if not labelled:
        raise RuntimeError('Validation set contains no supervised ball centers')
    return {'loss': total_loss/labelled, 'labelled_frames': labelled,
            'detected_frames': detected, 'detection_coverage': detected/labelled,
            **{f'hit_rate_{t}px_at1080p': hits[t]/labelled for t in hits},
            'mean_error_detected_px_at1080p': float(np.mean(errors)) if errors else None,
            'median_error_detected_px_at1080p': float(np.median(errors)) if errors else None,
            'threshold': threshold, 'seconds': time.perf_counter()-started,
            'metric_scope': 'positive-labelled training holdout frames only; missing labels masked; not official event score'}


def write_logs(run_dir, row):
    with (run_dir/'epochs.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, allow_nan=False)+'\n')
    csv_path = run_dir/'epochs.csv'
    flat = {k:v for k,v in row.items() if not isinstance(v,dict)}
    flat.update({'val_'+k:v for k,v in row['validation'].items() if k != 'metric_scope'})
    exists = csv_path.exists()
    with csv_path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat))
        if not exists:
            writer.writeheader()
        writer.writerow(flat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--weights', required=True, help='Original official pretrained checkpoint')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--runtime-package', default='blurball_runtime')
    p.add_argument('--expected-videos', type=int, default=154)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--sigma', type=float, default=2.5)
    p.add_argument('--seed', type=int, default=20260929)
    p.add_argument('--validation-groups', default='03,08,11,15,23', help='Fixed folder groups held out before training')
    p.add_argument('--validation-threshold', type=float, default=.7)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--train-bn', action='store_true', help='Default freezes BN running statistics')
    p.add_argument('--resume', help='Trusted training state, not inference export')
    p.add_argument('--max-train-batches', type=int, default=0, help='Smoke test only; 0 means full epoch')
    p.add_argument('--evaluate-only', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.sigma <= 0:
        p.error('Invalid epoch/batch/split/sigma configuration')
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir/'epochs.jsonl').exists() and not args.resume:
        raise ValueError('Run directory already contains results; choose a fresh directory or --resume')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This training entry point requires an available CUDA GPU')
    amp = not args.fp32
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    runtime = importlib.import_module(args.runtime_package+'.inference')
    records = load_records(args.cache_dir, args.expected_videos)
    train_records, val_records, split = grouped_split(records, args.seed, args.validation_groups.split(','))
    split_hash = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    train_data = TripletDataset(args.cache_dir, train_records)
    val_data = TripletDataset(args.cache_dir, val_records)
    if not len(train_data) or not len(val_data):
        raise ValueError('Empty train/validation windows')
    config = vars(args).copy()
    config.update({'source_weights_sha256': sha256(args.weights), 'split_sha256': split_hash,
                   'torch': torch.__version__, 'cuda': torch.version.cuda,
                   'gpu': torch.cuda.get_device_name(device), 'amp': amp,
                   'loss': 'masked sigmoid MSE; continuous Gaussian center target',
                   'freeze_bn_statistics': not args.train_bn, 'train_windows':len(train_data),
                   'validation_windows':len(val_data), 'train_videos':len(train_records),
                   'validation_videos':len(val_records), 'selection_rule': SELECTION_RULE,
                   'public_validation_gt_used_for_training': False,
                   'public_validation_gt_used_for_selection': False,
                   'blur_supervision': 'none; only real ball-box centers are supervised'})
    if not args.resume:
        atomic_json(run_dir/'config.json', config)
        atomic_json(run_dir/'split.json', split)
        atomic_json(run_dir/'cache_manifest.json', records)
    predictor = runtime.BlurBallPredictor(args.weights, str(device), args.validation_threshold, amp)
    model = predictor.model
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = MaskedGaussianMSE(args.sigma).to(device)
    start_epoch, best_trained, best_overall, bad_epochs = 1, None, None, 0
    elapsed_previous = 0.
    wall_start = time.perf_counter()
    history = []
    if args.resume:
        if not (run_dir/'config.json').is_file():
            raise ValueError('Resume requires the original run directory and its immutable epoch exports')
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        if state['split_sha256'] != split_hash or state['source_weights_sha256'] != config['source_weights_sha256']:
            raise ValueError('Resume split/pretrained source mismatch')
        # Prevent accidental changes to selection/supervision during resume.
        old_config = state['config']
        for key in ('seed','sigma','learning_rate','validation_threshold','validation_groups','batch_size','train_bn','fp32','max_train_batches'):
            if old_config[key] != config[key]:
                raise ValueError('Resume configuration mismatch: '+key)
        restore_best_exports(run_dir,state)
        model.load_state_dict(state['model_state_dict'], strict=True)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scaler.load_state_dict(state['scaler_state_dict'])
        start_epoch = state['epoch']+1
        best_trained, best_overall = state['best_trained'], state['best_overall']
        bad_epochs = state['bad_epochs']
        elapsed_previous = state['wall_seconds']
        history = state['history']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        # Recover logs from the committed state if an interruption happened
        # between checkpoint publication and log publication.
        for log_name in ('epochs.jsonl','epochs.csv'):
            (run_dir/log_name).unlink(missing_ok=True)
        for historical_row in history:
            write_logs(run_dir,historical_row)
        publish_audit(run_dir,config,split,history,best_trained,best_overall,bad_epochs)
        atomic_json(run_dir/'latest_state.json',{'path':str(Path(args.resume).resolve()),'epoch':state['epoch']})
    else:
        validation = validate(model, make_loader(val_data,args,False), val_data, criterion,
                              runtime, device, amp, args.validation_threshold)
        baseline = {'epoch':0, 'train_loss':None, 'training_seconds':0.,
                    'wall_seconds':time.perf_counter()-wall_start, 'validation':validation,
                    'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(device),
                    'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(device)}
        best_overall = {'epoch':0, 'validation':validation}
        save_inference(run_dir/'weights/best_overall.pth',model,0,None,validation)
        save_inference(run_dir/'weights/pretrained_evaluated.pth',model,0,None,validation)
        history.append(baseline)
        write_logs(run_dir,baseline)
        print(json.dumps(baseline),flush=True)
    if args.evaluate_only:
        atomic_json(run_dir/'pretrained_validation.json',history[0])
        return
    for epoch in range(start_epoch,args.epochs+1):
        model.train()
        if not args.train_bn:
            for module in model.modules():
                if isinstance(module,nn.modules.batchnorm._BatchNorm):
                    module.eval()
        train_start=time.perf_counter()
        running, supervised, batches = 0.,0,0
        for batch in make_loader(train_data,args,True,epoch):
            optimizer.zero_grad(set_to_none=True)
            inputs=batch['input'].to(device,non_blocking=True)
            centers=batch['centers'].to(device,non_blocking=True)
            known=batch['known'].to(device,non_blocking=True)
            context=torch.autocast('cuda',dtype=torch.float16) if amp else nullcontext()
            with context:
                logits=model(inputs)[0]
            loss,count=criterion(logits,centers,known)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss; previous epoch checkpoints retained')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
            running+=float(loss.detach())*count
            supervised+=count
            batches+=1
            if batches%100==0:
                print(json.dumps({'epoch':epoch,'batch':batches,'masked_mse':running/max(supervised,1),
                                  'train_seconds':time.perf_counter()-train_start}),flush=True)
            if args.max_train_batches and batches>=args.max_train_batches:
                break
        torch.cuda.synchronize(device)
        training_seconds=time.perf_counter()-train_start
        validation=validate(model,make_loader(val_data,args,False),val_data,criterion,
                            runtime,device,amp,args.validation_threshold)
        row={'epoch':epoch,'train_loss':running/max(supervised,1),'training_seconds':training_seconds,
             'wall_seconds':elapsed_previous+time.perf_counter()-wall_start,'validation':validation,
             'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(device),
             'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(device)}
        if best_trained is None or selection_rank(row)>selection_rank(best_trained):
            best_trained={'epoch':epoch,'validation':validation}
            save_inference(run_dir/'weights/best_trained.pth',model,epoch,row['train_loss'],validation)
            bad_epochs=0
        else:
            bad_epochs+=1
        if selection_rank(row)>selection_rank(best_overall):
            best_overall={'epoch':epoch,'validation':validation}
            save_inference(run_dir/'weights/best_overall.pth',model,epoch,row['train_loss'],validation)
        save_inference(run_dir/f'weights/epoch_{epoch:03d}.pth',model,epoch,row['train_loss'],validation)
        history.append(row)
        state={'epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
               'scaler_state_dict':scaler.state_dict(),'config':config,'split_sha256':split_hash,
               'source_weights_sha256':config['source_weights_sha256'],'best_trained':best_trained,
               'best_overall':best_overall,'bad_epochs':bad_epochs,'history':history,
               'wall_seconds':row['wall_seconds'],'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
               'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
        state_path=run_dir/f'checkpoints/epoch_{epoch:03d}.state.pt'
        atomic_torch_save(state_path,state)
        atomic_json(run_dir/'latest_state.json',{'path':str(state_path),'epoch':epoch})
        write_logs(run_dir,row)
        publish_audit(run_dir,config,split,history,best_trained,best_overall,bad_epochs)
        print(json.dumps(row),flush=True)
        if args.patience>0 and bad_epochs>=args.patience:
            break
    print(json.dumps({'best_trained':best_trained,'best_overall':best_overall,
                      'audit':str(run_dir/'training_audit.json')}),flush=True)


if __name__=='__main__':
    main()

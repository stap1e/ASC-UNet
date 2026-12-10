# -*- coding: utf-8 -*-
# ASC-U-Net: adaptive semantic context learning for 3D medical image segmentation.
# Fully supervised and staged:
#   Stage A  local U-Net supervised training       (encoder + decoder)
#   Stage B  multi-context supervised training     (+ shared context branch and fusion)
#   Stage C  context gain learning                 (segmentation frozen, gain predictor only)
#   Stage D  optional joint training
# Every stage ends with a validation.  For a context model it reports the gain
# calibration and the routing quality measured on the validation cases, plus the
# Dice of the deployable adaptive inference.
#
#   python methods/asc_unet.py --cli_dataset FLARE20 --variant M6_gain_routed --device cuda:0
import argparse
import json
import logging
import os
import pprint
import random
import shutil
import sys
import time
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
from utils.standalone import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DETERMINISTIC,
    DEFAULT_DEVICE,
    DEFAULT_SEED,
    DATASET_CONFIGS,
    count_params,
    evaluate_local_volumes,
    init_log,
    write_run_stamp,
)
METHOD_NAME = os.path.splitext(os.path.basename(__file__))[0]
from models.asc_unet import (
    ASCExperimentConfig,
    ASCSupervisedLoss,
    ASCUNet3D,
    EpochBatchSampler,
    NestedContextH5Dataset,
    RepeatedPassBatchSampler,
    ShapeCodedCropDataset,
    budget_curve,
    calibrate_entropy_thresholds,
    gain_regression_metrics,
    gain_target_quantiles,
    initialize_from_unet_checkpoint,
    nested_context_collate_fn,
    oracle_volume_evaluate,
    per_class_dice,
    routing_metrics,
    set_stage,
    sliding_window_adaptive,
    stage_parameters,
    stage_step,
)

VARIANT_DIR = os.path.join(project_root, 'configs', 'asc_unet')
SNAPSHOT_DIRS = ('methods', 'utils', 'configs', 'models', 'scripts')
SEGMENTATION_PREFIXES = ('encoder.', 'decoder.', 'context_semantic_encoder.', 'context_fusion.', 'spacing_conditioner.')
LOGGED_DIAGNOSTICS = (
    'gain', 'predicted_gain', 'positive_gain_ratio', 'negative_gain_ratio', 'fusion_gate_mean', 'fusion_gate_std',
    'context_padding_ratio', 'context_invalid_ratio',
)


def get_parser(datasetname):
    cfgs = DATASET_CONFIGS[datasetname]
    parser = argparse.ArgumentParser(description=f'ASC-U-Net on {datasetname}')
    parser.add_argument('--dataset', type=str, default=datasetname, choices=DATASET_CONFIGS.keys())
    # dataset arguments
    parser.add_argument('--base_dir', type=str, default=cfgs['base_dir'])
    parser.add_argument('--labelnum', type=int, default=None,
                        help='number of labeled training cases; default: labelnum of the dataset YAML, else the alias default')
    parser.add_argument('--config', type=str, default=cfgs['config'], help='dataset YAML')
    # ASC-U-Net arguments
    parser.add_argument('--variant', type=str, default='M6_gain_routed',
                        help='model variant: a name under configs/asc_unet/ or the path of a variant YAML')
    parser.add_argument('--local_shape', type=int, nargs=3, default=None, metavar=('D', 'H', 'W'),
                        help='override model.local_shape')
    parser.add_argument('--context_shapes', type=int, nargs='+', default=None, metavar='N',
                        help='override model.context_shapes with flat D H W triples')
    parser.add_argument('--stages', type=str, default=None,
                        help="override the stage epochs of the variant, e.g. 'A:20,B:20,C:5' or 'C:5' (other stages 0)")
    parser.add_argument('--init_from', type=str, default=None,
                        help='ASC checkpoint whose segmentation modules initialise this run (to share one Stage-B '
                             'checkpoint between M5, M6 and M7); combine with --stages')
    parser.add_argument('--init_unet', type=str, default=None,
                        help='original unet_3D_wtcls checkpoint used as Stage-A initialisation (path or path:key)')
    parser.add_argument('--resume', type=int, default=1, help='resume from latest.pth of the run directory')
    # run control
    parser.add_argument('--max_train_cases', type=int, default=None, help='use only the first N training cases')
    parser.add_argument('--max_val_cases', type=int, default=None, help='validate on only the first N validation cases')
    parser.add_argument('--max_iters_per_epoch', type=int, default=0, help='0: the whole epoch (smoke tests)')
    parser.add_argument('--val_interval', type=int, default=0, help='also validate every N epochs (0: at stage ends only)')
    parser.add_argument('--val_window_batch', type=int, default=4, help='windows per forward of the volume analyses')
    parser.add_argument('--num_workers', type=int, default=0, help='data loader processes; 0 is portable on Windows')
    parser.add_argument('--threads', type=int, default=0, help='PyTorch CPU threads; 0 uses the PyTorch default')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE, help='cpu or cuda:N (index among visible CUDA devices)')
    parser.add_argument('--exp', type=str, default=None, help='experiment description (run directory suffix)')
    parser.add_argument('--checkpoint_path', type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument('--deterministic', type=str, default=DEFAULT_DETERMINISTIC)
    return parser


def load_variant(args) -> ASCExperimentConfig:
    """The variant YAML with the command-line shape and schedule overrides applied."""
    path = args.variant if os.path.exists(args.variant) else os.path.join(VARIANT_DIR, f'{args.variant}.yaml')
    if not os.path.exists(path):
        raise FileNotFoundError(f'unknown variant {args.variant!r}: {path} does not exist')
    experiment = ASCExperimentConfig.from_yaml(path)
    changes = {}
    if args.local_shape:
        changes['local_shape'] = tuple(int(v) for v in args.local_shape)
    if args.context_shapes:
        flat = [int(v) for v in args.context_shapes]
        if len(flat) % 3:
            raise ValueError('--context_shapes takes D H W triples')
        changes['context_shapes'] = tuple(tuple(flat[i:i + 3]) for i in range(0, len(flat), 3))
    if args.stages:
        epochs = dict.fromkeys(('stage_a_epochs', 'stage_b_epochs', 'stage_c_epochs', 'stage_d_epochs'), 0)
        for item in args.stages.split(','):
            stage, _, count = item.strip().partition(':')
            key = {'A': 'stage_a_epochs', 'B': 'stage_b_epochs', 'C': 'stage_c_epochs', 'D': 'stage_d_epochs'}.get(stage.upper())
            if key is None or not count.isdigit():
                raise ValueError(f"cannot read the stage schedule {args.stages!r}; expected e.g. A:20,B:20,C:5")
            epochs[key] = int(count)
        experiment = experiment.replace(training=experiment.training.replace(**epochs))
    if changes:
        experiment = experiment.replace(model=experiment.model.replace(**changes))
    experiment = experiment.replace(training=experiment.training.replace(num_workers=args.num_workers))
    experiment.validate()
    for stage in experiment.training.stages():  # fail when the schedule is read, not after Stage A
        if stage != 'A' and not experiment.model.context.enabled:
            raise ValueError(f'stage {stage} needs context.enabled=True, but variant {args.variant!r} has it disabled; '
                             f'use --stages A:<epochs>')
        if stage in ('C', 'D') and not experiment.model.gain.enabled:
            raise ValueError(f'stage {stage} needs gain.enabled=True, but variant {args.variant!r} has it disabled')
    return experiment


def read_ids(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return [line.strip() for line in handle if line.strip()]


def split_gain_cases(train_ids, training):
    """``(fit_ids, gain_ids)``: the cases of Stages A, B and D, and the cases whose gains Stage C learns from."""
    holdout = training.gain_holdout_cases
    if not holdout or 'C' not in training.stages():
        return list(train_ids), list(train_ids)
    if holdout >= len(train_ids):
        raise ValueError(
            f'training.gain_holdout_cases ({holdout}) must be smaller than the number of training cases ({len(train_ids)})'
        )
    return list(train_ids[:-holdout]), list(train_ids[-holdout:])


def load_volume(base_dir, case_id):
    """``(image [1, D, H, W] float32, label [D, H, W] int64)`` of one case of the repository's HDF5 layout."""
    import h5py

    with h5py.File(os.path.join(base_dir, 'labeled_h5', f'{case_id}.h5'), 'r') as handle:
        image = np.asarray(handle['image'][()], dtype=np.float32)
        label = np.asarray(handle['label'][()])
    return torch.from_numpy(image)[None], torch.from_numpy(label.astype(np.int64))


class VolumeDataset(torch.utils.data.Dataset):
    """Whole ``(image [1, D, H, W], label [D, H, W])`` volumes of the validation split."""

    def __init__(self, base_dir, case_ids):
        self.base_dir = base_dir
        self.case_ids = list(case_ids)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, index):
        image, label = load_volume(self.base_dir, self.case_ids[index])
        return image, label.long()


def to_device(batch, device):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        elif key == 'context_images':
            out[key] = [image.to(device, non_blocking=True) for image in value]
        elif key == 'context_valid_masks':
            out[key] = [None if mask is None else mask.to(device, non_blocking=True) for mask in value]
        else:
            out[key] = value
    return out


def resolve_device(args):
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('--device cuda was requested but no GPU is visible')
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {device.index} is outside the visible device list')
    elif device.type != 'cpu':
        raise ValueError('--device must be cpu or cuda[:N]')
    return device


def snapshot_code(target_dir):
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir)
    for item in SNAPSHOT_DIRS:
        source = os.path.join(project_root, item)
        if os.path.isdir(source):
            shutil.copytree(source, os.path.join(target_dir, item),
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pth'))
        else:
            print(f'Warning: {item} not found.')


def _plain(value):
    """JSON / log friendly version of a metrics dictionary."""
    if isinstance(value, torch.Tensor):
        return value.tolist() if value.numel() <= 64 else f'tensor{tuple(value.shape)}'
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


# --------------------------------------------------------------------------- validation
def volume_mean_dice(dice) -> float:
    """Mean foreground Dice of one volume; ``nan`` when the volume has no foreground."""
    return float(torch.nanmean(dice))


@torch.no_grad()
def validate_context(model, experiment, spacing, volumes, device, cost_weights, window_batch=4):
    """Gain calibration and routing quality on whole validation volumes.

    ``oracle_volume_evaluate`` computes every candidate of every window: an
    analysis with ground truth, not a deployable path.  The reported routing
    metrics use the *measured* gain of the selected action.
    """
    model.eval()
    local_shape, context_shapes = experiment.model.local_shape, experiment.model.context_shapes
    costs = model.context_router.candidate_costs(local_shape, context_shapes).to(device)
    records = [
        oracle_volume_evaluate(
            model, image.to(device), label.to(device), local_shape, context_shapes, spacing,
            candidate_costs=costs, cost_weights=cost_weights, oracle_cost_weight=0.0,
            ignore_index=experiment.loss.ignore_index, chunk_hint=window_batch,
        )
        for image, label in volumes
    ]
    metrics = {}
    for key in [key for key in records[0] if key.endswith('_dice')]:  # local, candidate_k, oracle, routed_w, entropy
        metrics[f'analysis_{key}'] = float(np.nanmean([volume_mean_dice(record[key]) for record in records]))

    gains = torch.cat([record['window_gains'] for record in records])
    valid = torch.cat([record['window_counts'] for record in records]) > 0
    metrics['window_positive_gain_ratio'] = float(((gains > 0) & valid).sum() / valid.sum().clamp_min(1))
    metrics['window_negative_gain_ratio'] = float(((gains < 0) & valid).sum() / valid.sum().clamp_min(1))
    metrics['window_actual_gain_mean'] = float(gains[valid].mean()) if valid.any() else float('nan')
    # the scale of the measured gain target (nats per voxel), recorded as required by the loss definition
    metrics.update({f"gain_target_{name}": value for name, value in gain_target_quantiles(gains, valid).items()})
    predicted = [record['predicted_gain'] for record in records]
    if predicted[0] is not None:
        predicted = torch.cat(predicted)
        metrics.update({f'gain_{name}': value for name, value in gain_regression_metrics(predicted, gains, valid).items()})
        for weight in cost_weights:
            actions = torch.cat([record[f'routed_{weight:g}_actions'] for record in records])
            routing = routing_metrics(actions, gains, costs.cpu(), cost_weight=weight)
            metrics.update({
                f'routed_w{weight:g}_oracle_agreement': routing['oracle_action_agreement'].item(),
                f'routed_w{weight:g}_oracle_regret': routing['oracle_utility_regret'].item(),
                f'routed_w{weight:g}_selected_cost': routing['selected_context_cost'].item(),
                f'routed_w{weight:g}_local_only_ratio': routing['local_only_ratio'].item(),
                f'routed_w{weight:g}_action_histogram': [round(v, 4) for v in routing['selected_context_distribution'].tolist()],
            })
        metrics['budget_curve'] = budget_curve(predicted, gains, costs.cpu(), cost_weights)
    metrics['oracle_action_histogram'] = torch.bincount(
        torch.cat([record['oracle_actions'] for record in records]), minlength=len(context_shapes) + 1
    ).tolist()
    if 'window_entropy' in records[0]:
        metrics['window_entropy'] = torch.cat([record['window_entropy'] for record in records])
    return metrics


@torch.no_grad()
def validate_adaptive(model, experiment, spacing, volumes, device, cost_weights, window_batch):
    """Deployable inference: every window is routed by the model's own router (no label in the path)."""
    model.eval()
    local_shape, context_shapes = experiment.model.local_shape, experiment.model.context_shapes
    weights = cost_weights if model.context_gain_predictor is not None else (0.0,)
    metrics = {}
    for weight in weights:
        values, executed = [], 0
        for image, label in volumes:
            label = label.to(device)
            result = sliding_window_adaptive(model, image.to(device), local_shape, context_shapes, spacing,
                                             cost_weight=weight, chunk_hint=window_batch)
            executed += result['executed_context_count']
            values.append(volume_mean_dice(per_class_dice(
                result['probs'].argmax(dim=0), label, model.num_classes, experiment.loss.ignore_index
            )))
        metrics[f'adaptive_w{weight:g}_dice'] = float(np.nanmean(values))
        metrics[f'adaptive_w{weight:g}_executed_contexts'] = executed
    return metrics


def validate(model, experiment, dataset_cfg, args, val_ids, spacing, device, logger, tag):
    """Everything that is measured on the validation cases at one point of the training."""
    metrics = {}
    # Same sliding-window protocol as the other methods of the repository (val_patch_size, count blending).
    valloader = VolumeDataset(args.base_dir, val_ids)
    mean_dice, dice_class = evaluate_local_volumes(valloader, model, dataset_cfg, device, args.val_window_batch)
    metrics['local_volume_dice'] = mean_dice.item()
    metrics['local_class_dice'] = [round(v, 4) for v in dice_class.tolist()]
    if experiment.model.context.enabled:
        volumes = [load_volume(args.base_dir, case_id) for case_id in val_ids]
        weights = tuple(experiment.training.val_cost_weights)
        if model.context_router.routing_mode == 'entropy' and experiment.model.routing.entropy_thresholds is None:
            model.context_router.entropy_thresholds = None  # recalibrated on the current model at every validation
        metrics.update(validate_context(model, experiment, spacing, volumes, device, weights, args.val_window_batch))
        entropies = metrics.pop('window_entropy', None)
        if model.context_router.routing_mode == 'entropy' and model.context_router.entropy_thresholds is None and entropies is not None:
            # M5: the default ramp is not calibrated; place the thresholds at validation quantiles.
            thresholds = calibrate_entropy_thresholds(entropies, len(experiment.model.context_shapes))
            model.context_router.entropy_thresholds = tuple(float(t) for t in thresholds)
            logger.info('calibrated entropy thresholds (normalised entropy quantiles): %s', [round(t, 4) for t in thresholds])
            metrics['entropy_thresholds'] = [float(t) for t in thresholds]
        if model.context_router.routing_mode != 'oracle':  # the oracle variant has no deployable path
            metrics.update(validate_adaptive(model, experiment, spacing, volumes, device, weights, args.val_window_batch))
    return metrics


def log_metrics(logger, writer, metrics, step, prefix):
    logger.info('%s:\n%s', prefix, pprint.pformat(_plain(metrics), width=140))
    for name, value in metrics.items():
        if isinstance(value, float) and np.isfinite(value) and writer is not None:
            writer.add_scalar(f'{prefix}/{name}', value, step)


# --------------------------------------------------------------------------- training
def case_loader(dataset, experiment, args, num_cases, batch_size, **kwargs):
    """Loader over whole cases: ``training.iters_per_epoch`` iterations per epoch, or one pass over the cases."""
    iters = experiment.training.iters_per_epoch
    common = dict(num_workers=experiment.training.num_workers, pin_memory=args.device.startswith('cuda'))
    if iters is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, **common, **kwargs)
    batches = RepeatedPassBatchSampler(num_cases, batch_size, iters, seed=args.seed)
    return DataLoader(dataset, batch_sampler=batches, **common, **kwargs)


def build_stage_a_loader(experiment, dataset_cfg, args, train_ids, batch_size):
    """Local crops for Stage A: fixed-size crops, or several sizes per batch for M1."""
    num_workers = experiment.training.num_workers
    if experiment.model.dynamic_shape.enabled and experiment.training.batch_shapes:
        dataset = ShapeCodedCropDataset(
            None, None, experiment.training.batch_shapes, batch_size, base_dir=args.base_dir, ids=train_ids,
            ignore_label=experiment.loss.ignore_index, seed=args.seed,
        )
        return DataLoader(dataset, batch_sampler=EpochBatchSampler(dataset, experiment.training.iters_per_epoch),
                          num_workers=num_workers, pin_memory=args.device.startswith('cuda'))
    dataset = NestedContextH5Dataset(
        args.base_dir, train_ids, experiment.model.local_shape, spacing=dataset_cfg.get('spacing', (1.0, 1.0, 1.0)),
        ignore_label=experiment.loss.ignore_index, random_flip=experiment.training.random_flip, return_context=False,
    )
    return case_loader(dataset, experiment, args, len(train_ids), batch_size)


def build_nested_loader(experiment, dataset_cfg, args, train_ids, batch_size):
    dataset = NestedContextH5Dataset(
        args.base_dir, train_ids, experiment.model.local_shape, experiment.model.context_shapes,
        spacing=dataset_cfg.get('spacing', (1.0, 1.0, 1.0)), ignore_label=experiment.loss.ignore_index,
        random_flip=experiment.training.random_flip, return_context=True,
    )
    return case_loader(dataset, experiment, args, len(train_ids), batch_size, collate_fn=nested_context_collate_fn)


def build_optimizer(model, stage, parameters, seg_lr, gain_lr, weight_decay):
    """AdamW with one group per learning rate: the gain predictor has its own rate in Stages C and D."""
    predictor_parameters = list(model.context_gain_predictor.parameters()) if model.context_gain_predictor is not None else []
    if stage in ('C', 'D') and predictor_parameters:
        segmentation = [p for p in parameters if not any(p is g for g in predictor_parameters)]
        groups = [group for group in ({'params': segmentation, 'lr': seg_lr}, {'params': predictor_parameters, 'lr': gain_lr})
                  if group['params']]
    else:
        groups = [{'params': parameters, 'lr': seg_lr}]
    return torch.optim.AdamW(groups, lr=seg_lr, weight_decay=weight_decay), [group['lr'] for group in groups]


def train_epoch(model, criterion, loader, optimizer, scaler, experiment, stage, epoch, base_lr, total_iters, iter_offset,
                device, logger, writer, args):
    set_stage(model, stage)
    if hasattr(loader.dataset, 'epoch'):
        loader.dataset.epoch = epoch  # read by fresh (non-persistent) workers
    amp = experiment.training.amp and device.type == 'cuda'
    accumulate = experiment.training.gradient_accumulation_steps
    num_candidates, per_step = len(model.context_shapes), experiment.training.num_contexts_per_step
    log_interval = max(1, len(loader) // 10)
    meters = {'count': 0}
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader):
        if args.max_iters_per_epoch and index >= args.max_iters_per_epoch:
            break
        iteration = iter_offset + index
        factor = (1.0 - min(iteration, max(total_iters - 1, 1)) / max(total_iters, 1)) ** 0.9  # poly decay of the repository
        for group, lr in zip(optimizer.param_groups, base_lr):
            group['lr'] = lr * factor
        if isinstance(batch, dict):
            batch = to_device(batch, device)
        else:
            batch = [item.to(device, non_blocking=True) for item in batch]
        candidate_indices = None
        if stage in ('B', 'D') and per_step < num_candidates:
            # balanced round robin over the candidates: a training-cost control, not routing
            candidate_indices = [(iteration * per_step + j) % num_candidates for j in range(per_step)]
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = stage_step(model, criterion, batch, stage, candidate_indices)
            total = loss['total_loss'] / accumulate
        scaler.scale(total).backward()
        if (index + 1) % accumulate == 0 or index + 1 == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            row = {'total_loss': loss['total_loss'].detach(), 'local_loss': loss['local_loss'].detach(),
                   'context_loss': loss['context_loss'].detach(), 'gain_loss': loss['gain_loss'].detach()}
            for name, value in loss['diagnostics'].items():
                if name in LOGGED_DIAGNOSTICS and value.numel():
                    row[name] = value.float().mean()
        for name, value in row.items():
            meters[name] = meters.get(name, 0.0) + float(value)
        meters['count'] += 1
        if (index + 1) % log_interval == 0 or index + 1 == len(loader):
            means = {name: value / meters['count'] for name, value in meters.items() if name != 'count'}
            logger.info('stage %s epoch %d iter %d/%d: %s', stage, epoch, index + 1, len(loader),
                        ' '.join(f'{name}={value:.4f}' for name, value in means.items()))
            if writer is not None:
                for name, value in means.items():
                    writer.add_scalar(f'train_{stage}/{name}', value, iteration)
            meters = {'count': 0}
    return iter_offset + len(loader)


def save(model, optimizer, scaler, experiment, args, stage, epoch, iter_num, metrics, path):
    checkpoint = {
        'model': model.state_dict(), 'stage': stage, 'epoch': epoch, 'iter_num': iter_num,
        'variant': experiment.to_dict(), 'dataset': args.dataset, 'labelnum': args.labelnum,
        'num_classes': model.num_classes, 'local_shape': tuple(experiment.model.local_shape),
        'context_shapes': [tuple(s) for s in experiment.model.context_shapes],
        'entropy_thresholds': getattr(model.context_router, 'entropy_thresholds', None) if model.context_router else None,
        'val_metrics': _plain(metrics) if metrics else None,
    }
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
        checkpoint['scaler'] = scaler.state_dict() if scaler is not None else None
    torch.save(checkpoint, path)


def main(args, dataset_cfg, experiment, run_dir, device):
    logger = init_log('global', logging.INFO, os.path.join(run_dir, 'log.txt'))
    logger.propagate = False
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(run_dir, 'tb'))
    except Exception as error:  # tensorboard is optional
        logger.warning('no tensorboard writer: %s', error)
        writer = None
    logger.info('command line:\n%s', pprint.pformat(vars(args), width=140))
    logger.info('dataset config:\n%s', pprint.pformat(dataset_cfg, width=140))
    logger.info('ASC-U-Net experiment:\n%s', pprint.pformat(experiment.to_dict(), width=140))

    training = experiment.training
    num_classes = int(dataset_cfg['nclass'])
    spacing = tuple(float(s) for s in dataset_cfg.get('spacing', (1.0, 1.0, 1.0)))
    seg_lr = training.lr if training.lr is not None else float(dataset_cfg['lr'])
    batch_size = training.batch_size if training.batch_size is not None else int(dataset_cfg['batch_size'])

    torch.manual_seed(args.seed)
    model = ASCUNet3D.from_config(experiment, num_classes).to(device)
    criterion = ASCSupervisedLoss(experiment.loss, num_classes)
    logger.info('parameters: %.3fM (context branch %s)', count_params(model), 'on' if model.enable_context else 'off')
    if args.init_unet:
        path, _, key = args.init_unet.partition(':')
        report = initialize_from_unet_checkpoint(model, path, key or None)
        logger.info('Stage-A initialisation from the original U-Net: %s', report.summary())

    train_ids = read_ids(os.path.join(args.base_dir, 'train_l.txt'))
    if len(train_ids) < args.labelnum:
        raise ValueError(f'{args.base_dir}/train_l.txt has {len(train_ids)} cases, but {args.labelnum} were requested')
    train_ids = train_ids[:args.labelnum]
    val_ids = read_ids(os.path.join(args.base_dir, 'val.txt'))
    if not val_ids:
        raise ValueError(f'{args.base_dir}/val.txt is empty')
    if args.max_train_cases:
        train_ids = train_ids[:args.max_train_cases]
    if args.max_val_cases:
        val_ids = val_ids[:args.max_val_cases]
    fit_ids, gain_ids = split_gain_cases(train_ids, training)
    logger.info('training cases: %d (Stage C measures its gain targets on %d cases), validation cases: %d',
                len(fit_ids), len(gain_ids), len(val_ids))

    amp = training.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    state = {'stage': None, 'epoch': -1, 'iter_num': 0, 'optimizer': None}
    latest = os.path.join(run_dir, 'latest.pth')
    if args.resume and os.path.exists(latest):
        checkpoint = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        state = {'stage': checkpoint['stage'], 'epoch': checkpoint['epoch'], 'iter_num': checkpoint['iter_num'],
                 'optimizer': checkpoint.get('optimizer'), 'scaler': checkpoint.get('scaler')}
        if model.context_router is not None and checkpoint.get('entropy_thresholds'):
            model.context_router.entropy_thresholds = tuple(checkpoint['entropy_thresholds'])
        logger.info('resumed %s at stage %s epoch %d (iter %d)', latest, state['stage'], state['epoch'], state['iter_num'])
    elif args.init_from:
        source = torch.load(args.init_from, map_location='cpu', weights_only=False)
        weights = source.get('model', source)
        wanted = {name: value for name, value in model.state_dict().items() if name.startswith(SEGMENTATION_PREFIXES)}
        missing = [name for name in wanted if name not in weights]
        if missing:
            raise RuntimeError(f'--init_from {args.init_from} lacks {len(missing)} segmentation tensors (e.g. {missing[:4]})')
        model.load_state_dict({**model.state_dict(), **{name: weights[name] for name in wanted}})
        logger.info('segmentation modules initialised from %s (%d tensors); the gain predictor starts fresh',
                    args.init_from, len(wanted))

    stage_epochs = training.stage_epochs()
    stages = [stage for stage in training.stages() if stage_epochs[stage] > 0]
    resume_at = state['stage'] if state['stage'] in stages else None
    summary = {}
    if resume_at is not None:  # stages finished by an earlier run keep their recorded validation
        for earlier in stages[:stages.index(resume_at)]:
            done = os.path.join(run_dir, f'val_stage{earlier}.json')
            if os.path.exists(done):
                with open(done, 'r', encoding='utf-8') as handle:
                    summary[f'stage_{earlier}'] = json.load(handle)
        stages = stages[stages.index(resume_at):]
    for stage in stages:
        epochs = stage_epochs[stage]
        stage_ids = gain_ids if stage == 'C' else fit_ids
        if stage == 'A':
            loader = build_stage_a_loader(experiment, dataset_cfg, args, stage_ids, batch_size)
        else:
            loader = build_nested_loader(experiment, dataset_cfg, args, stage_ids, batch_size)
        if stage == 'C' and len(gain_ids) == len(fit_ids):
            logger.warning('Stage C measures its gain targets on the training cases themselves: once the network fits '
                           'them, their gains shrink towards 0 and the predictor underestimates the gain on unseen cases '
                           '(compare predicted and actual gain in val_stageC.json; training.gain_holdout_cases)')
        optimizer, base_lr = build_optimizer(model, stage, stage_parameters(model, stage), seg_lr, training.gain_lr,
                                             training.weight_decay)
        resuming = resume_at == stage
        start_epoch = state['epoch'] + 1 if resuming else 0
        if resuming and state['optimizer'] is not None:
            try:
                optimizer.load_state_dict(state['optimizer'])
                if amp and state['scaler']:
                    scaler.load_state_dict(state['scaler'])
            except ValueError:
                logger.warning('optimizer state not restored: the parameter groups changed')
        if start_epoch >= epochs:  # the stage was already finished by an earlier run
            done = os.path.join(run_dir, f'val_stage{stage}.json')
            if os.path.exists(done):
                with open(done, 'r', encoding='utf-8') as handle:
                    summary[f'stage_{stage}'] = json.load(handle)
            continue
        total_iters = epochs * len(loader)
        iter_offset = start_epoch * len(loader)
        contexts = f'{min(training.num_contexts_per_step, len(model.context_shapes))} of {len(model.context_shapes)} contexts per step, '
        logger.info('=== stage %s: %d epochs, %d iterations, lr %.4g, gain lr %.4g, batch %d, %samp %s ===',
                    stage, epochs, total_iters, seg_lr, training.gain_lr, batch_size,
                    '' if stage == 'A' else contexts, amp)
        for epoch in range(start_epoch, epochs):
            begin = time.time()
            iter_offset = train_epoch(model, criterion, loader, optimizer, scaler, experiment, stage, epoch, base_lr,
                                      total_iters, iter_offset, device, logger, writer, args)
            logger.info('stage %s epoch %d finished in %.1fs', stage, epoch, time.time() - begin)
            save(model, optimizer, scaler, experiment, args, stage, epoch, iter_offset, None, latest)
            if args.val_interval and (epoch + 1) % args.val_interval == 0 and epoch + 1 < epochs:
                metrics = validate(model, experiment, dataset_cfg, args, val_ids, spacing, device, logger, f'val_S{stage}_e{epoch}')
                log_metrics(logger, writer, metrics, iter_offset, f'val/stage{stage}/epoch{epoch}')
                save(model, optimizer, scaler, experiment, args, stage, epoch, iter_offset, metrics, latest)
        # ---- end of the stage
        metrics = validate(model, experiment, dataset_cfg, args, val_ids, spacing, device, logger, f'val_S{stage}_final')
        log_metrics(logger, writer, metrics, iter_offset, f'val/stage{stage}/final')
        save(model, optimizer, scaler, experiment, args, stage, epochs - 1, iter_offset, metrics, latest)
        save(model, None, None, experiment, args, stage, epochs - 1, iter_offset, metrics,
             os.path.join(run_dir, f'stage{stage}_final.pth'))
        summary[f'stage_{stage}'] = metrics
        with open(os.path.join(run_dir, f'val_stage{stage}.json'), 'w', encoding='utf-8') as handle:
            json.dump(_plain(metrics), handle, indent=2, default=str)
        resume_at = None
    with open(os.path.join(run_dir, 'summary.json'), 'w', encoding='utf-8') as handle:
        json.dump(_plain(summary), handle, indent=2, default=str)
    if writer is not None:
        writer.close()
    return summary


if __name__ == '__main__':
    data_parser = argparse.ArgumentParser(add_help=False)
    data_parser.add_argument('--cli_dataset', choices=DATASET_CONFIGS, default='FLARE20')
    known_args, remaining_args = data_parser.parse_known_args()
    dataset_name = known_args.cli_dataset
    parser = get_parser(dataset_name)
    args = parser.parse_args(remaining_args)
    if args.num_workers < 0 or args.threads < 0 or args.val_window_batch < 1:
        parser.error('--num_workers and --threads must be nonnegative, and --val_window_batch must be positive')
    if args.labelnum is not None and args.labelnum < 1:
        parser.error('--labelnum must be positive')
    for filename in ('train_l.txt', 'val.txt', 'labeled_h5'):
        path = os.path.join(args.base_dir, filename)
        if not os.path.exists(path):
            parser.error(f'dataset path missing: {path}. Set --base_dir to an ASC-U-Net HDF5 dataset.')
    if args.threads:
        torch.set_num_threads(args.threads)

    if str(args.deterministic).lower() in ('true', '1', 'yes'):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = resolve_device(args)  # also sets CUDA_VISIBLE_DEVICES from --device
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    with open(args.config, encoding='utf-8') as handle:
        dataset_cfg = yaml.safe_load(handle)
    if args.labelnum is None:
        args.labelnum = int(dataset_cfg.get('labelnum', DATASET_CONFIGS[dataset_name]['labelnum']))
    experiment = load_variant(args)
    shapes = '-'.join('x'.join(str(v) for v in s) for s in experiment.model.context_shapes)
    run_name = f"{args.dataset}_seed{args.seed}_label{args.labelnum}_L{'x'.join(str(v) for v in experiment.model.local_shape)}"
    if experiment.model.context.enabled:
        run_name += f'_ctx{shapes}'
    if experiment.training.gain_holdout_cases and 'C' in experiment.training.stages():
        run_name += f'_hold{experiment.training.gain_holdout_cases}'
    if args.exp:
        run_name += f'_{args.exp}'
    run_dir = os.path.join(args.checkpoint_path, METHOD_NAME, experiment.name, run_name)
    os.makedirs(run_dir, exist_ok=True)
    experiment.save_yaml(os.path.join(run_dir, 'config.yaml'))

    run_stamp_path, run_stamp_text = write_run_stamp(
        checkpoint_root=args.checkpoint_path, method_name=METHOD_NAME, experiment=f'{experiment.name}/{run_name}',
        dataset=args.dataset, seed=args.seed, device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        config_path=args.config, cp_path=run_dir, method_file=os.path.abspath(__file__), project_root=project_root,
    )
    print(run_stamp_text)
    print(f'Run stamp saved to: {run_stamp_path}')
    if not (args.resume and os.path.exists(os.path.join(run_dir, 'latest.pth'))):
        snapshot_code(os.path.join(run_dir, 'code'))

    main(args, dataset_cfg, experiment, run_dir, device)

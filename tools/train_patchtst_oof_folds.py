import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch import optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Subset

from data_provider.data_factory import data_provider
from tools.export_residual_memory import build_model, set_seed
from utils.tools import EarlyStopping, adjust_learning_rate

plt.switch_backend('agg')


def parse_range(text):
    start_s, end_s = text.split(':', 1)
    start = int(start_s)
    end = int(end_s)
    if start < 0 or end <= start:
        raise ValueError('invalid range {}'.format(text))
    return start, end


def make_excluded_mask(n_items, holdout_start, holdout_end, gap):
    mask = np.zeros(n_items, dtype=bool)
    start = max(0, holdout_start - gap)
    end = min(n_items, holdout_end + gap)
    mask[start:end] = True
    return mask


def forward_batch(args, model, device, batch, criterion):
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.float().to(device)
    batch_y = batch_y.float().to(device)
    batch_x_mark = batch_x_mark.float().to(device)
    batch_y_mark = batch_y_mark.float().to(device)

    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)
    outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    f_dim = -1 if args.features == 'MS' else 0
    outputs = outputs[:, -args.pred_len:, f_dim:]
    true = batch_y[:, -args.pred_len:, f_dim:]
    return criterion(outputs, true)


def evaluate(args, model, device, loader, criterion):
    losses = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            losses.append(float(forward_batch(args, model, device, batch, criterion).item()))
    model.train()
    return float(np.mean(losses)) if losses else float('inf')


def save_train_val_curve(train_losses, val_losses, path):
    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 4.8))
    plt.plot(epochs, train_losses, marker='o', markersize=3, linewidth=1.8, label='Train')
    plt.plot(epochs, val_losses, marker='o', markersize=3, linewidth=1.8, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('OOF Fold Backbone Training')
    plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches='tight')
    plt.close()


def train_one_fold(args, fold_id, holdout_start, holdout_end, n_train, train_dataset, val_loader, device):
    excluded = make_excluded_mask(n_train, holdout_start, holdout_end, args.fold_gap)
    train_indices = np.flatnonzero(~excluded).tolist()
    if not train_indices:
        raise ValueError('fold {} has no train indices after exclusion'.format(fold_id))

    fold_dir = os.path.join(args.output_root, 'fold_{}'.format(fold_id))
    checkpoint_path = os.path.join(fold_dir, 'checkpoint.pth')
    if os.path.isfile(checkpoint_path) and not args.force_retrain:
        print('fold {} checkpoint exists; skipping {}'.format(fold_id, checkpoint_path), flush=True)
        return checkpoint_path

    os.makedirs(fold_dir, exist_ok=True)
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=args.drop_last,
    )
    model = build_model(args).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    train_steps = max(1, int(np.ceil(len(train_loader) / max(1, args.accumulation_steps))))
    scheduler = None
    if args.lradj == 'TST':
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            steps_per_epoch=train_steps,
            pct_start=args.pct_start,
            epochs=args.train_epochs,
            max_lr=args.learning_rate,
        )

    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    train_losses = []
    val_losses = []

    print(
        'fold {} holdout [{}:{}) gap {} train_windows {} excluded {}'.format(
            fold_id, holdout_start, holdout_end, args.fold_gap, len(train_indices), int(excluded.sum())
        ),
        flush=True,
    )

    for epoch in range(args.train_epochs):
        epoch_time = time.time()
        model.train()
        optimizer.zero_grad()
        epoch_losses = []

        for i, batch in enumerate(train_loader):
            accumulation_steps = max(1, args.accumulation_steps)
            accumulation_index = i % accumulation_steps
            is_last = (i + 1) == len(train_loader)
            current_accumulation_steps = accumulation_steps
            remainder = len(train_loader) % accumulation_steps
            if not args.drop_last and remainder and i >= len(train_loader) - remainder:
                current_accumulation_steps = remainder

            loss = forward_batch(args, model, device, batch, criterion)
            epoch_losses.append(float(loss.item()))
            (loss / current_accumulation_steps).backward()

            should_step = (accumulation_index + 1) == accumulation_steps or (is_last and not args.drop_last)
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                if args.lradj == 'TST':
                    adjust_learning_rate(optimizer, epoch + 1, args, scheduler=scheduler, printout=False)
                    scheduler.step()

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float('inf')
        val_loss = evaluate(args, model, device, val_loader, criterion)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        save_train_val_curve(train_losses, val_losses, os.path.join(fold_dir, 'loss_curve.png'))
        print(
            'fold {} epoch {} | train {:.7f} val {:.7f} time {:.1f}s'.format(
                fold_id, epoch + 1, train_loss, val_loss, time.time() - epoch_time
            ),
            flush=True,
        )
        early_stopping(val_loss, model, fold_dir)
        if early_stopping.early_stop:
            print('fold {} early stopping'.format(fold_id), flush=True)
            break
        if args.lradj != 'TST':
            adjust_learning_rate(optimizer, epoch + 1, args)

    return checkpoint_path


def validate_fold_ranges(args, n_train):
    fold_ranges = [parse_range(item) for item in args.fold_range]
    coverage = np.zeros(n_train, dtype=np.int64)
    for start, end in fold_ranges:
        if end > n_train:
            raise ValueError('fold end {} exceeds train length {}'.format(end, n_train))
        coverage[start:end] += 1
    if not np.all(coverage == 1):
        raise ValueError('fold ranges must cover [0,{}) exactly once; missing={} duplicated={}'.format(
            n_train, int(np.sum(coverage == 0)), int(np.sum(coverage > 1))
        ))
    return fold_ranges


def print_fold_plan(args, fold_ranges, n_train):
    print('OOF fold plan:', flush=True)
    print('  train_windows={}'.format(n_train), flush=True)
    print('  fold_gap={}'.format(args.fold_gap), flush=True)
    print('  output_root={}'.format(args.output_root), flush=True)
    for fold_id, (start, end) in enumerate(fold_ranges):
        excluded = make_excluded_mask(n_train, start, end, args.fold_gap)
        train_windows = int((~excluded).sum())
        print(
            '  fold {}: holdout=[{}:{}) holdout_n={} excluded_n={} train_n={} checkpoint={}'.format(
                fold_id,
                start,
                end,
                end - start,
                int(excluded.sum()),
                train_windows,
                os.path.join(args.output_root, 'fold_{}'.format(fold_id), 'checkpoint.pth'),
            ),
            flush=True,
        )


def parse_args():
    parser = argparse.ArgumentParser(description='Train PatchTST OOF fold backbones for R3D-Diff audit.')
    parser.add_argument('--fold_range', action='append', required=True, help='start:end holdout train-window range')
    parser.add_argument('--fold_gap', type=int, default=0)
    parser.add_argument('--output_root', type=str, required=True)
    parser.add_argument('--fold_specs_out', type=str, default='')
    parser.add_argument('--require_cuda', action='store_true', default=False)
    parser.add_argument('--dry_run', action='store_true', default=False)
    parser.add_argument('--force_retrain', action='store_true', default=False)

    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--model', type=str, default='PatchTST')
    parser.add_argument('--model_id', type=str, required=True)
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--root_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--seq_len', type=int, default=336)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, required=True)
    parser.add_argument('--enc_in', type=int, required=True)
    parser.add_argument('--dec_in', type=int, required=True)
    parser.add_argument('--c_out', type=int, required=True)

    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--n_heads', type=int, default=16)
    parser.add_argument('--e_layers', type=int, default=3)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--expand', type=int, default=2)
    parser.add_argument('--d_conv', type=int, default=4)
    parser.add_argument('--factor', type=int, default=3)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--distil', action='store_false', default=True)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--individual', action='store_true', default=False)
    parser.add_argument('--fc_dropout', type=float, default=0.2)
    parser.add_argument('--head_dropout', type=float, default=0.0)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--padding_patch', type=str, default='end')
    parser.add_argument('--revin', type=int, default=1)
    parser.add_argument('--affine', type=int, default=0)
    parser.add_argument('--subtract_last', type=int, default=0)
    parser.add_argument('--decomposition', type=int, default=0)
    parser.add_argument('--kernel_size', type=int, default=25)
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly')

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--drop_last', action='store_true', default=False)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--pct_start', type=float, default=0.3)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu_type', type=str, default='cuda')
    parser.add_argument('--augmentation_ratio', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2021)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    cuda_ok = torch.cuda.is_available() and args.use_gpu and args.gpu_type == 'cuda'
    if args.require_cuda and not cuda_ok and not args.dry_run:
        raise RuntimeError('CUDA is required for OOF fold training; refusing CPU fallback.')
    device = torch.device('cuda:{}'.format(args.gpu)) if cuda_ok else torch.device('cpu')

    train_dataset, _ = data_provider(args, 'train')
    n_train = len(train_dataset)
    fold_ranges = validate_fold_ranges(args, n_train)
    print_fold_plan(args, fold_ranges, n_train)
    if args.dry_run:
        print('dry_run=true; no training, checkpoint writing, or memory export was performed.', flush=True)
        return

    os.makedirs(args.output_root, exist_ok=True)
    _, val_loader = data_provider(args, 'val')

    specs = []
    for fold_id, (start, end) in enumerate(fold_ranges):
        ckpt = train_one_fold(args, fold_id, start, end, n_train, train_dataset, val_loader, device)
        specs.append('{}:{}:{}'.format(start, end, ckpt))

    if args.fold_specs_out:
        with open(args.fold_specs_out, 'w', encoding='utf-8') as f:
            f.write(' '.join(specs))
            f.write('\n')
        print('wrote {}'.format(args.fold_specs_out), flush=True)
    else:
        print('FOLD_SPECS="{}"'.format(' '.join(specs)), flush=True)


if __name__ == '__main__':
    main()

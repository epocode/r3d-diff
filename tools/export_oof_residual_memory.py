import argparse
import importlib
import os
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data_provider.data_factory import data_provider
from tools.export_residual_memory import build_model, inverse_if_needed, set_seed
from utils.metrics import metric


def parse_fold_spec(spec):
    parts = spec.split(':', 2)
    if len(parts) != 3:
        raise ValueError('fold spec must be start:end:checkpoint, got {}'.format(spec))
    start = int(parts[0])
    end = int(parts[1])
    checkpoint = parts[2]
    if start < 0 or end <= start:
        raise ValueError('invalid fold range in {}'.format(spec))
    return start, end, checkpoint


def predict_indices(args, dataset, indices, checkpoint, device):
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    f_dim = -1 if args.features == 'MS' else 0

    model = build_model(args).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    xs = []
    ys = []
    mus = []
    residuals = []
    x_marks = []
    y_marks = []

    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)

            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            mu = outputs[:, -args.pred_len:, f_dim:]
            y = batch_y[:, -args.pred_len:, f_dim:]
            x = batch_x[:, :, f_dim:]

            x_np = x.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            mu_np = mu.detach().cpu().numpy()

            if dataset.scale and args.inverse:
                x_np = inverse_if_needed(dataset, x_np)
                y_np = inverse_if_needed(dataset, y_np)
                mu_np = inverse_if_needed(dataset, mu_np)

            xs.append(x_np)
            ys.append(y_np)
            mus.append(mu_np)
            residuals.append(y_np - mu_np)
            x_marks.append(batch_x_mark.detach().cpu().numpy())
            y_marks.append(batch_y_mark[:, -args.pred_len:, :].detach().cpu().numpy())

    return {
        'x': np.concatenate(xs, axis=0),
        'y': np.concatenate(ys, axis=0),
        'mu': np.concatenate(mus, axis=0),
        'residual': np.concatenate(residuals, axis=0),
        'x_mark': np.concatenate(x_marks, axis=0),
        'y_mark': np.concatenate(y_marks, axis=0),
    }


def save_npz(path, arrays):
    mae, mse, rmse, mape, mspe = metric(arrays['mu'], arrays['y'])
    np.savez_compressed(
        path,
        x=arrays['x'],
        y=arrays['y'],
        mu=arrays['mu'],
        residual=arrays['residual'],
        x_mark=arrays['x_mark'],
        y_mark=arrays['y_mark'],
        metrics=np.array([mae, mse, rmse, mape, mspe], dtype=np.float64),
    )
    print('saved {} | n {} | mse {:.6f} mae {:.6f}'.format(path, arrays['y'].shape[0], mse, mae), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Assemble an OOF train residual memory from fold checkpoints.'
    )
    parser.add_argument('--fold', action='append', required=True, help='start:end:checkpoint.pth')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--copy_val_test_from', type=str, required=True)
    parser.add_argument('--require_cuda', action='store_true', default=False)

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
    parser.add_argument('--inverse', action='store_true', default=False)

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
    parser.add_argument('--des', type=str, default='Exp')
    parser.add_argument('--itr_index', type=int, default=0)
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
    if args.require_cuda and not cuda_ok:
        raise RuntimeError('CUDA is required for this OOF export; refusing CPU fallback.')
    device = torch.device('cuda:{}'.format(args.gpu)) if cuda_ok else torch.device('cpu')

    os.makedirs(args.output_dir, exist_ok=True)
    train_dataset, _ = data_provider(args, 'train')
    n_train = len(train_dataset)

    fold_specs = [parse_fold_spec(spec) for spec in args.fold]
    coverage = np.zeros(n_train, dtype=np.int64)
    chunks = []
    chunk_indices = []

    for start, end, checkpoint in fold_specs:
        if end > n_train:
            raise ValueError('fold end {} exceeds train length {}'.format(end, n_train))
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(checkpoint)
        indices = list(range(start, end))
        coverage[start:end] += 1
        print('predicting train indices [{}:{}) with {}'.format(start, end, checkpoint), flush=True)
        chunks.append(predict_indices(args, train_dataset, indices, checkpoint, device))
        chunk_indices.append(np.asarray(indices, dtype=np.int64))

    if not np.all(coverage == 1):
        missing = int(np.sum(coverage == 0))
        duplicated = int(np.sum(coverage > 1))
        raise ValueError('fold ranges must cover each train index exactly once; missing={} duplicated={}'.format(
            missing, duplicated
        ))

    order = np.argsort(np.concatenate(chunk_indices, axis=0))
    arrays = {}
    for key in ['x', 'y', 'mu', 'residual', 'x_mark', 'y_mark']:
        arrays[key] = np.concatenate([chunk[key] for chunk in chunks], axis=0)[order]
    save_npz(os.path.join(args.output_dir, 'train.npz'), arrays)

    for split in ['val', 'test']:
        src = os.path.join(args.copy_val_test_from, '{}.npz'.format(split))
        dst = os.path.join(args.output_dir, '{}.npz'.format(split))
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        shutil.copy2(src, dst)
        print('copied {} -> {}'.format(src, dst), flush=True)

    with open(os.path.join(args.output_dir, 'setting.txt'), 'w', encoding='utf-8') as f:
        for key, value in sorted(vars(args).items()):
            if key == 'fold':
                for fold in value:
                    f.write('fold={}\n'.format(fold))
            else:
                f.write('{}={}\n'.format(key, value))
        f.write('oof_train_residuals=true\n')
        f.write('val_test_source={}\n'.format(args.copy_val_test_from))


if __name__ == '__main__':
    main()

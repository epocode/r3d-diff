import argparse
import importlib
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import random
from types import SimpleNamespace

import numpy as np
import torch

from data_provider.data_factory import data_provider
from utils.metrics import metric


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_setting(args):
    return '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.expand,
        args.d_conv,
        args.factor,
        args.embed,
        args.distil,
        args.des,
        args.itr_index,
    )


def build_model(args):
    module = importlib.import_module('models.{}'.format(args.model))
    model = module.Model(args).float()
    return model


def inverse_if_needed(dataset, values):
    shape = values.shape
    return dataset.inverse_transform(values.reshape(shape[0] * shape[1], shape[2])).reshape(shape)


def export_split(args, model, device, flag, output_dir):
    dataset, loader = data_provider(args, flag)
    f_dim = -1 if args.features == 'MS' else 0

    xs = []
    ys = []
    mus = []
    residuals = []
    x_marks = []
    y_marks = []

    model.eval()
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

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    mu = np.concatenate(mus, axis=0)
    residual = np.concatenate(residuals, axis=0)
    x_mark = np.concatenate(x_marks, axis=0)
    y_mark = np.concatenate(y_marks, axis=0)

    mae, mse, rmse, mape, mspe = metric(mu, y)
    path = os.path.join(output_dir, '{}.npz'.format(flag))
    np.savez_compressed(
        path,
        x=x,
        y=y,
        mu=mu,
        residual=residual,
        x_mark=x_mark,
        y_mark=y_mark,
        metrics=np.array([mae, mse, rmse, mape, mspe], dtype=np.float64),
    )
    print(
        '{} saved to {} | x {} y {} mu {} residual {} | mse {:.6f} mae {:.6f}'.format(
            flag, path, x.shape, y.shape, mu.shape, residual.shape, mse, mae
        ),
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Export point-forecast residual memory for R3D-Diff Day 1.')

    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--model', type=str, default='DLinear')
    parser.add_argument('--model_id', type=str, required=True)
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--root_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, required=True)
    parser.add_argument('--enc_in', type=int, required=True)
    parser.add_argument('--dec_in', type=int, required=True)
    parser.add_argument('--c_out', type=int, required=True)
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='')
    parser.add_argument('--splits', type=str, default='train,val,test')
    parser.add_argument('--inverse', action='store_true', default=False)

    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=2048)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--expand', type=int, default=2)
    parser.add_argument('--d_conv', type=int, default=4)
    parser.add_argument('--factor', type=int, default=3)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--distil', action='store_false', default=True)
    parser.add_argument('--des', type=str, default='R3DDay1')
    parser.add_argument('--itr_index', type=int, default=0)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--individual', action='store_true', default=False)
    parser.add_argument('--fc_dropout', type=float, default=0.05)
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
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--drop_last', action='store_true', default=False)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu_type', type=str, default='cuda')
    parser.add_argument('--augmentation_ratio', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2021)

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    set_seed(args.seed)

    if torch.cuda.is_available() and args.use_gpu and args.gpu_type == 'cuda':
        device = torch.device('cuda:{}'.format(args.gpu))
    else:
        device = torch.device('cpu')
        args.use_gpu = False

    setting = build_setting(args)
    checkpoint = args.checkpoint or os.path.join(args.checkpoints, setting, 'checkpoint.pth')
    output_dir = args.output_dir or os.path.join('r3ddiff_memory', setting)
    os.makedirs(output_dir, exist_ok=True)

    model = build_model(args).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)

    with open(os.path.join(output_dir, 'setting.txt'), 'w', encoding='utf-8') as f:
        for key, value in sorted(vars(args).items()):
            f.write('{}={}\n'.format(key, value))
        f.write('setting={}\n'.format(setting))
        f.write('checkpoint={}\n'.format(checkpoint))

    print('Loaded checkpoint {}'.format(checkpoint), flush=True)
    print('Exporting residual memory to {}'.format(output_dir), flush=True)

    for flag in [item.strip() for item in args.splits.split(',') if item.strip()]:
        export_split(args, model, device, flag, output_dir)


if __name__ == '__main__':
    main()

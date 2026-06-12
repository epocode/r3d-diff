#!/usr/bin/env python3
"""Train D3U's SVQ condition model for ETTm1 96-192.

D3U's released cond_model_main.py parser exposes e_layers/d_model/n_heads, while
the released condition models read e_layers_c/d_model_c/n_heads_c. This shim
keeps the official model code untouched and supplies both sets of names.
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D3U SVQ pretrain shim")
    parser.add_argument("--d3u_dir", type=Path, default=Path("/root/coding/D3U"))
    parser.add_argument("--data_root", type=str, default="/root/coding/dataset/ETT-small/")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    parsed = parser.parse_args()

    args = argparse.Namespace(
        is_training=True,
        model_id="ETTm1_96_192",
        model="SVQ",
        seed=parsed.seed,
        task_name="long_term_forecast",
        checkpoints="./checkpoints/all/",
        data="ETTm1",
        root_path=parsed.data_root,
        data_path="ETTm1.csv",
        features="M",
        target="OT",
        freq="h",
        seq_len=96,
        label_len=48,
        pred_len=192,
        save=False,
        pos_embed=False,
        patch_len=16,
        patch_size=16,
        stride=8,
        padding_patch="end",
        enc_in=7,
        dec_in=7,
        c_out=7,
        distil=True,
        decomposition=False,
        kernel_size=15,
        fourier_factor=1.0,
        e_layers=2,
        e_layers_c=2,
        d_layers=1,
        d_layers_c=1,
        n_heads=8,
        n_heads_c=8,
        d_model=512,
        d_model_c=512,
        d_ff=512,
        dropout=0.2,
        embed="timeF",
        activation="gelu",
        output_attention=False,
        factor=3,
        factor_c=3,
        decay=0.8,
        commitment_weight=1.0,
        fc_dropout=0.2,
        head_dropout=0.0,
        p_hidden_dims=[128, 128],
        p_hidden_layers=2,
        wFFN=0,
        svq=1,
        codebook_size=256,
        sout=0,
        individual=0,
        revin=1,
        affine=0,
        subtract_last=0,
        length=96,
        num_codebook=1,
        use_norm=1,
        channel_independence=False,
        inverse=False,
        class_strategy="projection",
        num_workers=4,
        itr=1,
        train_epochs=100,
        batch_size=128,
        test_batch_size=64,
        patience=15,
        delta=0.001,
        learning_rate=0.0001,
        des="Exp",
        loss="MSE",
        lradj="type1",
        use_amp=False,
        use_gpu=True,
        gpu=parsed.gpu,
        use_multi_gpu=False,
        devices="0",
    )
    args.d3u_dir = parsed.d3u_dir
    return args


def main() -> None:
    args = build_args()
    os.chdir(args.d3u_dir)
    sys.path.insert(0, str(args.d3u_dir))

    from models.exp.exp_long_term_forecasting_point import Exp_Long_Term_Forecast

    args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)
    if args.use_gpu:
        torch.cuda.set_device(args.gpu)

    if args.seed == -1:
        args.seed = int(np.random.randint(2147483647))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    setting = "{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}".format(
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
        args.factor,
        args.embed,
        args.distil,
        args.des,
        0,
    )

    print("Args in experiment:")
    print(args)
    print("Using seed:", args.seed)
    print(">>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>".format(setting))
    exp = Exp_Long_Term_Forecast(args)
    exp.train(setting)

    print(">>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(setting))
    exp.test(setting, test=1)

    src = args.d3u_dir / "checkpoints" / "all" / setting / "checkpoint.pth"
    dst = args.d3u_dir / "pretrain_checkpoints" / "SVQ" / "all" / "ETTm1" / "192" / "checkpoint.pth"
    if not src.exists():
        raise FileNotFoundError(f"Expected point checkpoint was not produced: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print("Installed D3U condition checkpoint:")
    print(" ", dst)


if __name__ == "__main__":
    main()

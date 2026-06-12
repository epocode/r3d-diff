from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, save_loss_curve, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

import CRPS.CRPS as pscore

warnings.filterwarnings('ignore')


def _crps_per_sample(args):
    """
    CRPS computation for a single test sample (D3U protocol).
    Uses the CRPS PyPI package (pscore), per-timestep per-channel, then mean.

    args: tuple of (pred_samples, true)
        pred_samples: (num_samples, pred_len, c_out)
        true: (pred_len, c_out)

    Returns: scalar CRPS (mean over channels, then mean over timesteps)
    """
    pred_samples, true = args
    p_in = pred_samples.transpose(1, 0, 2)  # (pred_len, num_samples, c_out)
    t_in = true
    all_res = []
    for ch in range(pred_samples.shape[-1]):
        crps_per_step = np.zeros(len(t_in))
        for t in range(len(t_in)):
            res = pscore(p_in[t, :, ch], t_in[t, ch]).compute()
            crps_per_step[t] = res[0]
        all_res.append(crps_per_step)
    return np.mean(np.array(all_res), axis=0).mean()


def _quantile_loss(target, forecast, q):
    return 2.0 * np.sum(np.abs((forecast - target) * ((target <= forecast) * 1.0 - q)))


class ProbabilisticMetricAccumulator:
    """
    Probabilistic metric accumulator aligned with D3U (ICLR 2025) protocol.

    CRPS: uses CRPS PyPI package (pscore), per-timestep per-channel, mean over all.
    CRPS_SUM: D3U calc_quantile_CRPS_sum protocol. Sum variables first,
    keep the prediction horizon dimension, then apply quantile loss.
    QICE / PICP: standard calibration metrics.
    """

    def __init__(self, num_workers=16):
        self.quantile_levels = np.arange(0.1, 1.0, 0.1)
        self.crps_sum_quantiles = np.arange(0.05, 1.0, 0.05)  # 19 quantiles
        # CRPS (pscore)
        self.crps_total = 0.0
        self.crps_count = 0
        # CRPS_SUM (quantile-based, D3U calc_quantile_CRPS_sum)
        self.crps_sum_qloss_sum = 0.0
        self.crps_sum_abs_target_sum = 0.0
        # QICE
        self.quantile_hits = np.zeros(len(self.quantile_levels), dtype=np.float64)
        self.quantile_count = 0
        # PICP
        self.picp_hits = 0.0
        self.picp_count = 0
        self._num_workers = num_workers

    def update(self, samples, true):
        """
        samples: (batch, num_samples, pred_len, c_out)
        true: (batch, pred_len, c_out)
        """
        batch_size = samples.shape[0]

        # --- CRPS (pscore, parallelized) ---
        import multiprocessing
        pairs = [(samples[i], true[i]) for i in range(batch_size)]
        num_workers = min(self._num_workers, batch_size)
        if num_workers > 1:
            try:
                with multiprocessing.Pool(num_workers) as pool:
                    crps_values = pool.map(_crps_per_sample, pairs)
            except Exception:
                crps_values = [_crps_per_sample(p) for p in pairs]
        else:
            crps_values = [_crps_per_sample(p) for p in pairs]
        self.crps_total += sum(crps_values)
        self.crps_count += batch_size

        # --- CRPS_SUM (D3U calc_quantile_CRPS_sum) ---
        sum_true = true.sum(axis=-1)        # (batch, pred_len)
        sum_samples = samples.sum(axis=-1)  # (batch, num_samples, pred_len)
        sum_target_abs = float(np.sum(np.abs(sum_true)))
        for q in self.crps_sum_quantiles:
            q_pred = np.quantile(sum_samples, q, axis=1)  # (batch, pred_len)
            qloss = _quantile_loss(sum_true, q_pred, q)
            self.crps_sum_qloss_sum += float(qloss)
        self.crps_sum_abs_target_sum += sum_target_abs

        # --- QICE ---
        for index, quantile in enumerate(self.quantile_levels):
            forecast_q = np.quantile(samples, quantile, axis=1)
            self.quantile_hits[index] += float(np.sum(true <= forecast_q))
        self.quantile_count += true.size

        # --- PICP (90% interval) ---
        lower = np.quantile(samples, 0.05, axis=1)
        upper = np.quantile(samples, 0.95, axis=1)
        self.picp_hits += float(np.sum((true >= lower) & (true <= upper)))
        self.picp_count += true.size

    def compute(self):
        crps = self.crps_total / max(self.crps_count, 1)
        crps_sum = (
            self.crps_sum_qloss_sum
            / max(self.crps_sum_abs_target_sum, 1e-12)
            / len(self.crps_sum_quantiles)
        )
        observed = self.quantile_hits / max(self.quantile_count, 1)
        qice = float(np.mean(np.abs(observed - self.quantile_levels)))
        picp = self.picp_hits / max(self.picp_count, 1)

        return crps, crps_sum, qice, picp


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        trainable_params = [param for param in self.model.parameters() if param.requires_grad]
        model_optim = optim.Adam(trainable_params, lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _core_model(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _model_requires_target(self):
        return bool(getattr(self._core_model(), 'requires_target', False))

    def _model_supports_probabilistic_forecast(self):
        return (
            bool(getattr(self._core_model(), 'supports_probabilistic_forecast', False))
            and getattr(self.args, 'iard_num_samples', 0) > 0
        )

    def _forward_model(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y=None,
                       return_samples=False):
        if self._model_requires_target():
            return self.model(
                batch_x,
                batch_x_mark,
                dec_inp,
                batch_y_mark,
                y=batch_y,
                return_samples=return_samples,
                num_samples=getattr(self.args, 'iard_num_samples', 0) if return_samples else 0,
            )
        return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

    def _unpack_outputs(self, outputs):
        if isinstance(outputs, dict):
            return outputs.get('pred'), outputs.get('loss'), outputs
        return outputs, None, {}

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                else:
                    outputs = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                outputs, model_loss, _ = self._unpack_outputs(outputs)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = model_loss if model_loss is not None else criterion(pred, true)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        accumulation_steps = max(1, self.args.accumulation_steps)
        if getattr(self.args, 'drop_last', False):
            train_steps = max(1, len(train_loader) // accumulation_steps)
        else:
            train_steps = max(1, int(np.ceil(len(train_loader) / accumulation_steps)))
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        train_losses = []
        vali_losses = []
        test_losses = []
        crps_scores = []   # (epoch, crps) 记录
        loss_curve_path = os.path.join(path, 'loss_curve.png')
        crps_eval_freq = int(getattr(self.args, 'crps_eval_freq', 5))   # 每几个 epoch 评一次
        crps_eval_batches = int(getattr(self.args, 'crps_eval_batches', 10))  # 用多少个 batch

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        scheduler = None
        if self.args.lradj == 'TST':
            scheduler = lr_scheduler.OneCycleLR(
                optimizer=model_optim,
                steps_per_epoch=train_steps,
                pct_start=self.args.pct_start,
                epochs=self.args.train_epochs,
                max_lr=self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            model_optim.zero_grad()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                accumulation_index = i % accumulation_steps
                accumulation_remainder = len(train_loader) % accumulation_steps
                is_last_accumulation = (i + 1) == len(train_loader)
                current_accumulation_steps = accumulation_steps
                if (
                    not getattr(self.args, 'drop_last', False)
                    and accumulation_remainder
                    and i >= len(train_loader) - accumulation_remainder
                ):
                    current_accumulation_steps = accumulation_remainder

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                        outputs, model_loss, _ = self._unpack_outputs(outputs)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = model_loss if model_loss is not None else criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                        loss_for_backward = loss / current_accumulation_steps
                else:
                    outputs = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                    outputs, model_loss, _ = self._unpack_outputs(outputs)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = model_loss if model_loss is not None else criterion(outputs, batch_y)
                    train_loss.append(loss.item())
                    loss_for_backward = loss / current_accumulation_steps

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                should_step = (accumulation_index + 1) == accumulation_steps
                if is_last_accumulation and not getattr(self.args, 'drop_last', False):
                    should_step = True

                if self.args.use_amp:
                    scaler.scale(loss_for_backward).backward()
                    if should_step:
                        scaler.unscale_(model_optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        scaler.step(model_optim)
                        scaler.update()
                        model_optim.zero_grad()
                else:
                    loss_for_backward.backward()
                    if should_step:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        model_optim.step()
                        model_optim.zero_grad()

                if should_step and self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, epoch + 1, self.args, scheduler=scheduler, printout=False)
                    scheduler.step()
            if getattr(self.args, 'drop_last', False) and len(train_loader) % accumulation_steps:
                model_optim.zero_grad()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)
            train_losses.append(train_loss)
            vali_losses.append(vali_loss)
            test_losses.append(test_loss)
            save_loss_curve(train_losses, vali_losses, test_losses, loss_curve_path)

            crps_str = ""
            if self._model_supports_probabilistic_forecast() and (epoch + 1) % crps_eval_freq == 0:
                crps_val = self._vali_crps(vali_loader, n_batches=crps_eval_batches)
                if crps_val is not None:
                    crps_scores.append((epoch + 1, crps_val))
                    crps_str = " | CRPS(val,快速): {:.4f}".format(crps_val)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}{5}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss, crps_str))
            print("Loss curve saved to {}".format(loss_curve_path))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def _vali_crps(self, vali_loader, n_batches=10, n_samples=20):
        """在验证集子集上快速估算 CRPS，用于训练过程中的监控。

        n_batches: 只跑前 n_batches 个 batch，控制速度
        n_samples: 采样数，比正式评测少，够估计趋势即可
        """
        if not self._model_supports_probabilistic_forecast():
            return None

        prob_metrics = ProbabilisticMetricAccumulator(num_workers=1)
        self.model.eval()
        f_dim = -1 if self.args.features == 'MS' else 0

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                if i >= n_batches:
                    break
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs = self._forward_model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark,
                    return_samples=True,
                )
                # 临时用少量样本：直接从模型取 samples，忽略默认的 num_samples
                # _forward_model 内部已用 iard_num_samples，这里取前 n_samples 个就够
                _, _, output_info = self._unpack_outputs(outputs)
                samples = output_info.get('samples')
                if samples is None:
                    continue

                samples = samples[:, :n_samples, -self.args.pred_len:, f_dim:]
                true = batch_y[:, -self.args.pred_len:, f_dim:]

                prob_metrics.update(
                    samples.detach().cpu().numpy(),
                    true.detach().cpu().numpy(),
                )

        crps, _, _, _ = prob_metrics.compute()
        self.model.train()
        return crps

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        mus = []
        sample_means = []
        sample_preds = []
        prob_metrics = ProbabilisticMetricAccumulator() if self._model_supports_probabilistic_forecast() else None
        eval_residual_scales = []
        eval_scales_arg = str(getattr(self.args, 'fb_eval_residual_scales', '')).strip()
        if prob_metrics is not None and eval_scales_arg:
            eval_residual_scales = [float(s) for s in eval_scales_arg.split(',') if s.strip()]
        scale_prob_metrics = {
            scale: ProbabilisticMetricAccumulator() for scale in eval_residual_scales
        }
        save_samples = bool(getattr(self.args, 'iard_save_samples', 0))
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            total_batches = len(test_loader)
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                if i % 10 == 0:
                    print(f'Testing: {i}/{total_batches}', flush=True)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._forward_model(
                            batch_x,
                            batch_x_mark,
                            dec_inp,
                            batch_y_mark,
                            return_samples=self._model_supports_probabilistic_forecast(),
                        )
                else:
                    outputs = self._forward_model(
                        batch_x,
                        batch_x_mark,
                        dec_inp,
                        batch_y_mark,
                        return_samples=self._model_supports_probabilistic_forecast(),
                    )
                outputs, _, output_info = self._unpack_outputs(outputs)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                samples = output_info.get('samples')
                mu = output_info.get('mu')
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if samples is not None:
                    samples = samples[:, :, -self.args.pred_len:, :].detach().cpu().numpy()
                if mu is not None:
                    mu = mu[:, -self.args.pred_len:, :].detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    if mu is not None:
                        mu = test_data.inverse_transform(mu.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    if samples is not None:
                        sample_shape = samples.shape
                        samples = test_data.inverse_transform(
                            samples.reshape(sample_shape[0] * sample_shape[1] * sample_shape[2], sample_shape[3])
                        ).reshape(sample_shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]
                if mu is not None:
                    mu = mu[:, :, f_dim:]
                if samples is not None:
                    samples = samples[:, :, :, f_dim:]
                    prob_metrics.update(samples, batch_y)
                    if scale_prob_metrics and mu is not None:
                        centered = samples - mu[:, None, :, :]
                        for scale, scale_metrics in scale_prob_metrics.items():
                            scaled_samples = mu[:, None, :, :] + scale * centered
                            scale_metrics.update(scaled_samples, batch_y)

                pred = mu if mu is not None else outputs
                sample_mean = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if mu is not None:
                    mus.append(mu)
                    sample_means.append(sample_mean)
                if samples is not None and save_samples:
                    sample_preds.append(samples)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        mus = np.concatenate(mus, axis=0) if mus else None
        sample_means = np.concatenate(sample_means, axis=0) if sample_means else None
        sample_preds = np.concatenate(sample_preds, axis=0) if sample_preds else None
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        if mus is not None:
            mus = mus.reshape(-1, mus.shape[-2], mus.shape[-1])
        if sample_means is not None:
            sample_means = sample_means.reshape(-1, sample_means.shape[-2], sample_means.shape[-1])
        if sample_preds is not None:
            sample_preds = sample_preds.reshape(-1, sample_preds.shape[1], sample_preds.shape[-2], sample_preds.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))

        # Also report sample_mean metrics (D3U protocol: MSE/MAE on sample mean)
        if sample_means is not None:
            sm_mae, sm_mse, sm_rmse, sm_mape, sm_mspe = metric(sample_means, trues)
            print('sample_mean mse:{}, mae:{}'.format(sm_mse, sm_mae))

        metric_values = [mae, mse, rmse, mape, mspe]
        if prob_metrics is not None:
            crps, crps_sum, qice, picp = prob_metrics.compute()
            metric_values.extend([crps, crps_sum, qice, picp])
            if sample_preds is not None:
                np.save(folder_path + 'samples.npy', sample_preds)
            print(
                'crps:{}, crps_sum:{}, qice:{}, picp:{}'.format(crps, crps_sum, qice, picp)
            )
            for scale, scale_metrics in scale_prob_metrics.items():
                s_crps, s_crps_sum, s_qice, s_picp = scale_metrics.compute()
                print(
                    'scale {} -> crps:{}, crps_sum:{}, qice:{}, picp:{}'.format(
                        scale, s_crps, s_crps_sum, s_qice, s_picp
                    )
                )

        np.save(folder_path + 'metrics.npy', np.array(metric_values))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        if mus is not None:
            np.save(folder_path + 'mu.npy', mus)
            if sample_means is not None:
                np.save(folder_path + 'sample_mean.npy', sample_means)
            np.save(folder_path + 'residual_true.npy', trues - mus)
            residual_pred = sample_means - mus if sample_means is not None else preds - mus
            np.save(folder_path + 'residual_pred.npy', residual_pred)

        return

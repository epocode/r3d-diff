import os
import re

import torch
from torch import nn
import torch.nn.functional as F

from models.PatchTST import Model as PatchTST


class DilatedResidualBlock(nn.Module):
    def __init__(self, hidden, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(1, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.proj = nn.Conv1d(hidden, hidden, kernel_size=1)

    def forward(self, x, scale, shift):
        residual = x
        x = self.norm(x)
        x = x * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        x = F.gelu(x)
        x = self.conv(x)
        x = F.gelu(x)
        x = self.proj(x)
        return residual + x


class ResidualDenoiser(nn.Module):
    def __init__(self, channels, hidden, steps, context_channels, layers=6):
        super().__init__()
        self.hidden = hidden
        dilations = [2 ** (index % 6) for index in range(layers)]
        self.input_proj = nn.Conv1d(channels * 2 + context_channels, hidden, kernel_size=1)
        self.time_embed = nn.Sequential(
            nn.Embedding(steps, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * len(dilations) * 2),
        )
        self.blocks = nn.ModuleList(
            [DilatedResidualBlock(hidden, dilation=dilation) for dilation in dilations]
        )
        self.output_proj = nn.Sequential(
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1),
        )

    def forward(self, noisy_residual, mean_forecast, history_context, t):
        x = torch.cat([noisy_residual, mean_forecast, history_context], dim=-1)
        x = self.input_proj(x.transpose(1, 2))
        film = self.time_embed(t).view(t.shape[0], len(self.blocks), 2, self.hidden)
        for index, block in enumerate(self.blocks):
            scale = film[:, index, 0, :]
            shift = film[:, index, 1, :]
            x = block(x, scale, shift)
        return self.output_proj(x).transpose(1, 2)


class Model(nn.Module):
    requires_target = True
    supports_probabilistic_forecast = True

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.channels = configs.c_out
        self.steps = int(getattr(configs, "iard_steps", 20))
        self.sample_steps = int(getattr(configs, "iard_sample_steps", 10))
        self.sample_chunk_size = int(getattr(configs, "iard_sample_chunk_size", 10))
        self.loss_weight = float(getattr(configs, "iard_diff_weight", 0.1))
        self.decoupled = bool(getattr(configs, "iard_decoupled", 1))
        self.freeze_backbone = bool(getattr(configs, "iard_freeze_backbone", 1))
        self.detach_backbone = bool(getattr(configs, "iard_detach_backbone", 0)) or self.decoupled
        self.parameterization = getattr(configs, "iard_parameterization", "x_start")
        if self.parameterization not in {"noise", "x_start"}:
            raise ValueError("iard_parameterization must be 'noise' or 'x_start'")
        self.sampler = getattr(configs, "iard_sampler", "dpm_solver")
        if self.sampler not in {"dpm_solver", "ddim"}:
            raise ValueError("iard_sampler must be 'dpm_solver' or 'ddim'")
        self.use_adaptive_schedule = bool(getattr(configs, "iard_adaptive_schedule", 1))
        self.use_gate = bool(getattr(configs, "iard_gate", 1))

        self.backbone = PatchTST(configs)
        self._load_backbone_checkpoint(configs)
        if self.decoupled and self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        hidden = int(getattr(configs, "iard_hidden", max(64, min(256, configs.d_model))))
        denoiser_layers = int(getattr(configs, "iard_denoiser_layers", 6))
        self.denoiser = ResidualDenoiser(
            self.channels,
            hidden,
            self.steps,
            context_channels=self.channels * 5,
            layers=denoiser_layers,
        )

        self.schedule_mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.steps),
            nn.Tanh(),
        )
        self.gate_net = nn.Sequential(
            nn.Conv1d(self.channels * 2, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, self.channels, kernel_size=1),
            nn.Sigmoid(),
        )

        beta_start = float(getattr(configs, "iard_beta_start", 1e-4))
        beta_end = float(getattr(configs, "iard_beta_end", 2e-2))
        base_beta = torch.linspace(beta_start, beta_end, self.steps)
        self.register_buffer("base_beta", base_beta)

    def _auto_backbone_checkpoint(self, configs):
        data_id = "custom" if getattr(configs, "data", "") == "custom" else configs.data
        model_id = getattr(configs, "model_id", f"{configs.data}_{configs.seq_len}_{configs.pred_len}")
        model_id = re.sub(r"_iard_(fixed|schedule|full).*?$", "", model_id)
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            getattr(configs, "task_name", "long_term_forecast"),
            model_id,
            "PatchTST",
            data_id,
            configs.features,
            configs.seq_len,
            configs.label_len,
            configs.pred_len,
            configs.d_model,
            configs.n_heads,
            configs.e_layers,
            configs.d_layers,
            configs.d_ff,
            configs.expand,
            configs.d_conv,
            configs.factor,
            configs.embed,
            configs.distil,
            "Exp",
            0,
        )
        return os.path.join(getattr(configs, "checkpoints", "./checkpoints/"), setting, "checkpoint.pth")

    def _load_backbone_checkpoint(self, configs):
        checkpoint = getattr(configs, "iard_backbone_checkpoint", "")
        if not checkpoint and self.decoupled:
            checkpoint = self._auto_backbone_checkpoint(configs)
        if not checkpoint:
            return
        if not os.path.exists(checkpoint):
            if self.decoupled:
                raise FileNotFoundError(
                    "IARD-Lite decoupled mode requires a pretrained PatchTST checkpoint. "
                    f"Tried: {checkpoint}. Pass --iard_backbone_checkpoint or run the matching PatchTST first."
                )
            print(f"Warning: IARD-Lite backbone checkpoint not found: {checkpoint}")
            return
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {key.replace("module.", "", 1): value for key, value in state.items()}
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        print(f"Loaded IARD-Lite PatchTST backbone from {checkpoint}")
        if missing:
            print(f"IARD-Lite backbone missing keys: {len(missing)}")
        if unexpected:
            print(f"IARD-Lite backbone unexpected keys: {len(unexpected)}")

    def train(self, mode=True):
        super().train(mode)
        if mode and self.decoupled and self.freeze_backbone:
            self.backbone.eval()
        return self

    def _instance_stats(self, x_enc):
        mean = x_enc.mean(dim=(1, 2))
        std = x_enc.std(dim=(1, 2), unbiased=False)
        if x_enc.shape[1] > 1:
            diff = (x_enc[:, 1:, :] - x_enc[:, :-1, :]).abs().mean(dim=(1, 2))
        else:
            diff = torch.zeros_like(mean)
        last = x_enc[:, -1, :].mean(dim=1)
        return torch.stack([mean, std, diff, last], dim=-1)

    def _beta(self, x_enc):
        beta = self.base_beta.unsqueeze(0).expand(x_enc.shape[0], -1)
        if not self.use_adaptive_schedule:
            return beta
        delta = self.schedule_mlp(self._instance_stats(x_enc))
        beta = beta * torch.exp(0.5 * delta)
        return beta.clamp(1e-5, 0.2)

    def _alpha_bar(self, beta, t):
        alpha_bar = torch.cumprod(1.0 - beta, dim=1)
        return alpha_bar.gather(1, t[:, None]).view(-1, 1, 1)

    def _gate(self, x_enc, mean_forecast):
        if not self.use_gate:
            return torch.ones_like(mean_forecast)
        vol = x_enc.std(dim=1, unbiased=False).unsqueeze(1).expand_as(mean_forecast)
        gate_in = torch.cat([mean_forecast, vol], dim=-1).transpose(1, 2)
        return self.gate_net(gate_in).transpose(1, 2)

    def _denoiser_context(self, x_enc, mean_forecast, gate):
        hist_mean = x_enc.mean(dim=1, keepdim=True)
        hist_std = x_enc.std(dim=1, keepdim=True, unbiased=False)
        if x_enc.shape[1] > 1:
            hist_diff = (x_enc[:, 1:, :] - x_enc[:, :-1, :]).abs().mean(dim=1, keepdim=True)
        else:
            hist_diff = torch.zeros_like(hist_mean)
        hist_last = x_enc[:, -1:, :]
        context = torch.cat([hist_mean, hist_std, hist_diff, hist_last], dim=-1)
        context = context.expand(-1, mean_forecast.shape[1], -1)
        return torch.cat([context, gate], dim=-1)

    @staticmethod
    def _expand_time(value, dims):
        return value.view(value.shape[0], *([1] * (dims - 1)))

    def _mean_forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if self.decoupled and self.freeze_backbone:
            with torch.no_grad():
                mean_forecast = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        else:
            mean_forecast = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return mean_forecast[:, -self.pred_len:, :]

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, y=None, return_samples=False, num_samples=0):
        mean_forecast = self._mean_forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)

        if y is None:
            if return_samples and num_samples > 0:
                gate = self._gate(x_enc, mean_forecast)
                beta = self._beta(x_enc)
                history_context = self._denoiser_context(x_enc, mean_forecast, gate)
                samples = self._sample_from_distribution(
                    mean_forecast,
                    gate,
                    beta,
                    history_context,
                    num_samples=num_samples,
                )
                return {"pred": samples.mean(dim=1), "samples": samples, "mu": mean_forecast}
            return mean_forecast

        target = y[:, -self.pred_len:, :].to(mean_forecast.device)
        residual_base = mean_forecast.detach() if self.detach_backbone else mean_forecast
        residual = target - residual_base

        batch = x_enc.shape[0]
        t = torch.randint(0, self.steps, (batch,), device=x_enc.device)
        eps = torch.randn_like(residual)
        beta = self._beta(x_enc)
        alpha_bar = self._alpha_bar(beta, t)
        noisy_residual = torch.sqrt(alpha_bar) * residual + torch.sqrt(1.0 - alpha_bar) * eps
        gate = self._gate(x_enc, mean_forecast)
        history_context = self._denoiser_context(x_enc, mean_forecast, gate)
        denoised = self.denoiser(noisy_residual, mean_forecast, history_context, t)

        diff_target = eps if self.parameterization == "noise" else residual
        diff_weight = 1.0 + gate if self.use_gate else 1.0
        diff_loss = ((denoised - diff_target).pow(2) * diff_weight).mean()
        det_loss = F.mse_loss(mean_forecast, target)
        loss = diff_loss if self.decoupled else det_loss + self.loss_weight * diff_loss
        return {
            "pred": mean_forecast,
            "loss": loss,
            "det_loss": det_loss.detach(),
            "diff_loss": diff_loss.detach(),
            "gate": gate.detach(),
        }

    @torch.no_grad()
    def sample(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, num_samples=20, sample_steps=None):
        mean_forecast = self._mean_forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        gate = self._gate(x_enc, mean_forecast)
        beta = self._beta(x_enc)
        history_context = self._denoiser_context(x_enc, mean_forecast, gate)
        return self._sample_from_distribution(mean_forecast, gate, beta, history_context, num_samples, sample_steps)

    @torch.no_grad()
    def _sample_from_distribution(self, mean_forecast, gate, beta, history_context, num_samples=20, sample_steps=None):
        batch_size = mean_forecast.shape[0]
        sample_chunks = []
        chunk_size = max(1, min(int(self.sample_chunk_size), int(num_samples)))
        for start in range(0, int(num_samples), chunk_size):
            current_samples = min(chunk_size, int(num_samples) - start)
            expanded_mean = mean_forecast.repeat_interleave(current_samples, dim=0)
            expanded_gate = gate.repeat_interleave(current_samples, dim=0)
            expanded_beta = beta.repeat_interleave(current_samples, dim=0)
            expanded_context = history_context.repeat_interleave(current_samples, dim=0)
            expanded_batch = batch_size * current_samples
            if self.sampler == "dpm_solver":
                chunk = self._sample_dpm_solver(
                    expanded_mean,
                    expanded_gate,
                    expanded_beta,
                    expanded_context,
                    expanded_batch,
                    sample_steps,
                )
            else:
                chunk = self._sample_ddim(
                    expanded_mean,
                    expanded_gate,
                    expanded_beta,
                    expanded_context,
                    expanded_batch,
                    sample_steps,
                )
            chunk = chunk.view(batch_size, current_samples, mean_forecast.shape[1], mean_forecast.shape[2])
            sample_chunks.append(chunk)
        return torch.cat(sample_chunks, dim=1)

    def _denoise(self, residual, mean_forecast, history_context, t):
        return self.denoiser(residual, mean_forecast, history_context, t)

    @torch.no_grad()
    def _sample_ddim(self, mean_forecast, gate, beta, history_context, batch_size, sample_steps=None):
        steps = int(sample_steps or self.sample_steps)
        step_ids = torch.linspace(self.steps - 1, 0, steps, device=mean_forecast.device).long().unique()
        step_ids = torch.sort(step_ids, descending=True).values

        residual = torch.randn_like(mean_forecast)
        for index, t_scalar in enumerate(step_ids):
            t = torch.full((batch_size,), int(t_scalar.item()), device=mean_forecast.device, dtype=torch.long)
            alpha_bar = self._alpha_bar(beta, t)
            denoised = self._denoise(residual, mean_forecast, history_context, t)
            if self.parameterization == "noise":
                pred_eps = denoised
                pred_x0 = (residual - torch.sqrt(1.0 - alpha_bar) * pred_eps) / torch.sqrt(alpha_bar)
            else:
                pred_x0 = denoised
                pred_eps = (residual - torch.sqrt(alpha_bar) * pred_x0) / torch.sqrt(1.0 - alpha_bar).clamp_min(1e-6)
            if index + 1 < len(step_ids):
                prev_scalar = step_ids[index + 1]
                prev_t = torch.full((batch_size,), int(prev_scalar.item()), device=mean_forecast.device, dtype=torch.long)
                prev_alpha_bar = self._alpha_bar(beta, prev_t)
                residual = torch.sqrt(prev_alpha_bar) * pred_x0 + torch.sqrt(1.0 - prev_alpha_bar) * pred_eps
            else:
                residual = pred_x0
        return mean_forecast + residual

    def _alpha_sigma_lambda(self, alpha_bar, index):
        alpha_bar_i = alpha_bar[:, index].clamp(1e-12, 1.0)
        alpha = torch.sqrt(alpha_bar_i)
        sigma = torch.sqrt((1.0 - alpha_bar_i).clamp_min(1e-12))
        lamb = torch.log(alpha) - torch.log(sigma)
        return alpha, sigma, lamb

    def _dpm_model_value(self, residual, mean_forecast, history_context, index, alpha, sigma):
        t = torch.full((residual.shape[0],), int(index), device=residual.device, dtype=torch.long)
        output = self._denoise(residual, mean_forecast, history_context, t)
        if self.parameterization == "x_start":
            return output
        return output

    def _dpm_first_update(self, residual, model_s, alpha_bar, s_index, t_index):
        dims = residual.dim()
        alpha_t, sigma_t, lambda_t = self._alpha_sigma_lambda(alpha_bar, t_index)
        _, sigma_s, lambda_s = self._alpha_sigma_lambda(alpha_bar, s_index)
        h = lambda_t - lambda_s
        if self.parameterization == "x_start":
            phi_1 = torch.expm1(-h)
            return (
                self._expand_time(sigma_t / sigma_s, dims) * residual
                - self._expand_time(alpha_t * phi_1, dims) * model_s
            )
        log_alpha_s = torch.log(torch.sqrt(alpha_bar[:, s_index].clamp(1e-12, 1.0)))
        log_alpha_t = torch.log(alpha_t)
        phi_1 = torch.expm1(h)
        return (
            self._expand_time(torch.exp(log_alpha_t - log_alpha_s), dims) * residual
            - self._expand_time(sigma_t * phi_1, dims) * model_s
        )

    def _dpm_second_update(self, residual, model_prev_1, model_prev_0, alpha_bar, prev_1_index, prev_0_index, t_index):
        dims = residual.dim()
        alpha_t, sigma_t, lambda_t = self._alpha_sigma_lambda(alpha_bar, t_index)
        _, sigma_prev_0, lambda_prev_0 = self._alpha_sigma_lambda(alpha_bar, prev_0_index)
        _, _, lambda_prev_1 = self._alpha_sigma_lambda(alpha_bar, prev_1_index)
        h_0 = lambda_prev_0 - lambda_prev_1
        h = lambda_t - lambda_prev_0
        r0 = h_0 / h.clamp_min(1e-12)
        d1_0 = self._expand_time(1.0 / r0, dims) * (model_prev_0 - model_prev_1)
        if self.parameterization == "x_start":
            phi_1 = torch.exp(-h) - 1.0
            return (
                self._expand_time(sigma_t / sigma_prev_0, dims) * residual
                - self._expand_time(alpha_t * phi_1, dims) * model_prev_0
                - 0.5 * self._expand_time(alpha_t * phi_1, dims) * d1_0
            )
        log_alpha_prev_0 = torch.log(torch.sqrt(alpha_bar[:, prev_0_index].clamp(1e-12, 1.0)))
        log_alpha_t = torch.log(alpha_t)
        phi_1 = torch.exp(h) - 1.0
        return (
            self._expand_time(torch.exp(log_alpha_t - log_alpha_prev_0), dims) * residual
            - self._expand_time(sigma_t * phi_1, dims) * model_prev_0
            - 0.5 * self._expand_time(sigma_t * phi_1, dims) * d1_0
        )

    @torch.no_grad()
    def _sample_dpm_solver(self, mean_forecast, gate, beta, history_context, batch_size, sample_steps=None):
        steps = int(sample_steps or self.sample_steps)
        alpha_bar = torch.cumprod(1.0 - beta, dim=1)
        step_ids = torch.linspace(self.steps - 1, 0, steps + 1, device=mean_forecast.device).long().unique()
        step_ids = torch.sort(step_ids, descending=True).values
        if len(step_ids) < 2:
            step_ids = torch.tensor([self.steps - 1, 0], device=mean_forecast.device, dtype=torch.long)

        residual = torch.randn_like(mean_forecast)
        model_prev = []
        index_prev = []
        for i in range(len(step_ids) - 1):
            s_index = int(step_ids[i].item())
            t_index = int(step_ids[i + 1].item())
            alpha_s, sigma_s, _ = self._alpha_sigma_lambda(alpha_bar, s_index)
            model_s = self._dpm_model_value(residual, mean_forecast, history_context, s_index, alpha_s, sigma_s)
            model_prev.append(model_s)
            index_prev.append(s_index)
            if len(model_prev) == 1:
                residual = self._dpm_first_update(residual, model_prev[-1], alpha_bar, s_index, t_index)
            else:
                residual = self._dpm_second_update(
                    residual,
                    model_prev[-2],
                    model_prev[-1],
                    alpha_bar,
                    index_prev[-2],
                    index_prev[-1],
                    t_index,
                )
            if len(model_prev) > 2:
                model_prev = model_prev[-2:]
                index_prev = index_prev[-2:]
        return mean_forecast + residual

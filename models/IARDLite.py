import os
import re
import math

import torch
from torch import nn
import torch.nn.functional as F

from models.PatchTST import Model as PatchTST


# ---------------------------------------------------------------------------
# Timestep Embedding (sinusoidal, same as D3U / DiT)
# ---------------------------------------------------------------------------

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


# ---------------------------------------------------------------------------
# Patch Embedding for 1D time series
# ---------------------------------------------------------------------------

class PatchEmbed1D(nn.Module):
    """Patch embedding: (B, seq_len) -> (B, patch_num, d_model)"""
    def __init__(self, seq_len, patch_size, stride, d_model, padding='end'):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.padding = padding
        if padding == 'end':
            self.pad_len = stride - (seq_len - patch_size) % stride
            if self.pad_len == stride:
                self.pad_len = 0
        else:
            self.pad_len = 0
        self.patch_num = (seq_len + self.pad_len - patch_size) // stride + 1
        self.proj = nn.Linear(patch_size, d_model)

    def forward(self, x):
        """x: (B, seq_len)"""
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len))
        # Unfold into patches: (B, patch_num, patch_size)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        return self.proj(x)  # (B, patch_num, d_model)


# ---------------------------------------------------------------------------
# Transformer Denoiser Block (adaLN-Zero, same as D3U PatchDNBlock)
# ---------------------------------------------------------------------------

class DenoiserBlock(nn.Module):
    def __init__(self, hidden, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, int(hidden * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden * mlp_ratio), hidden),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, 6 * hidden, bias=True),
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        h, _ = self.attn(h, h, h)
        x = x + gate_msa.unsqueeze(1) * h
        h = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        h = self.mlp(h)
        x = x + gate_mlp.unsqueeze(1) * h
        return x


# ---------------------------------------------------------------------------
# Final Layer (adaLN + flatten + linear, same as D3U)
# ---------------------------------------------------------------------------

class FinalLayer(nn.Module):
    def __init__(self, hidden, patch_num, output_len):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden * patch_num, output_len, bias=True)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, 2 * hidden, bias=True),
        )

    def forward(self, x, c):
        """x: (B, patch_num, hidden), c: (B, hidden)"""
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        x = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = x.flatten(start_dim=-2)  # (B, hidden * patch_num)
        return self.linear(x)  # (B, output_len)


# ---------------------------------------------------------------------------
# Residual Denoiser (D3U-aligned architecture)
# ---------------------------------------------------------------------------

class ResidualDenoiser(nn.Module):
    """
    Channel-independent Patch Transformer denoiser aligned with D3U's PatchDN.
    
    Input: noisy residual (B*C, pred_len) per channel
    Condition: mean_forecast (B*C, pred_len) + timestep (B*C,)
    Output: predicted x_0 or noise (B*C, pred_len)
    """
    def __init__(self, pred_len, hidden, steps, layers=1, num_heads=8,
                 patch_size=16, stride=8, mlp_ratio=4.0):
        super().__init__()
        self.hidden = hidden
        self.pred_len = pred_len

        # Patch embedding for noisy residual
        self.x_embedder = PatchEmbed1D(pred_len, patch_size, stride, hidden)
        patch_num = self.x_embedder.patch_num

        # Timestep embedding (sinusoidal)
        self.t_embedder = TimestepEmbedder(hidden)

        # Condition embedding (mean_forecast sequence -> hidden)
        self.y_embedder = nn.Linear(pred_len, hidden, bias=True)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DenoiserBlock(hidden, num_heads, mlp_ratio) for _ in range(layers)
        ])

        # Final layer: map back to pred_len
        self.final_layer = FinalLayer(hidden, patch_num, pred_len)

        self._init_weights()

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Timestep MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Condition embedder
        nn.init.normal_(self.y_embedder.weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.blocks:
            nn.init.constant_(block.adaLN[-1].weight, 0)
            nn.init.constant_(block.adaLN[-1].bias, 0)

        # Zero-out final layer
        nn.init.constant_(self.final_layer.adaLN[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, noisy_residual, mean_forecast, t):
        """
        noisy_residual: (B*C, pred_len)
        mean_forecast:  (B*C, pred_len)
        t:              (B*C,)
        
        Returns: (B*C, pred_len)
        """
        # Patch embed noisy residual
        x = self.x_embedder(noisy_residual)  # (B*C, patch_num, hidden)

        # Condition: timestep + mean_forecast
        t_emb = self.t_embedder(t)  # (B*C, hidden)
        y_emb = self.y_embedder(mean_forecast)  # (B*C, hidden)
        c = t_emb + y_emb  # (B*C, hidden)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, c)

        # Final layer -> pred_len
        return self.final_layer(x, c)  # (B*C, pred_len)


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

class Model(nn.Module):
    requires_target = True
    supports_probabilistic_forecast = True

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.channels = configs.c_out
        self.steps = int(getattr(configs, "iard_steps", 100))
        self.sample_steps = int(getattr(configs, "iard_sample_steps", 20))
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

        # Backbone
        self.backbone = PatchTST(configs)
        self._load_backbone_checkpoint(configs)
        if self.decoupled and self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Denoiser (D3U-aligned architecture)
        hidden = int(getattr(configs, "iard_hidden", 128))
        denoiser_layers = int(getattr(configs, "iard_denoiser_layers", 1))
        denoiser_heads = int(getattr(configs, "iard_denoiser_heads", 8))
        patch_size = int(getattr(configs, "iard_patch_size", 16))
        stride = int(getattr(configs, "iard_stride", 8))

        self.denoiser = ResidualDenoiser(
            pred_len=self.pred_len,
            hidden=hidden,
            steps=self.steps,
            layers=denoiser_layers,
            num_heads=denoiser_heads,
            patch_size=patch_size,
            stride=stride,
        )

        # Instance-adaptive schedule
        self.schedule_mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.steps),
            nn.Tanh(),
        )

        beta_start = float(getattr(configs, "iard_beta_start", 1e-4))
        beta_end = float(getattr(configs, "iard_beta_end", 0.1))
        base_beta = torch.linspace(beta_start, beta_end, self.steps)
        self.register_buffer("base_beta", base_beta)

    # ------------------------------------------------------------------
    # Backbone checkpoint loading
    # ------------------------------------------------------------------

    def _auto_backbone_checkpoint(self, configs):
        data_id = "custom" if getattr(configs, "data", "") == "custom" else configs.data
        model_id = getattr(configs, "model_id", f"{configs.data}_{configs.seq_len}_{configs.pred_len}")
        model_id = re.sub(r"_iard.*$", "", model_id)
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            getattr(configs, "task_name", "long_term_forecast"),
            model_id, "PatchTST", data_id, configs.features,
            configs.seq_len, configs.label_len, configs.pred_len,
            configs.d_model, configs.n_heads, configs.e_layers, configs.d_layers,
            configs.d_ff, configs.expand, configs.d_conv, configs.factor,
            configs.embed, configs.distil, "Exp", 0,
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
            return
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {key.replace("module.", "", 1): value for key, value in state.items()}
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        print(f"Loaded IARD-Lite PatchTST backbone from {checkpoint}")

    def train(self, mode=True):
        super().train(mode)
        if mode and self.decoupled and self.freeze_backbone:
            self.backbone.eval()
        return self

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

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
        delta = self.schedule_mlp(self._instance_stats(x_enc))
        beta = beta * torch.exp(0.5 * delta)
        return beta.clamp(1e-5, 0.2)

    def _alpha_bar(self, beta, t):
        alpha_bar = torch.cumprod(1.0 - beta, dim=1)
        return alpha_bar.gather(1, t[:, None]).view(-1, 1, 1)

    # ------------------------------------------------------------------
    # Backbone forward
    # ------------------------------------------------------------------

    def _mean_forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if self.decoupled and self.freeze_backbone:
            with torch.no_grad():
                mean_forecast = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        else:
            mean_forecast = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return mean_forecast[:, -self.pred_len:, :]

    # ------------------------------------------------------------------
    # Channel-independent helpers
    # ------------------------------------------------------------------

    def _to_ci(self, x):
        """(B, pred_len, C) -> (B*C, pred_len)"""
        B, T, C = x.shape
        return x.permute(0, 2, 1).reshape(B * C, T)

    def _from_ci(self, x, B, C):
        """(B*C, pred_len) -> (B, pred_len, C)"""
        return x.reshape(B, C, -1).permute(0, 2, 1)

    @staticmethod
    def _expand_time(value, dims):
        return value.view(value.shape[0], *([1] * (dims - 1)))

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, y=None, return_samples=False, num_samples=0):
        mean_forecast = self._mean_forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)

        if y is None:
            if return_samples and num_samples > 0:
                beta = self._beta(x_enc)
                samples = self._sample_from_distribution(
                    mean_forecast, beta, num_samples=num_samples,
                )
                return {"pred": samples.mean(dim=1), "samples": samples, "mu": mean_forecast}
            return mean_forecast

        target = y[:, -self.pred_len:, :].to(mean_forecast.device)
        residual = target - mean_forecast.detach()
        B, T, C = residual.shape

        t = torch.randint(0, self.steps, (B,), device=x_enc.device)
        eps = torch.randn_like(residual)
        beta = self._beta(x_enc)
        alpha_bar = self._alpha_bar(beta, t)
        noisy_residual = torch.sqrt(alpha_bar) * residual + torch.sqrt(1.0 - alpha_bar) * eps

        # Channel-independent: (B*C, pred_len)
        noisy_ci = self._to_ci(noisy_residual)
        mean_ci = self._to_ci(mean_forecast)
        t_ci = t.repeat_interleave(C)  # (B*C,)

        denoised_ci = self.denoiser(noisy_ci, mean_ci, t_ci)  # (B*C, pred_len)
        denoised = self._from_ci(denoised_ci, B, C)  # (B, pred_len, C)

        diff_target = eps if self.parameterization == "noise" else residual
        diff_loss = (denoised - diff_target).pow(2).mean()

        # Zero-mean regularization: penalize systematic bias in denoiser output
        # This prevents CRPS_SUM degradation from accumulated bias across channels and timesteps
        mean_bias = denoised.mean()
        bias_loss = mean_bias.pow(2)

        det_loss = F.mse_loss(mean_forecast, target)
        loss = diff_loss + 0.1 * bias_loss if self.decoupled else det_loss + self.loss_weight * diff_loss + 0.1 * bias_loss
        return {
            "pred": mean_forecast,
            "loss": loss,
            "det_loss": det_loss.detach(),
            "diff_loss": diff_loss.detach(),
        }

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _sample_from_distribution(self, mean_forecast, beta, num_samples=20, sample_steps=None):
        B, T, C = mean_forecast.shape
        mean_ci = self._to_ci(mean_forecast)  # (B*C, T)
        beta_ci = beta.repeat_interleave(C, dim=0)  # (B*C, steps)

        sample_chunks = []
        chunk_size = max(1, min(int(self.sample_chunk_size), int(num_samples)))
        for start in range(0, int(num_samples), chunk_size):
            current_samples = min(chunk_size, int(num_samples) - start)
            # Expand: (B*C*S, T)
            exp_mean = mean_ci.repeat_interleave(current_samples, dim=0)
            exp_beta = beta_ci.repeat_interleave(current_samples, dim=0)
            exp_batch = B * C * current_samples

            if self.sampler == "dpm_solver":
                chunk_ci = self._sample_dpm_solver(exp_mean, exp_beta, exp_batch, sample_steps)
            else:
                chunk_ci = self._sample_ddim(exp_mean, exp_beta, exp_batch, sample_steps)
            # (B*C*S, T) -> (B, S, T, C)
            chunk_ci = chunk_ci.reshape(B, C, current_samples, T).permute(0, 2, 3, 1)
            sample_chunks.append(chunk_ci)
        samples = torch.cat(sample_chunks, dim=1)  # (B, num_samples, T, C)

        # Mean correction: remove systematic bias in residual samples
        # Ensure sample mean equals backbone prediction (mu)
        # This corrects accumulated bias from the sampling process
        sample_mean = samples.mean(dim=1, keepdim=True)  # (B, 1, T, C)
        samples = samples - sample_mean + mean_forecast.unsqueeze(1)  # center on mu

        return samples

    def _denoise(self, residual, mean_ci, t):
        """residual: (batch, pred_len), mean_ci: (batch, pred_len), t: (batch,)"""
        return self.denoiser(residual, mean_ci, t)

    def _alpha_bar_ci(self, beta, t):
        alpha_bar = torch.cumprod(1.0 - beta, dim=1)
        return alpha_bar.gather(1, t[:, None]).view(-1, 1)

    @torch.no_grad()
    def _sample_ddim(self, mean_ci, beta, batch_size, sample_steps=None):
        steps = int(sample_steps or self.sample_steps)
        step_ids = torch.linspace(self.steps - 1, 0, steps, device=mean_ci.device).long().unique()
        step_ids = torch.sort(step_ids, descending=True).values

        residual = torch.randn_like(mean_ci)  # (batch, pred_len)
        for index, t_scalar in enumerate(step_ids):
            t = torch.full((batch_size,), int(t_scalar.item()), device=mean_ci.device, dtype=torch.long)
            alpha_bar = self._alpha_bar_ci(beta, t).unsqueeze(-1)  # (batch, 1, 1) -> broadcast
            # Actually (batch, 1) for 2D
            ab = alpha_bar.squeeze(-1)  # (batch, 1)
            denoised = self._denoise(residual, mean_ci, t)
            if self.parameterization == "noise":
                pred_eps = denoised
                pred_x0 = (residual - torch.sqrt(1.0 - ab) * pred_eps) / torch.sqrt(ab)
            else:
                pred_x0 = denoised
                pred_eps = (residual - torch.sqrt(ab) * pred_x0) / torch.sqrt(1.0 - ab).clamp_min(1e-6)
            if index + 1 < len(step_ids):
                prev_t = torch.full((batch_size,), int(step_ids[index + 1].item()), device=mean_ci.device, dtype=torch.long)
                prev_ab = self._alpha_bar_ci(beta, prev_t).squeeze(-1)  # (batch, 1)
                residual = torch.sqrt(prev_ab) * pred_x0 + torch.sqrt(1.0 - prev_ab) * pred_eps
            else:
                residual = pred_x0
        return mean_ci + residual

    def _alpha_sigma_lambda(self, alpha_bar, index):
        alpha_bar_i = alpha_bar[:, index].clamp(1e-12, 1.0)
        alpha = torch.sqrt(alpha_bar_i)
        sigma = torch.sqrt((1.0 - alpha_bar_i).clamp_min(1e-12))
        lamb = torch.log(alpha) - torch.log(sigma)
        return alpha, sigma, lamb

    @torch.no_grad()
    def _sample_dpm_solver(self, mean_ci, beta, batch_size, sample_steps=None):
        steps = int(sample_steps or self.sample_steps)
        alpha_bar = torch.cumprod(1.0 - beta, dim=1)
        step_ids = torch.linspace(self.steps - 1, 0, steps + 1, device=mean_ci.device).long().unique()
        step_ids = torch.sort(step_ids, descending=True).values
        if len(step_ids) < 2:
            step_ids = torch.tensor([self.steps - 1, 0], device=mean_ci.device, dtype=torch.long)

        residual = torch.randn_like(mean_ci)  # (batch, pred_len)
        model_prev = []
        index_prev = []
        for i in range(len(step_ids) - 1):
            s_index = int(step_ids[i].item())
            t_index = int(step_ids[i + 1].item())
            t = torch.full((batch_size,), s_index, device=mean_ci.device, dtype=torch.long)
            model_s = self._denoise(residual, mean_ci, t)
            model_prev.append(model_s)
            index_prev.append(s_index)

            dims = residual.dim()
            if len(model_prev) == 1:
                alpha_t, sigma_t, _ = self._alpha_sigma_lambda(alpha_bar, t_index)
                _, sigma_s, lambda_s = self._alpha_sigma_lambda(alpha_bar, s_index)
                _, _, lambda_t = self._alpha_sigma_lambda(alpha_bar, t_index)
                h = lambda_t - lambda_s
                if self.parameterization == "x_start":
                    phi_1 = torch.expm1(-h)
                    residual = (
                        self._expand_time(sigma_t / sigma_s, dims) * residual
                        - self._expand_time(alpha_t * phi_1, dims) * model_prev[-1]
                    )
                else:
                    log_alpha_s = torch.log(torch.sqrt(alpha_bar[:, s_index].clamp(1e-12)))
                    log_alpha_t = torch.log(alpha_t)
                    phi_1 = torch.expm1(h)
                    residual = (
                        self._expand_time(torch.exp(log_alpha_t - log_alpha_s), dims) * residual
                        - self._expand_time(sigma_t * phi_1, dims) * model_prev[-1]
                    )
            else:
                alpha_t, sigma_t, lambda_t = self._alpha_sigma_lambda(alpha_bar, t_index)
                _, sigma_prev_0, lambda_prev_0 = self._alpha_sigma_lambda(alpha_bar, index_prev[-1])
                _, _, lambda_prev_1 = self._alpha_sigma_lambda(alpha_bar, index_prev[-2])
                h_0 = lambda_prev_0 - lambda_prev_1
                h = lambda_t - lambda_prev_0
                r0 = h_0 / h.clamp_min(1e-12)
                d1_0 = self._expand_time(1.0 / r0, dims) * (model_prev[-1] - model_prev[-2])
                if self.parameterization == "x_start":
                    phi_1 = torch.exp(-h) - 1.0
                    residual = (
                        self._expand_time(sigma_t / sigma_prev_0, dims) * residual
                        - self._expand_time(alpha_t * phi_1, dims) * model_prev[-1]
                        - 0.5 * self._expand_time(alpha_t * phi_1, dims) * d1_0
                    )
                else:
                    log_alpha_prev_0 = torch.log(torch.sqrt(alpha_bar[:, index_prev[-1]].clamp(1e-12)))
                    log_alpha_t = torch.log(alpha_t)
                    phi_1 = torch.exp(h) - 1.0
                    residual = (
                        self._expand_time(torch.exp(log_alpha_t - log_alpha_prev_0), dims) * residual
                        - self._expand_time(sigma_t * phi_1, dims) * model_prev[-1]
                        - 0.5 * self._expand_time(sigma_t * phi_1, dims) * d1_0
                    )
            if len(model_prev) > 2:
                model_prev = model_prev[-2:]
                index_prev = index_prev[-2:]
        return mean_ci + residual

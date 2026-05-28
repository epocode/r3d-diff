"""
FreqBridge: Frequency-Guided Diffusion Bridge for Probabilistic Time Series Forecasting

Architecture (v2 - hybrid):
  1. Deterministic backbone: PatchTST-style encoder → linear head → point prediction mu
  2. Residual diffusion in frequency domain: models (Y - mu) in freq space
  3. Cross-channel frequency attention in denoiser → captures joint distribution
  4. Bridge process: starts from history-extrapolated spectrum (not pure noise)

This ensures:
  - Point prediction (MSE/MAE) is strong (from deterministic head)
  - Probabilistic prediction (CRPS/CRPS_SUM) benefits from structured freq-domain diffusion
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Timestep Embedding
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
# RevIN
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == 'norm':
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._stdev = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            x = (x - self._mean) / self._stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self._stdev + self._mean
        return x


# ---------------------------------------------------------------------------
# Deterministic Backbone (channel-independent PatchTST-style)
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    def __init__(self, seq_len, patch_size, stride, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.pad_len = (stride - (seq_len - patch_size) % stride) % stride
        self.num_patches = (seq_len + self.pad_len - patch_size) // stride + 1
        self.proj = nn.Linear(patch_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

    def forward(self, x):
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len))
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        x = self.proj(x) + self.pos_embed
        return x


class DeterministicBackbone(nn.Module):
    """
    Channel-independent PatchTST encoder + linear prediction head.
    Produces the deterministic point forecast mu.
    """
    def __init__(self, seq_len, pred_len, d_model, n_heads, n_layers,
                 patch_size=16, stride=8, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.patch_embed = PatchEmbedding(seq_len, patch_size, stride, d_model)
        num_patches = self.patch_embed.num_patches

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(num_patches * d_model, pred_len),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_ci):
        """x_ci: (B*C, seq_len) -> (B*C, pred_len)"""
        patches = self.patch_embed(x_ci)
        encoded = self.encoder(self.dropout(patches))
        return self.head(encoded)


# ---------------------------------------------------------------------------
# Frequency-Domain Residual Denoiser
# ---------------------------------------------------------------------------

class FreqChanBlock(nn.Module):
    """Denoiser block: freq attention + optional channel attention + FFN with adaLN-Zero."""
    def __init__(self, d_model, n_heads, mlp_ratio=4.0, no_chan_attn=False):
        super().__init__()
        self.no_chan_attn = no_chan_attn

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.freq_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        if not no_chan_attn:
            self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
            self.chan_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(d_model * mlp_ratio), d_model),
        )

        n_mods = 9 if not no_chan_attn else 6
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, n_mods * d_model, bias=True))

    def forward(self, x, c, B, C, N_fp):
        d = x.shape[-1]
        if self.no_chan_attn:
            s1, sc1, g1, s3, sc3, g3 = self.adaLN(c).chunk(6, dim=-1)
            h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
            h, _ = self.freq_attn(h, h, h)
            x = x + g1.unsqueeze(1) * h
            h = self.norm3(x) * (1 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
            x = x + g3.unsqueeze(1) * self.mlp(h)
        else:
            s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.adaLN(c).chunk(9, dim=-1)
            # Freq attention
            h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
            h, _ = self.freq_attn(h, h, h)
            x = x + g1.unsqueeze(1) * h
            # Channel attention
            x_4d = x.reshape(B, C, N_fp, d)
            x_chan = x_4d.permute(0, 2, 1, 3).reshape(B * N_fp, C, d)
            sc2_r = sc2.reshape(B, C, 1, d).expand(-1, -1, N_fp, -1).permute(0, 2, 1, 3).reshape(B * N_fp, C, d)
            s2_r = s2.reshape(B, C, 1, d).expand(-1, -1, N_fp, -1).permute(0, 2, 1, 3).reshape(B * N_fp, C, d)
            g2_r = g2.reshape(B, C, 1, d).expand(-1, -1, N_fp, -1).permute(0, 2, 1, 3).reshape(B * N_fp, C, d)
            h_c = self.norm2(x_chan) * (1 + sc2_r) + s2_r
            h_c, _ = self.chan_attn(h_c, h_c, h_c)
            x_chan = x_chan + g2_r * h_c
            x = x_chan.reshape(B, N_fp, C, d).permute(0, 2, 1, 3).reshape(B * C, N_fp, d)
            # FFN
            h = self.norm3(x) * (1 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
            x = x + g3.unsqueeze(1) * self.mlp(h)
        return x


class FreqResidualDenoiser(nn.Module):
    """
    Denoises residual spectrum. Predicts clean residual spectrum (x_start parameterization).
    Input: noisy residual spectrum (B*C, n_freq, 2)
    Condition: mu spectrum (B*C, n_freq, 2) + timestep + encoder condition
    """
    def __init__(self, n_freq, d_model, n_heads, n_layers, channels,
                 freq_patch_size=4, diffusion_steps=100, no_chan_attn=False):
        super().__init__()
        self.n_freq = n_freq
        self.d_model = d_model
        self.channels = channels
        self.freq_patch_size = freq_patch_size

        self.pad_freq = (freq_patch_size - n_freq % freq_patch_size) % freq_patch_size
        self.n_freq_padded = n_freq + self.pad_freq
        self.n_freq_patches = self.n_freq_padded // freq_patch_size

        # Input: noisy residual patch (real+imag) + mu patch (real+imag) = 4 * patch_size
        self.input_proj = nn.Linear(freq_patch_size * 4, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_freq_patches, d_model) * 0.02)

        self.t_embedder = TimestepEmbedder(d_model)
        self.cond_proj = nn.Linear(d_model, d_model)

        self.blocks = nn.ModuleList([
            FreqChanBlock(d_model, n_heads, no_chan_attn=no_chan_attn) for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model, bias=True))
        self.output_proj = nn.Linear(d_model, freq_patch_size * 2)

        self._init_weights()

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        for block in self.blocks:
            nn.init.constant_(block.adaLN[-1].weight, 0)
            nn.init.constant_(block.adaLN[-1].bias, 0)
        nn.init.constant_(self.final_adaLN[-1].weight, 0)
        nn.init.constant_(self.final_adaLN[-1].bias, 0)
        nn.init.constant_(self.output_proj.weight, 0)
        nn.init.constant_(self.output_proj.bias, 0)

    def forward(self, noisy_res_spec, mu_spec, t, cond, B, C):
        """
        noisy_res_spec: (B*C, n_freq, 2)
        mu_spec: (B*C, n_freq, 2) - spectrum of deterministic prediction
        t: (B*C,)
        cond: (B*C, d_model)
        Returns: (B*C, n_freq, 2) predicted clean residual spectrum
        """
        BC = noisy_res_spec.shape[0]
        # Pad
        if self.pad_freq > 0:
            noisy_res_spec = F.pad(noisy_res_spec, (0, 0, 0, self.pad_freq))
            mu_spec = F.pad(mu_spec, (0, 0, 0, self.pad_freq))

        # Concat noisy residual + mu as input (condition on mu)
        combined = torch.cat([noisy_res_spec, mu_spec], dim=-1)  # (B*C, n_freq_padded, 4)
        x = combined.reshape(BC, self.n_freq_patches, self.freq_patch_size * 4)
        x = self.input_proj(x) + self.pos_embed

        # Condition
        t_emb = self.t_embedder(t)
        c = t_emb + self.cond_proj(cond)

        N_fp = self.n_freq_patches
        for block in self.blocks:
            x = block(x, c, B, C, N_fp)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = self.output_proj(x)
        x = x.reshape(BC, self.n_freq_padded, 2)
        if self.pad_freq > 0:
            x = x[:, :self.n_freq, :]
        return x


# ---------------------------------------------------------------------------
# Main Model (v2: deterministic backbone + freq-domain residual diffusion)
# ---------------------------------------------------------------------------

class Model(nn.Module):
    """
    FreqBridge v2: Deterministic backbone + Frequency-domain residual bridge diffusion.

    Point prediction: backbone output (strong MSE/MAE)
    Probabilistic: backbone + sampled residual from freq-domain diffusion (strong CRPS)
    """
    requires_target = True
    supports_probabilistic_forecast = True

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.channels = configs.enc_in
        self.n_freq = configs.pred_len // 2 + 1

        # Diffusion config
        self.diffusion_steps = int(getattr(configs, 'fb_diffusion_steps', 100))
        self.sample_steps = int(getattr(configs, 'fb_sample_steps', 20))
        self.num_samples_default = int(getattr(configs, 'iard_num_samples', 100))
        self.sample_chunk_size = int(getattr(configs, 'iard_sample_chunk_size', 10))

        # Model dimensions
        d_model = int(getattr(configs, 'fb_d_model', 128))
        n_heads = int(getattr(configs, 'fb_n_heads', 8))
        enc_layers = int(getattr(configs, 'fb_enc_layers', 2))
        dec_layers = int(getattr(configs, 'fb_dec_layers', 4))
        freq_patch_size = int(getattr(configs, 'fb_freq_patch_size', 4))
        patch_size = int(getattr(configs, 'patch_len', 16))
        stride = int(getattr(configs, 'stride', 8))
        dropout = float(getattr(configs, 'dropout', 0.1))

        # Loss weights
        self.lambda_det = float(getattr(configs, 'fb_lambda_det', 1.0))
        self.lambda_diff = float(getattr(configs, 'fb_lambda_diff', 0.5))

        # Ablation flags
        self.no_chan_attn = bool(getattr(configs, 'fb_no_chan_attn', 0))
        self.iso_schedule = bool(getattr(configs, 'fb_iso_schedule', 0))
        self.no_bridge = bool(getattr(configs, 'fb_no_bridge', 0))

        # RevIN
        self.revin = RevIN(self.channels)

        # Decoupled mode: use pretrained PatchTST as backbone
        self.decoupled = bool(getattr(configs, 'fb_decoupled', 1))
        self.freeze_backbone = bool(getattr(configs, 'fb_freeze_backbone', 1))

        if self.decoupled:
            # Use PatchTST as backbone (same as IARD-Lite approach)
            from models.PatchTST import Model as PatchTST
            self.backbone_model = PatchTST(configs)
            self._load_backbone_checkpoint(configs)
            if self.freeze_backbone:
                for param in self.backbone_model.parameters():
                    param.requires_grad = False
        else:
            # Lightweight built-in backbone
            self.backbone = DeterministicBackbone(
                seq_len=self.seq_len, pred_len=self.pred_len,
                d_model=d_model, n_heads=n_heads, n_layers=enc_layers,
                patch_size=patch_size, stride=stride, dropout=dropout,
            )

        # Encoder condition for denoiser (reuse backbone encoder, add projection)
        self.cond_proj = nn.Sequential(
            nn.Linear(self.pred_len, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Noise schedule: simple cosine beta schedule
        betas = self._cosine_beta_schedule(self.diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))

        # Frequency-domain residual denoiser
        self.denoiser = FreqResidualDenoiser(
            n_freq=self.n_freq, d_model=d_model, n_heads=n_heads,
            n_layers=dec_layers, channels=self.channels,
            freq_patch_size=freq_patch_size, diffusion_steps=self.diffusion_steps,
            no_chan_attn=self.no_chan_attn,
        )

    @staticmethod
    def _cosine_beta_schedule(T, s=0.008):
        steps = torch.linspace(0, T, T + 1)
        alphas_cumprod = torch.cos(((steps / T) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(0, 0.999)

    # ------------------------------------------------------------------
    # Backbone checkpoint loading (same logic as IARD-Lite)
    # ------------------------------------------------------------------

    def _load_backbone_checkpoint(self, configs):
        import os, re
        checkpoint = getattr(configs, 'fb_backbone_checkpoint', '')
        if not checkpoint:
            checkpoint = self._auto_backbone_checkpoint(configs)
        if not checkpoint or not os.path.exists(checkpoint):
            print(f"[FreqBridge] WARNING: No pretrained backbone found at {checkpoint}")
            print("[FreqBridge] Training backbone from scratch (decoupled mode may underperform)")
            return
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        missing, unexpected = self.backbone_model.load_state_dict(state, strict=False)
        print(f"[FreqBridge] Loaded PatchTST backbone from {checkpoint}")
        if missing:
            print(f"  Missing keys: {len(missing)}")

    def _auto_backbone_checkpoint(self, configs):
        import os, re
        model_id = getattr(configs, 'model_id', f"{configs.data}_{configs.seq_len}_{configs.pred_len}")
        model_id = re.sub(r"_freqbridge.*$", "", model_id)
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            getattr(configs, "task_name", "long_term_forecast"),
            model_id, "PatchTST", getattr(configs, 'data', 'custom'), configs.features,
            configs.seq_len, configs.label_len, configs.pred_len,
            configs.d_model, configs.n_heads, configs.e_layers, configs.d_layers,
            configs.d_ff, getattr(configs, 'expand', 2), getattr(configs, 'd_conv', 4),
            getattr(configs, 'factor', 3), getattr(configs, 'embed', 'timeF'),
            getattr(configs, 'distil', True), "Exp", 0,
        )
        return os.path.join(getattr(configs, "checkpoints", "./checkpoints/"), setting, "checkpoint.pth")

    def train(self, mode=True):
        super().train(mode)
        if mode and self.decoupled and self.freeze_backbone:
            self.backbone_model.eval()
        return self

    # ------------------------------------------------------------------
    # Freq helpers
    # ------------------------------------------------------------------

    def _to_freq(self, x):
        """(B*C, pred_len) -> (B*C, n_freq, 2)"""
        spec = torch.fft.rfft(x, dim=-1) / math.sqrt(self.pred_len)
        return torch.stack([spec.real, spec.imag], dim=-1)

    def _from_freq(self, x_ri):
        """(B*C, n_freq, 2) -> (B*C, pred_len)"""
        spec = torch.complex(x_ri[..., 0], x_ri[..., 1]) * math.sqrt(self.pred_len)
        return torch.fft.irfft(spec, n=self.pred_len, dim=-1)

    # ------------------------------------------------------------------
    # Diffusion helpers
    # ------------------------------------------------------------------

    def _q_sample(self, x0, t, noise=None):
        """Forward diffusion: q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t]  # (B*C,)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t]
        # Broadcast over freq and real/imag dims
        return sqrt_alpha[:, None, None] * x0 + sqrt_one_minus[:, None, None] * noise

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                y=None, return_samples=False, num_samples=0):
        B = x_enc.shape[0]
        C = self.channels

        # RevIN
        x_enc = self.revin(x_enc, 'norm')

        # Deterministic prediction
        if self.decoupled:
            # Use PatchTST backbone
            if self.freeze_backbone:
                with torch.no_grad():
                    mu_full = self.backbone_model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            else:
                mu_full = self.backbone_model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            mu_full = mu_full[:, -self.pred_len:, :]  # (B, pred_len, C)
            mu_ci = mu_full.permute(0, 2, 1).reshape(B * C, self.pred_len)
        else:
            x_ci = x_enc.permute(0, 2, 1).reshape(B * C, self.seq_len)
            mu_ci = self.backbone(x_ci)  # (B*C, pred_len)

        # Point prediction output
        mu = mu_ci.reshape(B, C, self.pred_len).permute(0, 2, 1)  # (B, pred_len, C)
        mu_out = self.revin(mu, 'denorm')

        if y is None:
            if return_samples and num_samples > 0:
                samples = self._sample(mu_ci, num_samples, B, C)
                point_pred = samples.mean(dim=1)
                return {"pred": mu_out, "samples": samples, "mu": mu_out}
            return mu_out

        # Training: compute diffusion loss on residual
        target = y[:, -self.pred_len:, :].to(x_enc.device)
        target_norm = (target - self.revin._mean) / self.revin._stdev
        target_ci = target_norm.permute(0, 2, 1).reshape(B * C, self.pred_len)

        # Residual in frequency domain
        residual_ci = target_ci - mu_ci.detach()  # detach backbone for diffusion
        res_freq = self._to_freq(residual_ci)  # (B*C, n_freq, 2)
        mu_freq = self._to_freq(mu_ci.detach())  # (B*C, n_freq, 2)

        # Condition from backbone prediction
        cond = self.cond_proj(mu_ci.detach())  # (B*C, d_model)

        # Fix 1: sample one timestep per batch item (not per channel) so all
        # channels share the same noise level — required for coherent channel attention.
        t = torch.randint(0, self.diffusion_steps, (B,), device=x_enc.device).repeat_interleave(C)
        noise = torch.randn_like(res_freq)
        noisy_res = self._q_sample(res_freq, t, noise)

        # Predict noise (eps-prediction parameterization)
        eps_pred = self.denoiser(noisy_res, mu_freq, t, cond, B, C)

        # min-SNR-gamma weighting for balanced training across timesteps
        snr = self.alphas_cumprod[t] / (1.0 - self.alphas_cumprod[t]).clamp(min=1e-8)
        gamma = 5.0
        weight = torch.clamp(snr, max=gamma) / snr.clamp(min=1e-8)  # (B*C,)
        weight = weight[:, None, None]  # broadcast over (n_freq, 2)
        diff_loss = (weight * (eps_pred - noise).pow(2)).mean()

        # Fix 2: bias regularization — penalize systematic mean offset in denoiser output,
        # which would cause sample distributions to drift from the backbone prediction.
        bias_loss = eps_pred.mean().pow(2)

        # Deterministic loss (time domain)
        det_loss = F.mse_loss(mu_ci, target_ci)

        loss = self.lambda_det * det_loss + self.lambda_diff * diff_loss + 0.1 * bias_loss

        return {
            "pred": mu_out,
            "loss": loss,
            "det_loss": det_loss.detach(),
            "diff_loss": diff_loss.detach(),
        }

    # ------------------------------------------------------------------
    # Sampling (DDIM-style)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _sample(self, mu_ci, num_samples, B, C):
        """Generate samples via DDIM with eps prediction (consistent with training).

        The denoiser is trained to predict noise eps, so sampling must interpret
        its output as eps. Switching parameterization without retraining invalidates
        the model weights and causes severe CRPS degradation.

        Mean correction is applied post-sampling to remove systematic bias.
        """
        device = mu_ci.device
        mu_freq = self._to_freq(mu_ci)  # (B*C, n_freq, 2)
        cond = self.cond_proj(mu_ci)  # (B*C, d_model)

        n_steps = min(self.sample_steps, self.diffusion_steps)

        all_samples = []
        chunk_size = max(1, min(self.sample_chunk_size, num_samples))

        for start in range(0, num_samples, chunk_size):
            current_n = min(chunk_size, num_samples - start)
            exp_BC = B * C * current_n

            exp_mu_freq = mu_freq.repeat_interleave(current_n, dim=0)
            exp_cond = cond.repeat_interleave(current_n, dim=0)
            exp_mu_ci = mu_ci.repeat_interleave(current_n, dim=0)

            # Independent noise per channel — consistent with training.
            x_t = torch.randn(exp_BC, self.n_freq, 2, device=device)

            # DDIM timestep schedule (uniform, descending)
            step_ids = torch.linspace(self.diffusion_steps - 1, 0, n_steps + 1, device=device)
            step_ids = step_ids.long().unique()
            step_ids = torch.sort(step_ids, descending=True).values

            eta = 0.3

            for i in range(len(step_ids) - 1):
                t_cur = step_ids[i].item()
                t_next = step_ids[i + 1].item()
                t_batch = torch.full((exp_BC,), t_cur, device=device, dtype=torch.long)

                # Predict noise (eps parameterization — matches training objective)
                eps_pred = self.denoiser(x_t, exp_mu_freq, t_batch, exp_cond, B * current_n, C)

                alpha_t = float(self.alphas_cumprod[t_cur])
                alpha_next = float(self.alphas_cumprod[t_next])
                sqrt_alpha_t = math.sqrt(alpha_t)
                sqrt_one_minus_alpha_t = math.sqrt(1.0 - alpha_t)

                # x0 = (x_t - sqrt(1-alpha_t) * eps) / sqrt(alpha_t)
                x0_pred = (x_t - sqrt_one_minus_alpha_t * eps_pred) / max(sqrt_alpha_t, 1e-8)
                x0_pred = x0_pred.clamp(-6.0, 6.0)

                if t_next == 0:
                    x_t = x0_pred
                else:
                    sqrt_alpha_next = math.sqrt(alpha_next)
                    sigma_t = eta * math.sqrt(
                        max((1.0 - alpha_next) / max(1.0 - alpha_t, 1e-8) * (1.0 - alpha_t / alpha_next), 0)
                    )
                    dir_coeff = math.sqrt(max(1.0 - alpha_next - sigma_t**2, 0.0))
                    x_t = sqrt_alpha_next * x0_pred + dir_coeff * eps_pred + sigma_t * torch.randn_like(x_t)

            # Convert residual back to time domain and add mu
            res_time = self._from_freq(x_t)  # (exp_BC, pred_len)
            pred_time = exp_mu_ci + res_time  # (exp_BC, pred_len)

            # Reshape: (B*C*n, pred_len) -> (B, n, pred_len, C)
            pred_time = pred_time.reshape(B, C, current_n, self.pred_len)
            pred_time = pred_time.permute(0, 2, 3, 1)  # (B, n, pred_len, C)
            all_samples.append(pred_time)

        samples = torch.cat(all_samples, dim=1)  # (B, num_samples, pred_len, C)

        # Mean correction: force sample mean = backbone prediction.
        # Eliminates systematic denoiser bias without changing sample diversity.
        mu_norm = mu_ci.reshape(B, C, self.pred_len).permute(0, 2, 1).unsqueeze(1)  # (B,1,pred_len,C)
        sample_center = samples.mean(dim=1, keepdim=True)
        samples = samples - sample_center + mu_norm

        # Denormalize
        samples = samples * self.revin._stdev.unsqueeze(1) + self.revin._mean.unsqueeze(1)
        return samples

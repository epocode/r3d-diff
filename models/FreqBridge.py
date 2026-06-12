"""
FreqBridge: D3U Clone (time-domain residual diffusion)

Architecture matches D3U exactly:
  1. Frozen PatchTST backbone → y_T_mean (point prediction)
  2. Residual y_0 = target - y_T_mean  (time domain, D3U --bias mode)
  3. Linear beta schedule, T=100, x_start parameterization
  4. PatchDN denoiser (adaLN-Zero, time-domain patches, same as D3U)
  5. Symmetric timestep sampling during training
  6. DDIM sampling (eta=0), add y_T_mean at the end
"""

import math
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Timestep Embedding  (identical to D3U PatchDN)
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
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
        ).to(t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


# ---------------------------------------------------------------------------
# RevIN
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x, mode):
        if mode == 'norm':
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._stdev = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            return (x - self._mean) / self._stdev
        else:  # denorm
            return x * self._stdev + self._mean


# ---------------------------------------------------------------------------
# PatchDN  (D3U denoiser, time-domain)
# ---------------------------------------------------------------------------

def _modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PatchDNBlock(nn.Module):
    """adaLN-Zero block — identical to D3U PatchDNBlock."""
    def __init__(self, d_model, n_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, d_model)
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True))

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=1)
        h = _modulate(self.norm1(x), s1, sc1)
        h, _ = self.attn(h, h, h)
        x = x + g1.unsqueeze(1) * h
        h = _modulate(self.norm2(x), s2, sc2)
        x = x + g2.unsqueeze(1) * self.mlp(h)
        return x


class FinalLayer(nn.Module):
    """Final adaLN-Zero + linear projection — identical to D3U FinalLayer."""
    def __init__(self, d_model, patch_num, pred_len):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model, bias=True))
        self.proj = nn.Linear(d_model * patch_num, pred_len, bias=True)

    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        x = _modulate(self.norm(x), shift, scale)
        return self.proj(x.flatten(start_dim=1))


class PatchDN(nn.Module):
    """
    D3U denoiser.  use_pretraining_condition=True mode:
      condition = y_T_mean (backbone point prediction, shape B x pred_len x C).

    x:       (B, pred_len, C)  noisy residual
    t:       (B,)              timestep
    y_T_mean:(B, pred_len, C)  backbone prediction (condition)
    returns: (B, pred_len, C)  predicted clean residual  (x_start)
    """

    def __init__(self, pred_len, d_model, n_heads, depth=1,
                 patch_size=16, stride=8, mlp_ratio=4.0):
        super().__init__()
        self.pred_len = pred_len
        self.patch_size = patch_size
        self.stride = stride

        # 'end' padding: pad by stride, then unfold
        patch_num = (pred_len - patch_size) // stride + 2  # +2 = +1 (base) +1 (end-pad patch)
        self.patch_num = patch_num

        self.value_embedding = nn.Linear(patch_size, d_model, bias=False)
        pe = self._sincos_pe(patch_num, d_model)
        self.register_buffer('pos_embed', pe)

        self.t_embedder = TimestepEmbedder(d_model)
        # condition = backbone prediction flattened per channel
        self.y_embedder = nn.Linear(pred_len, d_model, bias=True)

        self.blocks = nn.ModuleList([PatchDNBlock(d_model, n_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(d_model, patch_num, pred_len)
        self._init_weights()

    @staticmethod
    def _sincos_pe(patch_num, d_model):
        pe = torch.zeros(1, patch_num, d_model)
        pos = torch.arange(patch_num).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def _init_weights(self):
        def _basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_basic)
        nn.init.normal_(self.value_embedding.weight, std=0.02)
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN[-1].weight)
            nn.init.zeros_(block.adaLN[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN[-1].bias)
        nn.init.zeros_(self.final_layer.proj.weight)
        nn.init.zeros_(self.final_layer.proj.bias)

    def _patchify(self, x):
        """x: (BC, pred_len) → (BC, patch_num, patch_size)  with end-padding."""
        x = F.pad(x, (0, self.stride))
        return x.unfold(dimension=-1, size=self.patch_size, step=self.stride)

    def forward(self, x, t, y_T_mean):
        B, pred_len, C = x.shape

        # Patch-embed noisy residual
        x_bc = x.permute(0, 2, 1).reshape(B * C, pred_len)
        x_p = self._patchify(x_bc)                          # (BC, patch_num, patch_size)
        x_emb = self.value_embedding(x_p) + self.pos_embed  # (BC, patch_num, d_model)

        # Timestep + condition embeddings  →  c: (BC, d_model)
        t_bc = t.repeat_interleave(C)
        t_emb = self.t_embedder(t_bc)
        y_bc = y_T_mean.permute(0, 2, 1).reshape(B * C, pred_len)
        y_emb = self.y_embedder(y_bc)
        c = t_emb + y_emb

        x_out = x_emb
        for block in self.blocks:
            x_out = block(x_out, c)

        x_out = self.final_layer(x_out, c)                   # (BC, pred_len)
        return x_out.reshape(B, C, pred_len).permute(0, 2, 1)


# ---------------------------------------------------------------------------
# Diffusion helpers
# ---------------------------------------------------------------------------

def _extract(a, t, x):
    """Gather a[t], broadcast to x.shape."""
    out = a.gather(0, t)
    return out.reshape([t.shape[0]] + [1] * (x.ndim - 1))


# ---------------------------------------------------------------------------
# Main Model  (D3U clone)
# ---------------------------------------------------------------------------

class Model(nn.Module):
    """
    D3U clone integrated into Time-Series-Library.

    Training
    --------
    1. Frozen PatchTST backbone → y_T_mean  (normalized)
    2. y_0 = target_norm - y_T_mean          (time-domain residual)
    3. y_t = q_sample(y_0, t, noise)
    4. x0_pred = PatchDN(y_t, t, y_T_mean)
    5. loss = MSE(x0_pred, y_0)

    Sampling
    --------
    1. y_t ~ N(0, I)
    2. DDIM reverse (eta=0, x_start)
    3. final = y_t + y_T_mean  →  denorm
    """

    requires_target = True
    supports_probabilistic_forecast = True

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.seq_len  = configs.seq_len
        self.channels = configs.enc_in

        # Diffusion config (D3U defaults)
        self.T            = int(getattr(configs, 'fb_diffusion_steps', 100))
        self.sample_steps = int(getattr(configs, 'fb_sample_steps',    20))
        self.num_samples_default  = int(getattr(configs, 'iard_num_samples',       100))
        self.sample_chunk_size    = int(getattr(configs, 'iard_sample_chunk_size',  10))
        self.parameterization = str(getattr(configs, 'fb_parameterization', 'noise')).lower()
        if self.parameterization not in {'noise', 'x_start'}:
            raise ValueError(f'Unsupported fb_parameterization: {self.parameterization}')
        self.sample_mean_correction = bool(int(getattr(configs, 'fb_sample_mean_correction', 0)))
        self.x0_clamp = float(getattr(configs, 'fb_x0_clamp', 0.0))
        self.sample_residual_scale = float(getattr(configs, 'fb_sample_residual_scale', 1.0))
        self.sampler = str(getattr(configs, 'fb_sampler', 'ddim')).lower()
        if self.sampler not in {'ddim', 'dpm_solver'}:
            raise ValueError(f'Unsupported fb_sampler: {self.sampler}')

        beta_start = float(getattr(configs, 'fb_beta_start', 1e-4))
        beta_end   = float(getattr(configs, 'fb_beta_end',   0.1))
        betas            = torch.linspace(beta_start, beta_end, self.T)
        alphas           = 1.0 - betas
        alphas_cumprod   = alphas.cumprod(0)

        self.register_buffer('betas',                        betas)
        self.register_buffer('alphas_cumprod',               alphas_cumprod)
        self.register_buffer('alphas_bar_sqrt',              alphas_cumprod.sqrt())
        self.register_buffer('one_minus_alphas_bar_sqrt',    (1 - alphas_cumprod).sqrt())
        self.register_buffer('sqrt_recip_alphas_cumprod',    (1.0 / alphas_cumprod).sqrt())
        self.register_buffer('sqrt_recipm1_alphas_cumprod',  (1.0 / alphas_cumprod - 1).sqrt())

        # Denoiser dims (from configs, same flags as before for script compat)
        d_model    = int(getattr(configs, 'fb_d_model',    128))
        n_heads    = int(getattr(configs, 'fb_n_heads',      8))
        depth      = int(getattr(configs, 'fb_enc_layers',   1))
        patch_size = int(getattr(configs, 'patch_len',       16))
        stride     = int(getattr(configs, 'stride',           8))

        # RevIN
        self.revin = RevIN(self.channels)

        # Frozen PatchTST backbone
        from models.PatchTST import Model as PatchTST
        self.backbone = PatchTST(configs)
        self._load_backbone(configs)
        for p in self.backbone.parameters():
            p.requires_grad = False

        # PatchDN denoiser (D3U, time domain)
        self.denoiser = PatchDN(
            pred_len=self.pred_len,
            d_model=d_model,
            n_heads=n_heads,
            depth=depth,
            patch_size=patch_size,
            stride=stride,
        )

    # ------------------------------------------------------------------

    def _load_backbone(self, configs):
        ckpt = getattr(configs, 'fb_backbone_checkpoint', '')
        if not ckpt:
            model_id = re.sub(r'_freqbridge.*$', '',
                               getattr(configs, 'model_id', ''))
            setting = (
                'long_term_forecast_{}_PatchTST_{}_ft{}_sl{}_ll{}_pl{}_'
                'dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_Exp_0'
            ).format(
                model_id,
                getattr(configs, 'data', 'custom'),
                configs.features,
                configs.seq_len, configs.label_len, configs.pred_len,
                configs.d_model, configs.n_heads,
                configs.e_layers, configs.d_layers, configs.d_ff,
                getattr(configs, 'expand', 2),
                getattr(configs, 'd_conv',  4),
                getattr(configs, 'factor',  3),
                getattr(configs, 'embed',   'timeF'),
                getattr(configs, 'distil',  True),
            )
            ckpt = os.path.join(
                getattr(configs, 'checkpoints', './checkpoints/'),
                setting, 'checkpoint.pth'
            )
        if ckpt and os.path.exists(ckpt):
            state = torch.load(ckpt, map_location='cpu')
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            state = {k.replace('module.', '', 1): v for k, v in state.items()}
            missing, _ = self.backbone.load_state_dict(state, strict=False)
            print(f'[FreqBridge/D3U] Loaded backbone: {ckpt}  (missing={len(missing)})')
        else:
            print(f'[FreqBridge/D3U] WARNING: backbone not found at {ckpt} — random init')

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.backbone.eval()   # backbone always in eval
        return self

    # ------------------------------------------------------------------
    # Diffusion helpers  (D3U exact)
    # ------------------------------------------------------------------

    def _q_sample(self, y0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(y0)
        return (_extract(self.alphas_bar_sqrt,           t, y0) * y0 +
                _extract(self.one_minus_alphas_bar_sqrt, t, y0) * noise)

    def _predict_x0_from_eps(self, y_t, t, eps):
        return (_extract(self.sqrt_recip_alphas_cumprod,  t, y_t) * y_t -
                _extract(self.sqrt_recipm1_alphas_cumprod, t, y_t) * eps)

    def _predict_eps_from_x0(self, y_t, t, x0):
        return ((_extract(self.sqrt_recip_alphas_cumprod, t, y_t) * y_t - x0) /
                _extract(self.sqrt_recipm1_alphas_cumprod, t, y_t).clamp_min(1e-12))

    # ------------------------------------------------------------------
    # Forward  (training + inference)
    # ------------------------------------------------------------------

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                y=None, return_samples=False, num_samples=0):
        B = x_enc.shape[0]

        # Normalize history
        x_enc = self.revin(x_enc, 'norm')

        # Backbone point prediction (frozen, always in eval)
        with torch.no_grad():
            y_T_mean = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
            y_T_mean = y_T_mean[:, -self.pred_len:, :]   # (B, pred_len, C), normalized

        y_T_mean_denorm = self.revin(y_T_mean, 'denorm')

        # ---- inference ----
        if y is None:
            if return_samples and num_samples > 0:
                samples = self._sample(y_T_mean, num_samples, B)
                return {'pred': y_T_mean_denorm, 'samples': samples, 'mu': y_T_mean_denorm}
            return y_T_mean_denorm

        # ---- training ----
        target      = y[:, -self.pred_len:, :].to(x_enc.device)
        target_norm = (target - self.revin._mean) / self.revin._stdev  # (B, pred_len, C)
        y_0         = target_norm - y_T_mean.detach()                  # time-domain residual

        # Symmetric timestep sampling  (D3U exact)
        half = (B + 1) // 2
        t_half = torch.randint(0, self.T, (half,), device=x_enc.device)
        t = torch.cat([t_half, self.T - 1 - t_half], dim=0)[:B]

        noise = torch.randn_like(y_0)
        y_t   = self._q_sample(y_0, t, noise)

        model_out = self.denoiser(y_t, t, y_T_mean.detach())   # (B, pred_len, C)
        target = noise if self.parameterization == 'noise' else y_0
        diff_loss = F.mse_loss(model_out, target)

        return {
            'pred':      y_T_mean_denorm,
            'loss':      diff_loss,
            'det_loss':  torch.tensor(0.0),
            'diff_loss': diff_loss.detach(),
        }

    def _postprocess_samples_norm(self, y_t, y_mean_tile, y_T_mean, B, n):
        samples_norm = y_t + y_mean_tile
        samples_norm = samples_norm.reshape(B, n, self.pred_len, self.channels)
        y_mean = y_T_mean.unsqueeze(1)
        if self.sample_mean_correction:
            sample_mean = samples_norm.mean(dim=1, keepdim=True)
            samples_norm = samples_norm - sample_mean + y_mean
        if self.sample_residual_scale != 1.0:
            samples_norm = y_mean + self.sample_residual_scale * (samples_norm - y_mean)
        return samples_norm

    @torch.no_grad()
    def _sample_dpm_solver(self, y_T_mean, num_samples, B):
        device = y_T_mean.device
        C = self.channels
        from models.samplers.dpm_solver import NoiseScheduleVP, model_wrapper, DPM_Solver

        ns = NoiseScheduleVP('discrete', alphas_cumprod=self.alphas_cumprod.to(device))
        all_samples = []
        chunk = max(1, min(self.sample_chunk_size, num_samples))

        for start in range(0, num_samples, chunk):
            n = min(chunk, num_samples - start)
            y_mean_tile = y_T_mean.repeat_interleave(n, dim=0)
            x_init = torch.randn(B * n, self.pred_len, C, device=device)

            def residual_model(x, t, cond):
                return self.denoiser(x, t, cond)

            model_fn = model_wrapper(
                residual_model,
                ns,
                model_type=self.parameterization,
                guidance_type='classifier-free',
                condition=y_mean_tile,
                unconditional_condition=None,
                guidance_scale=1.0,
            )
            solver = DPM_Solver(
                model_fn,
                ns,
                predict_x0=(self.parameterization == 'x_start'),
                thresholding=False,
            )
            y_t = solver.sample(
                x_init,
                steps=self.sample_steps,
                skip_type='time_uniform',
                method='multistep',
                order=2,
                lower_order_final=True,
            )
            samples_norm = self._postprocess_samples_norm(y_t, y_mean_tile, y_T_mean, B, n)
            samples = (samples_norm * self.revin._stdev.unsqueeze(1)
                       + self.revin._mean.unsqueeze(1))
            all_samples.append(samples)

        return torch.cat(all_samples, dim=1)

    # ------------------------------------------------------------------
    # DDIM sampling  (x_start, eta=0 — D3U equivalent)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _sample(self, y_T_mean, num_samples, B):
        """
        y_T_mean: (B, pred_len, C)  normalized backbone prediction.
        Returns:  (B, num_samples, pred_len, C)  denormalized samples.
        """
        if self.sampler == 'dpm_solver':
            return self._sample_dpm_solver(y_T_mean, num_samples, B)

        device = y_T_mean.device
        C      = self.channels

        # D3U/DDIM time pairs: [(T-1, ...), ..., (0, -1)].
        # The final 0 -> -1 pair is important: it performs the last x0 projection.
        steps = list(reversed(torch.linspace(-1, self.T - 1,
                                             steps=self.sample_steps + 1,
                                             device=device).long().tolist()))

        all_samples = []
        chunk = max(1, min(self.sample_chunk_size, num_samples))

        for start in range(0, num_samples, chunk):
            n = min(chunk, num_samples - start)

            # Tile backbone prediction
            y_mean_tile = y_T_mean.repeat_interleave(n, dim=0)  # (B*n, pred_len, C)

            # Start from pure Gaussian noise  (D3U: img = randn(y_shape))
            y_t = torch.randn(B * n, self.pred_len, C, device=device)

            t_batch_all = torch.zeros(B * n, device=device, dtype=torch.long)
            for i in range(len(steps) - 1):
                t_cur  = int(steps[i])
                t_next = int(steps[i + 1])
                t_batch_all.fill_(t_cur)

                model_out = self.denoiser(y_t, t_batch_all, y_mean_tile)
                if self.parameterization == 'noise':
                    eps_pred = model_out
                    x0_pred = self._predict_x0_from_eps(y_t, t_batch_all, eps_pred)
                else:
                    x0_pred = model_out
                    eps_pred = self._predict_eps_from_x0(y_t, t_batch_all, x0_pred)
                if self.x0_clamp > 0:
                    x0_pred = x0_pred.clamp(-self.x0_clamp, self.x0_clamp)

                if t_next < 0:
                    y_t = x0_pred
                    continue

                # DDIM update  (eta=0, D3U fast_sample 等价)
                ac_t    = float(self.alphas_cumprod[t_cur])
                ac_next = float(self.alphas_cumprod[t_next])
                y_t = math.sqrt(ac_next) * x0_pred + math.sqrt(1 - ac_next) * eps_pred

            # Add backbone prediction  (D3U: y_tile_seq + y_T_mean_tile)
            samples_norm = y_t + y_mean_tile                    # (B*n, pred_len, C)
            samples_norm = samples_norm.reshape(B, n, self.pred_len, C)

            y_mean = y_T_mean.unsqueeze(1)
            if self.sample_mean_correction:
                sample_mean = samples_norm.mean(dim=1, keepdim=True)      # (B,1,pred_len,C)
                samples_norm = samples_norm - sample_mean + y_mean
            if self.sample_residual_scale != 1.0:
                samples_norm = y_mean + self.sample_residual_scale * (samples_norm - y_mean)

            # Denormalize
            samples = (samples_norm * self.revin._stdev.unsqueeze(1)
                       + self.revin._mean.unsqueeze(1))         # (B, n, pred_len, C)
            all_samples.append(samples)

        return torch.cat(all_samples, dim=1)                    # (B, num_samples, pred_len, C)

"""Dual-stream Soft-Routed Spatiotemporal Attention for RCA and TSAD."""
import math

from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import MultiHeadAttention, ShiftedChannelAttention, StateLinear, masked_rows
from .config import ModelConfig, ACERConfig, SlotACERConfig, GainMultiResolutionConfig
from .srsa import SoftRoutedChannelAttention
from .activation_policy import activation_policy


class CorrectedProjection(nn.Module):
    """An affine map plus an initially zero learned nonlinear correction."""
    def __init__(self, in_features, out_features, linear_only=False):
        super().__init__()
        self.skip = StateLinear(in_features, out_features)
        self.hidden = None if linear_only else StateLinear(in_features, out_features)
        self.correction = None if linear_only else StateLinear(out_features, out_features)

    def forward(self, x):
        base = self.skip(x)
        if self.correction is None:
            return base
        return base + self.correction(F.gelu(self.hidden(x)))


def feed_forward(dim, bias=True):
    return nn.Sequential(StateLinear(dim, dim * 4, bias=bias), nn.GELU(),
                         StateLinear(dim * 4, dim, bias=bias))


def patch_positions(time, row_valid, patch_width, dim):
    # FP64 subtraction before reduction prevents loss of precision at large epochs.
    clock = time.double()
    delta = clock[:, 1:] - clock[:, :-1]
    good = row_valid[:, 1:] & row_valid[:, :-1] & (delta > 0)
    if clock.shape[1] == 1:
        step = torch.ones_like(clock[:, 0])
    else:
        ordered = torch.sort(torch.where(good, delta, torch.inf), dim=-1).values
        count = good.sum(dim=-1, keepdim=True)
        lo = ordered.gather(1, ((count - 1).clamp_min(0) // 2))
        hi = ordered.gather(1, (count // 2))
        step = torch.where(count > 0, (lo + hi) / 2, 1.0).squeeze(1)
    relative = torch.where(row_valid, clock - clock[:, :1], 0.0)
    patch_time = relative.unflatten(-1, (-1, patch_width)).sum(dim=-1)
    n = row_valid.unflatten(-1, (-1, patch_width)).sum(dim=-1).clamp_min(1)
    pos = patch_time / (n * patch_width * step[:, None])
    k = torch.arange(0, dim, 2, device=time.device, dtype=torch.float64)
    phase = pos[:, :, None] * torch.exp(k * (-math.log(10000.0) / dim))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class DualStreamBlock(nn.Module):
    def __init__(self, cfg, *, use_lag_vjp=False):
        super().__init__()
        s = cfg.stream_width
        self.time_norm = nn.LayerNorm(s)
        self.time_attention = MultiHeadAttention(s, cfg.temporal_heads,
                                                 gauge_fix_key_bias=isinstance(cfg, ACERConfig))
        self.channel_norm = nn.LayerNorm(s)
        if isinstance(cfg, GainMultiResolutionConfig):
            from .gw_srsa import GainSRSA
            self.channel_attention = GainSRSA(cfg, use_lag_vjp=use_lag_vjp)
        elif cfg.shifted_control:
            self.channel_attention = ShiftedChannelAttention(cfg)
        else:
            self.channel_attention = SoftRoutedChannelAttention(cfg, use_lag_vjp=use_lag_vjp)
        self.shifted_control = cfg.shifted_control
        self.t_ff_norm = nn.LayerNorm(s)
        self.c_ff_norm = nn.LayerNorm(s, bias=False)
        self.t_ff = feed_forward(s)
        self.c_ff = feed_forward(s, bias=False)

    def forward(self, temporal, relational, query_valid, source_visible, tile_remat=None):
        time_input = self.time_norm(temporal).flatten(0, 1)
        query = query_valid.flatten(0, 1)
        source = source_visible.flatten(0, 1)
        context = self.time_attention(time_input, time_input, source, query)
        a = masked_rows(temporal + context.reshape_as(temporal), query_valid)
        args = (self.channel_norm(a), relational, query_valid, source_visible)
        evidence = (self.channel_attention(*args) if self.shifted_control else
                    self.channel_attention(*args, tile_remat=tile_remat))
        b = masked_rows(relational + evidence, query_valid)
        temporal = masked_rows(a + self.t_ff(self.t_ff_norm(a)), query_valid)
        relational = masked_rows(b + self.c_ff(self.c_ff_norm(b)), query_valid)
        return temporal, relational


class SeedPool(nn.Module):
    """Shared learned seeds; the whole residual path vanishes on empty sets."""
    def __init__(self, dim, heads, seeds, source_chunk=None, *, gauge_fix_key_bias=False):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(seeds, dim))
        nn.init.normal_(self.seeds, std=0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads, gauge_fix_key_bias=gauge_fix_key_bias)
        self.ff = feed_forward(dim)
        self.source_chunk = source_chunk

    def forward(self, memory, valid):
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        # Match residual dtype to the surrounding features under mixed precision.
        seed = seed.to(memory.dtype)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid,
                                  query_ok, self.source_chunk)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


class SRSA(nn.Module):
    def __init__(self, config=None, *, activation_extra_gib=0, execution_profile=None):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        if activation_extra_gib < 0:
            raise ValueError('activation_extra_gib must be nonnegative')
        self.activation_extra_gib = activation_extra_gib
        gain = isinstance(cfg, GainMultiResolutionConfig)
        allowed = ((None, "recipe", "gw-srsa-tiled-v2") if gain else
                   (None, "recipe", "wide-tiles-v1", "adaptive-remat-v1", "adaptive-lag-v1"))
        if execution_profile not in allowed:
            raise ValueError("Unrecognized model execution profile")
        self.adaptive_execution = (activation_extra_gib > 0 if execution_profile is None else
                                   execution_profile in ("adaptive-remat-v1", "adaptive-lag-v1", "gw-srsa-tiled-v2"))
        if not self.adaptive_execution and activation_extra_gib:
            raise ValueError("Memory budgets require an adaptive execution profile")
        use_lag_vjp = execution_profile in ("adaptive-lag-v1", "gw-srsa-tiled-v2")
        w, s, d = cfg.patch_width, cfg.stream_width, cfg.final_width
        self.tokenizer = CorrectedProjection(getattr(cfg,"token_input_features",3*w), s)
        self.blocks = nn.ModuleList(DualStreamBlock(cfg, use_lag_vjp=use_lag_vjp) for _ in range(cfg.blocks))
        self.t_final = nn.LayerNorm(s)
        self.c_final = nn.LayerNorm(s, bias=False)
        self._build_heads(cfg, s, d, w)
        self._initialize()

    def _build_heads(self, cfg, s, d, w):
        self.root_pool = SeedPool(d, cfg.readout_heads, cfg.root_seeds)
        self.root_compress = CorrectedProjection(cfg.root_seeds*d, d)
        self.root_norm = nn.LayerNorm(d)
        self.root_self = MultiHeadAttention(d, cfg.readout_heads)
        self.root_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        self.unpatch = StateLinear(d, w*d)
        self.point_pool = SeedPool(d, cfg.readout_heads, cfg.point_seeds, cfg.source_chunk_size)
        self.point_compress = CorrectedProjection(cfg.point_seeds*d, d)
        self.point_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        if cfg.aux_reconstruction:
            self.mask_embedding = nn.Parameter(torch.empty(s))
            nn.init.normal_(self.mask_embedding,std=.02)
            self.reconstructor = nn.Sequential(StateLinear(d,d), nn.GELU(), StateLinear(d,d),
                                              nn.GELU(), StateLinear(d,1))

    def _initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, CorrectedProjection) and m.correction is not None:
                nn.init.zeros_(m.correction.weight)
                nn.init.zeros_(m.correction.bias)

    def remove_reconstruction_head(self):
        """Convert a strictly loaded training model into the clean diagnostic model."""
        if self.config.aux_reconstruction:
            del self.mask_embedding, self.reconstructor
            self.config = replace(self.config, aux_reconstruction=False)
        return self

    def decay_parameter_groups(self, weight_decay):
        """Decoupled decay applies only to affine projection/FFN weights."""
        decay_ids = {id(m.weight) for m in self.modules() if isinstance(m, nn.Linear)}
        for module in self.modules():
            if isinstance(module, nn.GRUCell):
                decay_ids.update((id(module.weight_ih), id(module.weight_hh)))
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) in decay_ids],
             "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) not in decay_ids],
             "weight_decay": 0.0},
        ]

    def tokenize(self, values, observed, time, channel_valid, row_valid=None):
        tokens, valid, observed_padded, _ = self._tokenize_with_positions(
            values, observed, time, channel_valid, row_valid)
        return tokens, valid, observed_padded

    def _tokenize_with_positions(self, values, observed, time, channel_valid, row_valid):
        if values.ndim != 3 or min(values.shape) < 1 or observed.shape != values.shape:
            raise ValueError("Expected nonempty values and observed tensors [batch,time,channel].")
        b, t, c = values.shape
        if time.shape != (b,t) or channel_valid.shape != (b,c):
            raise ValueError("Time and channel masks must match observation axes.")
        if row_valid is None:
            row_valid = torch.ones((b, t), dtype=torch.bool, device=values.device)
        if row_valid.shape != (b,t):
            raise ValueError("row_valid must have shape [batch,time].")
        w = self.config.patch_width
        pad = (-t) % w
        rows = F.pad(row_valid.bool(), (0,pad))
        obs = observed.bool() & channel_valid.bool()[:, None, :] & row_valid.bool()[:, :, None]
        clean = torch.where(obs, values, 0.0)
        x_patch = F.pad(clean.transpose(1, 2), (0,pad)).unflatten(-1, (-1,w))
        observed_padded = F.pad(obs.transpose(1, 2), (0,pad))
        obs_patch = observed_padded.unflatten(-1, (-1,w))
        valid = obs_patch.any(dim=-1)
        row_patch = rows.unflatten(-1, (-1,w))[:,None].expand_as(obs_patch)
        patch_input = torch.cat((x_patch, obs_patch.to(clean.dtype), row_patch.to(clean.dtype)), dim=-1)
        z = self.tokenizer(patch_input)
        pos = patch_positions(F.pad(time, (0,pad)), rows, w, z.shape[-1])
        return masked_rows(z + pos[:, None].to(z.dtype), valid), valid, observed_padded, pos

    def _run(self, fn, *args, rematerialize):
        if rematerialize and self.training and torch.is_grad_enabled():
            # These blocks and decoders are deterministic. Mask draws occur in the trainer.
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=not self.adaptive_execution)
        return fn(*args)

    def encode(self, tokens, query_valid, source_visible):
        policy = activation_policy(self.config, *query_valid.shape, self.activation_extra_gib)
        temporal, relational = tokens, torch.zeros_like(tokens)
        for block in self.blocks:
            temporal, relational = self._run(block, temporal, relational, query_valid, source_visible, policy.tile,
                                              rematerialize=policy.block)
        return masked_rows(torch.cat((self.t_final(temporal), self.c_final(relational)), dim=-1), query_valid)

    def root_head(self, encoded, valid):
        b, c, p, d = encoded.shape
        present = valid.any(dim=-1)
        pooled = self.root_pool(encoded.reshape(b*c, p, d), valid.reshape(b*c, p))
        u = masked_rows(self.root_compress(pooled.reshape(b,c,-1)), present)
        z = self.root_norm(u)
        summary = u + self.root_self(z,z,present,present,self.config.source_chunk_size)
        logits = self.root_score(summary).squeeze(-1)
        return torch.where(present, logits, 0.0), present

    def _point_chunk(self, encoded, observed):
        b,c,p,d = encoded.shape
        w = self.config.patch_width
        projected = self.unpatch(encoded)
        points = projected.reshape(b,c,p,w,d)
        features = points.reshape(b,c,p*w,d).transpose(1,2).reshape(b*p*w,c,d)
        valid = observed.transpose(1,2).reshape(b*p*w,c)
        pooled = self.point_pool(features, valid)
        summarised = self.point_compress(pooled.flatten(1))
        logits = self.point_score(summarised).reshape(b,p*w)
        return torch.where(valid.any(-1).reshape(b,p*w), logits, 0.0)

    def _reconstruction_sum(self,tokens,valid,selected,values,observed_pad,time,row_valid,pos):
        if selected.shape != valid.shape or selected.dtype != torch.bool:
            raise ValueError("reconstruction mask must be boolean [B,C,P]")
        selected = selected & valid
        w = self.config.patch_width
        pad = (-values.shape[1]) % w
        if (pos is None or (torch.is_grad_enabled() and time.requires_grad)
                or (row_valid is not None and row_valid.dtype != torch.bool)):
            # Use the original graph for differentiable clocks or noncanonical row masks.
            rows = torch.ones_like(time,dtype=torch.bool) if row_valid is None else row_valid
            pos = patch_positions(F.pad(time,(0,pad)),F.pad(rows,(0,pad)),w,tokens.shape[-1])
        masked = (pos[:,None].to(tokens.dtype) + self.mask_embedding.to(tokens.dtype))
        memory = self.encode(torch.where(selected[...,None],masked,tokens), valid, valid & ~selected)[selected]
        observed = observed_pad.unflatten(-1,(-1,w))[selected]
        target = F.pad(values.transpose(1,2),(0,pad)).unflatten(-1,(-1,w))[selected]
        def reconstruct(x,y,measured):
            prediction = self._reconstruct_tokens(x)
            accum_type = torch.float64 if prediction.dtype == torch.float64 else torch.float32
            residual = prediction.to(accum_type) - torch.where(measured,y,0.0).to(accum_type)
            return torch.where(measured,residual.square(),0.).sum()
        stride = self.config.patch_chunk_size * valid.shape[1]
        policy = activation_policy(self.config, *valid.shape, self.activation_extra_gib)
        # A zero-length slice still connects all auxiliary parameters to DDP.
        terms = [self._run(reconstruct,memory[i:i+stride],target[i:i+stride],observed[i:i+stride],
                           rematerialize=policy.decoder)
                 for i in range(0,max(1,len(memory)),stride)]
        return torch.stack(terms).sum()

    def _reconstruct_tokens(self,x):
        points = self.unpatch(x).reshape(-1,self.config.patch_width,self.config.final_width)
        return self.reconstructor(points).squeeze(-1)

    def forward(self, values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None, *, reconstruction_only=False):
        """Return logits and validity. Invalid logits are neutral placeholders.

        For scores use where(valid, sigmoid(logits), 0), preserving all benchmark
        rows and eligible candidates. time is the physical clock, not a row index.
        """
        if self.adaptive_execution:
            tokens, valid, observed_pad, pos = self._tokenize_with_positions(
                values, observed, time, channel_valid, row_valid)
        else:
            tokens, valid, observed_pad = self.tokenize(values, observed, time, channel_valid, row_valid)
            pos = None
        if reconstruction_only:
            if reconstruction_mask is None or not self.config.aux_reconstruction:
                raise ValueError("a masked-only view requires a reconstruction mask and head")
            return {"reconstruction_sse": self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, observed_pad, time, row_valid, pos)}
        encoded = self.encode(tokens, valid, valid)
        policy = activation_policy(self.config, *valid.shape, self.activation_extra_gib)
        root_logits, root_valid = self.root_head(encoded, valid)
        w, chunk = self.config.patch_width, self.config.patch_chunk_size
        point_scores = []
        for start in range(0, encoded.shape[2], chunk):
            stop = min(start + chunk, encoded.shape[2])
            point_scores.append(self._run(self._point_chunk, encoded[:,:,start:stop],
                                          observed_pad[:,:,start*w:stop*w],
                                          rematerialize=policy.decoder))
        t = values.shape[1]
        output = {"root_logits": root_logits, "root_valid": root_valid,
                "anomaly_logits": torch.cat(point_scores, dim=-1)[:, :t],
                "anomaly_valid": observed_pad.any(dim=1)[:, :t]}
        if reconstruction_mask is not None:
            if not self.config.aux_reconstruction:
                raise ValueError("the reconstruction control must be enabled in ModelConfig")
            output["reconstruction_sse"] = self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, observed_pad, time, row_valid, pos)
        return output


# The platform's existing training and benchmark adapters import this name.
ShiftedAttentionModel = SRSA


def masked_logmeanexp(logits, valid, inverse_temperature=1.):
    """Smooth maximum on supported patches. Empty support: constant zero, zero VJP."""
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    n = valid.sum(-1)
    safe = valid | ((n == 0).unsqueeze(-1) & (torch.arange(valid.shape[-1], device=valid.device)==0))
    s = torch.where(valid, logits, 0.).to(dtype).mul(inverse_temperature)
    z = (s.masked_fill(~safe, -torch.inf).logsumexp(-1) - n.clamp_min(1).to(dtype).log()) / inverse_temperature
    return torch.where(n > 0, z, 0.), n > 0


def two_round_readout(rounds, valid, theta, bias):
    """Reduce [B,2,C,P] *after* collecting all receivers and both rounds.

    Center only across observed channels at the same receiver time. Eligibility
    and label availability are loss masks, not features of this calculation.
    Within a round, amax shares a subgradient across tied valid peaks. Empty
    channels have a neutral placeholder and a zero derivative, including for
    the shared classification bias.
    """
    if (rounds.ndim != 4 or rounds.shape[1] != 2 or valid.shape != rounds[:, 0].shape
            or valid.dtype != torch.bool or theta.ndim != 0 or bias.ndim != 0):
        raise ValueError("Expected two score maps [B,2,C,P], valid [B,C,P] and two scalars")
    dtype = torch.float64 if rounds.dtype == torch.float64 else torch.float32
    mask = valid[:, None]
    z = rounds.to(dtype).masked_fill(~mask, 0.)
    n = mask.sum(2, keepdim=True)
    center = z.sum(2, keepdim=True) / n.clamp_min(1).to(dtype)
    relative = z - torch.where(n >= 2, center, 0.)
    live = valid.any(-1)
    peaks = relative.masked_fill(~mask, -torch.inf).amax(-1)
    peaks = torch.where(live[:, None], peaks, 0.)
    first = theta.to(dtype).sigmoid()
    scores = first * peaks[:, 0] + (1. - first) * peaks[:, 1]
    return {
        "root_scores": scores,
        "root_logits": torch.where(live, scores + bias, 0.),
        "root_first_logits": torch.where(live, peaks[:, 0] + bias, 0.),
        "root_valid": live,
        "root_rounds": z,
        "root_round_scores": peaks,
        "patch_valid": valid,
    }


class SRSAACER(SRSA):
    """Dual-stream encoder with system evidence and conditional patch-to-root readout."""
    def __init__(self, config=None, **kwargs):
        cfg = SlotACERConfig() if config is None else config
        if not isinstance(cfg, ACERConfig):
            raise ValueError("SRSAACER requires an ACERConfig")
        super().__init__(cfg, **kwargs)
        if getattr(cfg, "fusion_mode", None) is not None:
            from .multiresolution import ExtraDecoder, Fusion
            fine_only = isinstance(cfg, GainMultiResolutionConfig)
            if not fine_only:
                self.coarse = nn.ModuleDict({str(d):ExtraDecoder(self) for d in (8,32)})
            self.atf = Fusion(cfg.stream_width, cfg.fusion_mode, fine_only=fine_only)

    def _tokenize_with_positions(self, values, observed, time, channel_valid, row_valid):
        if hasattr(self, "atf"):
            from .multiresolution import prepare, tokenize_at
            x, seen, clock, rows = prepare(values, observed, time, channel_valid, row_valid)
            if self.atf.fine_only:
                from .trace_normalization import normalize
                x = normalize(x, seen, dtype=self.tokenizer.skip.weight.dtype)
            return tokenize_at(self, x, seen, clock, rows, 1)[:4]
        return super()._tokenize_with_positions(values,observed,time,channel_valid,row_valid)

    def _build_heads(self,cfg,s,d,w):
        if cfg.is_trace:
            self.unpatch = StateLinear(d, w*d)
            self.point_pool = SeedPool(d, cfg.readout_heads, cfg.point_seeds,
                                       cfg.source_chunk_size, gauge_fix_key_bias=False)
            self.point_compress = CorrectedProjection(cfg.point_seeds*d, d)
            self.point_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
            self.evidence_compress = CorrectedProjection(w*d+w, d)
            self.gru_norm = nn.LayerNorm(d, eps=1e-5)
            self.gru_cell = nn.GRUCell(d, cfg.gru_hidden_size, bias=cfg.gru_bias)
        else:
            self.evidence_pool = SeedPool(d,cfg.readout_heads,cfg.point_seeds,gauge_fix_key_bias=True)
            self.evidence_compress = CorrectedProjection(cfg.point_seeds*d,d)
            self.evidence_norm = nn.LayerNorm(d)
            self.point_affine = StateLinear(d,w)
        self.acer_qnorm, self.acer_enorm, self.acer_ffnorm = (nn.LayerNorm(d) for _ in range(3))
        self.acer_q, self.acer_k, self.acer_v, self.acer_gate, self.acer_out = (
            StateLinear(d,d,bias=False) for _ in range(5))
        self.acer_lag = nn.Parameter(torch.zeros(cfg.readout_heads,2*cfg.acer_radius+1))
        self.acer_ff = feed_forward(d)
        self.root_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d,1))
        if isinstance(cfg, GainMultiResolutionConfig) and cfg.acer_iterations == 2:
            self.root_theta = nn.Parameter(torch.zeros(()))
            self.root_bias = nn.Parameter(torch.zeros(()))
        if cfg.aux_reconstruction:
            self.mask_embedding = nn.Parameter(torch.empty(s))
            nn.init.normal_(self.mask_embedding, std=.02)
            self.reconstructor = nn.Sequential(StateLinear(d,d),nn.GELU(),StateLinear(d,d),
                                              nn.GELU(),StateLinear(d,1 if cfg.is_trace else w))

    def _reconstruct_tokens(self,x):
        if self.config.is_trace:
            return super()._reconstruct_tokens(x)
        return self.reconstructor(x)

    def _evidence_chunk(self,H,m):
        b,n,p,d = H.shape
        ok = m.transpose(1,2).reshape(b*p,n)
        features = H.transpose(1,2).reshape(b*p,n,d)
        seeds = self.evidence_pool(features,ok).reshape(b,p,-1)
        return masked_rows(self.evidence_norm(self.evidence_compress(seeds)), m.any(1))

    def evidence(self,H,m,remat):
        if self.config.is_trace:
            return self.point_evidence(H, m, remat, need_tsad=False)[1]
        # Bound channel PMA projection tensors. Never unpatch the high-dimensional H.
        step = max(1, 8192 // (H.shape[0]*H.shape[1]))
        return torch.cat([self._run(self._evidence_chunk,H[:,:,p:p+step],m[:,:,p:p+step],
                                    rematerialize=remat) for p in range(0,H.shape[2],step)],dim=1)

    def _point_evidence_chunk(self, H, observed, *, need_tsad=True, need_rca=True):
        """Point-level channel readout, with each of the W positions retaining its own mask."""
        b, n, patches, d = H.shape
        w = self.config.patch_width
        if observed.shape != (b, n, patches*w) or observed.dtype != torch.bool:
            raise ValueError("TRACE evidence requires the padded point mask [B,N,P*W]")
        features = self.unpatch(H).reshape(b,n,patches*w,d).transpose(1,2).reshape(-1,n,d)
        visible = observed.transpose(1,2).reshape(-1,n)
        seeds = self.point_pool(features, visible)
        summary = self.point_compress(seeds.flatten(1))
        ok = visible.any(-1).reshape(b,patches,w)
        points = masked_rows(self.point_score[0](summary).reshape(b,patches,w,d), ok)
        logits, evidence = None, None
        if need_tsad:
            logits = torch.where(ok, self.point_score[1](points).squeeze(-1), 0.).flatten(1)
        if need_rca:
            ordered = torch.cat((points.flatten(-2), ok.to(points.dtype)), dim=-1)
            evidence = masked_rows(self.evidence_compress(ordered), ok.any(-1))
        return logits, evidence

    def point_evidence(self, H, observed_pad, remat=False, *, need_tsad=True, need_rca=True):
        b,n,p,_ = H.shape
        w = self.config.patch_width
        if observed_pad.shape != (b,n,p*w) or observed_pad.dtype != torch.bool:
            raise ValueError("TRACE requires the real padded point mask [B,N,P*W]")
        step = min(self.config.patch_chunk_size, max(1, 8192 // (b*n*w)))
        # Each decoder strip pools all channels. Rematerialization covers unpatch,
        # point pooling and ordered compression together, without caching dense point tokens.
        def decode(h, obs):
            return self._point_evidence_chunk(h, obs, need_tsad=need_tsad, need_rca=need_rca)
        parts = [self._run(decode,H[:,:,a:a+step],observed_pad[:,:,a*w:(a+step)*w],
                           rematerialize=remat) for a in range(0,p,step)]
        scores = torch.cat([pair[0] for pair in parts], dim=1) if need_tsad else None
        evidence = torch.cat([pair[1] for pair in parts], dim=1) if need_rca else None
        return scores, evidence

    def _conditioned_score(self,H,q0,c,m):
        a = masked_rows(H + self.acer_out(self.acer_gate(q0).sigmoid()*c),m)
        Hc = masked_rows(a+self.acer_ff(self.acer_ffnorm(a)),m)
        return torch.where(m,self.root_score(Hc).squeeze(-1),0.)

    def _query_heads(self,H):
        q0 = self.acer_qnorm(H)
        q = self.acer_q(q0).unflatten(-1,(self.config.readout_heads,-1)).permute(0,3,1,2,4)
        return q0, q

    def _root_tile(self,H,k,v,m,e_ok,start):
        from .acer_kernel import acer_attention
        q0, q = self._query_heads(H)
        c = acer_attention(q,k,v,self.acer_lag,m,e_ok,query_start=start)
        return self._conditioned_score(H,q0,c.permute(0,2,3,1,4).reshape_as(H),m)

    def _slot_backend(self, H):
        backend = self.config.acer_backend
        if backend == "auto" and not self.training and H.is_cuda and H.shape[1] > 128:
            # The fused kernel tiles at most 128 channel lanes. Keep *all* receivers
            # in the exact streaming reduction on larger external evaluation series.
            backend = "tiled"
        return backend

    def _slot_root_scores(self,H,k,v,m,e_ok,remat):
        from .acer_slot import slot_attention
        cfg = self.config
        backend = self._slot_backend(H)
        if cfg.is_trace:
            return self._iterated_slot_scores(H, k, v, m, e_ok, backend, remat)
        scores = []
        for start in range(0,H.shape[2],cfg.acer_query_tile):
            strip = H[:,:,start:start+cfg.acer_query_tile]
            valid = m[:,:,start:start+cfg.acer_query_tile]
            q0, q = self._query_heads(strip)
            # Competition spans every receiver of this sample. K/V cover the entire window.
            context = slot_attention(q,k,v,valid,e_ok,self.acer_lag,query_start=start,
                                     backend=backend,key_tile=cfg.acer_key_tile)
            context = context.permute(0,2,3,1,4).reshape_as(strip)
            # Only the receiver-local nonlinear readout can be split into independent channels.
            parts = []
            for channel in range(0,H.shape[1],cfg.acer_channel_tile):
                sl = slice(channel,channel+cfg.acer_channel_tile)
                parts.append(self._run(self._conditioned_score,strip[:,sl],q0[:,sl],context[:,sl],
                                       valid[:,sl],rematerialize=remat))
            scores.append(torch.cat(parts,dim=1))
        return torch.cat(scores,dim=2)

    def _trace_gru(self, x, memory):
        """One attributed receiver slot per row. All gate arithmetic and memory are FP32/64."""
        d = self.config.final_width
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x = x.reshape(-1,d).to(dtype)
        hidden = memory.reshape(-1,d)
        cell = self.gru_cell
        with torch.autocast(x.device.type, enabled=False):
            if dtype == torch.float64 or self.config.gru_precision == "fp32":
                updated = cell(x, hidden)
            else:
                # Match PyTorch's reset/update/new packing, including reset * hidden_new_bias.
                # Only the two large affine matrix products use BF16 tensor cores.
                with torch.autocast(x.device.type, dtype=torch.bfloat16):
                    ih = F.linear(x, cell.weight_ih)
                    hh = F.linear(hidden, cell.weight_hh)
                ir, iz, inn = (ih.float()+cell.bias_ih).chunk(3, dim=-1)
                hr, hz, hn = (hh.float()+cell.bias_hh).chunk(3, dim=-1)
                reset = torch.sigmoid(ir+hr)
                update = torch.sigmoid(iz+hz)
                candidate = torch.tanh(inn+reset*hn)
                updated = candidate + update*(hidden-candidate)
        return updated.reshape_as(memory)

    def _trace_receiver(self, H, q0, context, memory, valid):
        gated = self.acer_gate(q0).sigmoid() * context
        injected = masked_rows(H+self.acer_out(gated), valid)
        x = masked_rows(self.gru_norm(injected), valid)
        memory = masked_rows(self._trace_gru(x, memory), valid)
        residual = masked_rows(injected+memory, valid)
        state = masked_rows(residual+self.acer_ff(self.acer_ffnorm(residual)), valid)
        return state, memory

    def _trace_strip(self, H, k, v, valid, e_ok, start, backend, all_rounds=False):
        """A target patch strip retains all competing receivers and all window evidence keys."""
        from .acer_slot import slot_attention
        cfg = self.config
        state = masked_rows(H, valid)
        dtype = torch.float64 if H.dtype == torch.float64 else torch.float32
        memory = torch.zeros_like(state, dtype=dtype)
        rounds = [] if all_rounds else None
        for _ in range(cfg.acer_iterations):
            q0, q = self._query_heads(state)
            context = slot_attention(q,k,v,valid,e_ok,self.acer_lag,query_start=start,
                                     backend=backend,key_tile=cfg.acer_key_tile)
            context = context.permute(0,2,3,1,4).reshape_as(state)
            if H.shape[1] <= cfg.acer_channel_tile:
                state, memory = self._trace_receiver(state, q0, context, memory, valid)
            else:
                # Split the local GRU/FFN only AFTER all receivers competed this round.
                outputs = []
                for i in range(0,H.shape[1],cfg.acer_channel_tile):
                    sl = slice(i, i+cfg.acer_channel_tile)
                    outputs.append(self._trace_receiver(state[:,sl],q0[:,sl],context[:,sl],
                                                        memory[:,sl],valid[:,sl]))
                state = torch.cat([h for h,_ in outputs],dim=1)
                memory = torch.cat([s for _,s in outputs],dim=1)
            if all_rounds:
                # A BF16 scalar projection rounds off the small difference of
                # peaks that determines the two-round mixing gradient.
                with torch.autocast(state.device.type, enabled=False):
                    logits = self.root_score(state.to(dtype)).squeeze(-1)
                rounds.append(torch.where(valid, logits, 0.))
        if all_rounds:
            return torch.stack(rounds, dim=1)
        return torch.where(valid, self.root_score(state).squeeze(-1), 0.)

    def _iterated_slot_scores(self, H, k, v, valid, e_ok, backend, remat):
        step = self.config.acer_query_tile
        # During rematerialization retain the two small score maps, never the
        # recurrent states for the entire window. Every strip sees all K/V.
        all_rounds = hasattr(self, "root_theta")
        return torch.cat([self._run(self._trace_strip, H[:,:,a:a+step], k, v,
                                    valid[:,:,a:a+step], e_ok, a, backend, all_rounds,
                                    rematerialize=remat)
                          for a in range(0,H.shape[2],step)],dim=-1)

    def _evidence_kv(self, E):
        """One full window of keys and values shared across receivers and rounds."""
        e0 = self.acer_enorm(E)
        return tuple(f(e0).unflatten(-1, (self.config.readout_heads, -1)).transpose(1, 2).contiguous()
                     for f in (self.acer_k, self.acer_v))

    def local_root_rounds(self, H, E, valid, start, stop):
        """Return [B,rounds,N,stop-start] logits with absolute fine-patch coordinates.

        Only receiver queries are local. All channels compete before channel tiling,
        and every round reads the original full-window evidence with updated queries.
        """
        if not self.config.is_trace or not hasattr(self, "acer_q"):
            raise ValueError("Local queries require a joint TRACE model")
        if (H.ndim != 4 or H.shape[:-1] != valid.shape or
                E.shape != (H.shape[0], H.shape[2], H.shape[3])):
            raise ValueError("Expected full-window H[B,N,P,D], E[B,P,D] and valid[B,N,P]")
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= H.shape[2]:
            raise ValueError("Invalid half-open receiver patch range")
        k, v = self._evidence_kv(E)
        e_ok = valid.any(1)
        backend = self._slot_backend(H)
        tiles = []
        for lo in range(start, stop, self.config.acer_query_tile):
            hi = min(stop, lo + self.config.acer_query_tile)
            tiles.append(self._trace_strip(H[:, :, lo:hi], k, v, valid[:, :, lo:hi],
                                           e_ok, lo, backend, all_rounds=True))
        return tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=-1)

    def root_from_evidence(self,H,E,m,remat=False,*,return_blocks=False,return_readout=False):
        """Window RCA. The optional legacy block tensor is the final raw map.

        return_readout=True exposes the complete joint objective input, including
        both maps and the directly supervised first-round classification logit.
        """
        if return_blocks and return_readout:
            raise ValueError("Choose one readout format")
        cfg = self.config
        e_ok = m.any(1)
        k, v = self._evidence_kv(E)
        if isinstance(cfg, SlotACERConfig):
            block = self._slot_root_scores(H,k,v,m,e_ok,remat)
        else:
            block = self._temporal_root_scores(H,k,v,m,e_ok,remat)
        if hasattr(self, "root_theta"):
            result = two_round_readout(block, m, self.root_theta, self.root_bias)
            if return_readout:
                return result
            z, ok = result["root_logits"], result["root_valid"]
            block = result["root_rounds"][:, -1]
        else:
            z,ok = masked_logmeanexp(block,m,cfg.pool_inverse_temperature)
            if return_readout:
                return {"root_logits": z, "root_valid": ok}
        return (z,ok,block) if return_blocks else (z,ok)

    def _temporal_root_scores(self,H,k,v,m,e_ok,remat):
        nc,nt = self.config.acer_channel_tile,self.config.acer_query_tile
        per_channel = []
        for i in range(0,H.shape[1],nc):
            per_time = []
            for p in range(0,H.shape[2],nt):
                sl = (slice(None),slice(i,i+nc),slice(p,p+nt))
                per_time.append(self._run(self._root_tile,H[sl],k,v,m[sl],e_ok,p,rematerialize=remat))
            per_channel.append(torch.cat(per_time,-1))
        return torch.cat(per_channel,1)

    def root_head(self, encoded, valid, observed_pad=None):
        # Standalone use; the joint path below computes E only once for both tasks.
        if self.config.is_trace:
            if observed_pad is None:
                raise ValueError("TRACE root_head requires the real padded point mask")
            evidence = self.evidence(encoded, observed_pad, False)
            return self.root_from_evidence(encoded, evidence, valid)
        return self.root_from_evidence(encoded,self.evidence(encoded,valid,False),valid)

    def forward(self, values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None, *,
                reconstruction_only=False, tasks="both", root_span=None):
        if root_span is not None and (not hasattr(self, "atf") or self.training or
                                      tasks != "rca" or reconstruction_mask is not None):
            raise ValueError("Local queries require a clean MR-TRACE evaluation with tasks='rca'")
        if hasattr(self, "atf"):
            from .multiresolution import forward
            return forward(self,values,observed,time,channel_valid,row_valid,
                           reconstruction_mask,reconstruction_only,tasks,root_span=root_span)
        if tasks not in ("both","tsad","rca"):
            raise ValueError("Expected tasks='both', 'tsad', or 'rca'")
        tokens, valid, obs, pos = self._tokenize_with_positions(values,observed,time,channel_valid,row_valid)
        if reconstruction_only and reconstruction_mask is None:
            raise ValueError("Masked-only view requires a reconstruction mask")
        if reconstruction_mask is not None and not self.config.aux_reconstruction:
            raise ValueError("No reconstruction head in exported inference model")
        out = {}
        if not reconstruction_only:
            H = self.encode(tokens, valid, valid)
            remat = activation_policy(self.config, *valid.shape,self.activation_extra_gib).decoder
            if self.config.is_trace:
                point_logits, E = self.point_evidence(H,obs,remat,need_tsad=tasks!="rca",
                                                       need_rca=tasks!="tsad")
            else:
                E = self.evidence(H,valid,remat)
            if tasks != "rca":
                ok = obs.any(1)[:,:values.shape[1]]
                if self.config.is_trace:
                    out["anomaly_logits"] = point_logits[:,:values.shape[1]]
                else:
                    out["anomaly_logits"] = torch.where(ok,self.point_affine(E).flatten(1)[:,:values.shape[1]],0.)
                out["anomaly_valid"] = ok
            if tasks != "tsad":
                out["root_logits"],out["root_valid"] = self.root_from_evidence(H,E,valid,remat)
        if reconstruction_mask is not None:
            out["reconstruction_sse"] = self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, obs, time, row_valid, pos)
        return out

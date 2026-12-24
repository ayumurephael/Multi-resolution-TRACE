"""Appendix E. Receiver-only ATF mixing and supervised competitive GRU rounds."""

import torch
from torch import nn
from torch.nn import functional as F

from .acer_slot import slot_attention, slot_with_mass, strength_offset
from .attention import masked_rows


def install(net):
    """Call after base initialization. Do not allocate dead ablation parameters."""
    cfg = net.config
    if cfg.receiver == "support_per_stream":
        net.acer_receiver_ab = nn.Parameter(torch.zeros(2, 2))
    if cfg.competition_log_mass:
        net.acer_competition = nn.Linear(cfg.readout_heads, cfg.final_width, bias=False)
        nn.init.zeros_(net.acer_competition.weight)


def receiver_start(pre, post, valid, ab):
    """Interpolate pre/post ATF independently for the two *contiguous* streams."""
    length = valid.sum(-1, keepdim=True).clamp_min(1).to(ab.dtype)
    gate = (ab[:, 0] + length.log2() / 10 * ab[:, 1]).sigmoid()
    gate = gate[:, :, None, :, None].to(pre.dtype)
    out = pre + (gate * (post - pre).unflatten(-1, (2, -1))).flatten(-2)
    return masked_rows(out, valid)


def _strip(net, H, k, v, valid, e_ok, start, offset, live):
    cfg = net.config
    state = masked_rows(H, valid)
    memory = torch.zeros_like(state, dtype=torch.float64 if H.dtype == torch.float64 else torch.float32)
    backend = cfg.acer_backend
    if H.size(1) > 128 and backend in ("auto", "triton"):
        # Kernel bound is on concurrent lanes only. The reference sweep still
        # competes across the entire receiver axis, never within a channel tile.
        backend = "tiled"
    result = []
    for _ in range(cfg.rca_rounds):
        q0, q = net._query_heads(state)
        args = q, k, v, valid, e_ok, net.acer_lag, start
        if cfg.competition_log_mass:
            context, mass = slot_with_mass(*args, backend=backend, key_tile=cfg.acer_key_tile,
                                           offset_and_mask=(offset, live))
            strength = mass.permute(0, 2, 3, 1).contiguous()
        else:
            context = slot_attention(*args, backend=backend, key_tile=cfg.acer_key_tile)
            strength = None
        context = context.permute(0, 2, 3, 1, 4).flatten(-2)
        # Only after competition can receiver-local GRU and FFN be split.
        if state.size(1) <= cfg.acer_channel_tile:
            state, memory = net._trace_receiver(state, q0, context, memory, valid, strength)
        else:
            pieces = []
            for a in range(0, H.size(1), cfg.acer_channel_tile):
                sl = slice(a, a + cfg.acer_channel_tile)
                d = None if strength is None else strength[:, sl]
                pieces.append(net._trace_receiver(state[:, sl], q0[:, sl], context[:, sl],
                                                  memory[:, sl], valid[:, sl], d))
            state = torch.cat([s for s, _ in pieces], 1)
            memory = torch.cat([m for _, m in pieces], 1)
        result.append(torch.where(valid, net.root_score(state).squeeze(-1), 0.))
    return torch.stack(result, dim=1)  # B, rounds, N, strip


def from_evidence(net, H, E, valid, remat=False, return_blocks=False):
    """Shared evidence keys/values and lag partition, then one LME over *all* targets."""
    from .model import masked_logmeanexp

    cfg = net.config
    e_ok = valid.any(1)
    e0 = net.acer_enorm(E)
    k, v = (f(e0).unflatten(-1, (cfg.readout_heads, -1)).transpose(1, 2).contiguous()
            for f in (net.acer_k, net.acer_v))
    if cfg.competition_log_mass:
        with torch.autocast(H.device.type, enabled=False):
            offset, live = strength_offset(valid, e_ok, net.acer_lag)
    parts = []
    for a in range(0, H.size(2), cfg.acer_query_tile):
        sl = slice(a, a + cfg.acer_query_tile)
        off, ok = (offset[..., sl], live[..., sl]) if cfg.competition_log_mass else (None, None)
        parts.append(net._run(_strip, net, H[:, :, sl], k, v, valid[:, :, sl], e_ok, a,
                              off, ok, rematerialize=remat))
    blocks = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
    scores, support = masked_logmeanexp(blocks, valid[:, None], cfg.pool_inverse_temperature)
    present = support[:, 0]
    if cfg.rca_inference == "last" or scores.size(1) == 1:
        logits = scores[:, -1]
        prob = logits.sigmoid()
    else:
        # Logit of the probability mixture, stable even for saturated rounds.
        logits = F.logsigmoid(scores).logsumexp(1) - F.logsigmoid(-scores).logsumexp(1)
        prob = scores.sigmoid().mean(1)
    out = {"root_round_logits": scores, "root_valid": present,
           "root_logits": torch.where(present, logits, 0.),
           "root_prob": torch.where(present, prob, 0.)}
    if return_blocks:
        out["root_blocks"] = blocks
    return out


def root_output(net, pre, post, E, valid, remat=False, return_blocks=False):
    """E always comes from the full post-ATF point decoder, including receiver controls."""
    if net.config.receiver == "support_per_stream":
        H = receiver_start(pre, post, valid, net.acer_receiver_ab)
    else:
        H = pre if net.config.receiver == "pre" else post
    return from_evidence(net, H, E, valid, remat, return_blocks)

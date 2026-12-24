"""Appendix E.1. Event-given localization without encoding history or target IDs."""

import math
import operator

import torch

from ..occupancy import as_tensor
from ..raw_views import check, normalize, normalize_reference
from .inference import starts


def _groups(keys):
    result = {}
    for i, key in enumerate(keys):
        result.setdefault(key, []).append(i)
    return list(result.values())


def random_tie_metrics(scores, positive):
    """Expected metrics under uniform permutations *within* exact score ties.

    Labels are used only here, after scoring. For the first group containing any
    positives, the chance of a first hit at rank j within the group is given by
    the hypergeometric order statistic. Recall is linear across all groups.
    """
    if (len(scores) != len(positive) or not any(positive)
            or not all(math.isfinite(float(x)) for x in scores)):
        raise ValueError("Expected finite scores and at least one true target")
    groups = sorted(_groups(scores), key=lambda g: -scores[g[0]])
    used = 0
    mrr, hit, recall = 0., 0., 0.
    for g in groups:
        n, m = len(g), sum(int(positive[i]) for i in g)
        if m and mrr == 0.:
            denom = math.comb(n, m)
            for j in range(1, n-m+2):
                probability = math.comb(n-j, m-1) / denom
                mrr += probability / (used+j)
                if used+j == 1:
                    hit = probability
        recall += min(max(3-used, 0), n) * (m/n)
        used += n
    return {"Hit@1": hit, "MRR": mrr, "Recall@3": recall / sum(map(int, positive)),
            "tie_sizes": [len(group) for group in groups]}


def _data(values, observed, device):
    x = as_tensor(values, device, torch.float64)
    m = torch.isfinite(x) if observed is None else as_tensor(observed, device, torch.bool)
    if x.ndim != 2 or m.shape != x.shape or min(x.shape) <= 0:
        raise ValueError("Expected nonempty values and mask [time,channels]")
    return x, m


def _reference(x, m, a, ref, mask, enabled, start, stop, source, names, order):
    if not enabled:
        if ref is not None or mask is not None:
            raise ValueError("Do not supply any reference in the strict no-history condition")
        return None, None, None, "disabled"
    if ref is None:
        if mask is not None or start is not None or stop is not None:
            raise ValueError("Reference metadata without reference rows")
        if not a:
            return None, None, None, "unavailable"
        start = max(a - 512, 0)
        return x[start:a], m[start:a], [start, a], "prefix"
    ref, obs = _data(ref, mask, x.device)
    if start is None or stop is None:
        raise ValueError("Provide the audited [reference_start, reference_stop) row bounds")
    start, stop = operator.index(start), operator.index(stop)
    if stop > a or stop-start != len(ref):
        raise ValueError("Overlapping, future or inconsistent reference bounds")
    if ref.size(1) != x.size(1):
        raise ValueError("Reference channel width mismatch")
    if names is not None or order is not None:
        if (names is None or order is None or len(names) != x.size(1)
                or len(set(names)) != len(names) or tuple(names) != tuple(order)):
            raise ValueError("Reference channel order mismatch")
    if not isinstance(source, str) or not source:
        raise ValueError("Reference source is required")
    return ref, obs, [start, stop], source


def _equivalence(classes, x, seen, ref, obs):
    # Time and external rate are shared by all sensors. On the native grid,
    # metadata depends only on support. Thus normalized values, observation
    # masks and the previous equivalence class suffice for the full event.
    y, mask = x.T[None], seen.T[None]
    z = normalize(y, mask) if ref is None else normalize_reference(y, mask, ref.T[None], obs.T[None])
    keys = torch.cat((classes[:, None], mask[0].double(), z[0]), 1)
    return keys.unique(dim=0, return_inverse=True)[1]


@torch.inference_mode()
def localize(model, values, a, b, observed=None, time=None, reference=None,
             reference_observed=None, allow_reference=True, *, reference_start=None,
             reference_stop=None, reference_source="independent", channel_order=None,
             reference_order=None, return_info=False):
    """Native 512/128 event windows, then the channelwise maximum probability.

    Row bounds are half-open in the recording's coordinates. A *verified*
    independent recording may use negative indices [-len(reference), 0).
    Unnamed raw arrays must be in the same sensor order. A missing reference
    requests up to 512 preceding rows, unless allow_reference=False. Sensors
    with no scored support keep their place, score zero and validity False.
    Return score[N], valid[N] and, with return_info=True, a JSON-safe audit.
    """
    if model.training or not getattr(model.config, "occupancy", False):
        raise ValueError("A joint MR-TRACE model in eval mode is required")
    device = next(model.parameters()).device
    a, b = operator.index(a), operator.index(b)
    x, seen = _data(values, observed, device)
    if not 0 <= a < b <= len(x):
        raise ValueError("Bad event bounds")
    t = (torch.arange(len(x), device=device, dtype=torch.double) if time is None
         else as_tensor(time, device, torch.double))
    if t.shape != (len(x),):
        raise ValueError("Expected clock [time]")
    check((torch.isfinite(t[a:b]).all() & (t[a:b].diff() > 0).all()), "Invalid event clock")
    ref, obs, bounds, source = _reference(x, seen, a, reference, reference_observed, allow_reference,
                                         reference_start, reference_stop, reference_source,
                                         channel_order, reference_order)
    view = {} if ref is None else {"reference": ref[None], "reference_observed": obs[None]}
    windows = [(a+i, min(b, a+i+512)) for i in starts(b-a, 512, 128)]
    n = x.size(1)
    support = torch.zeros(n, dtype=torch.bool, device=device)
    prob = torch.zeros(n, dtype=torch.double, device=device)
    active = torch.ones((1, n), dtype=torch.bool, device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    if return_info:
        classes = torch.zeros(n, device=device, dtype=torch.long)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for l, r in windows:
            out = model(x[None, l:r], seen[None, l:r], (t[l:r]-t[l])[None], active,
                        tasks="rca", view=view)
            score, ok = out["root_prob"][0].double(), out["root_valid"][0]
            check((~ok | (score.isfinite() & (score >= 0) & (score <= 1))).all(),
                  "Invalid root probability")
            support |= ok
            prob = torch.maximum(prob, torch.where(ok, score, 0.))
            if return_info:
                classes = _equivalence(classes, x[l:r], seen[l:r], ref, obs)
    if not return_info:
        return prob, support
    has_ref = torch.zeros_like(support) if obs is None else obs.any(0)
    if obs is None:
        constant = torch.zeros_like(support)
    else:
        low = ref.masked_fill(~obs, torch.inf).amin(0)
        high = ref.masked_fill(~obs, -torch.inf).amax(0)
        constant = has_ref & (low == high)
    eligible = int(support.sum())
    info = {"windows": [list(w) for w in windows], "source": source,
            "reference_rows": bounds, "available_channels": eligible,
            "missing_channels": (~support).nonzero().flatten().tolist(),
            "constant_scale_fallbacks": int((constant & support).sum()),
            "self_normalized_fraction": float((support & ~has_ref).sum()) / eligible if eligible else None,
            "equivalence_classes": _groups(classes.tolist()),
            "score_tie_groups": _groups(prob.tolist())}
    return prob, support, info

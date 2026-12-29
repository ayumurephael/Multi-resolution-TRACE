"""Evaluate the pinned VUS threshold grid by cumulative sums instead of repeated binary scans."""

import importlib
import numpy as np


def volume(grader, labels_original, score, windowSize, thre=250):
    y = np.asarray(labels_original)
    n = len(y)
    positives = int(y.sum())
    seg = grader.range_convers_new(y)
    thresholds = np.sort(-score)[np.linspace(0, n - 1, thre).astype(int)]
    # First descending threshold passed by each score; ties use the inclusive official test.
    bins = np.searchsorted(thresholds, -score, side="left")

    def cumulative(b, weights=None):
        return np.cumsum(np.bincount(b, weights=weights, minlength=thre))[:thre]

    predicted = cumulative(bins)
    base_hits = cumulative(bins[y == 1])
    widx = np.arange(windowSize + 1)
    tprs = np.zeros((len(widx), thre + 2))
    fprs = np.zeros_like(tprs)
    precs = np.ones((len(widx), thre + 1))
    tprs[:, -1] = 1
    fprs[:, -1] = 1
    for w in widx:
        ext = grader.sequencing(y, seg, w)
        groups = grader.new_sequence(ext, seg, w)
        shoulder = (y == 0) & (ext > 0)
        extra = cumulative(bins[shoulder], ext[shoulder])
        hits = base_hits + extra
        # All original positives have label 1. Only correctly predicted shoulder
        # elements are retained in the official per-threshold soft labels.
        effective = positives + 0.5 * extra
        existence = cumulative(np.array([bins[a : b + 1].min() for a, b in groups])) / len(groups)
        tprs[w, 1:-1] = np.minimum(1, hits / effective) * existence
        fprs[w, 1:-1] = (predicted - hits) / (n - effective)
        precs[w, 1:] = hits / predicted
    roc = np.sum(np.diff(fprs, axis=1) * (tprs[:, 1:] + tprs[:, :-1]) * 0.5, axis=1)
    pr = np.sum((tprs[:, 1:-1] - tprs[:, :-2]) * precs[:, 1:], axis=1)
    return tprs, fprs, precs, widx, sum(roc) / len(roc), sum(pr) / len(pr)


def install(paper):
    name = "evaluation.basic_metrics" if paper else "TSB_AD.evaluation.basic_metrics"
    module = importlib.import_module(name)
    module.basic_metricor.RangeAUC_volume_opt = volume

"""Label-free sample features and tail selections for the v2 collection.

Every feature here is computable before any adaptation step: prompt statistics come from the
input text and the frozen model forward, prefix statistics from the frozen model's own
generation. No reference answer enters this module.
"""

import numpy as np

MEASURED = (
    "input_ce",
    "prefix_ce",
    "prompt_tokens",
    "valid_prefix_tokens",
    "input_nll_std",
    "input_nll_max",
    "prefix_nll_std",
    "prefix_nll_max",
)
TEXT = ("text_chars", "digit_chars", "operator_chars")
ALL = MEASURED + TEXT

OPERATORS = "+-*/=×÷"


def text_of(record):
    return record["instruction"] + ("\n" + record["input"] if record["input"] else "")


def text_features(record):
    text = text_of(record)
    return dict(
        text_chars=len(text),
        digit_chars=sum(1 for ch in text if ch.isdigit()),
        operator_chars=sum(1 for ch in text if ch in OPERATORS),
    )


def ranks(values):
    """Average ranks, so tied values share the mean position."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    sorted_v = v[order]
    out = np.empty(len(v), dtype=np.float64)
    i, n = 0, len(v)
    while i < n:
        j = i
        while j + 1 < n and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        out[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    if denom <= 0.0:
        return float("nan")
    return float((ra * rb).sum() / denom)


def tail_mask(values, frac, side):
    """Select the `frac` share of entries with the largest or smallest value."""
    v = np.asarray(values, dtype=np.float64)
    k = max(int(round(frac * len(v))), 2)
    order = np.argsort(v, kind="stable")
    mask = np.zeros(len(v), dtype=bool)
    mask[order[-k:] if side == "high" else order[:k]] = True
    return mask


def batch_mean(values, pairs):
    """Batch-level feature of a two-question batch: the mean of its two questions."""
    return np.asarray(values, dtype=np.float64)[pairs].mean(1)


def batch_max(values, pairs):
    return np.asarray(values, dtype=np.float64)[pairs].max(1)


def batch_min(values, pairs):
    return np.asarray(values, dtype=np.float64)[pairs].min(1)
